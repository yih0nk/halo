"""Modal jobs on the public Halo image: `modal run scrubber/modal_jobs.py::train` and `::infer --out <dir>`."""

import json
import subprocess
import sys
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_DIR = "/workspace"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PROJECT_DIR = "/root/project"
DATA_DIR = "/tmp/scrubber/data"  # the path the training configs name
MODELS_DIR = "/cache/models"

app = modal.App("halo-scrubber")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/cache/hf",
            "PYTHONPATH": f"{HALO_DIR}:{PROJECT_DIR}",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(Path(__file__).parent, f"{PROJECT_DIR}/scrubber", ignore=["__pycache__", "tests"])
)
cache = modal.Volume.from_name("halo-scrubber-cache", create_if_missing=True, version=2)


def _generate_data(data_seed: int) -> None:
    command = [sys.executable, "-m", "scrubber.generate", "--out", DATA_DIR, "--seed", str(data_seed)]
    subprocess.run(command, check=True, cwd=PROJECT_DIR)


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=3600)
def run_model(model: str, split: str, seeds: list[int], limit: int | None, data_seed: int) -> dict[int, list[dict]]:
    """Generate the data in the container, run the model once per seed and return the outputs."""
    _generate_data(data_seed)
    results = {}
    for seed in seeds:
        out = Path(DATA_DIR).parent / f"outputs-seed{seed}.jsonl"
        command = [sys.executable, "-m", "scrubber.infer", "--model", model, "--seed", str(seed)]
        command += ["--data", f"{DATA_DIR}/{split}.jsonl", "--out", str(out)]
        subprocess.run([*command, *(["--limit", str(limit)] if limit else [])], check=True, cwd=PROJECT_DIR)
        results[seed] = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    cache.commit()
    return results


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=2 * 3600, memory=32768)
def train_model(config: str, name: str, overrides: list[str], data_seed: int) -> str:
    """Train with Halo's SFT script, merge the adapter and return the merged model's path on the volume."""
    _generate_data(data_seed)
    run_dir, merged = Path(f"/cache/runs/{name}"), Path(f"{MODELS_DIR}/{name}")
    command = [sys.executable, "scripts/training/sft.py", f"{PROJECT_DIR}/scrubber/configs/{config}"]
    subprocess.run([*command, f"--output_dir={run_dir}", *overrides], check=True, cwd=HALO_DIR)
    checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
    merge = [sys.executable, "scripts/after_training/merge_peft_adapters.py"]
    subprocess.run(
        [*merge, "--adapter_dir", str(checkpoints[-1]), "--output_dir", str(merged)], check=True, cwd=HALO_DIR
    )
    cache.commit()
    return str(merged)


@app.local_entrypoint()
def train(config: str = "sft-lora.yaml", name: str = "sft-lora", overrides: str = "", data_seed: int = 0) -> None:
    """Train and merge; `--overrides` takes Halo CLI overrides separated by spaces, such as `--max_steps=5`."""
    merged = train_model.remote(config, name, overrides.split(), data_seed)
    sys.stdout.write(f"merged model on the volume: {merged}\n")


@app.local_entrypoint()
def infer(
    out: str, model: str = BASE_MODEL, split: str = "eval", seeds: str = "0,1,2", limit: int = 0, data_seed: int = 0
) -> None:
    """Write `<out>/outputs-seed<N>.jsonl` for each seed; `--split eval-written` runs the model-written documents."""
    results = run_model.remote(model, split, [int(seed) for seed in seeds.split(",")], limit or None, data_seed)
    for seed, rows in results.items():
        path = Path(out) / f"outputs-seed{seed}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        sys.stdout.write(f"wrote {len(rows)} outputs to {path}\n")
