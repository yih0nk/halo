"""Modal jobs on the public Halo image: `modal run scrubber/modal_jobs.py::baseline --out <dir>`."""

import json
import subprocess
import sys
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PROJECT_DIR = "/root/project"

app = modal.App("halo-scrubber")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/cache/hf", "PYTHONPATH": PROJECT_DIR})
    .add_local_dir(Path(__file__).parent, f"{PROJECT_DIR}/scrubber", ignore=["__pycache__", "tests"])
)
cache = modal.Volume.from_name("halo-scrubber-cache", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=3600)
def run_model(model: str, seeds: list[int], limit: int | None, data_seed: int) -> dict[int, list[dict]]:
    """Generate the eval split in the container, run the model once per seed and return the outputs."""
    work = Path("/tmp/scrubber")
    subprocess.run(
        [sys.executable, "-m", "scrubber.generate", "--out", str(work / "data"), "--seed", str(data_seed)],
        check=True,
        cwd=PROJECT_DIR,
    )
    results = {}
    for seed in seeds:
        out = work / f"outputs-seed{seed}.jsonl"
        command = [sys.executable, "-m", "scrubber.infer", "--model", model, "--seed", str(seed)]
        command += ["--data", str(work / "data" / "eval.jsonl"), "--out", str(out)]
        subprocess.run([*command, *(["--limit", str(limit)] if limit else [])], check=True, cwd=PROJECT_DIR)
        results[seed] = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    cache.commit()
    return results


@app.local_entrypoint()
def baseline(out: str, model: str = BASE_MODEL, seeds: str = "0,1,2", limit: int = 0, data_seed: int = 0) -> None:
    """Write `<out>/outputs-seed<N>.jsonl` for each seed; score them with scrubber.evaluate."""
    results = run_model.remote(model, [int(seed) for seed in seeds.split(",")], limit or None, data_seed)
    for seed, rows in results.items():
        path = Path(out) / f"outputs-seed{seed}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        sys.stdout.write(f"wrote {len(rows)} outputs to {path}\n")
