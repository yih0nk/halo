"""Modal jobs on the public Halo image: `modal run scrubber/modal_jobs.py::train`, `::infer --out <dir>`, `::sample`."""

import json
import os
import shutil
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
GRPO_DIR = "/cache/data/grpo"  # the GRPO configs name their dataset here
WHITECIRCLE_KEY = "WHITECIRCLE_API_KEY"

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
presidio_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "presidio-analyzer==2.2.358",
        "spacy==3.8.7",
        "click==8.1.8",  # spacy imports it and this release does not pull it in
        "https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl",
    )
    .env({"PYTHONPATH": PROJECT_DIR})
    .add_local_dir(Path(__file__).parent, f"{PROJECT_DIR}/scrubber", ignore=["__pycache__", "tests"])
)
cache = modal.Volume.from_name("halo-scrubber-cache", create_if_missing=True, version=2)
whitecircle_secret = modal.Secret.from_dict({WHITECIRCLE_KEY: os.environ.get(WHITECIRCLE_KEY, "")})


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


@app.function(image=presidio_image, timeout=3600)
def run_presidio(splits: list[str]) -> dict[str, list[dict]]:
    """Scrub the eval splits with Presidio's default recognisers and return the outputs per split."""
    _generate_data(0)
    results = {}
    for split in splits:
        out = Path(DATA_DIR).parent / f"presidio-{split}.jsonl"
        command = [sys.executable, "-m", "scrubber.presidio_baseline", "--data", f"{DATA_DIR}/{split}.jsonl"]
        subprocess.run([*command, "--out", str(out)], check=True, cwd=PROJECT_DIR)
        results[split] = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    return results


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=2 * 3600, memory=65536)
def run_attack_command(model: str, systems: str) -> tuple[str, str]:
    """Run the re-identification attack over the planted eval splits; `systems` is the JSON of scrubbed texts."""
    _generate_data(0)
    work = Path(DATA_DIR).parent
    (work / "systems.json").write_text(systems, encoding="utf-8")
    command = [sys.executable, "-m", "scrubber.attack", "--model", model, "--systems", str(work / "systems.json")]
    command += ["--out", str(work / "attack.json"), "--data"]
    command += [f"{DATA_DIR}/{split}.jsonl" for split in ("eval", "eval-written", "eval-transfer")]
    table = subprocess.run(command, check=True, cwd=PROJECT_DIR, capture_output=True, text=True).stdout
    cache.commit()
    return table, (work / "attack.json").read_text(encoding="utf-8")


@app.function(image=image, secrets=[whitecircle_secret], timeout=1800)
def sync_whitecircle_policies(environment_id: str, region: str, create: bool) -> str:
    """List the account, then run Halo's policy tool on configs/whitecircle-policies.json; a dry run unless `create`."""
    listing = [sys.executable, "-m", "scrubber.whitecircle_judge", "--describe", "--region", region]
    tool = [sys.executable, "scripts/before_training/create_whitecircle_policies.py", "--region", region]
    tool += [
        "--environment-id",
        environment_id,
        "--policies",
        f"{PROJECT_DIR}/scrubber/configs/whitecircle-policies.json",
    ]
    described = subprocess.run(listing, cwd=PROJECT_DIR, capture_output=True, text=True)
    synced = subprocess.run([*tool, *([] if create else ["--dry-run"])], cwd=HALO_DIR, capture_output=True, text=True)
    return "".join(run.stdout + run.stderr for run in (described, synced))


@app.function(image=image, secrets=[whitecircle_secret], timeout=3600)
def run_whitecircle_judge(systems: str, splits: list[str], arguments: list[str], resume: str) -> str:
    """Judge the scrubs in the `systems` JSON with White Circle, keeping the verdicts in `resume`; returns the report."""
    _generate_data(0)
    work = Path(DATA_DIR).parent
    (work / "systems.json").write_text(systems, encoding="utf-8")
    command = [sys.executable, "-m", "scrubber.whitecircle_judge", "--systems", str(work / "systems.json")]
    if resume:
        (work / "resume.json").write_text(resume, encoding="utf-8")
        command += ["--resume", str(work / "resume.json")]
    command += ["--out", str(work / "judge.json"), *arguments]
    subprocess.run([*command, "--data", *(f"{DATA_DIR}/{split}.jsonl" for split in splits)], cwd=PROJECT_DIR)
    report = work / "judge.json"
    return report.read_text(encoding="utf-8") if report.exists() else ""


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=2 * 3600, memory=65536)
def run_eval_command(model: str, arguments: list[str]) -> tuple[str, str]:
    """Run the one-command eval as the judges do, with no token in the environment; returns its table and JSON."""
    report = Path("/tmp/scrubber-eval/report.json")
    command = [sys.executable, "-m", "scrubber.run_eval", "--model", model, "--json", str(report), *arguments]
    table = subprocess.run(command, check=True, cwd=PROJECT_DIR, capture_output=True, text=True).stdout
    cache.commit()
    return table, report.read_text(encoding="utf-8")


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=2 * 3600, memory=32768)
def train_model(script: str, config: str, name: str, overrides: list[str], data_seed: int) -> str:
    """Train with a Halo training script, merge the adapter and return the merged model's path on the volume."""
    _generate_data(data_seed)
    run_dir, merged = Path(f"/cache/runs/{name}"), Path(f"{MODELS_DIR}/{name}")
    shutil.rmtree(
        run_dir, ignore_errors=True
    )  # a preempted attempt leaves its checkpoints; Modal's restart starts over
    command = [sys.executable, f"scripts/training/{script}", f"{PROJECT_DIR}/scrubber/configs/{config}"]
    subprocess.run([*command, f"--output_dir={run_dir}", *overrides], check=True, cwd=HALO_DIR)
    checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
    merge = [sys.executable, "scripts/after_training/merge_peft_adapters.py"]
    subprocess.run(
        [*merge, "--adapter_dir", str(checkpoints[-1]), "--output_dir", str(merged)], check=True, cwd=HALO_DIR
    )
    cache.commit()
    return str(merged)


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=3 * 3600)
def sample_groups(
    model: str, samples: int, data_seed: int, limit: int, temperature: float, top_p: float, files: list[str], name: str
) -> str:
    """Sample several scrubs per training document, score them and write the offline GRPO rows to the volume."""
    _generate_data(data_seed)
    work, out = Path(DATA_DIR).parent, Path(f"{GRPO_DIR}/{name}.jsonl")
    documents = [f"{DATA_DIR}/{file}.jsonl" for file in files]
    lines = [line for path in documents for line in Path(path).read_text(encoding="utf-8").splitlines()[:limit]]
    (work / "train-all.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (work / "train-repeated.jsonl").write_text("".join(f"{line}\n" * samples for line in lines), encoding="utf-8")
    command = [sys.executable, "-m", "scrubber.infer", "--model", model, "--batch-size", "128"]
    command += ["--temperature", str(temperature), "--top-p", str(top_p), "--seed", str(data_seed)]
    command += ["--data", str(work / "train-repeated.jsonl"), "--out", str(work / "samples.jsonl")]
    subprocess.run(command, check=True, cwd=PROJECT_DIR)
    build = [sys.executable, "-m", "scrubber.grpo_data", "--data", str(work / "train-all.jsonl")]
    build += ["--outputs", str(work / "samples.jsonl"), "--out", str(out)]
    summary = subprocess.run(build, check=True, cwd=PROJECT_DIR, capture_output=True, text=True).stdout
    out.with_suffix(".samples.jsonl").write_bytes((work / "samples.jsonl").read_bytes())
    cache.commit()
    return summary


@app.local_entrypoint()
def train(
    config: str = "sft-lora.yaml",
    name: str = "sft-lora",
    script: str = "sft.py",
    overrides: str = "",
    data_seed: int = 0,
) -> None:
    """Train and merge; `--overrides` takes Halo CLI overrides separated by spaces, such as `--max_steps=5`."""
    merged = train_model.remote(script, config, name, overrides.split(), data_seed)
    sys.stdout.write(f"merged model on the volume: {merged}\n")


@app.local_entrypoint()
def evaluate(model: str = BASE_MODEL, out: str = "", arguments: str = "") -> None:
    """Run `python -m scrubber.run_eval` in the image; `--out` saves the JSON, `--arguments "--limit 8"` passes flags."""
    table, report = run_eval_command.remote(model, arguments.split())
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(report, encoding="utf-8")
    sys.stdout.write(table)


@app.local_entrypoint()
def attack(systems: str, out: str, model: str = "Qwen/Qwen3-30B-A3B-Instruct-2507") -> None:
    """Attack the scrubs in the `--systems` JSON file with `--model` and save the accuracies to `--out`."""
    table, report = run_attack_command.remote(model, Path(systems).read_text(encoding="utf-8"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(report, encoding="utf-8")
    sys.stdout.write(table)


@app.local_entrypoint()
def whitecircle_policies(environment_id: str, region: str = "us", create: bool = False) -> None:
    """Show what Halo's policy tool would change in the White Circle environment; `--create` makes the change."""
    sys.stdout.write(sync_whitecircle_policies.remote(environment_id, region, create))


@app.local_entrypoint()
def whitecircle_judge(
    systems: str,
    out: str,
    environment_id: str,
    policies: str,
    max_checks: int,
    splits: str = "eval,eval-written,eval-transfer,eval-human",
    limit: int = 0,
    region: str = "us",
    resume: str = "",
    arguments: str = "",
) -> None:
    """Judge the scrubs of `--systems` with the White Circle `--policies` (ids); `--resume` keeps an earlier report's verdicts."""
    flags = ["--environment-id", environment_id, "--policies", policies, "--region", region]
    flags += ["--max-checks", str(max_checks), *(["--limit", str(limit)] if limit else []), *arguments.split()]
    earlier = Path(resume).read_text(encoding="utf-8") if resume else ""
    report = run_whitecircle_judge.remote(Path(systems).read_text(encoding="utf-8"), splits.split(","), flags, earlier)
    if report:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(report, encoding="utf-8")


@app.local_entrypoint()
def presidio(out: str, splits: str = "eval,eval-written,eval-transfer,eval-human") -> None:
    """Write `<out>/<split>.jsonl` with Presidio's scrubs; score each with scrubber.evaluate."""
    for split, rows in run_presidio.remote(splits.split(",")).items():
        path = Path(out) / f"{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        sys.stdout.write(f"wrote {len(rows)} outputs to {path}\n")


@app.local_entrypoint()
def sample(
    model: str = f"{MODELS_DIR}/sft-lora-v2",
    samples: int = 6,
    data_seed: int = 1,
    limit: int = 1000,
    temperature: float = 1.0,
    top_p: float = 0.95,
    files: str = "train,train-written",
    name: str = "train-grpo",
) -> None:
    """Write the offline GRPO dataset `--name` on the volume from `--limit` documents of each of `--files`."""
    summary = sample_groups.remote(model, samples, data_seed, limit, temperature, top_p, files.split(","), name)
    sys.stdout.write(summary)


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
