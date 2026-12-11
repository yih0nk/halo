"""Modal jobs for baselines: `modal run scrubber/modal_baselines.py::gliner --out <json>`, `::zero_shot --name <name>`."""

import os
import subprocess
import sys
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"  # the image every model run uses
PROJECT_DIR = "/root/project"
RESULTS_DIR = "/cache/results"  # reports are kept on the volume, so a run outlives the machine that launched it

app = modal.App("halo-scrubber-baselines")
gliner_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("gliner==0.2.30", "torch==2.8.0", "sentencepiece==0.2.3", "protobuf==7.37.0", "tiktoken==0.14.0")
    .env({"PYTHONPATH": PROJECT_DIR, "HF_HOME": "/cache/hf"})
    .add_local_dir(Path(__file__).parent, f"{PROJECT_DIR}/scrubber", ignore=["__pycache__", "tests"])
)
halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/cache/hf", "PYTHONPATH": f"/workspace:{PROJECT_DIR}"})
    .add_local_dir(Path(__file__).parent, f"{PROJECT_DIR}/scrubber", ignore=["__pycache__", "tests"])
)
cache = modal.Volume.from_name("halo-scrubber-cache", create_if_missing=True, version=2)


@app.function(image=gliner_image, gpu="T4", volumes={"/cache": cache}, timeout=3600)
def run_gliner(splits: str) -> tuple[str, str]:
    """Mask the named eval splits with GLiNER and score them; returns the printed table and the report JSON."""
    report = Path("/tmp/gliner/report.json")
    command = [sys.executable, "-m", "scrubber.gliner_baseline", "--splits", splits, "--json", str(report)]
    table = subprocess.run(command, check=True, cwd=PROJECT_DIR, stdout=subprocess.PIPE, text=True).stdout
    cache.commit()
    return table, report.read_text(encoding="utf-8")


@app.function(image=halo_image, gpu="H100", volumes={"/cache": cache}, timeout=2 * 3600, memory=65536)
def run_zero_shot(model: str, name: str, arguments: list[str]) -> str:
    """Run the one-command eval on a model as it is and keep the report on the volume as `results/<name>.json`."""
    report = Path(RESULTS_DIR) / f"{name}.json"
    command = [sys.executable, "-m", "scrubber.run_eval", "--model", model, "--json", str(report), *arguments]
    table = subprocess.run(command, check=True, cwd=PROJECT_DIR, stdout=subprocess.PIPE, text=True).stdout
    report.with_suffix(".txt").write_text(table, encoding="utf-8")
    cache.commit()
    return table


@app.function(image=halo_image, gpu="H100", volumes={"/cache": cache}, timeout=3600, memory=65536)
def run_long(model: str, name: str, arguments: list[str]) -> str:
    """Score a model on the long documents, whole and in pieces, and keep `results/<name>.json` on the volume."""
    report = Path(RESULTS_DIR) / f"{name}.json"
    command = [sys.executable, "-m", "scrubber.run_long", "--model", model, "--json", str(report), *arguments]
    table = subprocess.run(command, check=True, cwd=PROJECT_DIR, stdout=subprocess.PIPE, text=True).stdout
    report.with_suffix(".txt").write_text(table, encoding="utf-8")
    cache.commit()
    return table


@app.function(image=halo_image, gpu="H100", volumes={"/cache": cache}, timeout=2700, memory=32768)
def run_training(config: str, name: str) -> str:
    """Train a config with Halo's SFT script as modal_jobs.py does, merge the adapter and keep `models/<name>`."""
    data, run_dir, merged = "/tmp/scrubber/data", Path(f"/cache/runs/{name}"), Path(f"/cache/models/{name}")
    subprocess.run(
        [sys.executable, "-m", "scrubber.generate", "--out", data, "--seed", "0"], check=True, cwd=PROJECT_DIR
    )
    command = [sys.executable, "scripts/training/sft.py", f"{PROJECT_DIR}/scrubber/configs/{config}"]
    memory = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}  # as in modal_jobs.py's image
    subprocess.run([*command, f"--output_dir={run_dir}"], check=True, cwd="/workspace", env=memory)
    checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
    merge = [sys.executable, "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(checkpoints[-1])]
    subprocess.run([*merge, "--output_dir", str(merged)], check=True, cwd="/workspace")
    cache.commit()
    return str(merged)


@app.function(image=halo_image, gpu="H100", volumes={"/cache": cache}, timeout=3600, memory=65536)
def run_recall(name: str, arguments: list[str]) -> str:
    """Run the no-shortlist attack and keep `results/<name>.json` and every reply on the volume."""
    report = Path(RESULTS_DIR) / f"{name}.json"
    command = [sys.executable, "-m", "scrubber.run_recall", "--json", str(report), *arguments]
    command += ["--replies", str(report.with_suffix(".replies.jsonl"))]
    table = subprocess.run(command, check=True, cwd=PROJECT_DIR, stdout=subprocess.PIPE, text=True).stdout
    report.with_suffix(".txt").write_text(table, encoding="utf-8")
    cache.commit()
    return table


@app.local_entrypoint()
def zero_shot(name: str, model: str = "Qwen/Qwen3-30B-A3B-Instruct-2507", arguments: str = "") -> None:
    """Score `--model` untuned with run_eval; with `modal run --detach` the report waits on the volume."""
    sys.stdout.write(run_zero_shot.remote(model, name, arguments.split()))


@app.local_entrypoint()
def gliner(out: str, splits: str = "eval,eval-written,eval-transfer,eval-human,eval-wiki,dev-wiki") -> None:
    """Write the GLiNER report of `--splits` to `--out`; one run, since the masker has no randomness."""
    table, report = run_gliner.remote(splits)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(report, encoding="utf-8")
    sys.stdout.write(table)


@app.local_entrypoint()
def long_documents(name: str, model: str = "Qwen/Qwen3-4B-Instruct-2507", arguments: str = "") -> None:
    """Score `--model` on the long documents with run_long; the report waits on the volume."""
    sys.stdout.write(run_long.remote(model, name, arguments.split()))


@app.local_entrypoint()
def recall_attack(name: str, arguments: str = "") -> None:
    """Attack scrubs with run_recall, for example `--arguments "--scrub-with <model>"`; the report waits on the volume."""
    call = run_recall.spawn(name, arguments.split())  # not tied to this machine: read the report from the volume
    sys.stdout.write(f"started {call.object_id}\n")


@app.local_entrypoint()
def retrain(config: str = "sft-both.yaml", name: str = "sft-both-rerun") -> None:
    """Train `--config` again and keep the merged model on the volume as `models/<name>`; run with `--detach`."""
    call = run_training.spawn(config, name)
    sys.stdout.write(f"started {call.object_id}\n")


@app.local_entrypoint()
def score(name: str, model: str, arguments: str = "") -> None:
    """Score `--model` with run_eval as a call that outlives this machine; the report waits on the volume."""
    call = run_zero_shot.spawn(model, name, arguments.split())
    sys.stdout.write(f"started {call.object_id}\n")
