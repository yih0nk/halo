"""Modal jobs for baselines: `modal run scrubber/modal_baselines.py::gliner --out <json>`, `::zero_shot --name <name>`."""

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
    sys.stdout.write(run_recall.remote(name, arguments.split()))
