"""Modal jobs for baselines that need their own image: `modal run scrubber/modal_baselines.py::gliner --out <json>`."""

import subprocess
import sys
from pathlib import Path

import modal

PROJECT_DIR = "/root/project"

app = modal.App("halo-scrubber-baselines")
gliner_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("gliner==0.2.30", "torch==2.8.0", "sentencepiece==0.2.3", "protobuf==7.37.0", "tiktoken==0.14.0")
    .env({"PYTHONPATH": PROJECT_DIR, "HF_HOME": "/cache/hf"})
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


@app.local_entrypoint()
def gliner(out: str, splits: str = "eval,eval-written,eval-transfer,eval-human,eval-wiki,dev-wiki") -> None:
    """Write the GLiNER report of `--splits` to `--out`; one run, since the masker has no randomness."""
    table, report = run_gliner.remote(splits)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(report, encoding="utf-8")
    sys.stdout.write(table)
