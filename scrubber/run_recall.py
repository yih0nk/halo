"""Runs the no-shortlist attack: `python -m scrubber.run_recall --attacker <id> --scrub-with <model> --json <path>`."""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

from scrubber.baselines import read_jsonl, scrub_regex
from scrubber.infer import generate_outputs, load_model
from scrubber.recall_attack import GUESSES, SPLITS, build_prompt, build_reports, format_table

ATTACKER = "Qwen/Qwen3-30B-A3B-Instruct-2507"
DEV_SPLITS = "dev-wiki-strict,dev-human-strict"
GUESS_TOKENS = 128  # room for GUESSES full names
SCRUB_SEED = 0  # the sampling seed of the scrubs the attacker reads


def builtin_systems(rows: list[dict]) -> dict[str, dict[str, str]]:
    """The texts that need no model: the document itself, its reference scrub and the regex baseline's scrub."""
    return {
        "original": {row["id"]: row["prompt"][-1]["content"] for row in rows},
        "reference": {row["id"]: row["gold"] for row in rows},
        "regex": {row["id"]: scrub_regex(row) for row in rows},
    }


def read_scrubs(path: Path) -> dict[str, str]:
    """The seed-0 scrubs of a file written by `run_eval --scrubs`: {document id: scrub}."""
    return {row["id"]: row["output"] for row in read_jsonl(path) if row.get("seed", SCRUB_SEED) == SCRUB_SEED}


def scrub_with(model_id: str, rows: list[dict], batch_size: int) -> dict[str, str]:
    """Scrub the rows with a model under each row's own instruction, then free the GPU for the attacker."""
    tokenizer, model = load_model(model_id)
    produced = generate_outputs(tokenizer, model, rows, SCRUB_SEED, batch_size=batch_size)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {row["id"]: row["output"] for row in produced}


def ask_attacker(tokenizer, model, texts: dict[str, str], batch_size: int) -> dict[str, str]:
    """The attacker's reply for each text, decoded greedily; long texts go first so a batch pads little."""
    asked = [{"id": doc_id, "prompt": build_prompt(text)} for doc_id, text in texts.items()]
    asked.sort(key=lambda row: -len(row["prompt"][0]["content"]))
    replies = generate_outputs(
        tokenizer, model, asked, 0, temperature=0, max_new_tokens=GUESS_TOKENS, batch_size=batch_size
    )
    return {row["id"]: row["output"] for row in replies}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attacker", default=ATTACKER, help="Hub id or local path of the model that guesses")
    parser.add_argument("--splits", default=DEV_SPLITS, help=f"separated by commas, from: {', '.join(SPLITS)}")
    parser.add_argument("--texts", default="original,reference,regex", help="texts that need no model, to attack")
    parser.add_argument("--scrub-with", nargs="*", default=[], help="models whose seed-0 scrubs are attacked")
    parser.add_argument("--scrubs", nargs="*", default=[], help="NAME=PATH of a file written by run_eval --scrubs")
    parser.add_argument("--limit", type=int, help="only the first N documents of each split")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--json", type=Path, required=True, help="write the report to this path")
    parser.add_argument("--replies", type=Path, help="also write every text and reply as JSON lines to this path")
    args = parser.parse_args()
    splits = {name: SPLITS[name]()[: args.limit] for name in args.splits.split(",")}
    everything = [row for rows in splits.values() for row in rows]
    texts = {name: held for name, held in builtin_systems(everything).items() if name in args.texts.split(",")}
    for named in args.scrubs:
        name, _, path = named.partition("=")
        if not path or name in texts:
            raise SystemExit(f"--scrubs takes NAME=PATH with a name not in use, got {named!r}")
        texts[name] = read_scrubs(Path(path))
        absent = [row["id"] for row in everything if row["id"] not in texts[name]]
        if absent:
            raise SystemExit(f"{path} has no seed-{SCRUB_SEED} scrub for {len(absent)} documents, such as {absent[0]}")
    for model_id in args.scrub_with:
        texts[f"scrubbed by {model_id}"] = scrub_with(model_id, everything, 4 * args.batch_size)
    tokenizer, model = load_model(args.attacker)
    systems = {
        name: {"texts": held, "replies": ask_attacker(tokenizer, model, held, args.batch_size)}
        for name, held in texts.items()
    }
    reports = build_reports(splits, systems)
    report = {
        "attacker": args.attacker,
        "guesses": GUESSES,
        "guess_tokens": GUESS_TOKENS,
        "scrub_seed": SCRUB_SEED,
        "batch_size": args.batch_size,
        "limit": args.limit,
        "scrub_files": args.scrubs,
        "reports": reports,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.replies:
        written = [
            {
                "split": split,
                "system": name,
                "id": row["id"],
                "text": held["texts"][row["id"]],
                "reply": held["replies"][row["id"]],
            }
            for name, held in systems.items()
            for split, rows in splits.items()
            for row in rows
        ]
        lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in written)
        args.replies.parent.mkdir(parents=True, exist_ok=True)
        args.replies.write_text(lines, encoding="utf-8")
    sys.stdout.write(format_table(reports))


if __name__ == "__main__":
    main()
