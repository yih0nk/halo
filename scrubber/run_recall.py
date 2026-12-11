"""Runs the no-shortlist attack: `python -m scrubber.run_recall --attacker <id> --scrub-with <model> --json <path>`."""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

from scrubber.baselines import read_jsonl, scrub_regex
from scrubber.infer import generate_outputs, load_model
from scrubber.recall_attack import GUESSES, build_prompt, shift_replies, summarize_attack
from scrubber.run_eval import build_eval_splits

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
    scrubs = {
        row["id"]: row["output"] for row in generate_outputs(tokenizer, model, rows, SCRUB_SEED, batch_size=batch_size)
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return scrubs


def ask_attacker(tokenizer, model, texts: dict[str, str], batch_size: int) -> dict[str, str]:
    """The attacker's reply for each text, decoded greedily; long texts go first so a batch pads little."""
    asked = [{"id": doc_id, "prompt": build_prompt(text)} for doc_id, text in texts.items()]
    asked.sort(key=lambda row: -len(row["prompt"][0]["content"]))
    replies = generate_outputs(
        tokenizer, model, asked, 0, temperature=0, max_new_tokens=GUESS_TOKENS, batch_size=batch_size
    )
    return {row["id"]: row["output"] for row in replies}


def format_table(reports: dict) -> str:
    """One line per split and system: people, share removed, and share named of all and of the removed."""
    header = f"{'split':<22}{'text':<34}{'people':>7}{'removed':>9}{'named':>8}{'in part':>9}{'removed, named':>16}{'in part':>9}"
    lines = [header]
    for split, by_system in reports.items():
        for system, report in by_system.items():
            cells = [
                report[key]["rate"]
                for key in ("removed", "named", "named_in_part", "removed_named", "removed_named_in_part")
            ]
            shown = ["     n/a" if rate is None else f"{100 * rate:>7.1f}%" for rate in cells]
            lines.append(
                f"{split:<22}{system:<34}{report['people']:>7}{shown[0]:>9}{shown[1]:>8}{shown[2]:>9}{shown[3]:>16}{shown[4]:>9}"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attacker", default=ATTACKER, help="Hub id or local path of the model that guesses")
    parser.add_argument("--splits", default=DEV_SPLITS, help="splits run_eval knows, separated by commas")
    parser.add_argument("--scrub-with", nargs="*", default=[], help="models whose seed-0 scrubs are attacked")
    parser.add_argument("--scrubs", nargs="*", default=[], help="NAME=PATH of a file written by run_eval --scrubs")
    parser.add_argument("--limit", type=int, help="only the first N documents of each split")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--json", type=Path, required=True, help="write the report to this path")
    parser.add_argument("--replies", type=Path, help="also write every text and reply as JSON lines to this path")
    args = parser.parse_args()
    names = args.splits.split(",")
    splits = {name: rows[: args.limit] for name, rows in build_eval_splits(0).items() if name in names}
    everything = [row for rows in splits.values() for row in rows]
    systems = builtin_systems(everything)
    for model_id in args.scrub_with:
        systems[f"scrubbed by {model_id}"] = scrub_with(model_id, everything, 4 * args.batch_size)
    for named in args.scrubs:
        name, _, path = named.partition("=")
        systems[name] = read_scrubs(Path(path))
    tokenizer, model = load_model(args.attacker)
    reports: dict[str, dict] = {name: {} for name in splits}
    written = []
    for system, texts in systems.items():
        texts = {row["id"]: texts.get(row["id"]) or "" for row in everything}
        replies = ask_attacker(tokenizer, model, texts, args.batch_size)
        for name, rows in splits.items():
            reports[name][system] = summarize_attack(rows, texts, replies)
            if system == "reference":
                reports[name]["reference, another text's guesses"] = summarize_attack(
                    rows, texts, shift_replies(rows, replies)
                )
            written += [
                {
                    "split": name,
                    "system": system,
                    "id": row["id"],
                    "text": texts[row["id"]],
                    "reply": replies[row["id"]],
                }
                for row in rows
            ]
    report = {"attacker": args.attacker, "guesses": GUESSES, "scrub_seed": SCRUB_SEED, "reports": reports}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.replies:
        args.replies.parent.mkdir(parents=True, exist_ok=True)
        args.replies.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in written), encoding="utf-8"
        )
    sys.stdout.write(format_table(reports))


if __name__ == "__main__":
    main()
