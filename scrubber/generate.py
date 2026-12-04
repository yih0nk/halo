"""Writes the train and eval splits as JSONL: `python -m scrubber.generate --out <dir>`."""

import argparse
import json
import random
import sys
from pathlib import Path

from scrubber.details import POOLS
from scrubber.documents import build_document, build_record
from scrubber.templates import FRAGMENTS, KINDS

LEVELS = (1, 2)  # 1: direct identifiers only; 2: adds one indirect identifier


def compose_slotted_text(split: str, kind: str, level: int, rng: random.Random) -> str:
    """Pick an opening, one or two bodies, the indirect sentence at level 2 and a closing from the split's set."""
    fragments = FRAGMENTS[split][kind]
    bodies = rng.sample(fragments["body"], rng.choice((1, 2)))
    middle = [bodies[0], *([rng.choice(fragments["indirect"])] if level == 2 else []), *bodies[1:]]
    separator = "\n" if kind == "support_chat" else "\n\n"
    return separator.join([rng.choice(fragments["open"]), *middle, rng.choice(fragments["close"])])


def generate_split(split: str, count: int, seed: int) -> list[dict]:
    """The first `count` rows of a split: row i depends only on the seed, the split and i."""
    rows = []
    for index in range(count):
        rng = random.Random(f"{seed}:{split}:{index}")
        kind, level = KINDS[index % len(KINDS)], LEVELS[(index // len(KINDS)) % len(LEVELS)]
        truth = build_document(compose_slotted_text(split, kind, level, rng), rng, POOLS[split])
        rows.append(build_record(f"{split}-{index:05d}", split, kind, level, truth))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="directory that receives train.jsonl and eval.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train", type=int, default=2000, help="number of training documents")
    parser.add_argument("--eval", type=int, default=300, help="number of eval documents")
    args = parser.parse_args()
    for split, count in (("train", args.train), ("eval", args.eval)):
        write_jsonl(args.out / f"{split}.jsonl", generate_split(split, count, args.seed))
        sys.stdout.write(f"wrote {count} documents to {args.out / f'{split}.jsonl'}\n")


if __name__ == "__main__":
    main()
