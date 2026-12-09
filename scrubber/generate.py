"""Writes the template and model-written splits and the SFT rows: `python -m scrubber.generate --out <dir>`."""

import argparse
import json
import random
import sys
from pathlib import Path

from scrubber.baselines import read_jsonl
from scrubber.details import POOLS
from scrubber.documents import (
    STRICT_PROMPT,
    SYSTEM_PROMPT,
    build_document,
    build_record,
    build_sft_record,
    build_written_document,
)
from scrubber.tab import PASSAGES, TRAIN_PASSAGES, build_truth
from scrubber.templates import FRAGMENTS, HARD_FRAGMENTS, KINDS

WRITTEN_SLOTS = Path(__file__).parent / "data"  # written-<split>.jsonl: documents a hosted model wrote, with slots
WRITTEN_LEVEL = 4
HUMAN_LEVEL = 5
LEVELS = (1, 2, 3)  # 1: direct identifiers only; 2: adds one indirect identifier; 3: adds the harder fragments


def _hard_middle(split: str, kind: str, rng: random.Random) -> list[str]:
    """One or two fragments of each harder group, with the indirect and keep slots numbered apart."""
    groups = HARD_FRAGMENTS[split][kind]
    picked = [rng.sample(groups[name], rng.choice((1, 2))) for name in ("hard", "other", "keep")]
    others = [text.replace("_N}", f"_{number}}}") for number, text in enumerate(picked[1], start=2)]
    keeps = [text.replace("_N.", f"_{number}.") for number, text in enumerate(picked[2], start=1)]
    return [*picked[0], *others, *keeps]


def compose_slotted_text(split: str, kind: str, level: int, rng: random.Random) -> str:
    """Pick an opening, one or two bodies, the indirect sentence from level 2, level 3's extras and a closing."""
    fragments = FRAGMENTS[split][kind]
    bodies = rng.sample(fragments["body"], rng.choice((1, 2)))
    middle = [bodies[0], *([rng.choice(fragments["indirect"])] if level >= 2 else []), *bodies[1:]]
    if level == 3:
        extras = [*middle[1:], *_hard_middle(split, kind, rng)]
        rng.shuffle(extras)
        middle = [middle[0], *extras]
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


def generate_written(name: str, seed: int) -> list[dict]:
    """The model-written documents in `written-<name>.jsonl`; only `train` is filled from the training pools."""
    pools, split = (
        POOLS["train" if name == "train" else "eval"],
        "eval-transfer" if name == "transfer" else f"{name}-written",
    )
    rows = []
    for row in read_jsonl(WRITTEN_SLOTS / f"written-{name}.jsonl"):
        truth = build_written_document(row, random.Random(f"{seed}:{row['id']}"), pools)
        rows.append(build_record(row["id"], split, row["kind"], WRITTEN_LEVEL, truth))
    return rows


def generate_human(strict: bool = False) -> list[dict]:
    """The benchmark's test passages with its annotators' identifiers; `strict` asks for its wider standard."""
    split, system, prefix = (
        ("eval-human-strict", STRICT_PROMPT, "strict-") if strict else ("eval-human", SYSTEM_PROMPT, "")
    )
    truths = [(prefix + row["id"], build_truth(row["text"], row["mentions"])) for row in read_jsonl(PASSAGES)]
    return [build_record(doc_id, split, "court case", HUMAN_LEVEL, truth, system) for doc_id, truth in truths]


def generate_human_train() -> list[dict]:
    """The benchmark's training passages under the strict prompt, every marked mention replaced in the reference."""
    return [
        build_record(
            row["id"],
            "train-human",
            "court case",
            HUMAN_LEVEL,
            build_truth(row["text"], row["mentions"], scoreable_only=False),
            STRICT_PROMPT,
        )
        for row in read_jsonl(TRAIN_PASSAGES)
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="directory that receives train.jsonl, eval.jsonl, their -written files, eval-transfer.jsonl, the eval-human files and the train-sft files",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train", type=int, default=2000, help="number of training documents")
    parser.add_argument("--eval", type=int, default=300, help="number of eval documents")
    args = parser.parse_args()
    for split, count in (("train", args.train), ("eval", args.eval)):
        rows, written = generate_split(split, count, args.seed), generate_written(split, args.seed)
        for name, part in ((split, rows), (f"{split}-written", written)):
            write_jsonl(args.out / f"{name}.jsonl", part)
            sys.stdout.write(f"wrote {len(part)} documents to {args.out / f'{name}.jsonl'}\n")
        if split == "train":
            write_jsonl(args.out / "train-sft.jsonl", [build_sft_record(row) for row in [*rows, *written]])
            strict = [build_sft_record(row) for row in [*rows, *written, *generate_human_train()]]
            write_jsonl(args.out / "train-sft-strict.jsonl", strict)
    last = {"eval-transfer": generate_written("transfer", args.seed), "eval-human": generate_human()}
    for name, part in ({**last, "eval-human-strict": generate_human(strict=True)}).items():
        write_jsonl(args.out / f"{name}.jsonl", part)
        sys.stdout.write(f"wrote {len(part)} documents to {args.out / f'{name}.jsonl'}\n")


if __name__ == "__main__":
    main()
