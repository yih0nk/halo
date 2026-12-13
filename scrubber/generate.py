"""Writes the template and model-written splits and the SFT rows: `python -m scrubber.generate --out <dir>`."""

import argparse
import json
import random
import re
import sys
import zlib
from pathlib import Path

from scrubber.baselines import read_jsonl
from scrubber.details import POOLS
from scrubber.documents import (
    STRICT_PROMPT,
    SYSTEM_PROMPT,
    build_document,
    build_gold_output,
    build_record,
    build_sft_record,
    build_written_document,
)
from scrubber.reference_edits import build_generalized_reference, find_marked_mentions
from scrubber.tab import (
    DEV_PASSAGES,
    PASSAGES,
    TRAIN_PASSAGES,
    build_truth,
    cautious_mentions,
    find_common_phrases,
    masked_mentions,
    read_passages,
)
from scrubber.templates import FRAGMENTS, HARD_FRAGMENTS, KINDS

WRITTEN_SLOTS = Path(__file__).parent / "data"  # written-<split>.jsonl: documents a hosted model wrote, with slots
WRITTEN_LEVEL = 4
HUMAN_LEVEL = 5
LEVELS = (1, 2, 3)  # 1: direct identifiers only; 2: adds one indirect identifier; 3: adds the harder fragments
GRPO_CASE_SHARE = 4  # one court case in this many is kept out of SFT, so GRPO samples passages the model has not seen
STANDARD_KEPT_TYPES = frozenset({"QUANTITY"})  # the standard prompt says to keep amounts, so its court references do
COURT_MARKS = WRITTEN_SLOTS / "court-marks-train.jsonl"  # person words a hosted model marked in strict passages
WRITTEN_SWAPS = WRITTEN_SLOTS / "written-generalized-train.jsonl"  # topic words a hosted model would generalize
MONEY_RE = re.compile(
    r"[€$£¥₺]|\b(?:EUR|USD|GBP|TRL|TRY|PLN|DKK|SEK|NOK|CHF|FRF|DEM|ATS|ITL|ESP|GRD|HUF|CZK|SKK|RUB|UAH|ROL|RON|BGN|HRK"
    r"|SIT|LTL|LVL|EEK|NLG|BEF|IEP|PTE|FIM|MKD|RSD|YTL|BAM|MDL|GEL|AMD|AZN)\b|(?i:\b(?:euros?|dollars?|pounds?|sterling"
    r"|liras?|lire|zlot\w*|kron\w*|francs?|marks?|roubles?|rubles?|hryvni\w*|lei|leva?|kunas?|forints?|korun\w*"
    r"|dinars?|denars?|schillings?|drachmas?|pesetas?|escudos?|guilders?|tolars?|litas|litai|lats|cents?)\b)"
)  # an amount of money, the only quantity the standard prompt keeps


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


def generate_split(split: str, count: int, seed: int, vague: bool = False) -> list[dict]:
    """The first `count` rows of a split: row i depends only on the seed, the split and i.

    `vague` makes the reference scrub write "someone" for an indirect identifier.
    """
    rows = []
    for index in range(count):
        rng = random.Random(f"{seed}:{split}:{index}")
        kind, level = KINDS[index % len(KINDS)], LEVELS[(index // len(KINDS)) % len(LEVELS)]
        truth = build_document(compose_slotted_text(split, kind, level, rng), rng, POOLS[split])
        rows.append(build_record(f"{split}-{index:05d}", split, kind, level, truth, vague=vague))
    return rows


def generate_written(name: str, seed: int, vague: bool = False) -> list[dict]:
    """The model-written documents in `written-<name>.jsonl`; only `train` is filled from the training pools."""
    pools, split = (
        POOLS["train" if name == "train" else "eval"],
        "eval-transfer" if name == "transfer" else f"{name}-written",
    )
    rows = []
    for row in read_jsonl(WRITTEN_SLOTS / f"written-{name}.jsonl"):
        truth = build_written_document(row, random.Random(f"{seed}:{row['id']}"), pools)
        rows.append(build_record(row["id"], split, row["kind"], WRITTEN_LEVEL, truth, vague=vague))
    return rows


def generate_human(strict: bool = False, dev: bool = False) -> list[dict]:
    """The benchmark's test passages (`dev`: its dev passages) with the annotators' identifiers.

    `strict` asks for the benchmark's wider standard in the prompt.
    """
    split, system, prefix = ("human-strict", STRICT_PROMPT, "strict-") if strict else ("human", SYSTEM_PROMPT, "")
    split, prefix = f"{'dev' if dev else 'eval'}-{split}", prefix + ("dev-" if dev and not strict else "")
    rows = read_passages(DEV_PASSAGES if dev else PASSAGES)
    truths = [(prefix + row["id"], build_truth(row["text"], masked_mentions(row))) for row in rows]
    return [build_record(doc_id, split, "court case", HUMAN_LEVEL, truth, system) for doc_id, truth in truths]


def is_standard_passage(row_id: str) -> bool:
    """Whether a court training passage carries the standard prompt when both prompts are taught: every other one."""
    return zlib.crc32(row_id.encode()) % 2 == 0


def _add_marks(taught: list[dict], marked: list[dict]) -> list[dict]:
    """The taught mentions plus each marked one that does not cross the edge of a taught one."""
    for mark in marked:
        crossing = (
            mention
            for mention in taught
            if mention["start"] < mark["end"]
            and mark["start"] < mention["end"]
            and not mark["start"] <= mention["start"] <= mention["end"] <= mark["end"]
            and not mention["start"] <= mark["start"] <= mark["end"] <= mention["end"]
        )
        if next(crossing, None) is None:
            taught = [*taught, mark]
    return taught


def generate_human_train(cautious: bool = True, both: bool = False, marks: dict | None = None) -> list[dict]:
    """The benchmark's training passages under the strict prompt: scored by the annotator's masks, taught `gold`.

    `gold` masks what the annotator masked; `cautious` adds every other marked phrase that is not common across the
    training passages, since no reader can tell which of those the annotator of a new passage would have masked.
    `both` gives every other passage the standard prompt, with a reference that leaves STANDARD_KEPT_TYPES in place.
    `marks` also masks the person words marked in each strict passage, and keeps only money under the standard prompt.
    """
    rows = read_passages(TRAIN_PASSAGES)
    common = find_common_phrases(rows)
    records = []
    for row in rows:
        standard = both and is_standard_passage(row["id"])
        taught = cautious_mentions(row, common) if cautious else masked_mentions(row)
        if standard:
            taught = [
                mention
                for mention in taught
                if mention["type"] not in STANDARD_KEPT_TYPES
                or (marks is not None and not MONEY_RE.search(mention["text"]))
            ]
        elif marks is not None:
            taught = _add_marks(taught, find_marked_mentions(row["text"], marks.get(row["id"], [])))
        reference = build_gold_output(build_truth(row["text"], taught, scoreable_only=False))
        truth = build_truth(row["text"], masked_mentions(row))
        system = SYSTEM_PROMPT if standard else STRICT_PROMPT
        record = build_record(row["id"], "train-human", "court case", HUMAN_LEVEL, truth, system)
        records.append({**record, "gold": reference})
    return records


def is_grpo_case(row_id: str) -> bool:
    """Whether a court passage's case is one of those kept out of SFT for GRPO."""
    return zlib.crc32(row_id.rsplit("-", 1)[0].encode()) % GRPO_CASE_SHARE == 0


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="directory that receives train.jsonl, eval.jsonl, their -written files, eval-transfer.jsonl, the human files and the train-sft files",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train", type=int, default=2000, help="number of training documents")
    parser.add_argument("--eval", type=int, default=300, help="number of eval documents")
    parser.add_argument(
        "--descriptions",
        choices=("vague", "specific"),
        default="vague",
        help="what a training reference writes for an indirect identifier: 'someone' or a general description",
    )
    args = parser.parse_args()
    for split, count in (("train", args.train), ("eval", args.eval)):
        vague = split == "train" and args.descriptions == "vague"
        rows, written = generate_split(split, count, args.seed, vague), generate_written(split, args.seed, vague)
        for name, part in ((split, rows), (f"{split}-written", written)):
            write_jsonl(args.out / f"{name}.jsonl", part)
            sys.stdout.write(f"wrote {len(part)} documents to {args.out / f'{name}.jsonl'}\n")
        if split == "train":
            write_jsonl(args.out / "train-sft.jsonl", [build_sft_record(row) for row in [*rows, *written]])
            swaps = {row["id"]: row["replacements"] for row in read_jsonl(WRITTEN_SWAPS)}
            generalized = [
                {**row, "gold": build_generalized_reference(json.loads(row["answer"]), swaps.get(row["id"], []))}
                for row in written
            ]
            files = {
                "train-sft-strict": ({}, written),
                "train-sft-strict-annotator": ({"cautious": False}, written),
                "train-sft-both": ({"both": True}, written),
                "train-sft-marked": (
                    {"both": True, "marks": {row["id"]: row["phrases"] for row in read_jsonl(COURT_MARKS)}},
                    generalized if vague else written,
                ),
            }
            for name, (options, documents) in files.items():
                human = [row for row in generate_human_train(**options) if not is_grpo_case(row["id"])]
                write_jsonl(args.out / f"{name}.jsonl", [build_sft_record(row) for row in [*rows, *documents, *human]])
            held = [row for row in generate_human_train() if is_grpo_case(row["id"])]
            write_jsonl(args.out / "train-human.jsonl", held)
    last = {"eval-transfer": generate_written("transfer", args.seed), "eval-human": generate_human()}
    last |= {
        "eval-human-strict": generate_human(strict=True),
        "dev-human": generate_human(dev=True),
        "dev-human-strict": generate_human(strict=True, dev=True),
    }
    for name, part in last.items():
        write_jsonl(args.out / f"{name}.jsonl", part)
        sys.stdout.write(f"wrote {len(part)} documents to {args.out / f'{name}.jsonl'}\n")


if __name__ == "__main__":
    main()
