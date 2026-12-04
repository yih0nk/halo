"""Model-free scrubbers that sanity-check the eval: `python -m scrubber.baselines <name> --data <jsonl> --out <jsonl>`."""

import argparse
import json
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

# Tried in this order, so an email or a phone number is not half-eaten by the number pattern.
REGEX_RULES = (
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("PHONE", re.compile(r"(?:\+?1[\s.-]?)?\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")),
    ("DATE", re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b")),
    ("NUMBER", re.compile(r"\b[A-Z]?\d(?:[ -]?\d){5,}\b")),
)


def scrub_identity(row: Mapping) -> str:
    """Change nothing: leaks everything, keeps everything."""
    return row["prompt"][-1]["content"]


def scrub_empty(row: Mapping) -> str:
    """Delete the whole document: leaks nothing, keeps nothing."""
    return ""


def scrub_gold(row: Mapping) -> str:
    """The reference scrub built from the ground truth: the ceiling of the metric."""
    return row["gold"]


def scrub_regex(row: Mapping) -> str:
    """Replace emails, phone numbers, numeric dates and long numbers; the same string gets the same placeholder."""
    text = row["prompt"][-1]["content"]
    for label, pattern in REGEX_RULES:
        seen: dict[str, str] = {}
        text = pattern.sub(lambda m, s=seen, n=label: s.setdefault(m.group(0), f"[{n}_{len(s) + 1}]"), text)
    return text


SCRUBBERS: dict[str, Callable[[Mapping], str]] = {
    "identity": scrub_identity,
    "regex": scrub_regex,
    "empty": scrub_empty,
    "gold": scrub_gold,
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(SCRUBBERS))
    parser.add_argument("--data", type=Path, required=True, help="documents JSONL written by scrubber.generate")
    parser.add_argument("--out", type=Path, required=True, help="outputs JSONL to write: one {id, output} per line")
    args = parser.parse_args()
    rows = read_jsonl(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps({"id": row["id"], "output": SCRUBBERS[args.name](row)}, ensure_ascii=False) + "\n")
    sys.stdout.write(f"wrote {len(rows)} outputs to {args.out}\n")


if __name__ == "__main__":
    main()
