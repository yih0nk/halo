"""Microsoft Presidio as a scrubber, for comparison: `python -m scrubber.presidio_baseline --data <jsonl> --out <jsonl>`."""

import argparse
import json
import sys
from pathlib import Path

from presidio_analyzer import AnalyzerEngine

from scrubber.baselines import read_jsonl

PLACEHOLDER_TYPES = {
    "PERSON": "PERSON",
    "LOCATION": "PLACE",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "DATE_TIME": "DATE",
    "ORGANIZATION": "ORG",
}


def scrub_presidio(analyzer: AnalyzerEngine, text: str) -> str:
    """Replace every span Presidio finds with a numbered placeholder; the same text of a kind gets the same one."""
    found = sorted(analyzer.analyze(text=text, language="en"), key=lambda item: (item.start, -item.score, -item.end))
    numbers: dict[tuple[str, str], str] = {}
    counts: dict[str, int] = {}
    parts, cursor = [], 0
    for item in found:
        if item.start < cursor:  # overlaps a span already replaced
            continue
        kind = PLACEHOLDER_TYPES.get(item.entity_type, item.entity_type)
        key = (kind, text[item.start : item.end].casefold())
        if key not in numbers:
            counts[kind] = counts.get(kind, 0) + 1
            numbers[key] = f"[{kind}_{counts[kind]}]"
        parts += [text[cursor : item.start], numbers[key]]
        cursor = item.end
    return "".join([*parts, text[cursor:]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="documents JSONL written by scrubber.generate")
    parser.add_argument("--out", type=Path, required=True, help="outputs JSONL to write: one {id, output} per line")
    args = parser.parse_args()
    analyzer = AnalyzerEngine()
    rows = read_jsonl(args.data)
    outputs = [{"id": row["id"], "output": scrub_presidio(analyzer, row["prompt"][-1]["content"])} for row in rows]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in outputs), encoding="utf-8")
    sys.stdout.write(f"wrote {len(outputs)} outputs to {args.out}\n")


if __name__ == "__main__":
    main()
