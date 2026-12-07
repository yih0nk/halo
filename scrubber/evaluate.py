"""Scores a file of scrubs: `python -m scrubber.evaluate --data <documents.jsonl> --outputs <outputs.jsonl>`."""

import argparse
import json
import sys
from pathlib import Path

from scrubber.baselines import read_jsonl
from scrubber.scoring import summarize


def _percent(value: float | None) -> str:
    return "   n/a" if value is None else f"{100 * value:5.1f}%"


def format_report(report: dict) -> str:
    """The report as the plain-text table the command prints."""
    lines = [
        f"documents                {report['documents']} ({report['missing_outputs']} without an output)",
        f"leak rate                {_percent(report['leak']['rate'])}  "
        f"({report['leak']['leaked']} of {report['leak']['total']} planted details survive)",
    ]
    for level, rate in report["leak_by_level"].items():
        lines.append(f"  {level:<22} {_percent(rate['rate'])}  ({rate['leaked']} of {rate['total']})")
    for name, rate in report["leak_by_type"].items():
        lines.append(f"  {name:<22} {_percent(rate['rate'])}  ({rate['leaked']} of {rate['total']})")
    lines += [
        f"placeholder coverage     {_percent(report['placeholder_coverage'])}  (planted spans given a placeholder)",
        f"placeholder consistency  {_percent(report['placeholder_consistency'])}  (of those, one per entity)",
        f"text preservation        {_percent(report['preservation'])}",
        f"non-private text kept    {_percent(report['kept_non_private'])}  (marked phrases a scrub must not touch)",
        f"reward                   {report['reward']:.4f}",
    ]
    for level, part in report["by_document_level"].items():
        lines.append(
            f"  level {level:<16} {part['reward']:.4f}  "
            f"(leak rate {_percent(part['leak_rate']).strip()}, {part['documents']} documents)"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="documents JSONL written by scrubber.generate")
    parser.add_argument("--outputs", type=Path, required=True, help="model outputs JSONL: one {id, output} per line")
    parser.add_argument("--json", type=Path, help="also write the report as JSON to this path")
    args = parser.parse_args()
    rows, produced = read_jsonl(args.data), read_jsonl(args.outputs)
    outputs = {row["id"]: row["output"] for row in produced}
    if len(outputs) != len(produced) or not outputs.keys() <= {row["id"] for row in rows}:
        raise SystemExit(f"{args.outputs} repeats an id or holds one that {args.data} does not have")
    report = summarize(rows, outputs)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(format_report(report))


if __name__ == "__main__":
    main()
