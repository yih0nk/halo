"""A human reference point on court text: a case's second annotator scored against its first (`-h`)."""

import argparse
import json
import sys
from pathlib import Path

from scrubber.baselines import read_jsonl
from scrubber.documents import build_gold_output
from scrubber.evaluate import format_report
from scrubber.generate import generate_human
from scrubber.scoring import summarize
from scrubber.tab import MASKED, build_truth


def build_second_scrubs(documents: list[dict], rows: list[dict]) -> dict[str, str]:
    """Each eval passage as its case's second annotator masked it; a case with one annotator is left out."""
    by_case = {document["doc_id"]: document for document in documents}
    scrubs = {}
    for row in rows:
        case, start = row["id"].split("tab-", 1)[1].rsplit("-", 1)
        document, text, start = by_case[case], row["prompt"][1]["content"], int(start)
        annotators = sorted(document["annotations"])
        if len(annotators) < 2:
            continue
        if document["text"][start : start + len(text)] != text:
            raise ValueError(f"{row['id']} is not the text of its case at that offset")
        mentions = [
            {
                "start": mention["start_offset"] - start,
                "end": mention["end_offset"] - start,
                "text": mention["span_text"],
                "entity": mention["entity_id"],
                "type": mention["entity_type"],
                "identifier": mention["identifier_type"],
            }
            for mention in document["annotations"][annotators[1]]["entity_mentions"]
            if start <= mention["start_offset"] and mention["end_offset"] <= start + len(text)
        ]
        masked = [
            mention
            for mention in mentions
            if mention["identifier"] in MASKED and text[mention["start"] : mention["end"]] == mention["text"]
        ]
        scrubs[row["id"]] = build_gold_output(build_truth(text, masked, scoreable_only=False)) if masked else text
    return scrubs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="the benchmark's echr_test.json or echr_dev.json")
    parser.add_argument("--dev", action="store_true", help="the dev passages; the test passages without it")
    parser.add_argument("--scrubs", type=Path, help="also score these {id, seed, output} lines on the same passages")
    parser.add_argument("--standard", action="store_true", help="with --scrubs: its scrubs under the standard prompt")
    args = parser.parse_args()
    rows = generate_human(strict=not args.standard, dev=args.dev)
    second = build_second_scrubs(json.loads(args.source.read_text(encoding="utf-8")), rows)
    shared = [row for row in rows if row["id"] in second]
    sys.stdout.write(
        f"== second annotator, {len(shared)} of {len(rows)} passages\n{format_report(summarize(shared, second))}"
    )
    if args.scrubs:
        produced = [line for line in read_jsonl(args.scrubs) if line["id"] in second]
        for seed in sorted({line["seed"] for line in produced}):
            outputs = {line["id"]: line["output"] for line in produced if line["seed"] == seed}
            sys.stdout.write(
                f"== {args.scrubs.name}, seed {seed}, same passages\n{format_report(summarize(shared, outputs))}"
            )


if __name__ == "__main__":
    main()
