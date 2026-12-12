"""Reference scrubs that bound the attack: `python -m scrubber.attack_floor --data <files> --out systems.json`."""

import argparse
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path

from scrubber.baselines import read_jsonl
from scrubber.documents import VAGUE_DESCRIPTION, build_gold_output

SENTENCE_GAP = re.compile(r"(?<=[.!?])[ \t]+|\n+")  # where one sentence ends and the next begins
NUMBERED_PLACEHOLDER = re.compile(r"\[[A-Z]+_\d+\]")  # a direct identifier's placeholder, such as [PERSON_1]
KEEP_BLANK = "something"  # what the keeps-blanked text writes for each phrase the score requires kept


def _placeholder(truth: Mapping, detail_id: str) -> str:
    return next(detail["placeholder"] for detail in truth["details"] if detail["id"] == detail_id)


def find_descriptions(truth: Mapping) -> tuple[str, list[tuple[int, int]]]:
    """The vague reference scrub and the character range of each "someone" it wrote for an indirect identifier."""
    reference = build_gold_output(truth, vague=True)
    indirect = {detail["id"] for detail in truth["details"] if detail["level"] == "indirect"}
    text, cursor, length, ranges = truth["text"], 0, 0, []
    for start, end, detail_id in truth["spans"]:
        length += start - cursor
        written = len(VAGUE_DESCRIPTION) if detail_id in indirect else len(_placeholder(truth, detail_id))
        if detail_id in indirect:
            ranges.append((length, length + written))
        length, cursor = length + written, end
    if length + len(text) - cursor != len(reference):
        raise ValueError("the description ranges do not line up with the reference scrub")
    return reference, ranges


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Character ranges of the sentences of a text: split after ., ! or ? and at line breaks."""
    ranges, start = [], 0
    for gap in SENTENCE_GAP.finditer(text):
        ranges.append((start, gap.start()))
        start = gap.end()
    return [(first, last) for first, last in [*ranges, (start, len(text))] if first < last]


def build_floor_texts(truth: Mapping) -> dict[str, str]:
    """The vague reference without the sentences that held a description, and those sentences alone."""
    reference, descriptions = find_descriptions(truth)
    sentences = split_sentences(reference)
    holds = [any(first < end and start < last for start, end in descriptions) for first, last in sentences]
    removed = [reference[first:last] for (first, last), held in zip(sentences, holds, strict=True) if held]
    rest, cursor = [], 0
    for (first, last), held in zip(sentences, holds, strict=True):
        if held:
            rest.append(reference[cursor:first])
            cursor = last
    return {"sentences-removed": "".join([*rest, reference[cursor:]]), "sentences-only": "\n".join(removed)}


def build_context_texts(truth: Mapping) -> dict[str, str]:
    """The floor text with each required keep phrase blanked, and the floor text cut to sentences with a placeholder."""
    floor = build_floor_texts(truth)["sentences-removed"]
    blanked = floor
    for phrase in sorted(truth.get("keep", []), key=len, reverse=True):
        blanked = blanked.replace(phrase, KEEP_BLANK)
    sentences = [floor[first:last] for first, last in split_sentences(floor)]
    held = " ".join(sentence for sentence in sentences if NUMBERED_PLACEHOLDER.search(sentence))
    return {"floor, keep phrases blanked": blanked, "only sentences holding a placeholder": held}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="documents JSONL from scrubber.generate")
    parser.add_argument("--out", type=Path, required=True, help="JSON to write: {system: {document id: text}}")
    parser.add_argument("--context", action="store_true", help="write the two texts of build_context_texts instead")
    args = parser.parse_args()
    build = build_context_texts if args.context else build_floor_texts
    systems: dict[str, dict[str, str]] = {}
    for row in (row for path in args.data for row in read_jsonl(path)):
        for system, text in build(json.loads(row["answer"])).items():
            systems.setdefault(system, {})[row["id"]] = text
    args.out.write_text(json.dumps(systems, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.stdout.write(f"wrote {len(systems)} systems for {len(next(iter(systems.values())))} documents to {args.out}\n")


if __name__ == "__main__":
    main()
