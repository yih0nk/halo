"""Cuts passages of the Text Anonymization Benchmark into rows: `python -m scrubber.tab --source echr_test.json`."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from scrubber.documents import build_gold_output
from scrubber.scoring import normalize, reward

PASSAGES = Path(__file__).parent / "data" / "tab-eval.jsonl"  # MIT, (C) Norsk Regnesentral; see data/TAB-LICENSE.txt
DEV_PASSAGES = PASSAGES.with_name("tab-dev.jsonl")  # from the benchmark's dev cases, for picking a model
TRAIN_PASSAGES = PASSAGES.with_name("tab-train.jsonl")  # from the benchmark's training cases
MASKED = ("DIRECT", "QUASI")  # the annotator's decisions that ask for a mask; the third is NO_MASK
MENTION_FIELDS = ("start", "end", "entity", "type", "identifier")  # the order a stored mention lists them in
COMMON_PASSAGES = 20  # a phrase is common when at least this many training passages hold it
COMMON_MASK_RATE = 0.1  # and the annotators masked at most this share of its mentions
MIN_WORDS, MAX_WORDS = 120, 300
MIN_DETAILS = 2
PASSAGES_PER_DOCUMENT = 2
PLACEHOLDER_TYPES = {"PERSON": "PERSON", "ORG": "ORG", "LOC": "PLACE", "CODE": "ID", "DATETIME": "DATE"}


def _passages(text: str) -> list[tuple[int, int]]:
    """Character ranges of runs of whole paragraphs that hold between MIN_WORDS and MAX_WORDS words."""
    ranges, start, cursor = [], 0, 0
    for paragraph in text.split("\n"):
        end = cursor + len(paragraph)
        if len(text[start:end].split()) > MAX_WORDS:
            start = cursor
        if MIN_WORDS <= len(text[start:end].split()) <= MAX_WORDS:
            ranges.append((start, end))
            start = end + 1
        cursor = end + 1
    return ranges


def read_passages(path: Path) -> list[dict]:
    """The stored passages, each mention as a dict with its text and the annotator's decision."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        mentions = [dict(zip(MENTION_FIELDS, mention, strict=True)) for mention in row["mentions"]]
        for mention in mentions:
            mention["text"] = row["text"][mention["start"] : mention["end"]]
        rows.append({**row, "mentions": mentions})
    return rows


def masked_mentions(row: dict) -> list[dict]:
    """The mentions the passage's annotator asked to mask."""
    return [mention for mention in row["mentions"] if mention["identifier"] in MASKED]


def find_common_phrases(rows: list[dict]) -> set[tuple[str, str]]:
    """Phrases many passages hold and the annotators nearly always left in place, such as a state or a court."""
    passages, seen, masked = Counter(), Counter(), Counter()
    for row in rows:
        keys = [(mention["type"], normalize(mention["text"])) for mention in row["mentions"]]
        passages.update(set(keys))
        seen.update(keys)
        masked.update(
            key for key, mention in zip(keys, row["mentions"], strict=True) if mention["identifier"] in MASKED
        )
    return {key for key in seen if passages[key] >= COMMON_PASSAGES and masked[key] <= COMMON_MASK_RATE * seen[key]}


def cautious_mentions(row: dict, common: set[tuple[str, str]]) -> list[dict]:
    """What a training reference masks: the annotator's choices and every other marked phrase that is not common."""
    return [
        mention
        for mention in row["mentions"]
        if mention["identifier"] in MASKED or (mention["type"], normalize(mention["text"])) not in common
    ]


def build_truth(text: str, mentions: list[dict], scoreable_only: bool = True) -> dict:
    """The ground truth for a passage: one detail per masked entity; for scoring, only text that occurs nowhere unmasked."""
    spans, last = [], 0
    for mention in sorted(mentions, key=lambda item: (item["start"], -item["end"])):
        if mention["start"] >= last:  # a mention nested in another is covered by it
            spans.append(mention)
            last = mention["end"]
    context = text
    for mention in spans:
        context = context[: mention["start"]] + " " * (mention["end"] - mention["start"]) + context[mention["end"] :]
    context = f" {normalize(context)} "
    entities: dict[str, list[dict]] = {}
    for mention in spans:
        hidden = f" {normalize(mention['text'])} " not in context and normalize(mention["text"])
        if hidden or not scoreable_only:
            entities.setdefault(mention["entity"], []).append(mention)
    details, kept, counts = [], [], {}
    for number, group in enumerate(entities.values(), start=1):
        first = group[0]
        kind = PLACEHOLDER_TYPES.get(first["type"], "DETAIL")
        counts[kind] = counts.get(kind, 0) + 1
        surfaces = list(dict.fromkeys(mention["text"] for mention in group))
        details.append(
            {
                "id": f"E{number}",
                "type": f"{first['identifier'].lower()} {first['type']}",
                "level": "direct",
                "surfaces": surfaces,
                "checks": surfaces,
                "keys": [],
                "placeholder": f"[{kind}_{counts[kind]}]",
            }
        )
        kept += [[mention["start"], mention["end"], f"E{number}"] for mention in group]
    return {"text": text, "details": details, "spans": sorted(kept), "keep": []}


def cut_passages(documents: list[dict], seed: int, per_document: int = PASSAGES_PER_DOCUMENT) -> list[dict]:
    """Up to `per_document` passages per document: its first, then seeded picks, each with its marked mentions."""
    rows = []
    for document in documents:
        annotation = document["annotations"][sorted(document["annotations"])[0]]
        ranges = _passages(document["text"])
        rng = random.Random(f"{seed}:{document['doc_id']}")
        order = ranges[:1] + rng.sample(ranges[1:], len(ranges[1:]))
        taken = 0
        for start, end in order:
            mentions = [
                {
                    "start": mention["start_offset"] - start,
                    "end": mention["end_offset"] - start,
                    "text": mention["span_text"],
                    "entity": mention["entity_id"],
                    "type": mention["entity_type"],
                    "identifier": mention["identifier_type"],
                }
                for mention in annotation["entity_mentions"]
                if start <= mention["start_offset"] and mention["end_offset"] <= end
            ]
            text = document["text"][start:end]
            masked = [mention for mention in mentions if mention["identifier"] in MASKED]
            if any(text[mention["start"] : mention["end"]] != mention["text"] for mention in masked):
                continue
            truth = build_truth(text, masked)
            if len(truth["details"]) < MIN_DETAILS or taken == per_document:
                continue
            if reward(truth, build_gold_output(truth)) != 1.0 or reward(truth, text) != 0.0:
                continue  # a detail the matching cannot see whole, such as one glued to other characters
            numbers: dict[str, int] = {}
            stored = [
                [
                    mention[field] if field != "entity" else numbers.setdefault(mention["entity"], len(numbers))
                    for field in MENTION_FIELDS
                ]
                for mention in mentions
                if text[mention["start"] : mention["end"]] == mention["text"]
            ]
            rows.append({"id": f"tab-{document['doc_id']}-{start}", "text": text, "mentions": stored})
            taken += 1
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="echr_test.json, echr_dev.json or echr_train.json")
    parser.add_argument("--out", type=Path, default=PASSAGES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-document", type=int, default=PASSAGES_PER_DOCUMENT, help="passages cut from a case")
    args = parser.parse_args()
    rows = cut_passages(json.loads(args.source.read_text(encoding="utf-8")), args.seed, args.per_document)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    sys.stdout.write(f"wrote {len(rows)} passages to {args.out}\n")


if __name__ == "__main__":
    main()
