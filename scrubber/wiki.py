"""Cuts Wikipedia passages of Re-DocRED into rows: `python -m scrubber.wiki --source dev_revised.json --split dev`."""

import argparse
import json
import random
import sys
from pathlib import Path

from scrubber.documents import STRICT_PROMPT, SYSTEM_PROMPT, build_gold_output, build_record
from scrubber.overlap import closest_overlap
from scrubber.scoring import reward
from scrubber.tab import MENTION_FIELDS, build_truth, masked_mentions, read_passages

# Annotations MIT, (C) 2023 tonytan48 (Re-DocRED); text from Wikipedia, CC BY-SA; see data/WIKI-LICENSE.txt
PASSAGES = Path(__file__).parent / "data" / "wiki-eval.jsonl"  # from Re-DocRED's test file, for the final numbers
DEV_PASSAGES = PASSAGES.with_name("wiki-dev.jsonl")  # from Re-DocRED's dev file, for picking a model
MIN_WORDS, MAX_WORDS = 120, 300  # the same bounds as the court passages
MIN_DETAILS = 2
PASSAGES_PER_SPLIT = 250
MAX_SHARED = 0.1  # a test passage sharing this much of its five-word sequences with a dev passage is left out
WIKI_LEVEL = 6  # the level label of these rows; 5 is the court passages
# Re-DocRED's entity types as the court benchmark's types, and whether this eval asks for a mask.
TYPES = {
    "PER": ("PERSON", "DIRECT"),
    "ORG": ("ORG", "QUASI"),
    "LOC": ("LOC", "QUASI"),
    "TIME": ("DATETIME", "QUASI"),
    "NUM": ("QUANTITY", "NO_MASK"),
    "MISC": ("MISC", "NO_MASK"),
}
NO_SPACE_BEFORE = {",", ".", ";", ":", "!", "?", ")", "]", "%", "'s", "n't", "'re", "'ve", "'ll", "'d", "'m", "'"}
NO_SPACE_AFTER = {"(", "[", "$", "£", "€"}


def join_tokens(sentences: list[list[str]]) -> tuple[str, list[list[tuple[int, int]]]]:
    """The passage as running text, and the character range of every token of every sentence."""
    parts, ranges, length, open_quote, glue = [], [], 0, False, True
    for sentence in sentences:
        ranges.append([])
        for token in sentence:
            closing = token == '"' and open_quote
            if not (glue or closing or token in NO_SPACE_BEFORE or token == "-"):
                parts.append(" ")
                length += 1
            parts.append(token)
            ranges[-1].append((length, length + len(token)))
            length += len(token)
            if token == '"':
                open_quote = not open_quote
            glue = token in NO_SPACE_AFTER or token == "-" or (token == '"' and open_quote)
    return "".join(parts), ranges


def document_mentions(document: dict) -> tuple[str, list[dict]]:
    """A Re-DocRED document as text and mentions in the court passages' fields; an entity keeps one number."""
    text, ranges = join_tokens(document["sents"])
    mentions = []
    for entity, cluster in enumerate(document["vertexSet"]):
        for mention in cluster:
            tokens = ranges[mention["sent_id"]][mention["pos"][0] : mention["pos"][1]]
            kind, identifier = TYPES[mention["type"]]
            start, end = tokens[0][0], tokens[-1][1]
            mentions.append(
                {
                    "start": start,
                    "end": end,
                    "text": text[start:end],
                    "entity": entity,
                    "type": kind,
                    "identifier": identifier,
                }
            )
    return text, sorted(mentions, key=lambda item: (item["start"], item["end"]))


def cut_passages(
    documents: list[dict],
    split: str,
    seed: int,
    count: int,
    skip_titles: frozenset = frozenset(),
    apart_from: tuple[str, ...] = (),
) -> list[dict]:
    """Up to `count` whole documents within the word bounds that the scorer can check, picked with the seed.

    Documents titled in `skip_titles` or sharing MAX_SHARED of their word sequences with a text of `apart_from` are left out.
    """
    rows = []
    for number, document in enumerate(documents):
        text, mentions = document_mentions(document)
        if document["title"] in skip_titles or not MIN_WORDS <= len(text.split()) <= MAX_WORDS:
            continue
        truth = build_truth(text, [mention for mention in mentions if mention["identifier"] != "NO_MASK"])
        if len(truth["details"]) < MIN_DETAILS:
            continue
        if reward(truth, build_gold_output(truth)) != 1.0 or reward(truth, text) != 0.0:
            continue  # a detail the matching cannot see whole, such as one glued to other characters
        stored = [[mention[field] for field in MENTION_FIELDS] for mention in mentions]
        rows.append({"id": f"wiki-{split}-{number:04d}", "title": document["title"], "text": text, "mentions": stored})
    shared = closest_overlap({row["id"]: row["text"] for row in rows}, list(apart_from))
    rows = [row for row in rows if shared[row["id"]] < MAX_SHARED]
    picked = random.Random(f"{seed}:{split}").sample(rows, min(count, len(rows)))
    return sorted(picked, key=lambda row: row["id"])


def generate_wiki(strict: bool = False, dev: bool = False) -> list[dict]:
    """The Wikipedia test passages (`dev`: the dev passages) as eval rows; `strict` uses the strict instruction."""
    split, system, prefix = ("wiki-strict", STRICT_PROMPT, "strict-") if strict else ("wiki", SYSTEM_PROMPT, "")
    split = f"{'dev' if dev else 'eval'}-{split}"
    rows = read_passages(DEV_PASSAGES if dev else PASSAGES)
    truths = [(prefix + row["id"], build_truth(row["text"], masked_mentions(row))) for row in rows]
    return [build_record(doc_id, split, "encyclopedia", WIKI_LEVEL, truth, system) for doc_id, truth in truths]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Re-DocRED's dev_revised.json or test_revised.json")
    parser.add_argument(
        "--split", choices=("dev", "eval"), required=True, help="dev from the dev file, eval from test"
    )
    parser.add_argument("--skip", type=Path, nargs="*", default=[], help="Re-DocRED files whose titles are left out")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=PASSAGES_PER_SPLIT)
    args = parser.parse_args()
    skip = frozenset(doc["title"] for path in args.skip for doc in json.loads(path.read_text(encoding="utf-8")))
    documents = json.loads(args.source.read_text(encoding="utf-8"))
    apart = tuple(row["text"] for row in read_passages(DEV_PASSAGES)) if args.split == "eval" else ()
    rows = cut_passages(documents, args.split, args.seed, args.count, skip, apart)
    out = DEV_PASSAGES if args.split == "dev" else PASSAGES
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    sys.stdout.write(f"wrote {len(rows)} passages to {out}\n")


if __name__ == "__main__":
    main()
