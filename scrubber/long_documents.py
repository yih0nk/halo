"""Long eval documents built from files in the repository: planted case files and joined Wikipedia passages."""

import random
import re

from scrubber.details import POOLS
from scrubber.documents import STRICT_PROMPT, build_document, build_gold_output, build_record
from scrubber.generate import LEVELS, compose_slotted_text
from scrubber.scoring import normalize, reward
from scrubber.tab import MASKED, build_truth, read_passages
from scrubber.templates import KINDS
from scrubber.wiki import DEV_PASSAGES, PASSAGES

FILES = 100  # planted case files per split
SECTIONS = 8  # documents in a case file, all about the same person
SECTION_BREAK = "\n\n* * *\n\n"
# The slots that mean the same thing in every section: the file's subject and what stays with that person.
SHARED_SLOTS = frozenset({"PERSON_1", "KIN_1", "EMAIL_1", "PHONE_1", "ADDRESS_1", "DATE_1"})
SLOT_NAME_RE = re.compile(r"\{([A-Z]+)_(\d+)")
PASSAGES_PER_DOCUMENT = 4  # Wikipedia passages joined into one long document
FILE_LEVEL, WIKI_LEVEL = 7, 8


def number_apart(slotted_text: str, section: int) -> str:
    """Give every slot that is not shared a number no other section uses."""

    def renumber(match: re.Match) -> str:
        kind, number = match.group(1), int(match.group(2))
        return match.group(0) if f"{kind}_{number}" in SHARED_SLOTS else f"{{{kind}_{100 * section + number}"

    return SLOT_NAME_RE.sub(renumber, slotted_text)


def compose_file(rng: random.Random, sections: int = SECTIONS) -> str:
    """A case file as slotted text: sections of every kind, with each section's other slots numbered apart."""
    kinds = [kind for _ in range(-(-sections // len(KINDS))) for kind in rng.sample(KINDS, len(KINDS))][:sections]
    parts = [
        number_apart(compose_slotted_text("eval", kind, rng.choice(LEVELS), rng), number)
        for number, kind in enumerate(kinds, start=1)
    ]
    return SECTION_BREAK.join(parts)


def generate_files(dev: bool = False, seed: int = 0, count: int = FILES) -> list[dict]:
    """The planted case files under the standard instruction; dev and test draw apart but share the eval fragments."""
    split = "dev-long" if dev else "eval-long"
    rows, index = [], 0
    while len(rows) < count:
        rng = random.Random(f"{seed}:{split}:{index}")
        index += 1
        try:
            truth = build_document(compose_file(rng), rng, POOLS["eval"])
        except ValueError:  # the pools ran out of unused values for a file this size
            continue
        if reward(truth, build_gold_output(truth)) == 1.0 and reward(truth, truth["text"]) == 0.0:
            rows.append(build_record(f"{split}-{len(rows):04d}", split, "case file", FILE_LEVEL, truth))
    return rows


def join_passages(passages: list[dict]) -> tuple[str, list[dict]]:
    """Passages joined by blank lines, with their mentions moved; entities that share a text and type become one."""
    text, mentions, names = "", [], {}
    for number, passage in enumerate(passages):
        offset = len(text) + (2 if text else 0)
        text += ("\n\n" if text else "") + passage["text"]
        groups: dict[int, list[dict]] = {}
        for mention in passage["mentions"]:
            groups.setdefault(mention["entity"], []).append(mention)
        for entity, group in groups.items():
            keys = {(mention["type"], normalize(mention["text"])) for mention in group}
            name = next((names[key] for key in sorted(keys) if key in names), f"{number}:{entity}")
            for key in keys:
                names.setdefault(key, name)
            mentions += [
                {**mention, "start": mention["start"] + offset, "end": mention["end"] + offset, "entity": name}
                for mention in group
            ]
    return text, sorted(mentions, key=lambda mention: mention["start"])


def generate_long_wiki(dev: bool = False, seed: int = 0) -> list[dict]:
    """Long documents of four Wikipedia passages each, under the strict instruction; dev and test articles differ."""
    split = "dev-long-wiki-strict" if dev else "eval-long-wiki-strict"
    passages = read_passages(DEV_PASSAGES if dev else PASSAGES)
    random.Random(f"{seed}:{split}").shuffle(passages)
    rows = []
    for start in range(0, len(passages) - PASSAGES_PER_DOCUMENT + 1, PASSAGES_PER_DOCUMENT):
        text, mentions = join_passages(passages[start : start + PASSAGES_PER_DOCUMENT])
        truth = build_truth(text, [mention for mention in mentions if mention["identifier"] in MASKED])
        if reward(truth, build_gold_output(truth)) == 1.0 and reward(truth, text) == 0.0:
            row_id = f"{split}-{start // PASSAGES_PER_DOCUMENT:03d}"
            rows.append(build_record(row_id, split, "encyclopedia", WIKI_LEVEL, truth, STRICT_PROMPT))
    return rows


def build_long_splits(seed: int = 0) -> dict[str, list[dict]]:
    """Every long split, from files in the repository."""
    return {
        "eval-long": generate_files(seed=seed),
        "dev-long": generate_files(dev=True, seed=seed),
        "eval-long-wiki-strict": generate_long_wiki(seed=seed),
        "dev-long-wiki-strict": generate_long_wiki(dev=True, seed=seed),
    }
