"""A re-identification attack with no shortlist; `python -m scrubber.recall_attack --replies <jsonl> --json <path>` rescores saved replies."""

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from scrubber.baselines import read_jsonl
from scrubber.generate import generate_human
from scrubber.scoring import find_leaks, normalize
from scrubber.wiki import generate_wiki

GUESSES = 10  # lines of the attacker's reply that are read for one text
NAME_WORD_CHARS = 3  # a shorter word, such as an initial, does not count as a shared name word
WHOLE_NAME_CHARS = 2  # unless it is a person's whole written form, such as "Li"
TITLES = frozenset(
    {"mr", "mrs", "ms", "miss", "dr", "sir", "judge", "justice", "professor", "prof", "lord", "lady"}
    | {"president", "king", "queen", "prince", "princess", "jr", "sr"}
)
# Words many names share, so sharing one of them says nothing.
PARTICLES = frozenset({"the", "and", "van", "von", "der", "den", "del", "dos", "das", "bin", "ibn", "iii", "saint"})
FOLDED = str.maketrans({"ı": "i", "ł": "l", "ø": "o", "đ": "d", "ð": "d", "æ": "ae", "œ": "oe", "ß": "ss", "þ": "th"})
THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)
LINE_START = re.compile(r"^\s*(?:[-*•]+|\(?\d+[.):]|\[[^\]]*\]\s*[:=-]?)\s*")  # a bullet, a number or a placeholder
LINE_END = re.compile(r"\s*(?:\(.*\)|\s[-–—:]\s.*)$")  # a remark after the name
CASE_PASSAGE = re.compile(r"^(.*tab-.*)-\d+$")  # a court passage's id ends with its place in the case
SPLITS: dict[str, Callable[[], list[dict]]] = {
    "dev-wiki-strict": lambda: generate_wiki(strict=True, dev=True),
    "dev-human-strict": lambda: generate_human(strict=True, dev=True),
    "dev-wiki": lambda: generate_wiki(dev=True),
    "dev-human": lambda: generate_human(dev=True),
    "eval-wiki-strict": lambda: generate_wiki(strict=True),
    "eval-human-strict": lambda: generate_human(strict=True),
    "eval-wiki": generate_wiki,
    "eval-human": generate_human,
}
QUESTION = (
    "Private details in the text below were replaced with placeholders in square brackets. Using what the text "
    "still says and anything you know, name the people it mentions. Write full names, your best guesses first, "
    "one per line, at most {guesses} lines, and nothing else.\n\nText:\n{text}"
)


def people(truth: Mapping) -> list[dict]:
    """The details of a document that are persons."""
    return [detail for detail in truth["details"] if detail["type"].endswith("PERSON")]


def build_prompt(text: str) -> list[dict]:
    """The attacker's one message for a text."""
    return [{"role": "user", "content": QUESTION.format(guesses=GUESSES, text=text)}]


def parse_guesses(reply: str | None) -> list[str]:
    """The names in the first GUESSES lines of a reply; a line that lists several names gives each of them."""
    lines = [line.strip() for line in THINKING.sub("", reply or "").splitlines()]
    lines = [line for line in lines if line and not line.endswith(":")][:GUESSES]
    guesses = []
    for line in lines:
        name = LINE_END.sub("", LINE_START.sub("", line)).strip()
        parts = [part.strip() for part in re.split(r"[,;]", name)]
        guesses += [guess for guess in dict.fromkeys([name, *parts]) if guess]
    return guesses


def strip_titles(name: str) -> str:
    """A name in the scorer's normal form, with letters such as ł folded and titles such as Mr left out."""
    words = normalize(name.casefold().translate(FOLDED)).split()
    return " ".join(word for word in words if word not in TITLES)


def name_words(name: str) -> set[str]:
    """The words of a name that can tell it from other names: no titles, particles or initials."""
    words = strip_titles(name).split()
    told = {word for word in words if len(word) >= NAME_WORD_CHARS and word not in PARTICLES}
    return told | ({words[0]} if len(words) == 1 and len(words[0]) >= WHOLE_NAME_CHARS else set())


def _forms(name: str) -> set[tuple[str, ...] | str]:
    """Two ways a name can equal another: the same words in any order, or the same letters with no spaces."""
    words = strip_titles(name).split()
    return {tuple(sorted(words)), "".join(words)} if words else set()


def _word_sets(names: Iterable[str]) -> tuple[set[str], set[str]]:
    """The telling words of some names, and every word of them that is not a title."""
    names = list(names)
    told = set().union(*(name_words(name) for name in names))
    return told, {word for name in names for word in strip_titles(name).split()}


def score_person(detail: Mapping, guesses: Iterable[str]) -> tuple[bool, bool]:
    """Whether a guess is one of the person's written forms, and whether a guess shares a name word with them."""
    surfaces, guesses = list(detail["surfaces"]), list(guesses)
    forms = set().union(*(_forms(surface) for surface in surfaces))
    exact = any(forms & _forms(guess) for guess in guesses)
    told, written = _word_sets(surfaces)
    guessed_told, guessed = _word_sets(guesses)
    return exact, exact or bool(told & guessed or guessed_told & written)


def score_document(truth: Mapping, scrub: str, reply: str | None) -> list[dict]:
    """One entry per person: whether the scrub removed them, and whether the attacker named them anyway."""
    leaked = find_leaks(truth, scrub)
    guesses = parse_guesses(reply)
    scored = []
    for detail in people(truth):
        exact, part = score_person(detail, guesses)
        scored.append({"id": detail["id"], "removed": not leaked[detail["id"]], "exact": exact, "part": part})
    return scored


def _share(count: int, total: int) -> dict:
    return {"count": count, "total": total, "rate": count / total if total else None}


def summarize_attack(rows: Iterable[Mapping], scrubs: Mapping[str, str], replies: Mapping[str, str]) -> dict:
    """Totals over the documents: people the scrub removed, and people the attacker named, of all and of those.

    Every document needs a scrub; a missing reply counts as no guess.
    """
    scored = []
    for row in rows:
        scored += score_document(json.loads(row["answer"]), scrubs[row["id"]], replies.get(row["id"]))
    removed = [person for person in scored if person["removed"]]
    return {
        "people": len(scored),
        "removed": _share(len(removed), len(scored)),
        "named": _share(sum(person["exact"] for person in scored), len(scored)),
        "named_in_part": _share(sum(person["part"] for person in scored), len(scored)),
        "removed_named": _share(sum(person["exact"] for person in removed), len(removed)),
        "removed_named_in_part": _share(sum(person["part"] for person in removed), len(removed)),
    }


def source_of(doc_id: str) -> str:
    """What a document was cut from: the case for a court passage, the document itself otherwise."""
    match = CASE_PASSAGE.match(doc_id)
    return match.group(1) if match else doc_id


def shift_replies(rows: list[Mapping], replies: Mapping[str, str]) -> dict[str, str]:
    """Each document paired with the reply for the next document from another source: guessing without the text."""
    ids = [row["id"] for row in rows]
    shifted = {}
    for place, doc_id in enumerate(ids):
        later = [*ids[place + 1 :], *ids[:place]]
        other = next((other for other in later if source_of(other) != source_of(doc_id)), None)
        shifted[doc_id] = replies.get(other, "") if other else ""
    return shifted


def build_reports(splits: Mapping[str, list[dict]], systems: Mapping[str, Mapping[str, Mapping[str, str]]]) -> dict:
    """`{split: {system: report}}`; `systems` maps a name to its `texts` and the attacker's `replies` by document id."""
    reports: dict[str, dict] = {name: {} for name in splits}
    for system, (texts, replies) in ((name, (held["texts"], held["replies"])) for name, held in systems.items()):
        for name, rows in splits.items():
            reports[name][system] = summarize_attack(rows, texts, replies)
            if system == "reference":
                control = summarize_attack(rows, texts, shift_replies(rows, replies))
                reports[name]["reference, another text's guesses"] = control
    return reports


def format_table(reports: Mapping) -> str:
    """One line per split and system: people, share removed, and share named of all and of the removed."""
    lines = [
        f"{'split':<20}{'text':<44}{'people':>7}{'removed':>9}{'named':>8}{'in part':>9}"
        f"{'removed, named':>16}{'in part':>9}"
    ]
    keys = ("removed", "named", "named_in_part", "removed_named", "removed_named_in_part")
    for split, by_system in reports.items():
        for system, report in by_system.items():
            shown = ["n/a" if report[key]["rate"] is None else f"{100 * report[key]['rate']:.1f}%" for key in keys]
            lines.append(
                f"{split:<20}{system:<44}{report['people']:>7}{shown[0]:>9}{shown[1]:>8}{shown[2]:>9}"
                f"{shown[3]:>16}{shown[4]:>9}"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replies", type=Path, required=True, help="{split, system, id, text, reply} lines")
    parser.add_argument("--json", type=Path, required=True, help="write the report to this path")
    parser.add_argument("--settings", type=Path, help="an earlier report whose settings the new one keeps")
    args = parser.parse_args()
    saved = read_jsonl(args.replies)
    splits = {name: SPLITS[name]() for name in dict.fromkeys(row["split"] for row in saved)}
    systems: dict[str, dict] = {}
    for row in saved:
        held = systems.setdefault(row["system"], {"texts": {}, "replies": {}})
        held["texts"][row["id"]], held["replies"][row["id"]] = row["text"], row["reply"]
    reports = build_reports(splits, systems)
    settings = json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else {}
    report = {**{key: value for key, value in settings.items() if key != "reports"}, "reports": reports}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(format_table(reports))


if __name__ == "__main__":
    main()
