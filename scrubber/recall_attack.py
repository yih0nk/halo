"""A re-identification attack with no shortlist: a model names the people a scrubbed text mentions, from what it knows."""

import json
import re
from collections.abc import Iterable, Mapping

from scrubber.scoring import find_leaks, normalize

GUESSES = 10  # names the attacker may give for one text; later lines are not read
NAME_WORD_CHARS = 3  # a shorter word, such as an initial, does not count as a shared name word
TITLES = frozenset({"mr", "mrs", "ms", "miss", "dr", "sir", "judge", "justice", "professor", "prof", "lord", "lady"})
# Words many names share, so sharing one of them says nothing.
PARTICLES = frozenset({"the", "and", "van", "von", "der", "den", "del", "dos", "das", "bin", "ibn", "iii", "saint"})
LINE_START = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s*")  # a bullet or a number before a guess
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
    """The first GUESSES non-empty lines of a reply, without bullets or numbering."""
    lines = (LINE_START.sub("", line).strip() for line in (reply or "").splitlines())
    return [line for line in lines if line][:GUESSES]


def strip_titles(name: str) -> str:
    """A name in the scorer's normal form, without titles such as Mr or Judge."""
    return " ".join(word for word in normalize(name).split() if word not in TITLES)


def name_words(name: str) -> set[str]:
    """The words of a name that can tell it from other names: no titles, particles or initials."""
    words = strip_titles(name).split()
    return {word for word in words if len(word) >= NAME_WORD_CHARS and word not in PARTICLES}


def score_person(detail: Mapping, guesses: Iterable[str]) -> tuple[bool, bool]:
    """Whether a guess is one of the person's written forms, and whether a guess shares a name word with them."""
    forms = {strip_titles(surface) for surface in detail["surfaces"]} - {""}
    words = set().union(*(name_words(surface) for surface in detail["surfaces"]))
    guesses = list(guesses)
    exact = any(strip_titles(guess) in forms for guess in guesses)
    return exact, exact or any(words & name_words(guess) for guess in guesses)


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
    """Totals over the documents: people the scrub removed, and people the attacker named, of all and of those."""
    scored = []
    for row in rows:
        scored += score_document(json.loads(row["answer"]), scrubs.get(row["id"]) or "", replies.get(row["id"]))
    removed = [person for person in scored if person["removed"]]
    return {
        "people": len(scored),
        "removed": _share(len(removed), len(scored)),
        "named": _share(sum(person["exact"] for person in scored), len(scored)),
        "named_in_part": _share(sum(person["part"] for person in scored), len(scored)),
        "removed_named": _share(sum(person["exact"] for person in removed), len(removed)),
        "removed_named_in_part": _share(sum(person["part"] for person in removed), len(removed)),
    }


def shift_replies(rows: list[Mapping], replies: Mapping[str, str]) -> dict[str, str]:
    """Each document paired with the next document's reply: what guessing without the text would hit."""
    ids = [row["id"] for row in rows]
    return {doc_id: replies.get(other, "") for doc_id, other in zip(ids, [*ids[1:], *ids[:1]], strict=True)}
