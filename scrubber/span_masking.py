"""Turns the spans a tagger finds into a scrub: cuts long text into pieces and numbers the placeholders."""

from collections.abc import Callable

CHUNK_WORDS = 150  # the taggers read a few hundred tokens at a time, so longer text is tagged in pieces
# The labels the tagger is asked for and the placeholder kind each one becomes; fixed before any run.
LABELS = {
    "person": "PERSON",
    "organization": "ORG",
    "location": "PLACE",
    "address": "ADDRESS",
    "phone number": "PHONE",
    "email": "EMAIL",
    "date": "DATE",
    "account number": "ACCOUNT",
    "identification number": "ID",
}
Span = tuple[int, int, str]  # start, end and placeholder kind


def chunk_ranges(text: str, max_words: int = CHUNK_WORDS) -> list[tuple[int, int]]:
    """Character ranges that cover the text in order, each with at most `max_words` words and cut between words."""
    ranges, start, words, inside = [], 0, 0, False
    for position, character in enumerate(text):
        if character.isspace():
            inside = False
            continue
        if not inside:
            if words == max_words:
                ranges.append((start, position))
                start, words = position, 0
            words, inside = words + 1, True
    return [*ranges, (start, len(text))] if text else []


def mask_spans(text: str, spans: list[Span]) -> str:
    """Replace each span with a numbered placeholder; the same text of a kind gets the same one, overlaps are skipped."""
    numbers: dict[tuple[str, str], str] = {}
    counts: dict[str, int] = {}
    parts, cursor = [], 0
    for start, end, kind in sorted(spans, key=lambda span: (span[0], -span[1])):
        if start < cursor:
            continue
        key = (kind, text[start:end].casefold())
        if key not in numbers:
            counts[kind] = counts.get(kind, 0) + 1
            numbers[key] = f"[{kind}_{counts[kind]}]"
        parts += [text[cursor:start], numbers[key]]
        cursor = end
    return "".join([*parts, text[cursor:]])


def scrub_tagged(text: str, tag: Callable[[str], list[dict]]) -> str:
    """Tag the text piece by piece with `tag`, which returns `{start, end, label}` spans, and mask what it finds."""
    spans = []
    for start, end in chunk_ranges(text):
        spans += [(start + item["start"], start + item["end"], LABELS[item["label"]]) for item in tag(text[start:end])]
    return mask_spans(text, spans)
