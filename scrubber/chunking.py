"""Scrubs a long document in pieces and joins the scrubs, so one entity keeps one placeholder across pieces."""

import re
from collections.abc import Callable
from difflib import SequenceMatcher

from scrubber.scoring import TOKEN_RE, normalize
from scrubber.span_masking import chunk_ranges

PIECE_WORDS = 200  # the most words in a piece; fixed before any run, near the length of the training documents
LINKED_BY_PART = frozenset({"PERSON"})  # kinds where a part of a name, such as a last name, links to the whole
NUMBERED_RE = re.compile(r"\[([A-Za-z][A-Za-z -]*?)[_ -]?(\d+)\]")
SENTENCE_RE = re.compile(r".+?(?:[.!?][\"')\]]*\s+|$)", re.DOTALL)
Piece = tuple[str, str, str]  # the spacing before a piece, its text, and the spacing after it


def _units(text: str, max_words: int) -> list[str]:
    """The text as paragraphs; a paragraph over the limit as sentences; a sentence over it as runs of words."""
    units = []
    for paragraph in re.findall(r"[^\n]*\n*", text):
        if len(paragraph.split()) <= max_words:
            units.append(paragraph)
            continue
        for sentence in SENTENCE_RE.findall(paragraph):
            units += [sentence[start:end] for start, end in chunk_ranges(sentence, max_words)]
    return [unit for unit in units if unit]


def split_text(text: str, max_words: int = PIECE_WORDS) -> list[Piece]:
    """Pieces of at most `max_words` words that join back into the text, cut between paragraphs where they fit."""
    packed, current = [], ""
    for unit in _units(text, max_words):
        if current and len((current + unit).split()) > max_words:
            packed.append(current)
            current = ""
        current += unit
    pieces = []
    for part in [*packed, current] if current else packed:
        body = part.strip()
        if not body and pieces:  # spacing only: it belongs after the piece before it
            pieces[-1] = (pieces[-1][0], pieces[-1][1], pieces[-1][2] + part)
            continue
        lead = len(part) - len(part.lstrip())
        pieces.append((part[:lead], body, part[lead + len(body) :]))
    return pieces


def _tokens(text: str) -> list[re.Match]:
    return list(TOKEN_RE.finditer(text))


def find_sources(piece: str, output: str) -> list[tuple[int, int, str | None]]:
    """Each numbered placeholder of the output as `(start, end, source)`: the text of the piece it stands for.

    The source is None when the piece does not show it: two placeholders with no kept word between them.
    """
    before, after = _tokens(piece), _tokens(output)
    in_piece = {token.group().casefold() for token in before}
    matcher = SequenceMatcher(
        None, [t.group().casefold() for t in before], [t.group().casefold() for t in after], autojunk=False
    )
    found = []
    for tag, a_start, a_end, b_start, b_end in matcher.get_opcodes():
        if tag == "equal":
            continue
        holders = [
            token
            for token in after[b_start:b_end]
            if NUMBERED_RE.fullmatch(token.group()) and token.group().casefold() not in in_piece
        ]
        source = piece[before[a_start].start() : before[a_end - 1].end()] if a_end > a_start else None
        found += [(token.start(), token.end(), source if len(holders) == 1 else None) for token in holders]
    return found


def _linked(kind: str, one: set[str], other: set[str]) -> bool:
    """Whether two sets of source texts name the same thing: a shared text, or for a person a shared part."""
    if one & other:
        return True
    if kind not in LINKED_BY_PART:
        return False
    return any(set(a.split()) <= set(b.split()) or set(b.split()) <= set(a.split()) for a in one for b in other)


def join_scrubs(pieces: list[Piece], outputs: list[str]) -> str:
    """Join the scrubs of the pieces and renumber the placeholders by first appearance over the whole document.

    Placeholders of two pieces become one when the texts they replaced link them; a missing scrub counts as empty.
    """
    groups: list[dict] = []  # one per entity: its kind, the source texts seen for it and its (piece, placeholder)s
    located = []
    for number, ((_, body, _), output) in enumerate(zip(pieces, outputs, strict=True)):
        places = find_sources(body, output or "")
        located.append(places)
        local: dict[str, set[str]] = {}
        for start, end, source in places:
            local.setdefault(output[start:end], set()).update({normalize(source)} if source else ())
        for placeholder, sources in local.items():
            kind = NUMBERED_RE.fullmatch(placeholder).group(1).upper()
            sources.discard("")
            same = [g for g in groups if g["kind"] == kind and _linked(kind, g["sources"], sources)]
            merged = {"kind": kind, "sources": set(sources), "members": {(number, placeholder)}}
            for group in same:
                merged["sources"] |= group["sources"]
                merged["members"] |= group["members"]
                groups.remove(group)
            groups.append(merged)
    owner = {member: group for group in groups for member in group["members"]}
    counts: dict[str, int] = {}
    parts = []
    for number, ((lead, _, tail), output) in enumerate(zip(pieces, outputs, strict=True)):
        output, cursor, written = output or "", 0, [lead]
        for start, end, _ in sorted(located[number]):
            group = owner[(number, output[start:end])]
            if "name" not in group:
                counts[group["kind"]] = counts.get(group["kind"], 0) + 1
                group["name"] = f"[{group['kind']}_{counts[group['kind']]}]"
            written += [output[cursor:start], group["name"]]
            cursor = end
        parts += [*written, output[cursor:], tail]
    return "".join(parts)


def piece_rows(rows: list[dict], max_words: int = PIECE_WORDS) -> list[dict]:
    """One row per piece of each document, with the document's own instruction and the id `<id>#<number>`."""
    made = []
    for row in rows:
        system, user = row["prompt"]
        for number, (_, body, _) in enumerate(split_text(user["content"], max_words)):
            made.append({"id": f"{row['id']}#{number:03d}", "prompt": [system, {**user, "content": body}]})
    return made


def scrub_in_pieces(
    rows: list[dict], generate: Callable[[list[dict]], list[dict]], max_words: int = PIECE_WORDS
) -> dict[str, str]:
    """`{id: scrub}` for each document: `generate` scrubs every piece as its own row, then the scrubs are joined."""
    outputs = {item["id"]: item["output"] for item in generate(piece_rows(rows, max_words))}
    scrubs = {}
    for row in rows:
        pieces = split_text(row["prompt"][1]["content"], max_words)
        scrubs[row["id"]] = join_scrubs(pieces, [outputs.get(f"{row['id']}#{n:03d}", "") for n in range(len(pieces))])
    return scrubs
