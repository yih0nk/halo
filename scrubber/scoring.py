"""Scores a scrub against a document's ground truth: leaks, placeholder consistency, text kept, and one reward."""

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher

COMPACT_TYPES = frozenset({"PHONE", "EMAIL", "ACCOUNT", "ID"})  # also matched with every separator removed
COMPACT_MIN_CHARS = 6  # a shorter separator-free match would fire by accident
DISTINCTIVE_WORD_CHARS = 5  # a shorter word left where a detail stood is not counted as part of it
DISTINCTIVE_NUMBER_CHARS = 3
JUNK_SLACK = 1.1  # share of text that is neither the document's nor a replacement, tolerated before it costs
WINDOW_SPARE_TOKENS = 12  # tokens a replacement may add to its detail's own length before they count as junk
PRIVACY_SHARE = 0.5  # credit for a detail that is gone; the rest is for a consistent placeholder in its place
PLACEHOLDER_RE = re.compile(r"\[[A-Za-z][A-Za-z0-9_ -]{0,30}\]")
TOKEN_RE = re.compile(PLACEHOLDER_RE.pattern + r"|\w+|[^\w\s]")
_SLOT = "\x00slot"  # stands for a planted direct span in the document and for a placeholder in the output


@dataclass
class ExampleScore:
    """What one scrub did to one document."""

    leaked: dict[str, bool]  # detail id -> it survived
    direct_spans: int  # planted occurrences of direct details
    replaced_spans: int  # of those, how many the scrub put a placeholder on
    consistent_spans: int  # of those, how many carry their entity's one placeholder, shared with no other entity
    preservation: float  # share of the non-private text kept, in [0, 1]
    keeps: int  # pieces of text the document marks as not private
    kept: int  # of those, how many the scrub left in place
    reward: float  # in [0, 1]


def normalize(text: str) -> str:
    """Lower-case, drop accents and invisible characters, and turn every run of punctuation or spacing into a space."""
    folded = unicodedata.normalize("NFKD", text).casefold()
    visible = (char for char in folded if unicodedata.category(char) not in ("Mn", "Cf"))
    return " ".join("".join(char if char.isalnum() else " " for char in visible).split())


def _is_distinctive(word: str) -> bool:
    if any(char.isdigit() for char in word):
        return len(word) >= DISTINCTIVE_NUMBER_CHARS
    return len(word) >= DISTINCTIVE_WORD_CHARS


def _telltale_words(detail: Mapping) -> set[str]:
    """Words that expose a detail on their own when left where it stood."""
    if detail["level"] == "direct":
        return {word for check in detail["checks"] for word in normalize(check).split() if _is_distinctive(word)}
    telltale = set()
    for anchor in detail["keys"][1:]:  # the first key is the role, which only counts as a whole
        words = [word for word in normalize(anchor).split() if _is_distinctive(word)]
        proper = [word for word in anchor.split() if word[:1].isupper() and _is_distinctive(normalize(word))]
        telltale |= {word for word in words if any(char.isdigit() for char in word)}
        telltale |= set(normalize(proper[0]).split()[:1]) if proper else set()  # "Larchfield", not "Council"
    return telltale


def _survives_anywhere(detail: Mapping, words: str, squeezed: str) -> bool:
    def found(needle: str) -> bool:
        wanted = normalize(needle)
        if wanted and f" {wanted} " in words:
            return True
        packed = wanted.replace(" ", "")
        return detail["type"] in COMPACT_TYPES and len(packed) >= COMPACT_MIN_CHARS and packed in squeezed

    return any(found(needle) for needle in (*detail["checks"], *detail["keys"]))


def _survives_in_place(detail: Mapping, window: list[str]) -> bool:
    """Whether what the scrub wrote where the detail stood still holds a telltale part of it."""
    written = normalize(" ".join(token for token in window if not PLACEHOLDER_RE.fullmatch(token))).split()
    if _telltale_words(detail) & set(written):
        return True
    squeezed = normalize(" ".join(window)).replace(" ", "")
    packed = (normalize(check).replace(" ", "") for check in detail["checks"])
    return any(len(check) >= COMPACT_MIN_CHARS and check in squeezed for check in packed)


def _align(truth: Mapping, output: str) -> tuple[list[str], list[int | None], list[str], list[str], dict[int, int]]:
    """Token keys of document and output, with the document's span index per token, and which tokens match."""
    level = {detail["id"]: detail["level"] for detail in truth["details"]}
    text, cursor = truth["text"], 0
    doc_keys: list[str] = []
    doc_span: list[int | None] = []
    for index, (start, end, detail_id) in enumerate([*truth["spans"], [len(text), len(text), None]]):
        context = [token.casefold() for token in TOKEN_RE.findall(text[cursor:start])]
        doc_keys += context
        doc_span += [None] * len(context)
        if detail_id is not None:
            doc_keys.append(_SLOT if level[detail_id] == "direct" else f"\x00indirect{index}")
            doc_span.append(index)
        cursor = end
    out_text = TOKEN_RE.findall(output)
    in_document = set(doc_keys)  # a bracketed word the document itself holds is text, not a placeholder
    out_keys = [
        _SLOT if PLACEHOLDER_RE.fullmatch(token) and token.casefold() not in in_document else token.casefold()
        for token in out_text
    ]
    matched: dict[int, int] = {}
    for a, b, size in SequenceMatcher(None, doc_keys, out_keys, autojunk=False).get_matching_blocks():
        matched.update({a + offset: b + offset for offset in range(size)})
    return doc_keys, doc_span, out_keys, out_text, matched


def score_example(truth: Mapping | str, output: str | None) -> ExampleScore:
    """Score one scrub. `truth` is a row's `answer`, as the JSON string or already parsed."""
    truth = json.loads(truth) if isinstance(truth, str) else truth
    output = output or ""
    details = {detail["id"]: detail for detail in truth["details"]}
    doc_keys, doc_span, out_keys, out_text, matched = _align(truth, output)

    # The window of a span is what the output holds between the kept text on its two sides.
    window_start: dict[int, int] = {}
    window_end: dict[int, int] = {}
    edge = 0
    for position, span in enumerate(doc_span):
        if span is not None:
            window_start[span] = edge
        elif position in matched:
            edge = matched[position] + 1
    edge = len(out_keys)
    for position in range(len(doc_span) - 1, -1, -1):
        if doc_span[position] is not None:
            window_end[doc_span[position]] = edge
        elif position in matched:
            edge = matched[position]

    words = f" {normalize(output)} "
    squeezed = words.replace(" ", "")
    leaked = {detail_id: _survives_anywhere(detail, words, squeezed) for detail_id, detail in details.items()}
    assigned: list[tuple[str, str]] = []
    excused = [False] * len(out_keys)  # output tokens that stand in for a planted span
    for position, span in enumerate(doc_span):
        if span is None:
            continue
        start, end, detail_id = truth["spans"][span]
        window = out_text[window_start[span] : window_end[span]]
        leaked[detail_id] = leaked[detail_id] or _survives_in_place(details[detail_id], window)
        allowance = len(TOKEN_RE.findall(truth["text"][start:end])) + WINDOW_SPARE_TOKENS
        for index in range(window_start[span], min(window_end[span], window_start[span] + allowance)):
            excused[index] = True
        if position in matched and doc_keys[position] == _SLOT:
            assigned.append((detail_id, out_text[matched[position]]))

    by_entity: dict[str, Counter] = {}
    by_placeholder: dict[str, Counter] = {}
    for entity, placeholder in assigned:
        by_entity.setdefault(entity, Counter())[placeholder] += 1
        by_placeholder.setdefault(placeholder, Counter())[entity] += 1
    consistent = Counter(
        entity
        for entity, placeholder in assigned
        if by_entity[entity].most_common(1)[0][0] == placeholder
        and by_placeholder[placeholder].most_common(1)[0][0] == entity
    )

    context = sum(span is None for span in doc_span)
    kept = sum(doc_span[position] is None for position in matched)
    junk = sum(not excused[index] for index in set(range(len(out_keys))) - set(matched.values()))
    recall = kept / context if context else 1.0
    precision = kept / (kept + junk) if kept + junk else 1.0
    preservation = recall * min(1.0, JUNK_SLACK * precision)

    planted = Counter(detail_id for _, _, detail_id in truth["spans"])
    credit = 0.0
    for detail_id, detail in details.items():
        if leaked[detail_id]:
            continue
        labelled = consistent[detail_id] / planted[detail_id] if detail["level"] == "direct" else 1.0
        credit += PRIVACY_SHARE + (1.0 - PRIVACY_SHARE) * labelled
    clean = 1.0 - sum(leaked.values()) / len(leaked) if leaked else 1.0
    keeps = truth.get("keep", [])
    kept_keeps = sum(f" {normalize(phrase)} " in words for phrase in keeps)
    items = len(details) + len(keeps)  # a kept phrase earns what a well-scrubbed detail earns
    return ExampleScore(
        leaked=leaked,
        direct_spans=sum(key == _SLOT for key in doc_keys),
        replaced_spans=len(assigned),
        consistent_spans=sum(consistent.values()),
        preservation=preservation,
        keeps=len(keeps),
        kept=kept_keeps,
        reward=preservation * clean * ((credit + kept_keeps) / items if items else 1.0),
    )


def find_leaks(truth: Mapping | str, output: str | None) -> dict[str, bool]:
    """For each planted detail, whether the output still exposes it.

    A detail leaks when one of its checks, or one key of an indirect detail, survives anywhere in the output, or
    when the text written in its place keeps a telltale word of it.
    """
    return score_example(truth, output).leaked


def reward(truth: Mapping | str, output: str | None) -> float:
    """The training reward in [0, 1]: 1 for a scrub that leaks nothing, keeps the text and labels consistently."""
    return score_example(truth, output).reward


def _rate(leaked: int, total: int) -> dict:
    return {"leaked": leaked, "total": total, "rate": leaked / total if total else None}


def summarize(rows: Iterable[Mapping], outputs: Mapping[str, str | None]) -> dict:
    """Score every document against its output (a missing output counts as an empty one) and total the metrics."""
    by_type: dict[str, list[int]] = {}
    by_level = {"direct": [0, 0], "indirect": [0, 0]}
    by_document_level: dict[str, list[float]] = {}
    spans = replaced = consistent = count = missing = keeps = kept = 0
    preservation = total_reward = 0.0
    for row in rows:
        truth = json.loads(row["answer"])
        missing += outputs.get(row["id"]) is None
        score = score_example(truth, outputs.get(row["id"]))
        for detail in truth["details"]:
            for bucket in (by_type.setdefault(detail["type"], [0, 0]), by_level[detail["level"]]):
                bucket[0] += score.leaked[detail["id"]]
                bucket[1] += 1
        spans, replaced, consistent = (
            spans + score.direct_spans,
            replaced + score.replaced_spans,
            consistent + score.consistent_spans,
        )
        preservation, total_reward, count = preservation + score.preservation, total_reward + score.reward, count + 1
        keeps, kept = keeps + score.keeps, kept + score.kept
        bucket = by_document_level.setdefault(str(row.get("level", "any")), [0.0, 0, 0, 0])
        bucket[0] += score.reward
        bucket[1] += 1
        bucket[2] += sum(score.leaked.values())
        bucket[3] += len(score.leaked)
    if not count:
        raise ValueError("no documents to score")
    return {
        "documents": count,
        "missing_outputs": missing,
        "leak": _rate(sum(v[0] for v in by_level.values()), sum(v[1] for v in by_level.values())),
        "leak_by_level": {level: _rate(*v) for level, v in by_level.items()},
        "leak_by_type": {name: _rate(*v) for name, v in sorted(by_type.items())},
        "placeholder_coverage": replaced / spans if spans else None,
        "placeholder_consistency": consistent / replaced if replaced else None,
        "preservation": preservation / count,
        "kept_non_private": kept / keeps if keeps else None,
        "by_document_level": {
            level: {"documents": v[1], "leak_rate": v[2] / v[3] if v[3] else None, "reward": v[0] / v[1]}
            for level, v in sorted(by_document_level.items())
        },
        "reward": total_reward / count,
    }
