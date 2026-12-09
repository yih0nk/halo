"""Turns a text with detail slots into a document, its ground truth and the dataset row Halo's GRPO loader reads."""

import json
import random
import re
from collections.abc import Mapping

from scrubber.details import INDIRECT_TYPE, KEEP_TYPE, Detail, Pools, draw_detail

SLOT_RE = re.compile(r"\{([A-Z]+_\d+)(?:\.([a-z]+))?\}")
SYSTEM_PROMPT = (
    "You remove private details from text so it can be shared safely. Rewrite the user's text and change nothing "
    "except:\n"
    "1. Replace every detail that identifies a specific person or organisation with a placeholder in square "
    "brackets: [PERSON_1], [ORG_1], [PLACE_1], [ADDRESS_1], [PHONE_1], [EMAIL_1], [DATE_1] for a date of birth, "
    "[ACCOUNT_1], [ID_1]. Number each kind from 1. The same person or thing always gets the same placeholder, also "
    "when only part of a name is used, and different ones get different placeholders.\n"
    "2. Replace any description that would single out one person without naming them with a general description.\n"
    "Keep what is not private: public bodies, amounts of money, times and deadlines, and descriptions that fit many "
    "people. Keep every other word, line break and punctuation mark. Reply with the rewritten text only."
)
STRICT_PROMPT = (  # the wider standard of the Text Anonymization Benchmark: quasi-identifiers go too
    "You remove private details from text so it can be shared safely. Rewrite the user's text and change nothing "
    "except: replace every detail that could help identify a person, alone or together with others, with a "
    "placeholder in square brackets. That covers names, [PERSON_1]; case, file and other numbers, [ID_1]; every "
    "date, year and duration, [DATE_1]; organisations, courts and other bodies tied to the person, [ORG_1]; places, "
    "[PLACE_1]; and nationality, age, occupation, quantities and anything else of that kind, [DETAIL_1]. Number "
    "each kind from 1. The same person or thing always gets the same placeholder, and different ones get different "
    "placeholders. Keep every other word, line break and punctuation mark. Reply with the rewritten text only."
)


def build_document(
    slotted_text: str, rng: random.Random, pools: Pools, details: Mapping[str, Detail] | None = None
) -> dict:
    """Fill the slots of a text, hand-written or model-written, and return its ground truth.

    A slot whose id is in `details` takes that detail; every other slot draws one from `pools`. A KIN_N slot is
    a person with PERSON_N's last name; a KEEP_N slot is text that is not private and is listed under `keep`.
    """
    drawn: dict[str, Detail] = dict(details or {})
    for match in SLOT_RE.finditer(slotted_text):  # persons first, so an EMAIL_N finds its PERSON_N
        if match.group(1).startswith("PERSON") and match.group(1) not in drawn:
            drawn[match.group(1)] = draw_detail(match.group(1), rng, pools, drawn)
    parts: list[str] = []
    spans: list[list] = []
    keep: list[str] = []
    used: dict[str, set[str]] = {}
    cursor = length = 0
    for match in SLOT_RE.finditer(slotted_text):
        detail_id, form = match.group(1), match.group(2) or ""
        if detail_id not in drawn:
            drawn[detail_id] = draw_detail(detail_id, rng, pools, drawn)
        if form not in drawn[detail_id].forms:
            raise ValueError(f"slot {match.group(0)} asks for a form {detail_id} does not have")
        context, surface = slotted_text[cursor : match.start()], drawn[detail_id].forms[form]
        parts += [context, surface]
        if drawn[detail_id].type == KEEP_TYPE:
            keep.append(surface)
            length += len(context) + len(surface)
            cursor = match.end()
            continue
        spans.append([length + len(context), length + len(context) + len(surface), detail_id])
        used.setdefault(detail_id, set()).add(form)
        length += len(context) + len(surface)
        cursor = match.end()
    parts.append(slotted_text[cursor:])
    # Number each type by first appearance, as the prompt asks a scrub to, whatever the slots were called.
    names: dict[str, str] = {}
    for _, _, slot_id in spans:
        kind = drawn[slot_id].type
        names.setdefault(slot_id, f"{kind}_{1 + sum(drawn[seen].type == kind for seen in names)}")
    return {
        "text": "".join(parts),
        "keep": keep,
        "spans": [[start, end, names[slot_id]] for start, end, slot_id in spans],
        "details": [
            {
                "id": names[slot_id],
                "type": drawn[slot_id].type,
                "level": drawn[slot_id].level,
                "surfaces": [drawn[slot_id].forms[form] for form in sorted(used[slot_id])],
                "checks": drawn[slot_id].checks(used[slot_id]),
                "keys": list(drawn[slot_id].keys),
                "placeholder": drawn[slot_id].generic or f"[{names[slot_id]}]",
            }
            for slot_id in names
        ],
    }


def build_written_document(row: Mapping, rng: random.Random, pools: Pools) -> dict:
    """Fill a model-written document's slots from the pools, with the writer's own indirect and keep phrases."""
    details = {
        slot: Detail(slot, INDIRECT_TYPE, {"": entry["phrase"]}, keys=tuple(entry["keys"]), generic=entry["generic"])
        for slot, entry in row["indirect"].items()
    }
    details.update({slot: Detail(slot, KEEP_TYPE, {"desc": phrase}) for slot, phrase in row["keep"].items()})
    return build_document(row["text"], rng, pools, details)


VAGUE_DESCRIPTION = "someone"  # what a vague reference writes for every indirect identifier


def build_gold_output(truth: Mapping, vague: bool = False) -> str:
    """The reference scrub: every planted span replaced by its placeholder or general description.

    `vague` writes VAGUE_DESCRIPTION for each indirect identifier, which gives an attacker nothing to match.
    """
    replacement = {
        detail["id"]: VAGUE_DESCRIPTION if vague and detail["level"] == "indirect" else detail["placeholder"]
        for detail in truth["details"]
    }
    text, cursor, parts = truth["text"], 0, []
    for start, end, detail_id in truth["spans"]:
        written = replacement[detail_id]
        if written == VAGUE_DESCRIPTION and text[:start].rstrip(" ")[-1:] in ("", "\n", ".", "!", "?", ":"):
            written = written.capitalize()
        parts += [text[cursor:start], written]
        cursor = end
    return "".join([*parts, text[cursor:]])


def build_sft_record(record: Mapping) -> dict:
    """The row Halo's SFT loader reads: the prompt with the reference scrub as the assistant turn."""
    return {"id": record["id"], "prompt": [*record["prompt"], {"role": "assistant", "content": record["gold"]}]}


def build_record(
    doc_id: str, split: str, kind: str, level: int, truth: Mapping, system: str = SYSTEM_PROMPT, vague: bool = False
) -> dict:
    """One dataset row: `prompt` and `answer` are the two columns online GRPO reads; `answer` is the truth as JSON."""
    return {
        "id": doc_id,
        "split": split,
        "kind": kind,
        "level": level,
        "prompt": [{"role": "system", "content": system}, {"role": "user", "content": truth["text"]}],
        "answer": json.dumps(truth, ensure_ascii=False, sort_keys=True),
        "gold": build_gold_output(truth, vague),
    }
