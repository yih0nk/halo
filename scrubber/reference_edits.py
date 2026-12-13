"""Asks a hosted model for reference edits: topic words to generalize in written documents, person words in court passages."""

import argparse
import json
import re
import sys
import time
import urllib.error
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scrubber.baselines import read_jsonl
from scrubber.documents import STRICT_PROMPT, VAGUE_DESCRIPTION, build_gold_output
from scrubber.scoring import PLACEHOLDER_RE, find_leaks, normalize
from scrubber.write_documents import post_chat

GENERALIZE_MODEL = "deepseek-ai/DeepSeek-V4-Pro-0813"
MARK_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
MAX_REPLY_TOKENS = 1024
ATTEMPTS = 6  # a request the host turns away for load is sent again, waiting twice as long each time
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504, 529})
NO_REASONING = {"chat_template_kwargs": {"thinking": False}}  # reasoning costs twenty times the answer
MAX_CHANGED_SHARE = 0.15  # an edit that rewrites more of the words than this is refused
MAX_LENGTH_DRIFT = 0.1  # nor one that grows or shrinks the text by more than this share of its words
GENERALIZE_INSTRUCTIONS = (
    'You help anonymise a document. Descriptions of a person were removed and now read "someone"; the user lists '
    "them. List every other word or short phrase in the document that points towards those descriptions: the "
    "person's trade or job, workplace, tools, materials, vehicles, animals, hobbies, and places or objects tied to "
    "them. Most documents hold several. Give each a general replacement of the same role that fits the sentence. "
    "Copy each phrase exactly as it appears in the document. Never list a placeholder in square brackets or a word "
    'inside the fixed phrases. Reply with JSON only: a list of objects with keys "from" and "to", or [] if nothing '
    "points towards the descriptions."
)
GENERALIZE_EXAMPLE = """Removed descriptions:
- the only farrier who shoes the riding school's ponies every Thursday

Fixed phrases:
- a refund within ten days

Document:
Subject: Parking permit [ID_1]

Dear Parking Office,

My permit [ID_1] was refused at the stables entrance on [DATE_1], although someone had cleared my horsebox with \
the yard manager [PERSON_2]. I unload my anvil and forge tools there each week and need the space by the paddock \
gate. I ask for a refund within ten days.

[PERSON_1]"""  # a made-up document, so no benchmark text reaches the prompt
GENERALIZE_EXAMPLE_REPLY = json.dumps(
    [
        {"from": "stables entrance", "to": "site entrance"},
        {"from": "horsebox", "to": "vehicle"},
        {"from": "yard manager", "to": "site manager"},
        {"from": "anvil and forge tools", "to": "equipment"},
        {"from": "paddock gate", "to": "side gate"},
    ]
)
FUNCTION_WORDS = frozenset(
    word
    for group in (
        "he she him her his hers they them their theirs it its himself herself themselves i me my we us our you your",
        "the a an this that these those first second third fourth fifth other others another both all each mr mrs ms s",
        "of in for at on to and or as",
    )
    for word in group.split()
)  # trimmed from both ends of a marked phrase, so "his wife" marks only "wife"
GENERIC_WORDS = frozenset(
    word
    for group in (
        "applicant applicants accused defendant defendants party parties counsel agent agents lawyer lawyers",
        "representative representatives government court courts judge judges prosecutor prosecutors public police",
        "officer officers president chamber registrar section commission delegate witness witnesses",
        "case cases application applications proceedings trial appeal appeals complaint complaints request requests",
        "detention evidence report opinion expert experts investigating investigation defence rapporteur ad hoc",
    )
    for word in group.split()
)  # words every case uses: trimmed from the start of a marked phrase, and a phrase of them alone stays
COUNT_WORDS = frozenset(
    {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}
)  # a lone count stays
MARK_INSTRUCTIONS = (
    "You help anonymise a court passage under a strict rule: besides names, numbers and dates, every word or phrase "
    'that describes a person in the case must go: a relative ("their daughter", "two children"), a job or post '
    '("school-teacher", "executive director"), health or injuries ("partly disabled", "myopia"), age, sex, '
    'nationality, a sentence or penalty ("life imprisonment"), and counts of people, hearings or things '
    '("nine hearings", "624 co-suspects"). Leave generic legal words ("the applicant", "the Court", "the '
    'Government", "lawyer") and placeholders in square brackets. Copy each phrase exactly as it appears. Reply '
    "with JSON only: a list of strings, or [] if there are none."
)


def build_request(truth: Mapping) -> str:
    """The user turn: the descriptions that were removed, the phrases to keep, and the vague reference scrub."""
    removed = [detail["surfaces"][0] for detail in truth["details"] if detail["level"] == "indirect"]
    fixed = truth.get("keep", [])
    return (
        "Removed descriptions:\n"
        + "\n".join(f"- {phrase}" for phrase in removed)
        + "\n\nFixed phrases:\n"
        + ("\n".join(f"- {phrase}" for phrase in fixed) or "- none")
        + "\n\nDocument:\n"
        + build_gold_output(truth, vague=True)
    )


def apply_replacements(truth: Mapping, replacements: list[Mapping]) -> str:
    """The vague reference with every listed phrase replaced in one pass, outside placeholders and fixed phrases."""
    reference = build_gold_output(truth, vague=True)
    table = {}
    for pair in replacements:
        old, new = str(pair.get("from", "")).strip(), str(pair.get("to", "")).strip()
        if old and old != new and "[" not in old + new and VAGUE_DESCRIPTION not in old.lower():
            table |= {old: new, old[:1].upper() + old[1:]: new[:1].upper() + new[1:]}
    if not table:
        return reference
    words = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(table, key=len, reverse=True))) + r")(?!\w)")
    fixed = sorted(truth.get("keep", []), key=len, reverse=True)
    protected = re.compile("|".join([PLACEHOLDER_RE.pattern, *map(re.escape, fixed)]))
    pieces, last = [], 0
    for match in protected.finditer(reference):
        pieces += [words.sub(lambda found: table[found.group(0)], reference[last : match.start()]), match.group(0)]
        last = match.end()
    return "".join([*pieces, words.sub(lambda found: table[found.group(0)], reference[last:])])


def check_edit(truth: Mapping, edited: str) -> str | None:
    """Why an edit is refused, or None: it must leak nothing, keep placeholders, fixed phrases and "someone", and move little."""
    reference = build_gold_output(truth, vague=True)
    if Counter(PLACEHOLDER_RE.findall(edited)) != Counter(PLACEHOLDER_RE.findall(reference)):
        return "placeholders changed"
    if any(phrase in reference and phrase not in edited for phrase in truth.get("keep", [])):
        return "a fixed phrase changed"
    if edited.lower().count(VAGUE_DESCRIPTION) < reference.lower().count(VAGUE_DESCRIPTION):
        return "a description came back"
    if any(find_leaks(truth, edited).values()):
        return "a detail leaks"
    before, after = normalize(reference).split(), normalize(edited).split()
    if abs(len(after) - len(before)) > MAX_LENGTH_DRIFT * len(before):
        return "length changed"
    if sum((Counter(before) - Counter(after)).values()) > MAX_CHANGED_SHARE * len(before):
        return "too much rewritten"
    return None


def build_generalized_reference(truth: Mapping, replacements: list[Mapping]) -> str:
    """The vague reference with the replacements applied, or left as it is when check_edit refuses them."""
    edited = apply_replacements(truth, replacements)
    return build_gold_output(truth, vague=True) if check_edit(truth, edited) else edited


def _trim_generic(phrase: str) -> str:
    """The phrase without function words at its ends or generic words at its start, or "" when only those and counts remain."""
    words = phrase.split()
    while words and set(normalize(words[0]).split()) <= FUNCTION_WORDS | GENERIC_WORDS:
        words.pop(0)
    while words and set(normalize(words[-1]).split()) <= FUNCTION_WORDS:
        words.pop()
    return (
        ""
        if set(normalize(" ".join(words)).split()) <= FUNCTION_WORDS | GENERIC_WORDS | COUNT_WORDS
        else " ".join(words)
    )


def find_marked_mentions(text: str, phrases: list[str]) -> list[dict]:
    """A mention, as the court passages store one, for every place a marked phrase occurs, in any case, ends trimmed."""
    mentions = []
    phrases = [trimmed for trimmed in map(_trim_generic, phrases) if trimmed and "[" not in trimmed]
    for number, phrase in enumerate(dict.fromkeys(phrases)):
        for match in re.finditer(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, flags=re.IGNORECASE):
            mentions.append(
                {"start": match.start(), "end": match.end(), "text": match.group(0), "entity": f"marked-{number}"}
                | {"type": "DEM", "identifier": "QUASI"}
            )
    return mentions


def _post_with_retries(body: dict) -> dict:
    for attempt in range(ATTEMPTS):
        try:
            return post_chat(body)
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUSES or attempt == ATTEMPTS - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == ATTEMPTS - 1:
                raise
        time.sleep(5 * 2**attempt)
    raise AssertionError("unreachable")


def _ask_list(model: str, messages: list[dict]) -> tuple[list, dict]:
    body = {"model": model, "temperature": 0.0, "max_tokens": MAX_REPLY_TOKENS, **NO_REASONING, "messages": messages}
    reply = _post_with_retries(body)
    found = re.search(r"\[.*\]", reply["choices"][0]["message"]["content"] or "", flags=re.DOTALL)
    try:
        listed = json.loads(found.group(0)) if found else []
    except json.JSONDecodeError:
        listed = []
    return listed, reply.get("usage", {})


def ask_replacements(row: Mapping) -> dict:
    """The topic words a hosted model would generalize in one written document's vague reference."""
    truth = json.loads(row["answer"])
    if not any(detail["level"] == "indirect" for detail in truth["details"]):
        return {"id": row["id"], "replacements": [], "usage": {}}
    messages = [
        {"role": "system", "content": GENERALIZE_INSTRUCTIONS},
        {"role": "user", "content": GENERALIZE_EXAMPLE},
        {"role": "assistant", "content": GENERALIZE_EXAMPLE_REPLY},
        {"role": "user", "content": build_request(truth)},
    ]
    listed, usage = _ask_list(GENERALIZE_MODEL, messages)
    return {"id": row["id"], "replacements": [pair for pair in listed if isinstance(pair, dict)], "usage": usage}


def ask_marks(row: Mapping) -> dict:
    """The person words a hosted model marks in one court passage under the strict instruction."""
    messages = [
        {"role": "system", "content": MARK_INSTRUCTIONS},
        {"role": "user", "content": row["prompt"][1]["content"]},
    ]
    listed, usage = _ask_list(MARK_MODEL, messages)
    return {"id": row["id"], "phrases": [phrase for phrase in listed if isinstance(phrase, str)], "usage": usage}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("generalize", "mark"), help="written documents' topic words or court marks")
    parser.add_argument(
        "--data", type=Path, required=True, help="train-written.jsonl, or train-sft-both.jsonl for its strict rows"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="JSONL to extend; rows already in it are not asked again"
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    done = {row["id"] for row in read_jsonl(args.out)} if args.out.exists() else set()
    rows = [row for row in read_jsonl(args.data) if row["id"] not in done]
    if args.task == "mark":
        rows = [row for row in rows if row["prompt"][0]["content"] == STRICT_PROMPT]
    tokens = Counter()
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("a", encoding="utf-8") as sink:
        for result in pool.map(ask_replacements if args.task == "generalize" else ask_marks, rows):
            tokens.update({key: result["usage"].get(key, 0) for key in ("prompt_tokens", "completion_tokens")})
            sink.write(json.dumps(result, ensure_ascii=False) + "\n")
            sink.flush()
    sys.stdout.write(f"added {len(rows)} rows to {args.out}, tokens {dict(tokens)}\n")


if __name__ == "__main__":
    main()
