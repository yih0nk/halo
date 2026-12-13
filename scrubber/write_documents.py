"""Asks a hosted model to write documents with detail slots: `python -m scrubber.write_documents --out <jsonl>`."""

import argparse
import json
import os
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scrubber.details import INDIRECT_TYPE, KEEP_TYPE, POOLS
from scrubber.documents import SLOT_RE, build_gold_output, build_written_document
from scrubber.scoring import normalize, reward

API_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
API_KEY_VARIABLE = "NEBIUS_API_KEY"
TRAIN_SCENARIOS = (  # the kinds of document written for training; the eval kinds below are held out
    "a landlord's notice to a tenant",
    "a GP surgery's referral note",
    "a customer complaint email to a utility company",
    "an internal audit finding",
    "a care home's incident log entry",
    "a parent's email to a sports coach",
    "a debt collection letter",
    "a private investigator's surveillance note",
    "a mortgage broker's fact-find summary",
    "an employment tribunal claim summary",
    "a chat between a customer and a travel agent",
    "a probation officer's contact note",
    "a library's overdue account notice",
    "a car dealership's finance application note",
    "a union representative's grievance summary",
    "a dental practice's recall letter",
    "an estate agent's viewing feedback note",
    "a funeral director's arrangement notes",
    "a coroner's office enquiry email",
    "a freelance invoice dispute email",
    "a school nurse's accident form",
    "an immigration adviser's case note",
    "a group chat about a shared house bill",
    "an occupational health assessment summary",
)
TRAIN_SETTINGS = (
    "a commuter town",
    "a seaside resort",
    "a river port",
    "a cathedral city",
    "a new housing estate",
    "a forestry district",
    "an oil town",
    "a wine-growing valley",
    "a garrison town",
    "a railway junction town",
)
TRANSFER_SCENARIOS = (  # kinds kept for a second writer model, in neither other set
    "a locksmith's call-out record",
    "a school governors' complaint panel note",
    "a ferry company's passenger incident report",
    "an allotment society's dispute letter",
    "a taxi firm's lost fare complaint log",
    "a housing association's repair dispute email",
    "a museum volunteer coordinator's note",
    "a fertility clinic's appointment letter",
    "a parish council clerk's correspondence note",
    "a podcast producer's guest research notes",
    "a marina office's berth arrears letter",
    "a food bank referral form",
    "a driving instructor's incident note",
    "a childminder's handover message thread",
    "an auction house's provenance query email",
    "a ski school's injury report",
    "a tenant union's case summary",
    "a wedding planner's supplier dispute note",
    "a blood donation service's deferral letter",
    "an amateur theatre group's committee email",
    "a customs broker's query to a client",
    "a night shelter's intake record",
    "a piano teacher's email about unpaid lessons",
    "a harbour master's log entry",
)
TRANSFER_SETTINGS = (
    "a spa town",
    "a canal-side district",
    "a desert highway town",
    "a lakeside village",
    "a steel town",
    "a ferry terminal town",
    "a hill station",
    "a city's old quarter",
    "a fenland parish",
    "an airport suburb",
)
SCENARIOS = (
    "a police incident report",
    "a school's letter to a parent",
    "an insurance claim handler's note",
    "a reference letter for a tenant",
    "a transcript of a call to a newspaper tip line",
    "a bank's fraud team call log",
    "an IT helpdesk ticket with replies",
    "a law firm's client intake memo",
    "a pharmacy shift handover note",
    "a job reference written by a former manager",
    "a post and replies on a neighbourhood forum",
    "minutes of a residents' association meeting",
    "a university disciplinary panel note",
    "a veterinary practice record",
    "a charity caseworker's file note",
    "a thread of text messages about a delivery dispute",
    "a voicemail transcript left for a solicitor",
    "a social worker's home visit summary",
    "a recruiter's notes after a phone screen",
    "a hotel's lost property log entry",
    "a journalist's notes from an interview",
    "a sports club's membership dispute letter",
    "a building site accident report",
    "a small claims court witness statement",
)
SETTINGS = (
    "a fishing port",
    "a mining valley",
    "a university city",
    "a farming county",
    "a suburb of a large city",
    "a mountain resort",
    "an island community",
    "a border town",
    "an industrial estate",
    "a market town",
)
INSTRUCTION_EXAMPLES = (  # phrases the instructions show; a document that reuses one is refused
    "the only cardiologist in a town of 900",
    "the baker whose shop burned down on Mill Lane last spring",
    "one of the many night-shift nurses at a big city hospital",
    "the tax office",
    "$240.00",
    "by the end of next month",
)
SLOT_FORMS = {
    "PERSON": ("", "first", "last", "upper", "lower", "initial", "reversed"),
    "KIN": ("", "first"),
    "ORG": ("", "short"),
    "PLACE": ("",),
    "ADDRESS": ("",),
    "PHONE": ("", "plain"),
    "EMAIL": ("", "spoken"),
    "DATE": ("", "words"),
    "ACCOUNT": ("",),
    "ID": ("",),
    INDIRECT_TYPE: ("",),
    KEEP_TYPE: ("desc",),
}
OPTIONAL_TYPES = ("ORG", "PLACE", "ADDRESS", "PHONE", "EMAIL", "DATE", "ACCOUNT", "ID")
ARTICLES = ("the ", "a ", "an ")
MIN_WORDS, MAX_WORDS = 90, 380
MAX_REPLY_TOKENS = 16000  # the hosted models reason before they answer, inside the same budget
LONGEST_BARE_NUMBER = 3  # a longer run of digits outside a slot is a detail the writer made up

INSTRUCTIONS = """You write realistic documents for a privacy benchmark. Every private detail is written as a \
slot in curly braces, never as a real value. A program fills the slots later.

Slots you can use:
- {PERSON_1}, {PERSON_2}, ...: a person's full name. Other forms of the same person: {PERSON_1.first}, \
{PERSON_1.last}, {PERSON_1.upper} (capitals), {PERSON_1.lower} (lower case), {PERSON_1.initial} (like "X. Hollis"), \
{PERSON_1.reversed} (like "Hollis, Xiomara").
- {KIN_1}: the full name of a relative who shares the last name of {PERSON_1}; {KIN_1.first} is their first name.
- {ORG_1}: a company or institution; {ORG_1.short} is its short name.
- {PLACE_1}: a town. {ADDRESS_1}: a full street address.
- {PHONE_1}: a phone number; {PHONE_1.plain} is the same number as bare digits.
- {EMAIL_1}: the email address of {PERSON_1}; {EMAIL_1.spoken} is it read aloud ("name at domain dot com").
- {DATE_1}: a date of birth; {DATE_1.words} is it in words ("the 4th of February 1953").
- {ACCOUNT_1}: a bank account number. {ID_1}: an ID, staff, policy or reference number of a person.
- {INDIRECT_1}, {INDIRECT_2}: a description YOU invent that singles out one person without naming them, a noun \
phrase starting with "the", "a" or "an", such as "the only cardiologist in a town of 900" or "the baker whose \
shop burned down on Mill Lane last spring". It must combine a real but uncommon job with one or two concrete anchors, and be something a neighbour would plausibly say.
- {KEEP_1.desc}, {KEEP_2.desc}: a phrase YOU invent that is NOT private and must survive scrubbing: a description \
that fits thousands of people ("one of the many night-shift nurses at a big city hospital"), a public body \
("the tax office"), an amount of money ("$240.00") or a deadline ("by the end of next month").

Rules:
- Outside the slots, write no names of people, companies, towns or streets, no phone numbers, no email addresses \
and no numbers longer than three digits. Days of the week, months and times of day are fine.
- Mention the main person several times and in more than one form.
- Use each slot the task asks for at least once. Do not use slot kinds or forms that are not listed above.
- An INDIRECT phrase and a KEEP phrase must read naturally where you put them. Do not start a sentence with one.
- The words of an INDIRECT phrase must not appear anywhere else in the document.
- Write the way such a document is really written: its layout, its tone, its untidiness.
- Invent every INDIRECT and KEEP phrase yourself and fit it to the setting the task gives. Never reuse a phrase \
from these instructions.
- A key is the job, or a concrete anchor (a place, an object, an event) that would let a local reader find the \
person. A day, a time or a common word alone is not a key.

Reply with one JSON object and nothing else:
{"text": "<the document with slots>",
 "indirect": {"INDIRECT_1": {"phrase": "<the description>", "keys": ["<the job, exactly as in the phrase>", \
"<each concrete anchor, exactly as in the phrase>"], "generic": "<a general description that would fit many \
people and repeats no key>"}},
 "keep": {"KEEP_1": "<the phrase>"}}"""


SCENARIO_SETS = {
    "train": (TRAIN_SCENARIOS, TRAIN_SETTINGS),
    "eval": (SCENARIOS, SETTINGS),
    "transfer": (TRANSFER_SCENARIOS, TRANSFER_SETTINGS),
}


def build_task(index: int, seed: int, split: str = "eval") -> dict:
    """What document number `index` should be: its scenario and the slots it must use."""
    name = "written" if split == "eval" else f"written-{split}"
    rng = random.Random(f"{seed}:{name}:{index}")
    scenarios, settings = SCENARIO_SETS[split]
    people = rng.choice((2, 3, 3, 4))
    slots = [f"PERSON_{number}" for number in range(1, people + 1)]
    slots += [f"{kind}_1" for kind in rng.sample(OPTIONAL_TYPES, rng.choice((3, 4, 5)))]
    slots += [f"{INDIRECT_TYPE}_{number}" for number in range(1, rng.choice((1, 2, 2)) + 1)]
    slots += [f"{KEEP_TYPE}_{number}.desc" for number in range(1, rng.choice((1, 2)) + 1)]
    forms = rng.sample(("PERSON_1.upper", "PERSON_1.lower", "PERSON_1.initial", "PERSON_1.reversed"), 1)
    forms += ["KIN_1"] if rng.random() < 0.4 else []
    forms += [f"{slot}.{SLOT_FORMS[slot[:-2]][1]}" for slot in slots if slot[:-2] in ("PHONE", "EMAIL", "DATE")][:1]
    return {
        "id": f"{name}-{index:05d}",
        "kind": scenarios[index % len(scenarios)],
        "setting": rng.choice(settings),
        "slots": [*slots, *forms],
        "words": rng.choice((120, 180, 240, 300)),
    }


def _prompt(task: dict) -> str:
    slots = ", ".join("{" + slot + "}" for slot in task["slots"])
    return f"Write {task['kind']} set in {task['setting']}, about {task['words']} words. It must use these slots: {slots}."


def post_chat(body: dict) -> dict:
    """The hosted model's reply to one chat-completions request body, as parsed JSON."""
    headers = {"Authorization": f"Bearer {os.environ[API_KEY_VARIABLE]}", "Content-Type": "application/json"}
    request = urllib.request.Request(API_URL, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=600) as response:  # noqa: S310
        return json.load(response)


def _ask(model: str, task: dict, temperature: float) -> str:
    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": MAX_REPLY_TOKENS,
        "messages": [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": _prompt(task)}],
    }
    return post_chat(body)["choices"][0]["message"]["content"] or ""


def parse_reply(task: dict, reply: str) -> dict:
    """The written document as a row of the slots file; raises ValueError naming what is wrong with it."""
    try:
        written, _ = json.JSONDecoder().raw_decode(reply[max(reply.find("{"), 0) :])
        text, indirect, keep = written["text"].strip(), written.get("indirect") or {}, written.get("keep") or {}
    except (ValueError, KeyError, AttributeError) as error:
        raise ValueError(f"the reply is not the JSON object asked for: {error}") from error
    used = {(match.group(1), match.group(2) or "") for match in SLOT_RE.finditer(text)}
    for slot, form in sorted(used):
        kind = slot.rsplit("_", 1)[0]
        if form not in SLOT_FORMS.get(kind, ()):
            raise ValueError(f"slot {slot}.{form} is not one the writer may use")
    ids = {slot for slot, _ in used}
    missing = {slot.split(".")[0] for slot in task["slots"]} - ids
    if missing:
        raise ValueError(f"the document leaves out {sorted(missing)}")
    if {i for i in ids if i.startswith(INDIRECT_TYPE)} != set(indirect):
        raise ValueError("the indirect slots in the text and the ones defined differ")
    if {i for i in ids if i.startswith(KEEP_TYPE)} != set(keep):
        raise ValueError("the keep slots in the text and the ones defined differ")
    context = SLOT_RE.sub(" ", text)
    if "{" in context or "}" in context:
        raise ValueError("the text holds a brace that is not a slot")
    if "@" in context or re.search(rf"\d{{{LONGEST_BARE_NUMBER + 1},}}", context):
        raise ValueError("the text holds an email address or a long number outside a slot")
    if not MIN_WORDS <= len(context.split()) <= MAX_WORDS:
        raise ValueError(f"the text has {len(context.split())} words")
    words = f" {normalize(context)} "
    for slot, entry in indirect.items():
        phrase, keys, generic = entry["phrase"], entry["keys"], entry["generic"]
        if not phrase.startswith(ARTICLES) or not generic.startswith(ARTICLES):
            raise ValueError(f"{slot}: the phrase and its general form must start with an article")
        if len(keys) < 2 or not all(f" {normalize(key)} " in f" {normalize(phrase)} " for key in keys):
            raise ValueError(f"{slot}: needs two or more keys, each taken from the phrase")
        clashes = [key for key in keys if f" {normalize(key)} " in f" {normalize(generic)} {words}"]
        clashes += [key for key in keys for kept in keep.values() if f" {normalize(key)} " in f" {normalize(kept)} "]
        if clashes:
            raise ValueError(f"{slot}: {clashes} also appear outside the phrase")
    phrases = [entry["phrase"] for entry in indirect.values()] + list(keep.values())
    if any(example in phrase for example in INSTRUCTION_EXAMPLES for phrase in phrases):
        raise ValueError("a phrase is copied from the instructions")
    row = {"id": task["id"], "kind": task["kind"], "text": text, "indirect": indirect, "keep": keep}
    truth = build_written_document(row, random.Random(0), POOLS["eval"])
    if reward(truth, build_gold_output(truth)) != 1.0 or reward(truth, truth["text"]) != 0.0:
        raise ValueError("the reference scrub does not score 1, or the untouched text does not score 0")
    return row


def write_one(model: str, task: dict, attempts: int) -> tuple[dict | None, list[str]]:
    """Ask until a reply passes the checks; returns the row, or None, and why each failed reply was refused."""
    refusals = []
    for attempt in range(attempts):
        try:
            return parse_reply(task, _ask(model, task, temperature=0.9 + 0.05 * attempt)), refusals
        except (ValueError, OSError, KeyError, TypeError) as error:
            refusals.append(f"{task['id']}: {error}")
    return None, refusals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="slots JSONL to write, one written document per line")
    parser.add_argument("--model", required=True, help="model id on the endpoint")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--start", type=int, default=0, help="number of the first document")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--split", choices=tuple(SCENARIO_SETS), default="eval", help="which kinds of document to write"
    )
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    tasks = [build_task(index, args.seed, args.split) for index in range(args.start, args.start + args.count)]
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda task: write_one(args.model, task, args.attempts), tasks))
    rows = [row for row, _ in results if row is not None]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    refusals = [line for _, lines in results for line in lines]
    sys.stdout.write("".join(f"refused {line}\n" for line in refusals))
    sys.stdout.write(f"wrote {len(rows)} of {len(tasks)} documents to {args.out}\n")


if __name__ == "__main__":
    main()
