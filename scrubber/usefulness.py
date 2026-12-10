"""A usefulness test: a reader model answers questions on what a scrub should keep (`python -m scrubber.usefulness -h`)."""

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scrubber.baselines import read_jsonl
from scrubber.documents import build_gold_output
from scrubber.scoring import PLACEHOLDER_RE

API = "https://openrouter.ai/api/v1/chat/completions"
KEY_USAGE_API = "https://openrouter.ai/api/v1/auth/key"
KEY_VARIABLE = "OPENROUTER_API_KEY"
WRITER = "anthropic/claude-haiku-5.5"  # writes the questions from the reference scrub
READER = "meta-llama/llama-4-maverick"  # answers them from each scrub; another model family than the writer
QUESTIONS = 3  # per document
OPTIONS = 4  # per question, before the reader's extra "does not say"
LETTERS = "ABCDE"
NOT_SAID = "The text does not say"
WRITER_TOKENS, READER_TOKENS = 3000, 40  # the writer reasons before it answers, and that counts as written tokens
ATTEMPTS = 8
LONGEST_WAIT = 30  # seconds between two attempts of one request
WORKERS = 4
CLOSED_BOOK, REFERENCE, ORIGINAL = "closed book", "reference", "original"
WRITE_PROMPT = (
    (
        "Below is a document from which private details were removed: a placeholder in square brackets, or the word "
        '"someone", stands where a person, an organisation, a place, a contact detail or a description of a person '
        "was. Write QUESTIONS multiple-choice questions that test whether a reader took in what the document says.\n"
        "- Ask about what happened, what was decided or asked for, amounts, deadlines, conditions and reasons.\n"
        "- Each question must be answerable from this text alone and not from general knowledge.\n"
        "- Never ask who someone is, never ask about a placeholder, and use no placeholder in a question or an option.\n"
        "- Give OPTIONS short options: exactly one is right, and the others are plausible for this document.\n"
        'Reply with JSON only: [{"question": "...", "options": ["...", "..."], "answer": 0}], where "answer" is the '
        "position of the right option, counted from 0.\n\nDocument:\n"
    )
    .replace("QUESTIONS", str(QUESTIONS))
    .replace("OPTIONS", str(OPTIONS))
)
READ_PROMPT = (
    "Answer each question from the text below and from nothing else. Reply with one line per question: its number, "
    "a full stop and the letter of your answer. Pick E when the text does not say.\n\nText:\n"
)
CLOSED_PROMPT = (
    "Answer each question as well as you can; there is no text to read. Reply with one line per question: its "
    "number, a full stop and the letter of your answer. Pick E when you cannot tell.\n"
)
PICK_RE = re.compile(r"^\W*(\d+)\W+([A-E])\b", re.MULTILINE)

Ask = Callable[[str, str, int], str]  # (model, prompt, most tokens to write) -> the reply


class BudgetReached(RuntimeError):
    """The spending cap was reached, so no further request is sent."""


class Budget:
    """Dollars the key has been charged in all, against a cap."""

    def __init__(self, cap: float, spent: float = 0.0) -> None:
        self.cap, self.spent, self.requests = cap, spent, 0
        self._lock = threading.Lock()

    def require_room(self) -> None:
        with self._lock:
            if self.spent >= self.cap:
                raise BudgetReached(f"${self.spent:.4f} spent of a ${self.cap:.2f} cap")

    def charge(self, cost: float) -> None:
        with self._lock:
            self.spent, self.requests = self.spent + cost, self.requests + 1


def require_key() -> str:
    key = os.environ.get(KEY_VARIABLE)
    if not key:
        raise SystemExit(f"{KEY_VARIABLE} is not set: put it in .env and load it before this command")
    return key


def read_key_usage(key: str) -> float:
    """Dollars OpenRouter has charged the key so far, so a cap holds across runs."""
    request = urllib.request.Request(KEY_USAGE_API, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return float(json.loads(response.read())["data"]["usage"])


def build_ask(budget: Budget, key: str) -> Ask:
    """A function that sends one prompt through OpenRouter and charges what the reply cost to the budget."""

    def ask(model: str, prompt: str, max_tokens: int) -> str:
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
        payload |= {"usage": {"include": True}, "provider": {"sort": "price"}}
        payload |= {"temperature": 0, "seed": 0} if model == READER else {}
        request = urllib.request.Request(
            API,
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        for attempt in range(ATTEMPTS):
            budget.require_room()
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    reply = json.loads(response.read())
            except urllib.error.HTTPError as error:
                if error.code not in (408, 429, 500, 502, 503, 504) or attempt == ATTEMPTS - 1:
                    body = error.read(300).decode(errors="replace")
                    raise RuntimeError(f"OpenRouter refused the request with HTTP {error.code}: {body}") from error
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt == ATTEMPTS - 1:
                    raise RuntimeError(f"OpenRouter could not be reached: {error}") from error
            else:
                cost = reply.get("usage", {}).get("cost")
                if cost is None:
                    raise RuntimeError("OpenRouter's reply states no cost, so the budget cannot be kept")
                budget.charge(float(cost))
                return reply["choices"][0]["message"]["content"] or ""
            time.sleep(min(2**attempt, LONGEST_WAIT))
        raise AssertionError("unreachable")

    return ask


def parse_questions(reply: str, doc_id: str) -> list[dict]:
    """The well-formed questions of a writer's reply, their options shuffled by a seed taken from the document id."""
    start, end = reply.find("["), reply.rfind("]")
    try:
        items = json.loads(reply[start : end + 1])
    except ValueError:
        return []
    questions = []
    for number, item in enumerate(items if isinstance(items, list) else []):
        options, answer = (item.get("options"), item.get("answer")) if isinstance(item, dict) else (None, None)
        texts = [item.get("question"), *options] if isinstance(options, list) else [None]
        if not all(isinstance(text, str) and text.strip() for text in texts) or len(set(options)) != OPTIONS:
            continue
        if type(answer) is not int or not 0 <= answer < OPTIONS or any(PLACEHOLDER_RE.search(text) for text in texts):
            continue
        order = random.Random(f"{doc_id}:{number}").sample(range(OPTIONS), OPTIONS)
        shuffled = [options[index].strip() for index in order]
        questions.append({"question": texts[0].strip(), "options": shuffled, "answer": order.index(answer)})
    return questions[:QUESTIONS]


def write_questions(doc_id: str, reference: str, ask: Ask) -> list[dict]:
    """The writer's questions on a reference scrub; a reply that holds none is asked for once more."""
    for _ in range(2):
        questions = parse_questions(ask(WRITER, WRITE_PROMPT + reference, WRITER_TOKENS), doc_id)
        if questions:
            break
    return questions


def format_questions(questions: list[dict]) -> str:
    """The questions as the reader sees them, each with its lettered options and the extra "does not say"."""
    blocks = []
    for number, item in enumerate(questions, start=1):
        options = [*item["options"], NOT_SAID]
        lines = [f"   {letter}. {option}" for letter, option in zip(LETTERS, options, strict=True)]
        blocks.append("\n".join([f"{number}. {item['question']}", *lines]))
    return "\n".join(blocks)


def parse_picks(reply: str, count: int) -> list[int | None]:
    """The option the reader picked for each question, None where its reply names none."""
    found = {int(number): LETTERS.index(letter) for number, letter in reversed(PICK_RE.findall(reply))}
    return [found.get(number) for number in range(1, count + 1)]


def read_answers(text: str | None, questions: list[dict], ask: Ask) -> list[int | None]:
    """The reader's picks for a document's questions, from `text` or, with None, from no text at all."""
    listed = format_questions(questions)
    prompt = (
        f"{CLOSED_PROMPT}\nQuestions:\n{listed}" if text is None else f"{READ_PROMPT}{text}\n\nQuestions:\n{listed}"
    )
    return parse_picks(ask(READER, prompt, READER_TOKENS), len(questions))


def build_report(rows: list[dict], questions: Mapping[str, list], picks: Mapping[str, Mapping[str, list]]) -> dict:
    """Per system and split: the share of valid questions answered right; valid means right from the original."""
    report: dict = {"questions": {}, "accuracy": {}}
    for row in rows:
        asked, original = questions.get(row["id"], []), picks.get(ORIGINAL, {}).get(row["id"])
        if not asked or original is None:
            continue
        valid = [pick == item["answer"] for pick, item in zip(original, asked, strict=True)]
        for name in (row["split"], "all"):
            counts = report["questions"].setdefault(name, {"written": 0, "valid": 0})
            counts["written"], counts["valid"] = counts["written"] + len(asked), counts["valid"] + sum(valid)
        for system, by_document in picks.items():
            if row["id"] not in by_document:
                continue
            right = [pick == item["answer"] for pick, item in zip(by_document[row["id"]], asked, strict=True)]
            for name in (row["split"], "all"):
                tally = report["accuracy"].setdefault(system, {}).setdefault(name, {"right": 0, "of": 0})
                tally["right"] += sum(ok and kept for ok, kept in zip(right, valid, strict=True))
                tally["of"] += sum(valid)
    for by_split in report["accuracy"].values():
        for tally in by_split.values():
            tally["rate"] = tally["right"] / tally["of"] if tally["of"] else None
    return report


def _load(path: Path, field: str) -> dict:
    return {row["id"]: row[field] for row in read_jsonl(path)} if path.exists() else {}


def _run(jobs: list[tuple[str, Callable[[], list]]], path: Path, field: str, done: dict) -> None:
    """Run the jobs in parallel and append each result to the cache file as it arrives; stop at the budget."""
    lock = threading.Lock()

    def work(job: tuple[str, Callable[[], list]]) -> None:
        doc_id, call = job
        try:
            result = call()
        except BudgetReached:
            return
        with lock, path.open("a", encoding="utf-8") as cache:
            cache.write(json.dumps({"id": doc_id, field: result}, ensure_ascii=False) + "\n")
            done[doc_id] = result

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(work, [job for job in jobs if job[0] not in done]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="documents JSONL from scrubber.generate")
    parser.add_argument("--systems", type=Path, required=True, help="JSON: {system: {document id: scrubbed text}}")
    parser.add_argument(
        "--cache", type=Path, required=True, help="directory of questions and answers already paid for"
    )
    parser.add_argument("--out", type=Path, required=True, help="JSON to write: the report")
    parser.add_argument("--budget", type=float, required=True, help="no request is sent once the key's usage is here")
    parser.add_argument("--limit", type=int, help="only the first N documents of each data file")
    args = parser.parse_args()
    rows = [row for path in args.data for row in read_jsonl(path)[: args.limit]]
    systems = json.loads(args.systems.read_text(encoding="utf-8"))
    references = {row["id"]: build_gold_output(json.loads(row["answer"]), vague=True) for row in rows}
    originals = {row["id"]: row["prompt"][1]["content"] for row in rows}
    texts = {ORIGINAL: originals, CLOSED_BOOK: dict.fromkeys(references), REFERENCE: references} | systems
    key = require_key()
    budget = Budget(args.budget, read_key_usage(key))
    ask = build_ask(budget, key)
    args.cache.mkdir(parents=True, exist_ok=True)

    questions = _load(args.cache / "questions.jsonl", "questions")
    writes = [
        (doc_id, lambda doc_id=doc_id, text=text: write_questions(doc_id, text, ask))
        for doc_id, text in references.items()
    ]
    _run(writes, args.cache / "questions.jsonl", "questions", questions)
    picks = {}
    for system, by_document in texts.items():
        path = args.cache / f"answers-{system.replace(' ', '-')}.jsonl"
        picks[system] = _load(path, "picks")
        reads = [
            (doc_id, lambda doc_id=doc_id, text=by_document[doc_id]: read_answers(text, questions[doc_id], ask))
            for doc_id in references
            if doc_id in by_document and questions.get(doc_id)
        ]
        _run(reads, path, "picks", picks[system])

    report = build_report(rows, questions, picks)
    report |= {"writer": WRITER, "reader": READER, "key_usage": round(budget.spent, 4)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for system, by_split in report["accuracy"].items():
        cells = "  ".join(
            f"{name} {100 * tally['rate']:.1f}% of {tally['of']}" for name, tally in by_split.items() if tally["of"]
        )
        sys.stdout.write(f"{system:<26}{cells}\n")
    sys.stdout.write(
        f"the key's usage is ${budget.spent:.4f} after {budget.requests} requests (cap ${budget.cap:.2f})\n"
    )


if __name__ == "__main__":
    main()
