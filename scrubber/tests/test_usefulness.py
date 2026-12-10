"""The usefulness test: questions parsed and shuffled, picks read, and accuracy counted on valid questions only."""

import json
import threading

import pytest

from scrubber import usefulness
from scrubber.usefulness import Budget, BudgetReached, build_report, format_questions, parse_picks, parse_questions


def _reply(*items: dict) -> str:
    return "Here are the questions:\n" + json.dumps(list(items))


def _item(answer: int = 0, **changes) -> dict:
    return {
        "question": "What was decided?",
        "options": ["refused", "granted", "adjourned", "struck out"],
        "answer": answer,
    } | changes


def test_questions_keep_their_right_option_through_the_shuffle_and_malformed_ones_are_dropped():
    good = [_item(answer) for answer in range(usefulness.OPTIONS)]
    for number, item in enumerate(parse_questions(_reply(*good[:3]), "doc-1")):
        assert sorted(item["options"]) == sorted(good[number]["options"])
        assert item["options"][item["answer"]] == good[number]["options"][good[number]["answer"]]
    assert parse_questions(_reply(*good[:3]), "doc-1") == parse_questions(_reply(*good[:3]), "doc-1")
    orders = {tuple(parse_questions(_reply(good[0]), f"doc-{number}")[0]["options"]) for number in range(20)}
    assert len(orders) > 5
    bad = [
        _item(options=["a", "b", "c"]),
        _item(options=["a", "a", "b", "c"]),
        _item(answer=4),
        _item(answer=True),
        _item(question="Who is [PERSON_1]?"),
        _item(options=["[ORG_1]", "b", "c", "d"]),
        _item(question=" "),
        "not a question",
    ]
    assert parse_questions(_reply(*bad), "doc-1") == []
    assert parse_questions("no list here", "doc-1") == [] and parse_questions("[1, 2", "doc-1") == []
    assert len(parse_questions(_reply(*good, *good), "doc-1")) == usefulness.QUESTIONS


def test_the_reader_sees_an_extra_option_for_a_text_that_does_not_say():
    shown = format_questions(parse_questions(_reply(_item(), _item(1)), "doc-1"))
    assert shown.count(f"E. {usefulness.NOT_SAID}") == 2 and shown.startswith("1. What was decided?\n   A. ")
    assert "\n2. What was decided?\n" in shown


def test_picks_are_read_per_question_number_and_a_missing_line_is_no_pick():
    assert parse_picks("1. B\n2. E\n3. A", 3) == [1, 4, 0]
    assert parse_picks("Answers:\n1) c\n3: D", 3) == [None, None, 3]
    assert parse_picks("**1.** A\n2. B and then some\n2. C", 2) == [0, 1]
    assert parse_picks("I cannot tell.", 2) == [None, None]


def test_accuracy_counts_only_questions_the_reader_gets_right_from_the_original():
    rows = [{"id": "a", "split": "eval"}, {"id": "b", "split": "eval-human"}, {"id": "c", "split": "eval"}]
    asked = [{"question": "?", "options": ["w", "x", "y", "z"], "answer": 2}] * 3
    questions = {"a": asked, "b": asked, "c": []}
    picks = {
        usefulness.ORIGINAL: {"a": [2, 2, 0], "b": [2, None, 2]},
        "scrub": {"a": [2, 4, 2], "b": [4, 2, 2]},
        "partial": {"a": [2, 2, 2]},
    }
    report = build_report(rows, questions, picks)
    assert report["questions"] == {
        "eval": {"written": 3, "valid": 2},
        "all": {"written": 6, "valid": 4},
        "eval-human": {"written": 3, "valid": 2},
    }
    scrub = report["accuracy"]["scrub"]
    assert (scrub["eval"]["right"], scrub["eval"]["of"]) == (1, 2)
    assert (scrub["eval-human"]["right"], scrub["eval-human"]["of"]) == (1, 2)
    assert scrub["all"]["rate"] == 0.5
    assert report["accuracy"][usefulness.ORIGINAL]["all"]["rate"] == 1.0
    assert report["accuracy"]["partial"] == {
        "eval": {"right": 2, "of": 2, "rate": 1.0},
        "all": {"right": 2, "of": 2, "rate": 1.0},
    }


def test_the_reader_gets_no_text_in_the_closed_book_prompt():
    seen = []

    def ask(model: str, prompt: str, max_tokens: int) -> str:
        seen.append((model, prompt, max_tokens))
        return "1. A"

    asked = parse_questions(_reply(_item()), "doc-1")
    assert usefulness.read_answers("The appeal was refused.", asked, ask) == [0]
    assert usefulness.read_answers(None, asked, ask) == [0]
    assert all(model == usefulness.READER and limit == usefulness.READER_TOKENS for model, _, limit in seen)
    assert "The appeal was refused." in seen[0][1] and "Text:" not in seen[1][1] and "no text to read" in seen[1][1]
    assert usefulness.write_questions("doc-1", "The appeal was refused.", lambda *_: _reply(_item())) == asked


def test_a_reply_without_questions_is_asked_for_once_more_and_no_further():
    replies = iter(['[{"question": "What was dec', _reply(_item())])
    assert len(usefulness.write_questions("doc-1", "text", lambda *_: next(replies))) == 1
    calls = []
    assert usefulness.write_questions("doc-1", "text", lambda *_: calls.append(1) or "cut off") == []
    assert len(calls) == 2


def test_no_request_is_allowed_once_the_cap_is_reached():
    budget = Budget(0.01)
    budget.require_room()
    budget.charge(0.004)
    budget.require_room()
    budget.charge(0.006)
    with pytest.raises(BudgetReached):
        budget.require_room()
    assert budget.requests == 2 and budget.spent == pytest.approx(0.01)
    with pytest.raises(BudgetReached):
        Budget(2.0, spent=2.0).require_room()


def test_results_are_cached_as_they_arrive_and_paid_work_is_not_repeated(tmp_path):
    path, done, calls = tmp_path / "answers.jsonl", {"a": [0]}, []
    lock = threading.Lock()

    def job(doc_id: str, fails: bool = False):
        def call() -> list:
            with lock:
                calls.append(doc_id)
            if fails:
                raise BudgetReached("cap")
            return [len(doc_id)]

        return doc_id, call

    usefulness._run([job("a"), job("bb"), job("ccc", fails=True)], path, "picks", done)
    assert sorted(calls) == ["bb", "ccc"] and done == {"a": [0], "bb": [2]}
    assert usefulness._load(path, "picks") == {"bb": [2]}
    usefulness._run([job("bb")], path, "picks", done)
    assert sorted(calls) == ["bb", "ccc"]
