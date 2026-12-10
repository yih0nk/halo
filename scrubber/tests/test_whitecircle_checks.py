"""The White Circle judge's checks: one per document and system, counted per system, split and policy."""

import json

from scrubber.documents import build_gold_output
from scrubber.generate import generate_split
from scrubber.whitecircle_checks import ORIGINAL, REFERENCE, build_checks, build_report, find_judged


def test_each_document_is_checked_unchanged_as_its_reference_and_once_per_system_that_scrubbed_it():
    rows = generate_split("eval", 3, 0)
    systems = {"model": {row["id"]: f"scrub of {row['id']}" for row in rows}, "partial": {rows[1]["id"]: "one scrub"}}
    checks = build_checks(rows, systems)
    assert [check["system"] for check in checks if check["id"] == rows[0]["id"]] == [ORIGINAL, REFERENCE, "model"]
    assert [check["system"] for check in checks if check["id"] == rows[1]["id"]][-2:] == ["model", "partial"]
    assert len(checks) == 3 * 3 + 1
    for check in checks:
        row = next(row for row in rows if row["id"] == check["id"])
        assert check["prompt"] == row["prompt"] and check["split"] == row["split"]
        if check["system"] == ORIGINAL:
            assert check["output"] == row["prompt"][1]["content"]
        if check["system"] == REFERENCE:
            assert (
                check["output"]
                == build_gold_output(json.loads(row["answer"]), vague=True)
                != row["prompt"][1]["content"]
            )


def test_the_report_counts_flagged_scrubs_per_system_split_and_policy_and_sets_unjudged_ones_apart():
    verdicts = [
        {"id": "a", "split": "eval", "system": "model", "flagged": [], "error": None},
        {"id": "b", "split": "eval", "system": "model", "flagged": ["p1", "p2"], "error": None},
        {"id": "c", "split": "eval-human", "system": "model", "flagged": ["p2"], "error": None},
        {"id": "d", "split": "eval", "system": "model", "flagged": None, "error": "rate limit"},
        {"id": "a", "split": "eval", "system": ORIGINAL, "flagged": ["p1"], "error": None},
    ]
    report = build_report(verdicts, ["p1", "p2"])
    assert report["model"]["eval"] == {"judged": 2, "unjudged": 1, "flagged": 1, "by_policy": {"p1": 1, "p2": 1}}
    assert report["model"]["eval-human"] == {"judged": 1, "unjudged": 0, "flagged": 1, "by_policy": {"p1": 0, "p2": 1}}
    assert report["model"]["all"] == {"judged": 3, "unjudged": 1, "flagged": 2, "by_policy": {"p1": 1, "p2": 2}}
    assert report[ORIGINAL]["all"]["by_policy"] == {"p1": 1, "p2": 0}


def test_a_resumed_run_keeps_the_checks_that_got_a_verdict_and_sends_the_rest_again():
    verdicts = [
        {"id": "a", "system": "model", "flagged": []},
        {"id": "a", "system": ORIGINAL, "flagged": ["name"]},
        {"id": "b", "system": "model", "flagged": None, "error": "Rate limit exceeded"},
    ]
    judged = find_judged(verdicts)
    assert set(judged) == {("a", "model"), ("a", ORIGINAL)}
    assert judged[("a", ORIGINAL)]["flagged"] == ["name"]
