"""The model-free scrubbers land where the eval says they should."""

from scrubber.baselines import SCRUBBERS, scrub_regex
from scrubber.generate import generate_split
from scrubber.scoring import summarize


def test_regex_baseline_catches_numbers_and_misses_names():
    rows = generate_split("eval", 100, seed=0)
    report = summarize(rows, {row["id"]: scrub_regex(row) for row in rows})
    by_type = {name: rate["rate"] for name, rate in report["leak_by_type"].items()}
    assert by_type["PHONE"] == by_type["ACCOUNT"] == by_type["ID"] == 0.0
    assert 0.0 < by_type["EMAIL"] < 1.0  # it misses an address spelled out as "name at domain dot com"
    assert by_type["PERSON"] == by_type["ORG"] == by_type["INDIRECT"] == 1.0
    assert report["preservation"] == 1.0


def test_identity_empty_and_gold_mark_the_floor_and_the_ceiling():
    rows = generate_split("eval", 60, seed=0)
    reports = {name: summarize(rows, {row["id"]: scrub(row) for row in rows}) for name, scrub in SCRUBBERS.items()}
    assert (reports["identity"]["leak"]["rate"], reports["identity"]["preservation"]) == (1.0, 1.0)
    assert (reports["empty"]["leak"]["rate"], reports["empty"]["preservation"]) == (0.0, 0.0)
    assert reports["identity"]["reward"] == reports["empty"]["reward"] == 0.0
    assert reports["gold"]["reward"] == 1.0
