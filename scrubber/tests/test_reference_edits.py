"""The reference edits a hosted model proposes are applied outside placeholders and keep phrases, or refused."""

import json

from scrubber.documents import build_gold_output
from scrubber.generate import generate_written
from scrubber.reference_edits import apply_replacements, build_generalized_reference, check_edit, find_marked_mentions


def _truth() -> dict:
    return json.loads(
        next(row for row in generate_written("train", 0, vague=True) if row["id"] == "written-train-00001")["answer"]
    )


def test_replacements_leave_placeholders_keep_phrases_and_someone_alone():
    truth = _truth()
    pairs = [
        {"from": "footbridge steps", "to": "steps"},
        {"from": "knee", "to": "joint"},
        {"from": "[PERSON_1]", "to": "him"},
        {"from": "someone", "to": "a clerk"},
    ]
    edited = apply_replacements(truth, pairs)
    reference = build_gold_output(truth, vague=True)
    assert "footbridge" not in edited and "footbridge" in reference
    assert edited.count("[PERSON_1]") == reference.count("[PERSON_1]") and edited.count("someone") == reference.count(
        "someone"
    )
    assert "a leaflet about knee exercises" in edited and "right joint" in edited
    assert check_edit(truth, edited) is None and build_generalized_reference(truth, pairs) == edited


def test_an_edit_that_leaks_or_drops_a_placeholder_is_refused():
    truth = _truth()
    reference = build_gold_output(truth, vague=True)
    leaking = [{"from": "footbridge steps", "to": "steps above the station buffet"}]
    assert check_edit(truth, apply_replacements(truth, leaking)) == "a detail leaks"
    assert build_generalized_reference(truth, leaking) == reference
    assert check_edit(truth, reference.replace("[PERSON_1]", "him", 1)) == "placeholders changed"


def test_a_marked_phrase_loses_its_generic_ends_and_becomes_a_mention_at_every_place_it_occurs():
    text = "Their daughter, a school-teacher, met their daughter's teacher and the applicant's mother."
    phrases = ["their daughter", "school-teacher", " ", "the applicant’s mother", "the applicant's", "two", "he"]
    mentions = find_marked_mentions(text, phrases)
    assert [(text[m["start"] : m["end"]], m["text"], m["entity"]) for m in mentions] == [
        ("daughter", "daughter", "marked-0"),
        ("daughter", "daughter", "marked-0"),
        ("school-teacher", "school-teacher", "marked-1"),
        ("mother", "mother", "marked-2"),
    ]
