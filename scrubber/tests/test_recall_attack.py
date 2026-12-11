"""The no-shortlist attack reads guesses line by line and counts a person as named only when a guess fits them."""

import json

from scrubber.recall_attack import (
    GUESSES,
    build_prompt,
    parse_guesses,
    people,
    score_document,
    score_person,
    shift_replies,
    summarize_attack,
)
from scrubber.wiki import generate_wiki

PERSON = {"id": "E1", "type": "direct PERSON", "surfaces": ["Mr E. Kanar", "Mr Kanar"]}


def test_guesses_are_read_one_per_line_without_numbering() -> None:
    reply = "1. Ada Lovelace\n- Charles Babbage\n\n* Mary Somerville\n3) Luigi Menabrea"
    assert parse_guesses(reply) == ["Ada Lovelace", "Charles Babbage", "Mary Somerville", "Luigi Menabrea"]
    assert parse_guesses(None) == []


def test_only_the_first_guesses_count() -> None:
    reply = "\n".join(f"Person {number}" for number in range(GUESSES + 5))
    assert parse_guesses(reply) == [f"Person {number}" for number in range(GUESSES)]


def test_a_written_form_is_an_exact_hit_with_or_without_a_title() -> None:
    assert score_person(PERSON, ["E. Kanar"]) == (True, True)
    assert score_person(PERSON, ["Judge Kanar"]) == (True, True)


def test_a_shared_name_word_is_a_hit_in_part_only() -> None:
    assert score_person(PERSON, ["Erdal Kanar"]) == (False, True)


def test_titles_initials_and_particles_are_not_shared_name_words() -> None:
    assert score_person(PERSON, ["Mr E. Polat", "the applicant"]) == (False, False)
    noble = {"id": "E2", "type": "direct PERSON", "surfaces": ["Ludwig van der Rohe"]}
    assert score_person(noble, ["Anna van der Berg"]) == (False, False)


def test_a_person_left_in_the_scrub_is_not_counted_as_removed() -> None:
    row = generate_wiki(strict=True, dev=True)[3]
    truth = json.loads(row["answer"])
    first = people(truth)[0]
    assert all(person["removed"] for person in score_document(truth, row["gold"], ""))
    kept = score_document(truth, truth["text"], first["surfaces"][0])
    assert not kept[0]["removed"] and kept[0]["exact"]


def test_the_attacker_reads_the_scrub_and_nothing_else() -> None:
    row = generate_wiki(strict=True, dev=True)[3]
    asked = build_prompt(row["gold"])[0]["content"]
    assert row["gold"] in asked
    assert not any(surface in asked for person in people(json.loads(row["answer"])) for surface in person["surfaces"])


def test_totals_count_named_people_among_all_and_among_the_removed() -> None:
    rows = generate_wiki(strict=True, dev=True)[:20]
    scrubs = {row["id"]: row["gold"] for row in rows}
    names = {
        row["id"]: "\n".join(person["surfaces"][0] for person in people(json.loads(row["answer"]))[:GUESSES])
        for row in rows
    }
    count = sum(len(people(json.loads(row["answer"]))) for row in rows)
    perfect = summarize_attack(rows, scrubs, names)
    assert perfect["people"] == count and perfect["removed"]["rate"] == 1.0
    assert perfect["removed_named"]["count"] == sum(
        min(len(people(json.loads(row["answer"]))), GUESSES) for row in rows
    )
    silent = summarize_attack(rows, scrubs, {})
    assert silent["named"]["count"] == silent["named_in_part"]["count"] == 0
    untouched = summarize_attack(rows, {row["id"]: row["prompt"][-1]["content"] for row in rows}, names)
    assert untouched["removed"]["count"] == 0 and untouched["removed_named"]["rate"] is None


def test_guesses_from_another_text_name_fewer_people() -> None:
    rows = generate_wiki(strict=True, dev=True)[:40]
    scrubs = {row["id"]: row["gold"] for row in rows}
    names = {row["id"]: "\n".join(p["surfaces"][0] for p in people(json.loads(row["answer"]))) for row in rows}
    shifted = shift_replies(rows, names)
    assert shifted[rows[0]["id"]] == names[rows[1]["id"]] and shifted[rows[-1]["id"]] == names[rows[0]["id"]]
    own, other = summarize_attack(rows, scrubs, names), summarize_attack(rows, scrubs, shifted)
    assert other["named_in_part"]["count"] < own["named_in_part"]["count"] / 4
