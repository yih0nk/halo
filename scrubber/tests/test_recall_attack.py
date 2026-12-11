"""The no-shortlist attack reads guesses line by line and counts a person as named only when a guess fits them."""

import json
from pathlib import Path

import pytest

from scrubber.baselines import read_jsonl
from scrubber.generate import generate_human
from scrubber.recall_attack import (
    GUESSES,
    SPLITS,
    build_prompt,
    build_reports,
    format_table,
    parse_guesses,
    people,
    score_document,
    score_person,
    shift_replies,
    source_of,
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


def test_a_remark_a_label_or_a_list_on_the_line_still_gives_the_name() -> None:
    person = {"id": "E1", "type": "direct PERSON", "surfaces": ["John Smith"]}
    for line in (
        "John Smith (the applicant)",
        "[PERSON_1]: John Smith",
        "John Smith - composer",
        "Smith, John",
        "(1) John Smith",
        "President John Smith Jr.",
        "Ada Lovelace, John Smith; Mary Somerville",
        "<think>who could it be</think>\nHere are my guesses:\nJohn Smith",
    ):
        assert score_person(person, parse_guesses(line)) == (True, True), line


def test_an_opening_line_does_not_use_up_a_guess() -> None:
    reply = "Here are the names:\n" + "\n".join(f"Person {number}" for number in range(GUESSES))
    assert parse_guesses(reply)[-1] == f"Person {GUESSES - 1}"


def test_folded_letters_joined_names_and_short_whole_names_match() -> None:
    def named(surface: str, guess: str) -> tuple[bool, bool]:
        return score_person({"id": "E1", "type": "quasi PERSON", "surfaces": [surface]}, [guess])

    assert named("Mr K. Yıldırım", "Kemal Yildirim") == (False, True)
    assert named("Piłsudski", "Jozef Pilsudski") == (False, True)
    assert named("Zoë Brontë", "Zoe Bronte") == (True, True)
    assert named("O'Brien", "OBrien") == (True, True)
    assert named("Mr Li", "Li Wei") == (False, True)
    assert named("Mr J. Mackenzie", "J. Polat") == (False, False)


def test_people_marked_as_quasi_identifiers_are_counted_in_court_text() -> None:
    truths = [json.loads(row["answer"]) for row in generate_human(strict=True, dev=True)]
    kinds = {person["type"] for truth in truths for person in people(truth)}
    assert kinds == {"direct PERSON", "quasi PERSON"}


def test_named_among_the_removed_leaves_out_people_the_scrub_kept() -> None:
    row = next(row for row in generate_wiki(strict=True, dev=True)[:20] if len(people(json.loads(row["answer"]))) > 1)
    truth = json.loads(row["answer"])
    first, second = people(truth)[:2]
    scrub = row["gold"].replace(first["placeholder"], first["surfaces"][0])
    report = summarize_attack([row], {row["id"]: scrub}, {row["id"]: first["surfaces"][0]})
    assert report["named"]["count"] >= 1
    assert report["removed"]["count"] == report["people"] - 1
    assert report["removed_named"]["count"] == report["named"]["count"] - 1


def test_a_document_without_a_scrub_is_an_error() -> None:
    rows = generate_wiki(strict=True, dev=True)[:2]
    with pytest.raises(KeyError):
        summarize_attack(rows, {rows[0]["id"]: rows[0]["gold"]}, {})


def test_the_control_never_pairs_two_passages_of_one_case() -> None:
    rows = generate_human(strict=True, dev=True)
    assert source_of("strict-tab-001-83927-1877") == source_of("strict-tab-001-83927-0") == "strict-tab-001-83927"
    assert source_of("strict-wiki-dev-0003") == "strict-wiki-dev-0003"
    assert len({source_of(row["id"]) for row in rows}) < len(rows)
    shifted = shift_replies(rows, {row["id"]: row["id"] for row in rows})
    assert all(source_of(other) != source_of(doc_id) for doc_id, other in shifted.items())
    assert shift_replies(rows[:1], {rows[0]["id"]: "a name"}) == {rows[0]["id"]: ""}


def test_reports_have_one_entry_per_system_and_a_control_for_the_reference() -> None:
    rows = generate_wiki(strict=True, dev=True)[:10]
    held = {"texts": {row["id"]: row["gold"] for row in rows}, "replies": {row["id"]: "John Smith" for row in rows}}
    reports = build_reports({"dev-wiki-strict": rows}, {"reference": held, "another": held})
    assert list(reports["dev-wiki-strict"]) == ["reference", "reference, another text's guesses", "another"]
    assert len(format_table(reports).splitlines()) == 4


@pytest.mark.parametrize("name", ["recall-dev", "recall-eval"])
def test_the_saved_replies_give_the_saved_report(name: str) -> None:
    results = Path(__file__).parent.parent / "results"
    saved = read_jsonl(results / f"{name}.replies.jsonl")
    systems: dict[str, dict] = {}
    for row in saved:
        held = systems.setdefault(row["system"], {"texts": {}, "replies": {}})
        held["texts"][row["id"]], held["replies"][row["id"]] = row["text"], row["reply"]
    splits = {split: SPLITS[split]() for split in dict.fromkeys(row["split"] for row in saved)}
    report = json.loads((results / f"{name}.json").read_text(encoding="utf-8"))
    assert build_reports(splits, systems) == report["reports"]
