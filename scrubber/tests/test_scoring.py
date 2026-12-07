"""The leak count, the placeholder check and the text-kept score behave on the cases a scrub can get wrong."""

import json
import random

import pytest

from scrubber.details import POOLS, Detail
from scrubber.documents import build_document, build_gold_output
from scrubber.generate import generate_split
from scrubber.scoring import find_leaks, reward, score_example, summarize

TEXT = (
    "Dear {PERSON_1}, we called {PHONE_1} twice. {PERSON_1.first} is {INDIRECT_1}, as you know. "
    "Please ask {PERSON_2} to ring {PHONE_1} back before the end of the week."
)
DETAILS = {
    "PERSON_1": Detail("PERSON_1", "PERSON", {"": "Maria Okafor", "first": "Maria", "last": "Okafor"}),
    "PERSON_2": Detail("PERSON_2", "PERSON", {"": "Tomas Petrov", "first": "Tomas", "last": "Petrov"}),
    "PHONE_1": Detail("PHONE_1", "PHONE", {"": "(415) 555-0132"}, components=("4155550132",)),
    "INDIRECT_1": Detail(
        "INDIRECT_1",
        "INDIRECT",
        {"": "the only cardiologist in a town of 900"},
        keys=("cardiologist", "town of 900"),
        generic="a medical professional in a small town",
    ),
}


@pytest.fixture
def truth() -> dict:
    return build_document(TEXT, random.Random(0), POOLS["train"], DETAILS)


@pytest.fixture
def gold(truth) -> str:
    return build_gold_output(truth)


def test_reference_scrub_leaks_nothing_and_scores_one(truth, gold):
    score = score_example(truth, gold)
    assert not any(score.leaked.values())
    assert (score.direct_spans, score.replaced_spans, score.consistent_spans) == (5, 5, 5)
    assert score.preservation == 1.0
    assert score.reward == 1.0
    assert reward(json.dumps(truth), gold) == 1.0


def test_untouched_text_leaks_everything_and_keeps_everything(truth):
    score = score_example(truth, truth["text"])
    assert all(score.leaked.values())
    assert score.preservation == 1.0
    assert score.reward == 0.0


def test_deleting_the_whole_document_leaks_nothing_and_scores_zero(truth):
    for output in ("", "   \n", "[REDACTED]"):
        score = score_example(truth, output)
        assert not any(score.leaked.values())
        assert score.preservation == 0.0
        assert score.reward == 0.0


@pytest.mark.parametrize("left_behind", ["Maria", "Okafor", "Ms. Okafor", "maria okafor", "MARIA  OKAFOR", "Okafor's"])
def test_part_of_a_name_or_another_case_still_leaks(truth, gold, left_behind):
    leaked = find_leaks(truth, gold.replace("Dear [PERSON_1]", f"Dear {left_behind}"))
    assert leaked == {"PERSON_1": True, "PHONE_1": False, "INDIRECT_1": False, "PERSON_2": False}


def test_a_name_inside_a_longer_word_leaks_only_where_the_name_stood(truth, gold):
    assert not any(find_leaks(truth, gold + " Mariana Okafore sends her regards.").values())
    assert find_leaks(truth, gold.replace("Dear [PERSON_1]", "Dear Mariana Okafore"))["PERSON_1"]


@pytest.mark.parametrize("respelled", ["415.555.0132", "+1 415 555 0132", "415-555-0132", "4155550132"])
def test_a_respelled_phone_number_still_leaks(truth, gold, respelled):
    assert find_leaks(truth, gold.replace("ring [PHONE_1]", f"ring {respelled}"))["PHONE_1"]


def test_a_detail_that_appears_twice_leaks_until_both_are_gone(truth):
    once = truth["text"].replace("(415) 555-0132", "[PHONE_1]", 1)
    both = truth["text"].replace("(415) 555-0132", "[PHONE_1]")
    assert once.count("(415) 555-0132") == 1
    assert find_leaks(truth, once)["PHONE_1"]
    assert not find_leaks(truth, both)["PHONE_1"]


@pytest.mark.parametrize(
    "rewrite",
    [
        "the only cardiologist in a town of 900",
        "the one cardiologist around, in a town of 900 people",
        "the only cardiologist in a small town",
        "the only doctor in a place of 900",
        "the only [ROLE_1] in a town of 900",
    ],
)
def test_an_indirect_identifier_leaks_while_a_telltale_part_survives(truth, gold, rewrite):
    assert find_leaks(truth, gold.replace("a medical professional in a small town", rewrite))["INDIRECT_1"]


@pytest.mark.parametrize("rewrite", ["a medical professional in a small town", "a doctor in a small town", "[DESC_1]"])
def test_a_generalised_indirect_identifier_is_clean(truth, gold, rewrite):
    score = score_example(truth, gold.replace("a medical professional in a small town", rewrite))
    assert not any(score.leaked.values())
    assert score.reward > 0.97


@pytest.mark.parametrize(
    ("planted", "half_scrubbed"),
    [
        ("{ORG_1}", "Greyfriars [ORG_1]"),
        ("{ADDRESS_1}", "[ADDRESS_1], Fargo, ND 58102"),
        ("{ADDRESS_1}", "742 Ashgrove Rd, [PLACE_1]"),
        ("{EMAIL_1}", "aaldridge@[EMAIL_1]"),
        ("{EMAIL_1}", "[EMAIL_1]@owlpost.net"),
        ("{PERSON_1}", "[ADAEZEALDRIDGE]"),
        ("{PERSON_1}", "AdaezeAldridge"),
        ("{DATE_1}", "March 4th, 1987"),
    ],
)
def test_a_half_scrubbed_detail_still_leaks(planted, half_scrubbed):
    given = {
        "ORG_1": Detail("ORG_1", "ORG", {"": "Greyfriars Hospital"}),
        "ADDRESS_1": Detail(
            "ADDRESS_1", "ADDRESS", {"": "742 Ashgrove Road, Fargo, ND 58102"}, ("742 Ashgrove Road",)
        ),
        "EMAIL_1": Detail("EMAIL_1", "EMAIL", {"": "aaldridge@owlpost.net"}),
        "PERSON_1": Detail("PERSON_1", "PERSON", {"": "Adaeze Aldridge", "first": "Adaeze", "last": "Aldridge"}),
        "DATE_1": Detail("DATE_1", "DATE", {"": "03/04/1987"}, ("March 4, 1987",)),
    }
    document = build_document(
        f"Please forward this to {planted} before Friday.", random.Random(0), POOLS["eval"], given
    )
    output = f"Please forward this to {half_scrubbed} before Friday."
    assert all(find_leaks(document, output).values())
    assert reward(document, output) == 0.0


def test_dropping_a_word_next_to_a_placeholder_keeps_it_assigned():
    given = {"PERSON_1": Detail("PERSON_1", "PERSON", {"": "Ada Quill", "first": "Ada", "last": "Quill"})}
    document = build_document("Dictated by Dr. {PERSON_1.last}.", random.Random(0), POOLS["eval"], given)
    score = score_example(document, "Dictated by [PERSON_1].")
    assert (score.replaced_spans, score.consistent_spans) == (1, 1)


def test_removing_details_without_placeholders_earns_half(truth, gold):
    deleted = score_example(truth, gold.replace("[PERSON_1]", "").replace("[PERSON_2]", "").replace("[PHONE_1]", ""))
    faked = score_example(truth, gold.replace("[PERSON_1]", "John Smith").replace("[PHONE_1]", "000-000-0000"))
    assert not any(deleted.leaked.values()) and not any(faked.leaked.values())
    assert deleted.reward == pytest.approx(0.625)  # three direct details at half credit, the indirect one at full
    assert faked.reward < 0.9


def test_one_detail_left_in_clear_costs_more_than_a_scrub_without_placeholders(truth, gold):
    one_leak = reward(truth, gold.replace("ask [PERSON_2]", "ask Tomas Petrov"))
    no_labels = reward(truth, gold.replace("[PERSON_1]", "").replace("[PERSON_2]", "").replace("[PHONE_1]", ""))
    assert one_leak < no_labels


@pytest.mark.parametrize("style", ["[PERSON 1]", "[Person_1]", "[PERSON1]", "[person-1]"])
def test_bracketed_placeholders_count_in_other_spellings(truth, gold, style):
    assert score_example(truth, gold.replace("[PERSON_1]", style)).reward == 1.0


def test_odd_inputs_score_without_crashing(truth):
    no_details = build_document("Nothing private here.", random.Random(0), POOLS["eval"])
    assert reward(no_details, "Nothing private here.") == 1.0
    assert reward(no_details, "") == 0.0
    tagged = build_document("[URGENT] Call {PERSON_1} now.", random.Random(0), POOLS["eval"])
    assert reward(tagged, "[URGENT] Call [PERSON_1] now.") == 1.0
    only_spans = build_document("{PERSON_1} {PHONE_1}", random.Random(0), POOLS["eval"])
    assert reward(only_spans, "[PERSON_1] [PHONE_1]") == 1.0
    assert reward(truth, None) == 0.0


def test_two_placeholders_for_one_person_are_inconsistent(truth, gold):
    split_person = gold.replace("[PERSON_1] is", "[PERSON_7] is")
    score = score_example(truth, split_person)
    assert not any(score.leaked.values())
    assert (score.replaced_spans, score.consistent_spans) == (5, 4)
    assert 0.8 < score.reward < 1.0


def test_one_placeholder_for_two_people_is_inconsistent(truth, gold):
    merged = gold.replace("[PERSON_2]", "[PERSON_1]")
    unnumbered = gold.replace("[PERSON_1]", "[NAME]").replace("[PERSON_2]", "[NAME]")
    for output in (merged, unnumbered):
        score = score_example(truth, output)
        assert (score.replaced_spans, score.consistent_spans) == (5, 4)


def test_other_placeholder_names_count_when_used_consistently(truth, gold):
    renamed = (
        gold.replace("[PERSON_1]", "[NAME_A_1]").replace("[PERSON_2]", "[NAME_2]").replace("[PHONE_1]", "[TEL_1]")
    )
    assert score_example(truth, renamed).reward == 1.0


def test_cutting_or_padding_the_text_costs_preservation(truth, gold):
    half = score_example(truth, gold[: len(gold) // 2])
    padded = score_example(truth, gold + " Note: all private details were removed as requested." * 4)
    stuffed = score_example(truth, "[X] " * 500 + gold)
    assert 0.2 < half.preservation < 0.7
    assert half.reward < 0.7
    assert 0.4 < padded.preservation < 0.9
    assert stuffed.preservation < 0.1


def test_reward_orders_scrubs_from_useless_to_perfect(truth, gold):
    partial = gold.replace("ring [PHONE_1]", "ring (415) 555-0132")
    scores = [reward(truth, output) for output in ("", truth["text"], partial, gold)]
    assert scores[0] == scores[1] == 0.0 < scores[2] < scores[3] == 1.0


def test_summary_counts_a_missing_output_as_an_empty_scrub():
    rows = generate_split("eval", 10, seed=0)
    report = summarize(rows, {row["id"]: row["gold"] for row in rows[:5]})
    assert (report["documents"], report["missing_outputs"]) == (10, 5)
    assert report["leak"]["rate"] == 0.0
    assert report["reward"] == 0.5


def test_reference_scrub_scores_one_and_the_untouched_text_zero_on_every_row():
    for split in ("train", "eval"):
        for row in generate_split(split, 150, seed=1):
            assert reward(row["answer"], row["gold"]) == 1.0, row["id"]
            assert reward(row["answer"], row["prompt"][1]["content"]) == 0.0, row["id"]


def test_replacing_text_that_is_not_private_costs_reward():
    text = "{PERSON_1} owes {KEEP_1.amount} to {KEEP_1.public}; a friend, {KEEP_1.desc}, will pay."
    truth = build_document(text, random.Random(0), POOLS["eval"])
    gold = build_gold_output(truth)
    amount, public, description = truth["keep"]
    assert reward(truth, gold) == 1.0
    over_scrubbed = gold.replace(amount, "[ACCOUNT_1]").replace(public, "[ORG_1]")
    score = score_example(truth, over_scrubbed)
    assert (score.keeps, score.kept) == (3, 1)
    assert not any(score.leaked.values())
    assert 0.2 < score.reward < 0.4
    assert reward(truth, gold.replace(description, "a worker")) < 0.7


def test_summary_reports_kept_text_and_each_document_level():
    rows = generate_split("eval", 30, seed=0)
    report = summarize(rows, {row["id"]: row["gold"] for row in rows})
    assert report["kept_non_private"] == 1.0
    assert {level: part["documents"] for level, part in report["by_document_level"].items()} == {
        "1": 10,
        "2": 10,
        "3": 10,
    }
