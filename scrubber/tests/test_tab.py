"""The court passages: three splits from separate cases, and the cautious reference a strict scrub is taught."""

import json

from scrubber import tab
from scrubber.generate import generate_human, generate_human_train, is_grpo_case
from scrubber.overlap import closest_overlap
from scrubber.scoring import find_leaks, reward


def _row(number: int, court_masked: bool = False) -> dict:
    text = f"Mr Example {number} appealed to the Supreme Court."
    name, court = f"Mr Example {number}", "Supreme Court"
    mentions = [
        {"start": 0, "end": len(name), "text": name, "entity": 0, "type": "PERSON", "identifier": "DIRECT"},
        {
            "start": text.index(court),
            "end": text.index(court) + len(court),
            "text": court,
            "entity": 1,
            "type": "ORG",
            "identifier": "QUASI" if court_masked else "NO_MASK",
        },
    ]
    return {"id": f"row-{number}", "text": text, "mentions": mentions}


def test_a_phrase_is_common_only_when_many_passages_hold_it_and_annotators_left_it():
    rows = [_row(number) for number in range(tab.COMMON_PASSAGES)]
    assert tab.find_common_phrases(rows) == {("ORG", "supreme court")}
    assert tab.find_common_phrases(rows[1:]) == set()
    often_masked = [_row(number, court_masked=number < tab.COMMON_PASSAGES // 2) for number in range(len(rows))]
    assert tab.find_common_phrases(often_masked) == set()


def test_the_cautious_reference_masks_what_the_annotator_left_unless_the_phrase_is_common():
    row = _row(0)
    assert [m["text"] for m in tab.cautious_mentions(row, {("ORG", "supreme court")})] == ["Mr Example 0"]
    assert [m["text"] for m in tab.cautious_mentions(row, set())] == ["Mr Example 0", "Supreme Court"]
    masked = _row(0, court_masked=True)
    assert len(tab.cautious_mentions(masked, {("ORG", "supreme court")})) == 2


def test_train_dev_and_eval_passages_come_from_separate_cases():
    cases = [
        {row["id"].rsplit("-", 1)[0] for row in tab.read_passages(path)}
        for path in (tab.TRAIN_PASSAGES, tab.DEV_PASSAGES, tab.PASSAGES)
    ]
    assert all(cases) and not (cases[0] & cases[1] or cases[0] & cases[2] or cases[1] & cases[2])


def test_dev_passages_score_at_the_bounds_under_the_strict_prompt():
    dev, test = generate_human(strict=True, dev=True), generate_human(strict=True)
    assert len(dev) == 251 and dev[0]["prompt"][0] == test[0]["prompt"][0]
    for row in dev:
        assert reward(row["answer"], row["gold"]) == 1.0 and reward(row["answer"], row["prompt"][1]["content"]) == 0.0


def test_training_references_leak_nothing_the_annotator_masked_and_the_cautious_one_masks_more():
    cautious, annotator = generate_human_train()[:400], generate_human_train(cautious=False)[:400]
    more = 0
    for taught, faithful in zip(cautious, annotator, strict=True):
        assert taught["answer"] == faithful["answer"] and taught["prompt"] == faithful["prompt"]
        assert not any(find_leaks(taught["answer"], taught["gold"]).values())
        assert reward(faithful["answer"], faithful["gold"]) > 0.95
        assert json.loads(taught["answer"])["text"] == taught["prompt"][1]["content"]
        more += taught["gold"].count("[") > faithful["gold"].count("[")
    assert more > 200


def test_cases_kept_for_grpo_are_about_a_quarter_and_a_case_is_never_split():
    ids = [row["id"] for row in tab.read_passages(tab.TRAIN_PASSAGES)]
    held = {row_id.rsplit("-", 1)[0] for row_id in ids if is_grpo_case(row_id)}
    seen = {row_id.rsplit("-", 1)[0] for row_id in ids if not is_grpo_case(row_id)}
    assert not held & seen and 0.2 < len(held) / (len(held) + len(seen)) < 0.3


def test_overlap_is_the_share_of_word_sequences_the_closest_training_text_holds():
    shared = "the case originated in an application against the republic lodged with the commission"
    training = [shared, "nothing here matches at all in any way whatsoever today"]
    half = shared + " and then nine entirely different closing words follow right here now"
    overlap = closest_overlap({"same": shared, "half": half, "new": "a b c d e f g h"}, training)
    assert overlap["same"] == 1.0 and overlap["new"] == 0.0 and 0.4 < overlap["half"] < 0.6
