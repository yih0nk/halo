"""The attack's floor texts: the vague reference cut at the sentences that held a description."""

import json

from scrubber import attack_floor
from scrubber.documents import VAGUE_DESCRIPTION, build_gold_output
from scrubber.generate import generate_split, generate_written


def test_sentences_split_after_a_full_stop_and_at_line_breaks():
    text = "One here. Two there!\nThree?  Four"
    sentences = [text[start:end] for start, end in attack_floor.split_sentences(text)]
    assert sentences == ["One here.", "Two there!", "Three?", "Four"]


def test_floor_texts_split_the_reference_at_the_sentences_that_held_a_description():
    checked = 0
    for row in [*generate_split("eval", 60, 0), *generate_written("eval", 0)[:40]]:
        truth = json.loads(row["answer"])
        indirect = {detail["id"] for detail in truth["details"] if detail["level"] == "indirect"}
        reference, descriptions = attack_floor.find_descriptions(truth)
        assert reference == build_gold_output(truth, vague=True)
        assert len(descriptions) == sum(detail_id in indirect for _, _, detail_id in truth["spans"])
        assert all(reference[start:end].lower() == VAGUE_DESCRIPTION for start, end in descriptions)
        floor = attack_floor.build_floor_texts(truth)
        if not indirect:
            assert floor == {"sentences-removed": reference, "sentences-only": ""}
            continue
        checked += 1
        held = floor["sentences-only"].split("\n")
        assert sum(sentence.lower().count(VAGUE_DESCRIPTION) for sentence in held) >= len(descriptions)
        assert all(sentence in reference for sentence in held)
        assert len(floor["sentences-removed"]) + sum(map(len, held)) == len(reference)
        start = 0
        for sentence in held:  # the removed text is the reference with exactly these sentences cut, in order
            start = reference.index(sentence, start) + len(sentence)
    assert checked >= 60
