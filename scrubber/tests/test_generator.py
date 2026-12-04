"""The generator is deterministic, its rows fit Halo's GRPO columns, and the two splits share nothing."""

import json
import random

from scrubber.details import POOLS, Detail
from scrubber.documents import SLOT_RE, build_document, build_gold_output
from scrubber.generate import generate_split
from scrubber.templates import FRAGMENTS, KINDS


def test_same_seed_gives_the_same_rows_and_another_seed_does_not():
    assert generate_split("eval", 40, seed=3) == generate_split("eval", 40, seed=3)
    assert generate_split("eval", 40, seed=3) != generate_split("eval", 40, seed=4)


def test_a_longer_split_starts_with_the_shorter_one():
    assert generate_split("train", 50, seed=0)[:20] == generate_split("train", 20, seed=0)


def test_rows_carry_the_columns_online_grpo_reads():
    for row in generate_split("train", 30, seed=0):
        assert [turn["role"] for turn in row["prompt"]] == ["system", "user"]
        assert isinstance(row["answer"], str)
        truth = json.loads(row["answer"])
        assert truth["text"] == row["prompt"][1]["content"]
        surfaces = {detail["id"]: detail["surfaces"] for detail in truth["details"]}
        for start, end, detail_id in truth["spans"]:
            assert truth["text"][start:end] in surfaces[detail_id]


def test_levels_and_kinds_are_balanced_and_labelled():
    rows = generate_split("eval", 40, seed=0)
    assert {row["kind"] for row in rows} == set(KINDS)
    for row in rows:
        levels = [detail["level"] for detail in json.loads(row["answer"])["details"]]
        assert levels.count("indirect") == (1 if row["level"] == 2 else 0)
        assert levels.count("direct") >= 2


def test_placeholders_are_numbered_by_first_appearance():
    for row in generate_split("eval", 40, seed=0):
        seen: dict[str, int] = {}
        for _, _, detail_id in json.loads(row["answer"])["spans"]:
            kind, number = detail_id.rsplit("_", 1)
            assert int(number) <= seen.get(kind, 0) + 1
            seen[kind] = max(seen.get(kind, 0), int(number))


def _planted_strings(split: str) -> set[str]:
    planted = set()
    for row in generate_split(split, 400, seed=0):
        for detail in json.loads(row["answer"])["details"]:
            planted.update(s.casefold() for s in (*detail["surfaces"], *detail["checks"], *detail["keys"]))
    return planted


def test_splits_share_no_planted_value():
    assert not _planted_strings("train") & _planted_strings("eval")


def test_splits_share_no_pool_entry():
    train, evaluation = POOLS["train"], POOLS["eval"]
    for name in ("first_names", "last_names", "streets", "cities", "orgs", "email_domains", "area_codes", "roles"):
        assert not set(getattr(train, name)) & set(getattr(evaluation, name)), name
    assert not set(train.lead_digits) & set(evaluation.lead_digits)
    assert train.year_parity != evaluation.year_parity
    assert not {p[0] for p in train.indirect_patterns} & {p[0] for p in evaluation.indirect_patterns}


def _fragments(split: str) -> set[str]:
    return {text for kind in FRAGMENTS[split].values() for group in kind.values() for text in group}


def test_splits_share_no_template_and_no_sentence():
    assert not _fragments("train") & _fragments("eval")
    sentences = {
        split: {
            line.strip()
            for text in _fragments(split)
            for line in SLOT_RE.sub("_", text).split("\n")
            if any(char.isalpha() for char in line)  # a line that is only a slot holds no template text
        }
        for split in ("train", "eval")
    }
    assert not sentences["train"] & sentences["eval"]


def test_a_model_written_text_with_slots_takes_the_same_path():
    text = "Ticket from {PERSON_1}: call {PERSON_1.first} on {PHONE_1}. Escalated by {PERSON_2}."
    given = {"PERSON_1": Detail("PERSON_1", "PERSON", {"": "Ada Quill", "first": "Ada", "last": "Quill"})}
    truth = build_document(text, random.Random(0), POOLS["eval"], given)
    assert truth["text"].startswith("Ticket from Ada Quill: call Ada on ")
    assert [detail["id"] for detail in truth["details"]] == ["PERSON_1", "PHONE_1", "PERSON_2"]
    assert truth["details"][0]["checks"] == ["Ada Quill", "Ada", "Quill"]
    assert build_gold_output(truth) == "Ticket from [PERSON_1]: call [PERSON_1] on [PHONE_1]. Escalated by [PERSON_2]."
