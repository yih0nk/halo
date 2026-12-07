"""The generator is deterministic, its rows fit Halo's GRPO columns, and the two splits share nothing."""

import json
import random

from scrubber.details import POOLS, Detail
from scrubber.documents import SLOT_RE, build_document, build_gold_output
from scrubber.generate import generate_split
from scrubber.templates import FRAGMENTS, HARD_FRAGMENTS, KINDS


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
        truth = json.loads(row["answer"])
        levels = [detail["level"] for detail in truth["details"]]
        assert levels.count("direct") >= 2
        if row["level"] == 3:
            assert 2 <= levels.count("indirect") <= 3
            assert truth["keep"]
        else:
            assert levels.count("indirect") == row["level"] - 1
            assert not truth["keep"]


def test_a_hard_document_keeps_its_indirect_details_apart_and_its_non_private_text_in_the_reference():
    for row in generate_split("eval", 90, seed=1):
        truth = json.loads(row["answer"])
        indirect = [detail for detail in truth["details"] if detail["level"] == "indirect"]
        keys = [key for detail in indirect for key in detail["keys"]]
        assert len(keys) == len(set(keys))
        assert len({detail["placeholder"] for detail in indirect}) == len(indirect)
        for phrase in truth["keep"]:
            assert phrase in row["gold"]
            assert not any(key in phrase for key in keys)


def test_a_relative_shares_the_last_name_and_gets_another_placeholder():
    text = "{PERSON_1} lives with {KIN_1}. {KIN_1.first} called about {PERSON_1.upper}."
    truth = build_document(text, random.Random(0), POOLS["eval"])
    person, kin = truth["details"]
    assert (person["id"], kin["id"]) == ("PERSON_1", "PERSON_2")
    assert person["surfaces"][0].split()[-1] == kin["surfaces"][0].split()[-1]
    assert person["surfaces"][0].split()[0] != kin["surfaces"][0].split()[0]
    assert build_gold_output(truth) == "[PERSON_1] lives with [PERSON_2]. [PERSON_2] called about [PERSON_1]."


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
    names = ("first_names", "last_names", "streets", "cities", "orgs", "email_domains", "area_codes", "roles")
    for name in (*names, "common_roles", "keep_patterns", "keep_public", "keep_times"):
        assert not set(getattr(train, name)) & set(getattr(evaluation, name)), name
    assert not set(train.lead_digits) & set(evaluation.lead_digits)
    assert train.year_parity != evaluation.year_parity
    assert not {p[0] for p in train.indirect_patterns} & {p[0] for p in evaluation.indirect_patterns}
    assert not {p[2] for p in train.indirect_patterns} & {p[2] for p in evaluation.indirect_patterns}
    shared = set(train.indirect_fillers) & set(evaluation.indirect_fillers)
    assert not any(set(train.indirect_fillers[name]) & set(evaluation.indirect_fillers[name]) for name in shared)
    assert not {role for role, _ in train.roles + evaluation.roles} & set(train.common_roles + evaluation.common_roles)


def _fragments(split: str) -> set[str]:
    kinds = [*FRAGMENTS[split].values(), *HARD_FRAGMENTS[split].values()]
    return {text for kind in kinds for group in kind.values() for text in group}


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
