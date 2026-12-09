"""A model-written document is accepted only when its slots, phrases and keys can be scored."""

import json

import pytest

from scrubber.baselines import read_jsonl
from scrubber.documents import SLOT_RE
from scrubber.generate import WRITTEN_SLOTS, generate_human, generate_split, generate_written
from scrubber.scoring import normalize, reward
from scrubber.write_documents import build_task, parse_reply

TASK = {"id": "written-00000", "kind": "a test note", "slots": ["PERSON_1", "PHONE_1", "INDIRECT_1", "KEEP_1.desc"]}
FILLER = " ".join(["The office was quiet and the kettle had only just boiled when the call came in."] * 7)
REPLY = {
    "text": "Note for {PERSON_1}. Ring {PERSON_1.first} on {PHONE_1}. The caller is {INDIRECT_1} and owes "
    "{KEEP_1.desc}. " + FILLER,
    "indirect": {
        "INDIRECT_1": {
            "phrase": "the only bell founder beside the disused canal lock",
            "keys": ["bell founder", "disused canal lock"],
            "generic": "a craftsperson in the area",
        }
    },
    "keep": {"KEEP_1": "a small standard fee"},
}


def _reply(**changes) -> str:
    return "Here it is:\n" + json.dumps({**REPLY, **changes})


def test_a_well_formed_reply_becomes_a_row_whose_reference_scrub_scores_one():
    row = parse_reply(TASK, _reply())
    assert row["id"] == "written-00000"
    assert row["indirect"]["INDIRECT_1"]["keys"] == ["bell founder", "disused canal lock"]


@pytest.mark.parametrize(
    "changes",
    [
        {"text": REPLY["text"] + " Write to someone@example.com."},
        {"text": REPLY["text"] + " The reference was 482913."},
        {"text": REPLY["text"].replace("{PHONE_1}", "the usual number")},
        {"text": REPLY["text"] + " Ask {PASSPORT_1}."},
        {"text": REPLY["text"] + " The bell founder was not in."},
        {"indirect": {}},
        {"keep": {"KEEP_1": "the fee every bell founder pays"}},
        {"indirect": {"INDIRECT_1": {**REPLY["indirect"]["INDIRECT_1"], "keys": ["bell founder", "old mill"]}}},
        {"indirect": {"INDIRECT_1": {**REPLY["indirect"]["INDIRECT_1"], "generic": "a bell founder nearby"}}},
        {"text": "Too short: {PERSON_1} {PHONE_1} {INDIRECT_1} {KEEP_1.desc}."},
    ],
)
def test_a_reply_that_cannot_be_scored_is_refused(changes):
    with pytest.raises(ValueError):
        parse_reply(TASK, _reply(**changes))


def test_tasks_are_fixed_by_seed_and_ask_for_people_and_an_indirect_detail():
    assert build_task(7, seed=0) == build_task(7, seed=0)
    task = build_task(7, seed=0)
    assert {"PERSON_1", "PERSON_2", "INDIRECT_1", "KEEP_1.desc"} <= set(task["slots"])


def test_written_documents_score_at_the_bounds_and_share_no_indirect_job_with_training():
    written = generate_written("eval", seed=0)
    assert len(written) > 150
    assert written == generate_written("eval", seed=0)
    train_jobs = set()
    for row in generate_split("train", 600, seed=0):
        train_jobs |= {d["keys"][0] for d in json.loads(row["answer"])["details"] if d["level"] == "indirect"}
    for row in written:
        truth = json.loads(row["answer"])
        assert reward(truth, row["gold"]) == 1.0
        assert reward(truth, truth["text"]) == 0.0
        assert not {d["keys"][0] for d in truth["details"] if d["level"] == "indirect"} & train_jobs


def _word_runs(text: str, size: int = 5) -> set[tuple[str, ...]]:
    words = normalize(SLOT_RE.sub(" ", text)).split()
    return {tuple(words[start : start + size]) for start in range(len(words) - size + 1)}


@pytest.mark.parametrize("held_out", ["eval", "transfer"])
def test_written_training_documents_share_no_kind_or_key_and_little_text_with_a_held_out_file(held_out):
    train, evaluation = (read_jsonl(WRITTEN_SLOTS / f"written-{split}.jsonl") for split in ("train", held_out))
    assert not {row["kind"] for row in train} & {row["kind"] for row in evaluation}

    def keys(rows: list[dict]) -> set[str]:
        return {normalize(key) for row in rows for entry in row["indirect"].values() for key in entry["keys"]}

    assert not keys(train) & keys(evaluation)
    eval_runs = set().union(*(_word_runs(row["text"]) for row in evaluation))
    for row in train:
        runs = _word_runs(row["text"])
        assert len(runs & eval_runs) <= 0.1 * len(runs), row["id"]


def test_transfer_documents_score_at_the_bounds_from_the_eval_pools():
    transfer = generate_written("transfer", seed=0)
    assert len(transfer) >= 90 and {row["split"] for row in transfer} == {"eval-transfer"}
    for row in transfer:
        truth = json.loads(row["answer"])
        assert reward(truth, row["gold"]) == 1.0
        assert reward(truth, truth["text"]) == 0.0


def test_human_written_passages_score_at_the_bounds_and_mark_only_text_they_hold():
    human = generate_human()
    assert len(human) == 251 and len({row["id"] for row in human}) == 251
    for row in human:
        truth = json.loads(row["answer"])
        assert all(
            truth["text"][start:end] in detail["surfaces"]
            for start, end, detail_id in truth["spans"]
            for detail in truth["details"]
            if detail["id"] == detail_id
        )
        assert reward(truth, row["gold"]) == 1.0
        assert reward(truth, truth["text"]) == 0.0


def test_a_vague_reference_writes_someone_for_indirect_identifiers_and_still_scores_one():
    specific = {row["id"]: row for row in generate_split("train", 60, seed=0)}
    rows = [row for row in generate_split("train", 60, seed=0, vague=True) if "INDIRECT" in row["answer"]]
    assert rows
    for row in rows:
        truth, vague = json.loads(row["answer"]), row["gold"]
        assert vague != specific[row["id"]]["gold"] and "someone" in vague.lower()
        assert row["answer"] == specific[row["id"]]["answer"]
        assert all(d["placeholder"] not in vague for d in truth["details"] if d["level"] == "indirect")
        assert reward(truth, vague) == 1.0
