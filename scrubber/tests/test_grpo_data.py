"""Offline GRPO rows keep a document only when its scrubs differ in reward, and always hold the reference scrub."""

import json

from scrubber.generate import generate_split
from scrubber.grpo_data import build_groups


def test_groups_hold_the_reference_scrub_and_distinct_samples_and_drop_tied_documents():
    leaky, clean = generate_split("train", 2, seed=0)
    outputs = [
        {"id": leaky["id"], "output": json.loads(leaky["answer"])["text"]},
        {"id": leaky["id"], "output": json.loads(leaky["answer"])["text"]},
        {"id": leaky["id"], "output": leaky["gold"]},
        {"id": clean["id"], "output": clean["gold"]},
    ]
    groups = build_groups([leaky, clean], outputs)
    assert [group["id"] for group in groups] == [leaky["id"]]
    assert groups[0]["rewards"] == [1.0, 0.0]
    assert groups[0]["completions"][0] == [{"role": "assistant", "content": leaky["gold"]}]
    assert groups[0]["prompt"] == leaky["prompt"]
