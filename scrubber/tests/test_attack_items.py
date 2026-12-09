"""Attack items hold the true phrase once among phrases of other documents, the same for every seed-0 build."""

import json

import pytest

pytest.importorskip("torch")

from scrubber.attack import CANDIDATES, build_items  # noqa: E402
from scrubber.generate import generate_split  # noqa: E402


def test_each_item_holds_its_own_phrase_once_among_phrases_of_other_documents():
    rows = generate_split("eval", 60, seed=0)
    items = build_items(rows)
    own = {row["id"]: {d["surfaces"][0] for d in json.loads(row["answer"])["details"]} for row in rows}
    assert items and items == build_items(rows)
    for item in items:
        assert len(set(item["options"])) == CANDIDATES
        assert item["options"][item["answer"]] in own[item["id"]]
        assert len(own[item["id"]] & set(item["options"])) == 1
