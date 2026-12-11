import json

import pytest

from scrubber.chunking import find_sources, join_scrubs, piece_rows, scrub_in_pieces, split_text
from scrubber.long_documents import SHARED_SLOTS, build_long_splits, number_apart
from scrubber.overlap import closest_overlap
from scrubber.scoring import score_example
from scrubber.wiki import MAX_SHARED

SPLITS = build_long_splits()


def scrub_alone(truth: dict, pieces: list) -> list[str]:
    """A perfect scrub of each piece on its own, with placeholders numbered from 1 inside the piece."""
    text, details, outputs, cursor = truth["text"], {d["id"]: d for d in truth["details"]}, [], 0
    for lead, body, tail in pieces:
        start = cursor + len(lead)
        end, cursor = start + len(body), start + len(body) + len(tail)
        names, counts, parts, at = {}, {}, [], start
        for span_start, span_end, detail_id in truth["spans"]:
            if span_start < start or span_end > end:
                continue
            written = details[detail_id]["placeholder"]
            if details[detail_id]["level"] == "direct":
                kind = written.strip("[]").rsplit("_", 1)[0]
                if detail_id not in names:
                    counts[kind] = counts.get(kind, 0) + 1
                    names[detail_id] = f"[{kind}_{counts[kind]}]"
                written = names[detail_id]
            parts += [text[at:span_start], written]
            at = span_end
        outputs.append("".join(parts) + text[at:end])
    return outputs


@pytest.mark.parametrize("words", [5, 40, 200])
def test_pieces_join_back_into_the_text_and_keep_the_limit(words):
    for rows in SPLITS.values():
        text = rows[0]["prompt"][1]["content"]
        pieces = split_text(text, words)
        assert "".join(lead + body + tail for lead, body, tail in pieces) == text
        assert all(0 < len(body.split()) <= words and body == body.strip() for _, body, _ in pieces)


def test_a_piece_ends_at_a_paragraph_when_one_fits():
    text = "One two three.\n\nFour five six seven.\n\nEight nine."
    assert [body for _, body, _ in split_text(text, 7)] == ["One two three.\n\nFour five six seven.", "Eight nine."]
    assert [body for _, body, _ in split_text("A b c. D e f. G h.", 3)] == ["A b c.", "D e f.", "G h."]


def test_a_placeholder_is_traced_to_the_text_it_replaced():
    piece = "Dr. Jane Okoro met Acme Ltd on Monday."
    output = "Dr. [PERSON_1] met [ORG_1] on Monday."
    assert [source for _, _, source in find_sources(piece, output)] == ["Jane Okoro", "Acme Ltd"]
    assert [source for _, _, source in find_sources("Jane Okoro Acme", "[PERSON_1] [ORG_1]")] == [None, None]
    assert find_sources("See note [REF_1] here.", "See note [REF_1] here.") == []


def test_one_entity_keeps_one_placeholder_across_pieces():
    pieces = [("", "Jane Okoro called Raj Patel.", "\n\n"), ("", "Patel wrote to Lena Voss and to Okoro.", "")]
    outputs = ["[PERSON_1] called [PERSON_2].", "[PERSON_1] wrote to [PERSON_2] and to [PERSON_3]."]
    joined = join_scrubs(pieces, outputs)
    assert joined == "[PERSON_1] called [PERSON_2].\n\n[PERSON_2] wrote to [PERSON_3] and to [PERSON_1]."


def test_kinds_are_numbered_apart_and_a_missing_scrub_is_empty():
    pieces = [("", "Call 555 0100.", " "), ("", "Lost.", " "), ("", "Call 555 0199 or Acme.", "")]
    outputs = ["Call [PHONE_1].", None, "Call [PHONE_1] or [ORG_1]."]
    assert join_scrubs(pieces, outputs) == "Call [PHONE_1].  Call [PHONE_2] or [ORG_1]."


def test_joined_piece_scrubs_score_like_a_whole_scrub():
    for name, rows in SPLITS.items():
        joined, unlinked = [], []
        for row in rows[:20]:
            truth = json.loads(row["answer"])
            pieces = split_text(truth["text"])
            outputs = scrub_alone(truth, pieces)
            joined.append(score_example(truth, join_scrubs(pieces, outputs)).reward)
            plain = "".join(lead + output + tail for (lead, _, tail), output in zip(pieces, outputs, strict=True))
            unlinked.append(score_example(truth, plain).reward)
        assert min(joined) > 0.95, name
        assert sum(unlinked) / len(unlinked) < 0.9, name  # without the join, the pieces' numbers clash


def test_scrub_in_pieces_sends_each_piece_with_the_documents_instruction():
    rows = SPLITS["dev-long"][:2]
    seen = []

    def echo(pieces: list[dict]) -> list[dict]:
        seen.extend(pieces)
        return [{"id": piece["id"], "output": piece["prompt"][1]["content"]} for piece in pieces]

    scrubs = scrub_in_pieces(rows, echo)
    assert scrubs == {row["id"]: row["prompt"][1]["content"] for row in rows}
    assert {piece["prompt"][0]["content"] for piece in seen} == {rows[0]["prompt"][0]["content"]}
    assert [piece["id"] for piece in seen] == [piece["id"] for piece in piece_rows(rows)]


def test_long_rows_are_long_unique_and_score_at_the_bounds():
    ids = [row["id"] for rows in SPLITS.values() for row in rows]
    assert len(ids) == len(set(ids))
    for name, rows in SPLITS.items():
        assert len(rows) >= 50, name
        for row in rows:
            truth = json.loads(row["answer"])
            assert len(truth["text"].split()) > 500
            assert score_example(truth, row["gold"]).reward == 1.0
            assert score_example(truth, truth["text"]).reward == 0.0


def test_a_case_file_follows_one_person_through_every_section():
    assert (
        number_apart("{PERSON_1.first} and {PERSON_2} at {ORG_1}", 3)
        == "{PERSON_1.first} and {PERSON_302} at {ORG_301}"
    )
    assert "PERSON_1" in SHARED_SLOTS
    truth = json.loads(SPLITS["eval-long"][0]["answer"])
    subject = truth["details"][0]
    sections = truth["text"].split("* * *")
    assert len(sections) == 8
    assert all(any(surface in section for surface in subject["surfaces"]) for section in sections)


def test_long_dev_and_test_documents_do_not_share_text():
    for dev, test in (("dev-long-wiki-strict", "eval-long-wiki-strict"),):
        texts = {row["id"]: row["prompt"][1]["content"] for row in SPLITS[test]}
        shared = closest_overlap(texts, [row["prompt"][1]["content"] for row in SPLITS[dev]])
        assert max(shared.values()) < MAX_SHARED
    dev_files = {row["prompt"][1]["content"] for row in SPLITS["dev-long"]}
    assert not dev_files & {row["prompt"][1]["content"] for row in SPLITS["eval-long"]}
