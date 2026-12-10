"""The GLiNER masker's own code: cutting long text, mapping spans back and numbering placeholders."""

from scrubber.span_masking import chunk_ranges, mask_spans, scrub_tagged


def test_chunks_cover_the_text_in_order_and_cut_between_words():
    text = "one two three\nfour five  six seven"
    ranges = chunk_ranges(text, max_words=3)
    assert [text[start:end] for start, end in ranges] == ["one two three\n", "four five  six ", "seven"]
    assert "".join(text[start:end] for start, end in ranges) == text
    assert chunk_ranges("", 3) == [] and chunk_ranges("short text", 3) == [(0, 10)]


def test_the_same_text_gets_the_same_placeholder_and_overlaps_are_skipped():
    text = "Ada met Ben. ada called Ben Hale."
    spans = [(0, 3, "PERSON"), (8, 11, "PERSON"), (13, 16, "PERSON"), (24, 32, "PERSON"), (24, 27, "PERSON")]
    assert mask_spans(text, spans) == "[PERSON_1] met [PERSON_2]. [PERSON_1] called [PERSON_3]."
    assert mask_spans(text, []) == text


def test_spans_found_in_a_later_piece_land_at_their_place_in_the_whole_text():
    text = " ".join(f"word{number}" for number in range(400)) + " Zed Quill wrote from Northfield."

    def tag(piece: str) -> list[dict]:
        found = []
        for name, label in (("Zed Quill", "person"), ("Northfield", "location")):
            if name in piece:
                found.append({"start": piece.index(name), "end": piece.index(name) + len(name), "label": label})
        return found

    scrubbed = scrub_tagged(text, tag)
    assert scrubbed.endswith("word399 [PERSON_1] wrote from [PLACE_1].") and scrubbed.startswith("word0 word1 ")
