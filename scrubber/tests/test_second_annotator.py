"""The second annotator's scrub of a passage: their masks only, and none for a case with one annotator."""

from scrubber.scoring import PLACEHOLDER_RE
from scrubber.second_annotator import build_second_scrubs

TEXT = "Preamble. Mr Adams met Ms Baker in Leeds on 3 May 2001."


def _mention(phrase: str, entity: str, kind: str, identifier: str) -> dict:
    start = TEXT.index(phrase)
    return {
        "start_offset": start,
        "end_offset": start + len(phrase),
        "span_text": phrase,
        "entity_id": entity,
        "entity_type": kind,
        "identifier_type": identifier,
    }


def _document(annotations: dict) -> dict:
    return {"doc_id": "001-1", "text": TEXT, "annotations": annotations}


def _row(start: int) -> dict:
    return {"id": f"strict-tab-001-1-{start}", "prompt": [{"content": "system"}, {"content": TEXT[start:]}]}


def test_the_scrub_masks_what_the_second_annotator_masked_and_nothing_of_the_first():
    first = {
        "entity_mentions": [_mention("Mr Adams", "e1", "PERSON", "DIRECT"), _mention("Leeds", "e2", "LOC", "QUASI")]
    }
    second = {
        "entity_mentions": [
            _mention("Ms Baker", "e3", "PERSON", "QUASI"),
            _mention("3 May 2001", "e4", "DATETIME", "QUASI"),
            _mention("Leeds", "e2", "LOC", "NO_MASK"),
            _mention("Preamble", "e5", "MISC", "QUASI"),
        ]
    }
    start = TEXT.index("Mr Adams")
    scrubs = build_second_scrubs([_document({"annotator1": first, "annotator2": second})], [_row(start)])
    scrub = scrubs[f"strict-tab-001-1-{start}"]
    assert "Mr Adams" in scrub and "Leeds" in scrub and "Ms Baker" not in scrub and "3 May 2001" not in scrub
    assert len(PLACEHOLDER_RE.findall(scrub)) == 2 and scrub.startswith("Mr Adams met [")


def test_a_case_with_one_annotator_is_left_out_and_a_second_who_masked_nothing_returns_the_text():
    one = {"annotator1": {"entity_mentions": [_mention("Mr Adams", "e1", "PERSON", "DIRECT")]}}
    assert build_second_scrubs([_document(one)], [_row(0)]) == {}
    nothing = one | {"annotator2": {"entity_mentions": [_mention("Leeds", "e2", "LOC", "NO_MASK")]}}
    assert build_second_scrubs([_document(nothing)], [_row(0)]) == {"strict-tab-001-1-0": TEXT}
