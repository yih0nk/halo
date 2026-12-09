"""The Wikipedia passages: token joining, the two splits and their distance from each other and from training."""

from scrubber import wiki
from scrubber.generate import generate_human_train, generate_split, generate_written
from scrubber.overlap import closest_overlap
from scrubber.scoring import reward
from scrubber.tab import read_passages

DOCUMENT = {
    "title": "Ada Example",
    "sents": [
        [
            "Ada",
            '"',
            "Addie",
            '"',
            "Example",
            "(",
            "born",
            "1901",
            ")",
            "was",
            "a",
            "well",
            "-",
            "known",
            "pilot",
            ".",
        ],
        ["Example", "'s", "club", ",", "Northfield", "Flyers", ",", "won", "two", "cups", "."],
    ],
    "vertexSet": [
        [
            {"type": "PER", "sent_id": 0, "pos": [0, 5], "name": "Ada Example"},
            {"type": "PER", "sent_id": 1, "pos": [0, 1], "name": "Example"},
        ],
        [{"type": "TIME", "sent_id": 0, "pos": [7, 8], "name": "1901"}],
        [{"type": "ORG", "sent_id": 1, "pos": [4, 6], "name": "Northfield Flyers"}],
        [{"type": "NUM", "sent_id": 1, "pos": [8, 9], "name": "two"}],
    ],
}


def test_tokens_join_into_running_text_and_mentions_keep_their_place():
    text, mentions = wiki.document_mentions(DOCUMENT)
    assert (
        text
        == 'Ada "Addie" Example (born 1901) was a well-known pilot. Example\'s club, Northfield Flyers, won two cups.'
    )
    assert [(m["text"], m["entity"], m["type"], m["identifier"]) for m in mentions] == [
        ('Ada "Addie" Example', 0, "PERSON", "DIRECT"),
        ("1901", 1, "DATETIME", "QUASI"),
        ("Example", 0, "PERSON", "DIRECT"),
        ("Northfield Flyers", 2, "ORG", "QUASI"),
        ("two", 3, "QUANTITY", "NO_MASK"),
    ]


def test_a_document_outside_the_word_bounds_or_with_a_skipped_title_is_left_out():
    long = {**DOCUMENT, "sents": [*DOCUMENT["sents"], *[["Filler", "words", "follow", "here", "."]] * 30]}
    assert len(wiki.cut_passages([DOCUMENT], "dev", 0, 10)) == 0
    assert len(wiki.cut_passages([long], "dev", 0, 10)) == 1
    assert len(wiki.cut_passages([long], "dev", 0, 10, frozenset({"Ada Example"}))) == 0
    assert len(wiki.cut_passages([long], "dev", 0, 10, apart_from=(wiki.document_mentions(long)[0],))) == 0


def test_dev_and_eval_passages_come_from_separate_articles_and_share_little_text():
    dev, test = read_passages(wiki.DEV_PASSAGES), read_passages(wiki.PASSAGES)
    assert len(dev) == len(test) == wiki.PASSAGES_PER_SPLIT
    assert not {row["title"] for row in dev} & {row["title"] for row in test}
    assert len({row["id"] for row in dev + test}) == len(dev) + len(test)
    shared = closest_overlap({row["id"]: row["text"] for row in test}, [row["text"] for row in dev])
    assert max(shared.values()) < wiki.MAX_SHARED


def test_no_training_text_shares_more_than_a_few_word_sequences_with_a_wikipedia_passage():
    training = generate_human_train() + generate_split("train", 2000, 0) + generate_written("train", 0)
    passages = {row["id"]: row["text"] for row in read_passages(wiki.DEV_PASSAGES) + read_passages(wiki.PASSAGES)}
    shared = closest_overlap(passages, [row["prompt"][1]["content"] for row in training])
    assert max(shared.values()) < 0.05


def test_passages_score_at_the_bounds_under_both_instructions():
    for strict in (False, True):
        for dev in (False, True):
            rows = wiki.generate_wiki(strict=strict, dev=dev)
            assert len(rows) == wiki.PASSAGES_PER_SPLIT and rows[0]["split"].startswith("dev" if dev else "eval")
            for row in rows:
                assert reward(row["answer"], row["gold"]) == 1.0
                assert reward(row["answer"], row["prompt"][1]["content"]) == 0.0


def test_wikipedia_row_ids_differ_from_every_other_eval_row():
    ids = [row["id"] for strict in (False, True) for dev in (False, True) for row in wiki.generate_wiki(strict, dev)]
    assert len(set(ids)) == len(ids) and all("wiki-" in row_id for row_id in ids)
