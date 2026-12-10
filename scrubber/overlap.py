"""How much of a court test passage repeats a training passage, and a model's scores by that overlap."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scrubber.baselines import read_jsonl
from scrubber.generate import generate_human
from scrubber.scoring import normalize, summarize
from scrubber.tab import PASSAGES, TRAIN_PASSAGES, read_passages

SEQUENCE_WORDS = 5
LOW_OVERLAP = 0.2  # below this share a passage counts as new text


def word_sequences(text: str) -> set[str]:
    """Every run of SEQUENCE_WORDS words of the normalized text."""
    words = normalize(text).split()
    return {" ".join(words[start : start + SEQUENCE_WORDS]) for start in range(len(words) - SEQUENCE_WORDS + 1)}


def closest_overlap(texts: dict[str, str], training: list[str]) -> dict[str, float]:
    """For each text, the largest share of its word sequences that one training text also holds."""
    holders = defaultdict(set)
    for number, text in enumerate(training):
        for sequence in word_sequences(text):
            holders[sequence].add(number)
    overlap = {}
    for key, text in texts.items():
        sequences = word_sequences(text)
        shared = Counter(number for sequence in sequences for number in holders.get(sequence, ()))
        overlap[key] = max(shared.values()) / len(sequences) if shared else 0.0
    return overlap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scrubs", type=Path, required=True, help="{id, seed, output} lines from run_eval --scrubs")
    parser.add_argument("--threshold", type=float, default=LOW_OVERLAP)
    parser.add_argument("--standard", action="store_true", help="score the scrubs made under the standard prompt")
    args = parser.parse_args()
    training = [row["text"] for row in read_passages(TRAIN_PASSAGES)]
    prefix = "" if args.standard else "strict-"
    overlap = closest_overlap({f"{prefix}{row['id']}": row["text"] for row in read_passages(PASSAGES)}, training)
    by_seed = defaultdict(dict)
    for row in read_jsonl(args.scrubs):
        by_seed[row["seed"]][row["id"]] = row["output"]
    rows = generate_human(strict=not args.standard)
    bands = {
        f"overlap below {args.threshold:.0%}": [row for row in rows if overlap[row["id"]] < args.threshold],
        f"overlap of {args.threshold:.0%} or more": [row for row in rows if overlap[row["id"]] >= args.threshold],
        "all": rows,
    }
    for name, band in bands.items():
        reports = [summarize(band, {row["id"]: outputs[row["id"]] for row in band}) for outputs in by_seed.values()]
        leak = sum(report["leak"]["rate"] for report in reports) / len(reports)
        kept = sum(report["preservation"] for report in reports) / len(reports)
        reward = sum(report["reward"] for report in reports) / len(reports)
        sys.stdout.write(
            f"{name:<24}{len(band):>5} passages  leak {100 * leak:5.2f}%  text kept {100 * kept:5.1f}%  reward {reward:.4f}\n"
        )


if __name__ == "__main__":
    main()
