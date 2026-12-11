"""Scores a model on the long documents, scrubbed whole and in pieces: `python -m scrubber.run_long --model <id>`."""

import argparse
import json
import sys
from pathlib import Path

from scrubber.chunking import PIECE_WORDS, scrub_in_pieces
from scrubber.infer import generate_outputs, load_model
from scrubber.long_documents import build_long_splits
from scrubber.scoring import summarize

WHOLE_TOKENS = 2048  # new tokens for a whole long document; the pieces keep the 768 every other score uses
MODES = ("whole", "pieces")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub id or local path of the model to score")
    parser.add_argument("--seeds", default="0,1,2", help="sampling seeds, separated by commas")
    parser.add_argument("--splits", default="dev-long,dev-long-wiki-strict", help="long splits to score")
    parser.add_argument("--piece-words", type=int, default=PIECE_WORDS, help="the most words in a piece")
    parser.add_argument("--whole-tokens", type=int, default=WHOLE_TOKENS, help="new tokens for a whole document")
    parser.add_argument("--limit", type=int, help="only the first N documents of each split")
    parser.add_argument("--batch-size", type=int, default=64, help="pieces per batch; whole documents use a quarter")
    parser.add_argument("--json", type=Path, help="also write every report as JSON to this path")
    parser.add_argument("--scrubs", type=Path, help="also write every scrub as {id, mode, seed, output} lines")
    args = parser.parse_args()
    built = build_long_splits()
    splits = {name: built[name][: args.limit] for name in args.splits.split(",")}
    rows = [row for split in splits.values() for row in split]
    tokenizer, model = load_model(args.model)
    reports = {name: {mode: {} for mode in MODES} for name in splits}
    written = []
    for seed in (int(seed) for seed in args.seeds.split(",")):
        whole = generate_outputs(
            tokenizer, model, rows, seed, max_new_tokens=args.whole_tokens, batch_size=max(1, args.batch_size // 4)
        )
        scrubs = {
            "whole": {item["id"]: item["output"] for item in whole},
            "pieces": scrub_in_pieces(
                rows,
                lambda pieces, seed=seed: generate_outputs(tokenizer, model, pieces, seed, batch_size=args.batch_size),
                args.piece_words,
            ),
        }
        for mode in MODES:
            written += [{"id": key, "mode": mode, "seed": seed, "output": text} for key, text in scrubs[mode].items()]
            for name, split in splits.items():
                reports[name][mode][seed] = summarize(split, scrubs[mode])
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        report = {"model": args.model, "piece_words": args.piece_words, "whole_tokens": args.whole_tokens}
        report["reports"] = reports
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.scrubs:
        args.scrubs.parent.mkdir(parents=True, exist_ok=True)
        args.scrubs.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in written), encoding="utf-8"
        )
    lines = [f"model {args.model}, pieces of at most {args.piece_words} words"]
    for name, by_mode in reports.items():
        for mode, by_seed in by_mode.items():
            rewards = [report["reward"] for report in by_seed.values()]
            leak = sum(report["leak"]["rate"] for report in by_seed.values()) / len(by_seed)
            per_seed = "  ".join(f"{value:.4f}" for value in rewards)
            lines.append(
                f"{name:<24}{mode:<8}reward {sum(rewards) / len(rewards):.4f}  leak {100 * leak:.2f}%   {per_seed}"
            )
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
