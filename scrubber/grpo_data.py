"""Builds offline GRPO rows from sampled scrubs: `python -m scrubber.grpo_data --data <jsonl>... --outputs <jsonl> --out <jsonl>`."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from scrubber.baselines import read_jsonl
from scrubber.scoring import reward

MIN_REWARD_GAP = 0.02  # a group whose best and worst scrub differ by less teaches nothing and is dropped


def build_groups(rows: list[dict], outputs: list[dict], min_gap: float = MIN_REWARD_GAP) -> list[dict]:
    """One `{id, prompt, completions, rewards}` per document: its distinct sampled scrubs and the reference scrub."""
    sampled = defaultdict(list)
    for output in outputs:
        sampled[output["id"]].append(output["output"])
    groups = []
    for row in rows:
        truth = json.loads(row["answer"])
        scrubs = list(dict.fromkeys([row["gold"], *sampled[row["id"]]]))
        rewards = [round(reward(truth, scrub), 4) for scrub in scrubs]
        if max(rewards) - min(rewards) < min_gap:
            continue
        completions = [[{"role": "assistant", "content": scrub}] for scrub in scrubs]
        groups.append({"id": row["id"], "prompt": row["prompt"], "completions": completions, "rewards": rewards})
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="documents JSONL from scrubber.generate")
    parser.add_argument(
        "--outputs", type=Path, required=True, help="sampled scrubs: several {id, output} per document"
    )
    parser.add_argument("--out", type=Path, required=True, help="offline GRPO JSONL to write")
    parser.add_argument("--min-gap", type=float, default=MIN_REWARD_GAP)
    args = parser.parse_args()
    rows = [row for path in args.data for row in read_jsonl(path)]
    outputs = read_jsonl(args.outputs)
    groups = build_groups(rows, outputs, args.min_gap)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(group, ensure_ascii=False) + "\n" for group in groups), encoding="utf-8")
    completions = sum(len(group["rewards"]) for group in groups)
    sys.stdout.write(
        f"wrote {len(groups)} groups with {completions} scrubs to {args.out} "
        f"({len(rows) - len(groups)} of {len(rows)} documents dropped: every scrub within {args.min_gap})\n"
    )


if __name__ == "__main__":
    main()
