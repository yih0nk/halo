"""The eval in one command: `python -m scrubber.run_eval --model <Hub id or path>` scores a model on three seeds."""

import argparse
import json
import sys
from pathlib import Path

from scrubber.evaluate import format_report
from scrubber.generate import generate_human, generate_split, generate_written
from scrubber.infer import generate_outputs, load_model
from scrubber.scoring import summarize
from scrubber.wiki import generate_wiki

EVAL_DOCUMENTS = 300
PLANTED_SPLITS = ("eval", "eval-written", "eval-transfer")  # the splits behind the headline score


def build_eval_splits(data_seed: int) -> dict[str, list[dict]]:
    """Every eval split, built from the files in the repository: no download, the same rows for a seed."""
    return {
        "eval": generate_split("eval", EVAL_DOCUMENTS, data_seed),
        "eval-written": generate_written("eval", data_seed),
        "eval-transfer": generate_written("transfer", data_seed),
        "eval-human": generate_human(),
        "eval-human-strict": generate_human(strict=True),
        "dev-human": generate_human(dev=True),
        "dev-human-strict": generate_human(strict=True, dev=True),
        "eval-wiki": generate_wiki(),
        "eval-wiki-strict": generate_wiki(strict=True),
        "dev-wiki": generate_wiki(dev=True),
        "dev-wiki-strict": generate_wiki(strict=True, dev=True),
    }


def score_model(
    model_id: str,
    seeds: list[int],
    data_seed: int,
    limit: int | None,
    batch_size: int,
    names: tuple[str, ...],
    scrubs: Path | None = None,
) -> dict:
    """`{split: {seed: report}}` over the named splits, with `all` for every document together.

    `scrubs` also receives every scrub as one `{id, seed, output}` JSON line.
    """
    splits = {name: rows[:limit] for name, rows in build_eval_splits(data_seed).items() if name in names}
    splits["all"] = [row for rows in splits.values() for row in rows]
    tokenizer, model = load_model(model_id)
    reports = {name: {} for name in splits}
    written = []
    for seed in seeds:
        produced = generate_outputs(tokenizer, model, splits["all"], seed, batch_size=batch_size)
        outputs = {row["id"]: row["output"] for row in produced}
        if len(outputs) != len(produced):
            raise SystemExit("two eval documents share an id, so their outputs cannot be told apart")
        written += [{"id": row["id"], "seed": seed, "output": row["output"]} for row in produced]
        for name, rows in splits.items():
            reports[name][seed] = summarize(rows, {row["id"]: outputs[row["id"]] for row in rows})
    if scrubs:
        scrubs.parent.mkdir(parents=True, exist_ok=True)
        scrubs.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in written), encoding="utf-8")
    return reports


def format_summary(model_id: str, reports: dict) -> str:
    """One line per split: mean reward and leak rate over the seeds, then each seed's reward."""
    lines = [f"model {model_id}", f"{'split':<15}{'documents':>10}{'reward':>9}{'leak rate':>11}   reward per seed"]
    for name, by_seed in reports.items():
        rewards = [report["reward"] for report in by_seed.values()]
        leak = sum(report["leak"]["rate"] for report in by_seed.values()) / len(by_seed)
        documents = next(iter(by_seed.values()))["documents"]
        per_seed = "  ".join(f"{value:.4f}" for value in rewards)
        lines.append(f"{name:<15}{documents:>10}{sum(rewards) / len(rewards):>9.4f}{100 * leak:>10.2f}%   {per_seed}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub id or local path of the model to score")
    parser.add_argument("--seeds", default="0,1,2", help="sampling seeds, separated by commas")
    parser.add_argument("--data-seed", type=int, default=0, help="seed of the documents; another seed draws new ones")
    parser.add_argument("--limit", type=int, help="only the first N documents of each split")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--splits",
        default=",".join(PLANTED_SPLITS),
        help="splits to score; eval-human, eval-human-strict, dev-human and dev-human-strict are the court-case passages",
    )
    parser.add_argument("--json", type=Path, help="also write every report as JSON to this path")
    parser.add_argument("--scrubs", type=Path, help="also write every scrub as {id, seed, output} lines to this path")
    parser.add_argument("--details", action="store_true", help="also print the full report of each split and seed")
    args = parser.parse_args()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    reports = score_model(
        args.model, seeds, args.data_seed, args.limit, args.batch_size, tuple(args.splits.split(",")), args.scrubs
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"model": args.model, "reports": reports}, indent=2) + "\n", encoding="utf-8")
    if args.details:
        for name, by_seed in reports.items():
            for seed, report in by_seed.items():
                sys.stdout.write(f"== {name}, seed {seed}\n{format_report(report)}")
    sys.stdout.write(format_summary(args.model, reports))


if __name__ == "__main__":
    main()
