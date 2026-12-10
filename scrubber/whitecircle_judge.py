"""White Circle as a second judge of scrubs, through Halo's reward scorer: `python -m scrubber.whitecircle_judge -h`."""

import argparse
import asyncio
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import API_KEY_VARIABLE, WhiteCircleScorer, require_whitecircle
from halo.rewards.terms import WhiteCircleTerm, metric_key
from scrubber.baselines import read_jsonl
from scrubber.whitecircle_checks import build_checks, build_report, find_judged

TERM_NAME = "privacy"  # the set's name in configs/whitecircle-policies.json
RATE_LIMIT_ERROR = "Rate limit exceeded"  # the note of a check the API turned away unjudged
RATE_LIMIT_PAUSE = 30  # seconds to wait after a batch in which a check was turned away
NOT_SENT = "not sent: the run's time was up"


def describe_account(region: str) -> str:
    """The account's conditions, policies and 30-day usage, read only: what Halo's policy tool would repoint or reuse."""
    with require_whitecircle().WhiteCircle(api_key=os.environ[API_KEY_VARIABLE], region=region) as client:
        conditions, policies, usage = client.conditions.list(), client.policies.list(), client.billing.usage()
    names = {policy.id: policy.name for policy in policies}
    lines = [f"{len(conditions)} conditions, {len(policies)} policies"]
    for condition in conditions:
        selected = [names.get(policy_id, policy_id) for policy_id in condition.policy_ids]
        lines.append(
            f"condition {condition.name!r}: environments {list(condition.environment_ids)}, policies {selected}"
        )
    lines += [f"policy {policy.name!r}: {policy.id}" for policy in policies]
    lines.append(f"usage: {usage.message.count} messages, {usage.total_micros} millionths of a dollar in all")
    return "\n".join(lines) + "\n"


def _read_verdict(check: dict, result, keys: dict[str, str]) -> dict:
    """One check with the ids of the policies its scrub breaks, or with the error that left it without a verdict."""
    judged = result.score is not None and all(key in result.metrics for key in keys.values())
    broken = [policy for policy, key in keys.items() if result.metrics[key]] if judged else None
    verdict = {key: check[key] for key in ("id", "split", "system")}
    return verdict | {"flagged": broken, "error": None if judged else result.error or result.detail}


async def judge(checks: list[dict], term: WhiteCircleTerm, batch: int, pause: float, minutes: float) -> list[dict]:
    """A verdict per check, `batch` at a time; one turned away for the rate limit is sent again until `minutes` are up."""
    scorer = WhiteCircleScorer(term)
    keys = {policy: metric_key(term, policy) for policy in term.policies}
    verdicts = [
        {key: check[key] for key in ("id", "split", "system")} | {"flagged": None, "error": NOT_SENT}
        for check in checks
    ]
    queue, start = deque(range(len(checks))), time.monotonic()
    try:
        while queue and time.monotonic() - start < 60 * minutes:
            taken = [queue.popleft() for _ in range(min(batch, len(queue)))]
            samples = [
                ScoringSample(
                    checks[index]["prompt"],
                    [{"role": "assistant", "content": checks[index]["output"]}],
                    final_answer=checks[index]["output"],
                )
                for index in taken
            ]
            for index, result in zip(taken, await scorer.score(samples), strict=True):
                verdicts[index] = _read_verdict(checks[index], result, keys)
            turned_away = [index for index in taken if RATE_LIMIT_ERROR in (verdicts[index]["error"] or "")]
            queue.extend(turned_away)
            judged = sum(verdicts[index]["flagged"] is not None for index in taken)
            sys.stdout.write(
                f"{time.monotonic() - start:6.0f} s  {judged} judged, {len(turned_away)} turned away, "
                f"{len(taken) - judged - len(turned_away)} failed, {len(queue)} to go\n"
            )
            sys.stdout.flush()
            if queue:
                await asyncio.sleep(RATE_LIMIT_PAUSE if turned_away else pause)
    finally:
        await scorer.aclose()
    return verdicts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="us")
    parser.add_argument("--describe", action="store_true", help="only list the account's conditions and policies")
    parser.add_argument("--data", type=Path, nargs="+", help="documents JSONL from scrubber.generate")
    parser.add_argument("--systems", type=Path, help="JSON: {system: {document id: scrubbed text}}")
    parser.add_argument("--environment-id", help="White Circle environment the policies are attached to")
    parser.add_argument("--policies", help="policy ids, separated by commas")
    parser.add_argument("--max-checks", type=int, help="refuse to send more checks than this")
    parser.add_argument("--resume", type=Path, help="an earlier report: its judged checks are kept and not sent again")
    parser.add_argument("--concurrency", type=int, default=2, help="checks in flight at once")
    parser.add_argument("--batch", type=int, default=4, help="checks sent before each pause")
    parser.add_argument("--pause", type=float, default=10, help="seconds between batches")
    parser.add_argument("--minutes", type=float, default=30, help="stop sending after this long and write the report")
    parser.add_argument("--limit", type=int, help="only the first N documents of each data file")
    parser.add_argument("--out", type=Path, help="JSON to write: the report and every verdict")
    args = parser.parse_args()
    if args.describe:
        sys.stdout.write(describe_account(args.region))
        return
    required = ("data", "systems", "environment_id", "policies", "max_checks", "out")
    if missing := [name for name in required if getattr(args, name) is None]:
        parser.error(f"a judging run needs {', '.join('--' + name.replace('_', '-') for name in missing)}")
    rows = [row for path in args.data for row in read_jsonl(path)[: args.limit]]
    checks = build_checks(rows, json.loads(args.systems.read_text(encoding="utf-8")))
    earlier = json.loads(args.resume.read_text(encoding="utf-8"))["verdicts"] if args.resume else []
    judged = find_judged(earlier)
    pending = [check for check in checks if (check["id"], check["system"]) not in judged]
    if len(pending) > args.max_checks:
        raise SystemExit(f"{len(pending)} checks would be sent, over --max-checks {args.max_checks}; nothing was sent")
    policies = args.policies.split(",")
    term = WhiteCircleTerm(
        name=TERM_NAME,
        environment_id=args.environment_id,
        policies=policies,
        region=args.region,
        max_concurrency=args.concurrency,
    )
    sent = iter(asyncio.run(judge(pending, term, args.batch, args.pause, args.minutes)))
    verdicts = [judged.get((check["id"], check["system"])) or next(sent) for check in checks]
    report = {
        "checks": len(checks),
        "policies": policies,
        "report": build_report(verdicts, policies),
        "verdicts": verdicts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for system, by_split in report["report"].items():
        cells = "  ".join(f"{split} {cell['flagged']}/{cell['judged']}" for split, cell in by_split.items())
        sys.stdout.write(f"{system:<12}{cells}\n")
    left = sum(verdict["flagged"] is None for verdict in verdicts)
    sys.stdout.write(
        f"{len(checks)} checks, {len(checks) - len(pending)} kept from before; {left} without a verdict\n"
    )


if __name__ == "__main__":
    main()
