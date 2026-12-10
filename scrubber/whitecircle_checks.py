"""Which scrubs a White Circle judging run checks, and how its verdicts are counted."""

import json
from collections.abc import Mapping

from scrubber.documents import build_gold_output

ORIGINAL, REFERENCE = "original", "reference"


def build_checks(rows: list[dict], systems: Mapping[str, Mapping[str, str]]) -> list[dict]:
    """One check per document and system that scrubbed it, plus the text unchanged and the reference scrub."""
    checks = []
    for row in rows:
        texts = {
            ORIGINAL: row["prompt"][1]["content"],
            REFERENCE: build_gold_output(json.loads(row["answer"]), vague=True),
        }
        texts |= {system: scrubs[row["id"]] for system, scrubs in systems.items() if row["id"] in scrubs}
        for system, text in texts.items():
            checks.append(
                {"id": row["id"], "split": row["split"], "system": system, "prompt": row["prompt"], "output": text}
            )
    return checks


def find_judged(verdicts: list[dict]) -> dict[tuple[str, str], dict]:
    """The verdicts of an earlier run that hold a result, by document id and system; the rest are sent again."""
    return {(verdict["id"], verdict["system"]): verdict for verdict in verdicts if verdict["flagged"] is not None}


def build_report(verdicts: list[dict], policies: list[str]) -> dict:
    """Per system and split: scrubs judged, the share with any policy broken, and the share for each policy."""
    report: dict = {}
    for verdict in verdicts:
        for split in (verdict["split"], "all"):
            cell = report.setdefault(verdict["system"], {}).setdefault(
                split, {"judged": 0, "unjudged": 0, "flagged": 0, "by_policy": dict.fromkeys(policies, 0)}
            )
            if verdict["flagged"] is None:
                cell["unjudged"] += 1
                continue
            cell["judged"], cell["flagged"] = cell["judged"] + 1, cell["flagged"] + bool(verdict["flagged"])
            for policy in verdict["flagged"]:
                cell["by_policy"][policy] += 1
    return report
