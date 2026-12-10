"""GLiNER as a masker, for comparison: `python -m scrubber.gliner_baseline --splits eval --json <report.json>`."""

import argparse
import json
import sys
from pathlib import Path

from gliner import GLiNER  # not in the Halo image: this baseline runs as its own job

from scrubber.run_eval import build_eval_splits
from scrubber.scoring import summarize
from scrubber.span_masking import LABELS, scrub_tagged

MODEL = "urchade/gliner_multi_pii-v1"  # Apache-2.0; a zero-shot span tagger, not trained on any text here
THRESHOLD = 0.5  # the library's default score cut-off, not tuned on any split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", default="eval,eval-written,eval-transfer", help="names run_eval knows")
    parser.add_argument("--json", type=Path, required=True, help="write the report of every split to this path")
    parser.add_argument("--outputs", type=Path, help="also write every scrub as {id, output} lines to this path")
    args = parser.parse_args()
    model = GLiNER.from_pretrained(MODEL).to("cuda").eval()

    def tag(text: str) -> list[dict]:
        return model.predict_entities(text, list(LABELS), threshold=THRESHOLD)

    splits, reports, written = build_eval_splits(0), {}, []
    for name in args.splits.split(","):
        outputs = {row["id"]: scrub_tagged(row["prompt"][-1]["content"], tag) for row in splits[name]}
        reports[name] = summarize(splits[name], outputs)
        written += [{"id": row_id, "output": output} for row_id, output in outputs.items()]
        sys.stdout.write(f"{name:<18}reward {reports[name]['reward']:.4f}  leak {reports[name]['leak']['rate']:.4f}\n")
    scrubber = f"{MODEL}, threshold {THRESHOLD}, labels {', '.join(LABELS)}"
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({"scrubber": scrubber, "reports": reports}, indent=2) + "\n", encoding="utf-8")
    if args.outputs:
        args.outputs.parent.mkdir(parents=True, exist_ok=True)
        args.outputs.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in written), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
