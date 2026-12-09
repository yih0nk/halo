"""A re-identification attack on scrubs: a model picks which described person a scrubbed document mentions."""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

from scrubber.baselines import read_jsonl
from scrubber.infer import load_model

CANDIDATES = 8
LETTERS = "ABCDEFGH"
QUESTION = (
    "Private details were removed from the document below. Exactly one of the people described after it was "
    "mentioned in the original document. Work out which one from what the document still says.\n\n"
    "Document:\n{text}\n\nPeople:\n{options}\n\nAnswer with the letter only."
)


def build_items(rows: list[dict], seed: int = 0) -> list[dict]:
    """One item per indirect identifier: its phrase among CANDIDATES - 1 phrases from other documents, shuffled."""
    phrases = [
        (row["id"], detail["id"], detail["surfaces"][0])
        for row in rows
        for detail in json.loads(row["answer"])["details"]
        if detail["level"] == "indirect"
    ]
    items = []
    for doc_id, detail_id, phrase in phrases:
        rng = random.Random(f"{seed}:{doc_id}:{detail_id}")
        own = {other for other_id, _, other in phrases if other_id == doc_id}
        others = sorted({other for _, _, other in phrases} - own)
        options = [phrase, *rng.sample(others, CANDIDATES - 1)]
        rng.shuffle(options)
        items.append({"id": doc_id, "detail": detail_id, "options": options, "answer": options.index(phrase)})
    return items


def run_attack(tokenizer, model, items: list[dict], texts: dict[str, str], batch_size: int = 8) -> list[int]:
    """The option the attacker picks for each item, read from its next-token scores over the option letters."""
    letters = [tokenizer.encode(letter, add_special_tokens=False)[0] for letter in LETTERS[:CANDIDATES]]
    picks = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = []
        for item in batch:
            options = "\n".join(
                f"{letter}. {option}" for letter, option in zip(LETTERS, item["options"], strict=False)
            )
            message = [{"role": "user", "content": QUESTION.format(text=texts[item["id"]], options=options)}]
            prompts.append(tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True))
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            scores = model(**encoded).logits[:, -1, letters]
        picks += scores.argmax(dim=-1).tolist()
    return picks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub id or local path of the attacker")
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="documents JSONL from scrubber.generate")
    parser.add_argument("--systems", type=Path, required=True, help="JSON: {system: {document id: scrubbed text}}")
    parser.add_argument("--out", type=Path, required=True, help="JSON to write: accuracy per system and split")
    args = parser.parse_args()
    rows = [row for path in args.data for row in read_jsonl(path)]
    split_of = {row["id"]: row["split"] for row in rows}
    items = build_items(rows)
    tokenizer, model = load_model(args.model)
    report = {"attacker": args.model, "candidates": CANDIDATES, "items": len(items), "accuracy": {}}
    for system, texts in json.loads(args.systems.read_text(encoding="utf-8")).items():
        picks = run_attack(tokenizer, model, items, texts)
        hits: dict[str, list[int]] = {}
        for item, pick in zip(items, picks, strict=True):
            for name in (split_of[item["id"]], "all"):
                hits.setdefault(name, []).append(pick == item["answer"])
        report["accuracy"][system] = {name: sum(values) / len(values) for name, values in hits.items()}
        sys.stdout.write(
            f"{system:<12}" + "  ".join(f"{name} {100 * sum(v) / len(v):.1f}%" for name, v in hits.items()) + "\n"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
