"""Runs a model over documents and writes its scrubs to a JSONL file; `--help` lists the flags."""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scrubber.baselines import read_jsonl


def generate_outputs(
    model_id: str,
    rows: list[dict],
    seed: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    batch_size: int,
) -> list[dict]:
    """One `{id, output}` per row, sampled with the given seed; temperature 0 decodes greedily."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
    sampling = {"do_sample": False}
    if temperature > 0:
        sampling = {"do_sample": True, "temperature": temperature, "top_p": top_p}
    torch.manual_seed(seed)
    outputs = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True) for row in batch
        ]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            generated = model.generate(**encoded, max_new_tokens=max_new_tokens, **sampling)
        texts = tokenizer.batch_decode(generated[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        outputs += [{"id": row["id"], "output": text.strip()} for row, text in zip(batch, texts, strict=True)]
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub id or local path of the model to run")
    parser.add_argument("--data", type=Path, required=True, help="documents JSONL written by scrubber.generate")
    parser.add_argument("--out", type=Path, required=True, help="outputs JSONL to write: one {id, output} per line")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7, help="0 decodes greedily")
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="only the first N documents")
    args = parser.parse_args()
    rows = read_jsonl(args.data)[: args.limit]
    outputs = generate_outputs(
        args.model, rows, args.seed, args.temperature, args.top_p, args.max_new_tokens, args.batch_size
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in outputs), encoding="utf-8")
    sys.stdout.write(f"wrote {len(outputs)} outputs to {args.out}\n")


if __name__ == "__main__":
    main()
