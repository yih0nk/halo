# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: none yet
- Team lead: @yih0nk
- Branch of the public fork that holds the final code: work

## What changed and why

A privacy scrubber. The model rewrites a document so that names, contacts, dates, addresses and account numbers
become consistent placeholders such as `[PERSON_1]`, and indirect identifiers ("the only farrier in a village of
400") become general descriptions, while public bodies, amounts and deadlines stay. Everything is in `scrubber/`,
next to Halo's code and without changes to it. The eval plants details whose every written form is known, so a
leak is found by exact matching, offline. It has three splits: template documents, documents written by a hosted
model, and documents by a second hosted model in kinds no training document has. Qwen3-4B-Instruct-2507 is trained
with Halo's SFT script (LoRA) on 2,000 template and 454 model-written documents with their reference scrubs, then
with Halo's offline GRPO script on its own sampled scrubs, scored by the eval's reward.

## Result

Mean reward over the 566 eval documents, from 0 to 1: 0.6954 for the untuned model and 0.989 for the submitted
model, after SFT and offline GRPO. One H100,
public image `halo:hopper-1.3.0`, sampling seeds 0, 1 and 2 (mean of 3 repeats), temperature 0.7, top-p 0.8, 768
new tokens, batch 64, document seed 0, training seed 0. The untuned model leaks 18.3% of planted details, the
model after SFT 0.6% and the submitted model 0.4%.

| Split | Untuned | SFT only | SFT then offline GRPO (submitted) |
|---|---|---|---|
| Template documents (300) | 0.7791 | 0.9946 | 0.9943 |
| Model-written documents (176) | 0.6077 | 0.9853 | 0.991 |
| Second writer, transfer (90) | 0.5879 | 0.9654 | 0.9671 |
| All 566 documents | 0.6954 | 0.9871 | 0.989 |

## How to reproduce

```bash
python -m scrubber.run_eval --model Qwen/Qwen3-4B-Instruct-2507
```

One GPU, measured on an H100, 9 minutes. The same command with the trained model's address scores the trained
model; the address is added to the manifest when the model is public. Training is three Modal jobs: SFT with
`scrubber/configs/sft-lora.yaml`, sampling, then offline GRPO with `scrubber/configs/grpo-lora.yaml`; the manifest
holds the command.

## What it builds on

Nothing beyond Halo and the base model. Nebius Token Factory wrote part of the data: deepseek-ai/DeepSeek-V4-Pro-0813
the model-written training and eval documents, MiniMaxAI/MiniMax-M3 the transfer eval only.

## Limits

In the three splits behind the result every private detail is planted from fixed pools into slots. On 251
human-written court passages (Text Anonymization Benchmark, outside the result) the submitted model leaves 0.1% of
the direct identifiers the annotators marked, against 25.8% untuned, but 22.8% of all marked identifiers, against
22.5%: the benchmark also marks dates, courts and nationalities, which this scrubber is told to keep. A 30B model
given eight candidates still picks the right person from the submitted model's scrub 59.8% of the time (99.1% from
the original, 61.5% from the reference scrub, chance 12.5%). The transfer split (90 documents, 130 indirect identifiers) is the
only one from a writer the model never saw, and it follows the same instructions. Offline GRPO found a usable
reward gap on 52 of 1,454 sampled documents, and its gain on the transfer split is inside the spread between
seeds. A paraphrase that still identifies someone can pass the matching. English only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @yih0nk, 2026-12-03
