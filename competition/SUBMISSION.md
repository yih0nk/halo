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
400") become "someone", while public bodies, amounts and deadlines stay. Everything is in `scrubber/`, next to
Halo's code and without changes to it. The eval plants details whose every written form is known, so a leak is
found by exact matching, offline. It has three splits: template documents, documents written by a hosted model,
and documents by a second hosted model in kinds no training document has. Qwen3-4B-Instruct-2507 is trained in
one run of Halo's SFT script (LoRA) on 2,000 template and 454 model-written documents with their reference scrubs
and on 3,564 human-written court passages of the Text Anonymization Benchmark, whose references mask what the
annotators masked and every other phrase they marked that is not common.

## Result

Mean reward over the 566 eval documents, from 0 to 1: 0.6954 for the untuned model and 0.9944 for the submitted
model. One H100, public image `halo:hopper-1.3.0`, sampling seeds 0, 1 and 2 (mean of 3 repeats), temperature
0.7, top-p 0.8, 768 new tokens, batch 64, document seed 0, training seed 0. The untuned model leaks 18.3% of
planted details and the submitted model 0.16%. The submitted model's run sampled the two court splits in the same
pass.

| Split | Untuned | Submitted model |
|---|---|---|
| Template documents (300) | 0.7791 | 0.9996 |
| Model-written documents (176) | 0.6077 | 0.995 |
| Second writer, transfer (90) | 0.5879 | 0.9759 |
| All 566 documents | 0.6954 | 0.9944 |
| Court test passages, strict instruction (251) | 0.8103 | 0.8958 |
| Court test passages, standard instruction (251) | 0.6453 | 0.7243 |

## How to reproduce

```bash
python -m scrubber.run_eval --model Qwen/Qwen3-4B-Instruct-2507
```

One GPU, measured on an H100, 9 minutes. The same command with the trained model's address scores the trained
model; the address is added to the manifest when the model is public. `--splits eval-human-strict` and `--splits
eval-human` give the court rows. Training is one Modal job, SFT with `scrubber/configs/sft-strict.yaml`; the
manifest holds the command.

## What it builds on

Halo, the base model and the Text Anonymization Benchmark (NorskRegnesentral/text-anonymization-benchmark, MIT
licence): 3,564 passages of its training cases are training data, its development cases chose between models and
its test cases give the court rows. Nebius Token Factory wrote part of the data: deepseek-ai/DeepSeek-V4-Pro-0813
the model-written training and eval documents, MiniMaxAI/MiniMax-M3 the transfer eval only.

## Limits

In the three splits behind the result every private detail is planted from fixed pools into slots. The court
passages are outside the result, and there the submitted model needs the strict instruction: under the standard
one it leaves 17.5% of the identifiers the annotators marked, against 22.5% untuned; under the strict one 4.0%
against 8.5%, and still 16.1% of the marked bodies, places, nationalities and quantities. On the 92 court test
passages that share less than 20% of their five-word sequences with a training passage it leaves 6.9% against
14.4%. A 30B model given eight candidates still picks the right person from the submitted model's scrub 32.7% of
the time (99.1% from the original, chance 12.5%), and 52.1% of the time on model-written documents. The transfer
split (90 documents, 130 indirect identifiers) is the only planted one from a writer the model never saw. Offline
GRPO did not help on court passages. A paraphrase that still identifies someone can pass the matching. English
only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @yih0nk, 2026-12-03
- Rules read and accepted by: @myin25, 2026-12-09
