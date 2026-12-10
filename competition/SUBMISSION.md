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
annotators masked and every other phrase they marked that is not common. Half of the court passages carry the
standard instruction and half a strict one, so the model scrubs such text under either.

## Result

Mean reward over the 566 eval documents, from 0 to 1: 0.6954 for the untuned model and 0.993 for the submitted
model. One H100, public image `halo:hopper-1.3.0`, sampling seeds 0, 1 and 2 (mean of 3 repeats), temperature
0.7, top-p 0.8, 768 new tokens, batch 64, document seed 0, training seed 0. The untuned model leaks 18.3% of
planted details and the submitted model 0.20%. The court rows are one sampling seed, seed 0 on both sides.

| Split | Untuned | Submitted model |
|---|---|---|
| Template documents (300) | 0.7791 | 0.9994 |
| Model-written documents (176) | 0.6076 | 0.9949 |
| Second writer, transfer (90) | 0.5879 | 0.9675 |
| All 566 documents | 0.6954 | 0.993 |
| Court test passages, standard instruction (251) | 0.6457 | 0.8697 |
| Court test passages, strict instruction (251) | 0.8119 | 0.8944 |

An earlier model, trained with one instruction per kind of text, scored 0.9944 on the 566 documents and 0.7243
on the court passages under the standard instruction, a mean of three seeds.

White Circle's policy check is a second judge that does not know what was planted. It read the first 40
documents of each planted split and 40 court passages under the standard instruction. It flags 1 of the
submitted model's 120 planted scrubs and none of its 40 court scrubs (untuned model: 70 of 120), and none of the
four planted scrubs in which the eval finds a description left.

## How to reproduce

```bash
python -m scrubber.run_eval --model Qwen/Qwen3-4B-Instruct-2507
```

One GPU, measured on an H100, 9 minutes. The same command with the trained model's address scores the trained
model; the address is added to the manifest when the model is public. `--splits eval-human --seeds 0` and
`--splits eval-human-strict --seeds 0` give the court rows. Training is one Modal job, SFT with
`scrubber/configs/sft-both.yaml`; the manifest holds the command.

## What it builds on

Halo, the base model and the Text Anonymization Benchmark (NorskRegnesentral/text-anonymization-benchmark, MIT
licence): 3,564 passages of its training cases are training data, its development cases chose between models and
its test cases give the court rows. Nebius Token Factory wrote part of the data: deepseek-ai/DeepSeek-V4-Pro-0813
the model-written training and eval documents, MiniMaxAI/MiniMax-M3 the transfer eval only.

## Limits

In the three splits behind the result every private detail is planted from fixed pools into slots. The court
passages are outside the result and were sampled with one seed: the submitted model leaves 6.5% of the
identifiers the annotators marked under the standard instruction and 4.0% under the strict one, and still 25.3%
and 16.6% of the marked bodies, places, nationalities and quantities. On the 207 passages a second human
annotator also marked, that annotator leaves 10.6% and the model 7.3% and 4.5%. On
the 92 court test passages that share less than 20% of their five-word sequences with a training passage the
model leaves 12.2% and 6.6%. It scores 0.0014 less on the planted documents than the earlier model trained with
one instruction per kind of text, and 0.0084 less on the transfer split. A 30B model given eight candidates
still picks the right person from the submitted model's scrub 32.5% of the time (99.1% from the original, chance
12.5%), and 52.1% of the time on model-written documents. The transfer split (90 documents, 130 indirect
identifiers) is the only planted one from a writer the model never saw. Offline GRPO did not help on court
passages. A paraphrase that still identifies someone can pass the matching. English only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @yih0nk, 2026-12-03
- Rules read and accepted by: @myin25, 2026-12-09
