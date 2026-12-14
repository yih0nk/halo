# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: modal, nebius, openrouter, white-circle
- Team lead: @yih0nk
- Branch of the public fork that holds the final code: work
- Writeup: https://yihanhon-halo-scrubber.static.hf.space
- Post on X, with the launch video: https://x.com/yihanhon/status/2132369827331465397

## What changed and why

A privacy scrubber. The model rewrites a document so that names, contacts, dates, addresses and account numbers
become consistent placeholders such as `[PERSON_1]`, and indirect identifiers ("the only farrier in a village of
400") become "someone", while public bodies, amounts and deadlines stay. Everything is in `scrubber/`, next to
Halo's code and without changes to it. The eval plants details whose every written form is known, so a leak is
found by exact matching, offline, and it adds human-written court passages of the Text Anonymization Benchmark,
scored against the annotators' masks.

Qwen3-4B-Instruct-2507 is trained in one run of Halo's SFT script (LoRA) on
2,000 template and 454 model-written documents with their reference scrubs and on 3,564 court passages. Half of
the passages carry the standard instruction and half a strict one, so the model scrubs such text under either.
The strict references mask what the annotators masked, every other phrase they marked that is not common, and
the words that describe a person (relatives, jobs, health, sentences) as DeepSeek-V4.1-Flash marked them.

## Result

Mean reward from 0 to 1 over the 592 texts least like the training documents: 90 documents from a writer the
training data never used and 251 court test passages under each instruction. The untuned model scores 0.7079
and leaves 16.6% of the details; the submitted model scores 0.8946 and leaves 4.1%. Conditions: one H100, public
image `halo:hopper-1.3.0`, sampling seeds 0, 1 and 2 (mean of 3 repeats), temperature 0.7, top-p 0.8, 768 new
tokens, batch 64, document seed 0, training seed 0.

| Split | Untuned | Submitted model |
|---|---|---|
| Second writer, transfer (90) | 0.5894 | 0.9686 |
| Court test passages, standard instruction (251) | 0.6491 | 0.8657 |
| Court test passages, strict instruction (251) | 0.8092 | 0.8968 |
| All 592 texts | 0.7079 | 0.8946 |
| Planted documents, all 566 (command without `--splits`) | 0.6954 | 0.992 |

On the 566 planted documents the untuned model leaks 18.3% of the details and the submitted model 0.22%. The
first submission was the same recipe without the marked person words. It scored 0.993 on the planted documents.
On the court test passages run alone it scored 0.8646 and 0.8952, the submitted model 0.8662 and 0.8952. Under
the strict instruction the submitted model leaves 2.9% of the identifiers, the first submission 4.0%.

## How to reproduce

```bash
python -m scrubber.run_eval --model Qwen/Qwen3-4B-Instruct-2507 --splits eval-transfer,eval-human,eval-human-strict
```

One GPU, measured on an H100, 9 minutes for the untuned model and 13 for the trained one. The same command with
the trained model's address scores the trained model: `yihanhon/halo-scrubber-4b` on Hugging Face, private until
the final submission. Without `--splits` it scores the 566 planted documents. Training is one Modal job, SFT with
`scrubber/configs/sft-court.yaml`; the manifest holds the command.

## What it builds on

Halo, the base model and the Text Anonymization Benchmark (NorskRegnesentral/text-anonymization-benchmark, MIT
licence): 3,564 passages of its training cases are training data, its development cases chose between models and
its test cases give the court rows. Nebius Token Factory made part of the data: deepseek-ai/DeepSeek-V4-Pro-0813
wrote the model-written training and eval documents, MiniMaxAI/MiniMax-M3 the transfer eval only, and
deepseek-ai/DeepSeek-V4.1-Flash-1017 marked the person words in the strict court training passages.

## Limits

The 90 transfer documents follow the same instructions and slot layout as the training ones, and the court
passages are one kind of human-written text, judgments of one court. There the submitted model leaves 6.6% of the
identifiers the annotators marked under the standard instruction and 2.9% under the strict one, and still 24.3%
and 11.5% of the marked bodies, places, nationalities, quantities and descriptions of a person. On the 92 court
test passages that share less than 20% of their five-word sequences with a training passage it leaves 11.9% and
4.4%. Under the strict instruction it keeps 94.6% of the text, against 95.9% for the first submission.

A 30B model
given eight candidates still picks the right person from its scrub 33.2% of the time (99.1% from the original,
chance 12.5%), and 52.8% of the time on model-written documents. Offline GRPO did not help on court passages. A
paraphrase that still identifies someone can pass the matching. The second-annotator comparison, the usefulness
test and White Circle's policy check ran on the first submission. English only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @yih0nk, 2026-12-03
- Rules read and accepted by: @myin25, 2026-12-09
