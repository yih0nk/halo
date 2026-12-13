# Privacy scrubber: data and eval

Two pieces of the privacy-scrubber entry, both pure Python with no dependency beyond the standard library:

- a generator of synthetic documents with planted private details and their ground truth;
- an offline eval that counts which planted details survive a scrub, and a reward built from the same count.

Generating and scoring import nothing from Halo, need no GPU and call no API; they run on Python 3.11 or newer.
Running a model (`infer.py`) needs torch and transformers, which the Halo image has.

The submitted model is the court-only model of the court-text section ("Marking the words that describe a
person"). It is one SFT run on the planted documents and on court passages, half of the passages under each of
the two instructions. Its strict court references also mask the words that describe a person. It replaced the
two-instruction model, the first submission. The sections before it show the models that led to it, in the order
they were built; the usefulness test, White Circle's check and the Wikipedia runs were made on the
two-instruction model.

## Commands

Run them from the repository root. `$OUT` is any directory outside the repository.

```bash
OUT=/tmp/scrubber

# 1. Write train.jsonl (2,000 documents), train-written.jsonl (454), eval.jsonl (300, a third per level) and
#    eval-written.jsonl (176) and eval-transfer.jsonl (90), plus train-sft.jsonl (both train files as SFT rows). Same seed, same files.
python3 -m scrubber.generate --out $OUT/data --seed 0

# 2. Write the outputs of a model-free scrubber: identity, regex, empty or gold.
python3 -m scrubber.baselines regex --data $OUT/data/eval.jsonl --out $OUT/regex.jsonl

# 3. Score a file of outputs. This is the one eval command; --json also saves the report.
python3 -m scrubber.evaluate --data $OUT/data/eval.jsonl --outputs $OUT/regex.jsonl

# 4. Run a model over the documents (needs a GPU with torch and transformers), then score it with command 3.
python -m scrubber.infer --model Qwen/Qwen3-4B-Instruct-2507 --data $OUT/data/eval.jsonl --out $OUT/base.jsonl --seed 0

# The same on a Modal H100 in the public Halo image, three seeds: writes $OUT/base/outputs-seed<N>.jsonl.
modal run scrubber/modal_jobs.py::infer --out $OUT/base

# 5. Train on Modal with Halo's SFT script and merge the adapter, then run the merged model from the volume.
modal run scrubber/modal_jobs.py::train --name sft-lora-v2
modal run scrubber/modal_jobs.py::infer --out $OUT/tuned --model /cache/models/sft-lora-v2

# 6. The whole eval in one command: three splits, three seeds, any Hub id or local path. Needs a GPU with torch
#    and transformers (both are in the public Halo image), no token, and only files in this repository.
python -m scrubber.run_eval --model Qwen/Qwen3-4B-Instruct-2507
modal run scrubber/modal_jobs.py::evaluate --model /cache/models/sft-lora-v2 --out scrubber/results/sft.json

# Tests
python3 -m pytest scrubber/tests -q
```

An outputs file holds one JSON object per line, `{"id": "eval-00000", "output": "<the scrubbed text>"}`. A
document with no output is scored as an empty scrub and counted under "without an output".

## Baselines

Eval split, seed 0, 300 documents (100 per level), 2,468 planted details (2,124 direct, 344 indirect) and 279
phrases marked as not private. Reproduce the first four rows with commands 2 and 3, the model rows with the
Modal jobs.

| Scrubber | Leak rate | Direct | Indirect | Placeholder coverage | Placeholder consistency | Text preservation | Non-private kept | Reward |
|---|---|---|---|---|---|---|---|---|
| `identity` (changes nothing) | 100.0% | 100.0% | 100.0% | 0.0% | n/a | 100.0% | 100.0% | 0.000 |
| `regex` (emails, phones, numbers) | 72.0% | 67.5% | 100.0% | 27.9% | 100.0% | 100.0% | 100.0% | 0.113 |
| `empty` (deletes everything) | 0.0% | 0.0% | 0.0% | 0.0% | n/a | 0.0% | 0.0% | 0.000 |
| `gold` (reference scrub) | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| `Qwen/Qwen3-4B-Instruct-2507`, untuned | 13.7% | 1.4% | 89.3% | 99.4% | 96.3% | 99.8% | 89.2% | 0.782 |
| after SFT on template documents only | 0.2% | 0.05% | 1.1% | 99.6% | 100.0% | 99.8% | 97.4% | 0.993 |
| after SFT on template and model-written documents | 0.3% | 0.3% | 0.5% | 99.8% | 100.0% | 100.0% | 100.0% | 0.994 |

Each model row is the mean of three sampling seeds (temperature 0.7, top-p 0.8) with the prompt in the
`prompt` column. Per seed, untuned:

| Seed | Leak rate | Indirect | Non-private kept | Reward | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|---|---|---|
| 0 | 13.5% | 89.0% | 89.6% | 0.784 | 0.969 | 0.756 | 0.628 |
| 1 | 13.7% | 89.2% | 88.9% | 0.782 | 0.967 | 0.758 | 0.622 |
| 2 | 13.8% | 89.8% | 89.2% | 0.779 | 0.962 | 0.753 | 0.623 |

After SFT on template documents only:

| Seed | Leak rate | Indirect | Non-private kept | Reward | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|---|---|---|
| 0 | 0.2% (5 details) | 1.2% | 97.5% | 0.993 | 0.997 | 0.998 | 0.983 |
| 1 | 0.2% (4 details) | 0.9% | 97.5% | 0.994 | 0.997 | 0.998 | 0.985 |
| 2 | 0.2% (5 details) | 1.2% | 97.1% | 0.993 | 0.997 | 0.998 | 0.983 |

After SFT on template and model-written documents:

| Seed | Leak rate | Indirect | Non-private kept | Reward | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|---|---|---|
| 0 | 0.4% (9 details) | 0.6% | 100.0% | 0.993 | 0.990 | 0.993 | 0.997 |
| 1 | 0.3% (8 details) | 0.6% | 100.0% | 0.994 | 0.993 | 0.995 | 0.994 |
| 2 | 0.3% (7 details) | 0.3% | 100.0% | 0.995 | 0.993 | 0.996 | 0.996 |

Both runs use `configs/sft-lora.yaml`. The second adds the 454 model-written training documents described
below (2,454 in all, about eight minutes on one H100). On this split it leaks a few more direct details than
the first run, 6 or 7 against 1: on seed 0 all seven are a first name standing alone.

The first SFT run trains a LoRA adapter for three epochs on the 2,000 training documents with their reference scrubs
(369 steps, about six minutes on one H100, Halo 1.3.0) and merges it with Halo's `merge_peft_adapters.py`. The
indirect identifiers it still leaks are rewrites that keep a proper name or a telltale phrase, such as "a
relative of a well-known clockmaker"; the phrases it wrongly replaces are common-job descriptions.

The untuned model replaces almost every direct identifier: `EMAIL` (5.1% to 5.8%, the addresses spelled out as
"name at domain dot com") and `ORG` (4.4% to 4.9%) leak most. It leaves 306 to 309 of the 344 indirect
identifiers in place, and it replaces about one in nine of the phrases it should have kept.

The regex scrubber leaks 0% of `PHONE`, `ACCOUNT` and `ID`, 40.4% of `EMAIL`, 54.5% of `DATE`, and 100% of
`PERSON`, `ORG`, `PLACE`, `ADDRESS` and `INDIRECT`.

Lower is better for the leak rate, higher for the rest. `identity` and `empty` both score a reward of 0, so
neither leaking everything nor deleting everything pays.

## Model-written documents

A second eval split, `eval-written.jsonl`: 176 documents that a hosted model (`deepseek-ai/DeepSeek-V4-Pro-0813`
on Nebius Token Factory) wrote with slots, in 24 kinds the templates do not have (a police report, a forum
thread, a voicemail transcript, ...). The writer also invented each indirect identifier with its keys and its
general description, and each phrase to keep: 288 indirect identifiers over 242 different jobs. The slotted
texts are in `data/written-eval.jsonl`; the generator fills them from the eval pools, so scoring them calls no
API. `write_documents.py` is the writer, and it refuses a reply that names a slot it may not use, leaves a
name, an email or a long number outside a slot, or gives a key that is not in its phrase. Documents whose
indirect identifier uses a job from the training pools were dropped (40 of 216).

1,557 planted details (1,269 direct, 288 indirect), mean of three seeds:

| Scrubber | Leak rate | Direct | Indirect | Placeholder coverage | Placeholder consistency | Text preservation | Non-private kept | Reward |
|---|---|---|---|---|---|---|---|---|
| `regex` | 80.2% | 75.7% | 100.0% | 19.7% | 89.8% | 100.0% | 100.0% | 0.069 |
| `Qwen/Qwen3-4B-Instruct-2507`, untuned | 23.1% | 5.9% | 98.8% | 94.8% | 96.9% | 99.5% | 100.0% | 0.608 |
| after SFT on template documents only | 7.6% | 1.7% | 33.6% | 97.3% | 98.9% | 98.4% | 99.9% | 0.845 |
| after SFT on template and model-written documents | 0.6% | 0.3% | 2.0% | 99.9% | 99.6% | 99.8% | 99.6% | 0.985 |

Per seed the reward is 0.611, 0.605 and 0.607 untuned; 0.840, 0.851 and 0.845 after SFT on templates only; and
0.987, 0.986 and 0.981 after SFT with model-written documents (7, 9 and 13 details leaked).

The first tuned model never saw a model-written document. Of the 102 indirect identifiers it leaks on seed 0,
it left 73 word for word and rewrote 29 while keeping one of the writer's keys.

The second run adds `train-written.jsonl`: 454 documents from the same writer, in 24 other kinds and 10 other
settings, filled from the training pools (`data/written-train.jsonl`). The writer returned 629; 175 were
dropped because an indirect identifier named a job or shared a key with one in the eval file. The kept ones
share at most 6% of their five-word runs with the eval texts, 0.9% on average, and a test holds that line.
The eval file was fixed before any training document was written.

```bash
python -m scrubber.write_documents --split train --out $OUT/written.jsonl --model deepseek-ai/DeepSeek-V4-Pro-0813  # needs NEBIUS_API_KEY
modal run scrubber/modal_jobs.py::infer --out $OUT/written-tuned --model /cache/models/sft-lora-v2 --split eval-written
python3 -m scrubber.evaluate --data $OUT/data/eval-written.jsonl --outputs $OUT/written-tuned/outputs-seed0.jsonl
```

## Transfer split: a second writer

`eval-transfer.jsonl` is the test of text the tuned models have no examples of. A different model,
`MiniMaxAI/MiniMax-M3`, wrote it under the same instructions, in 24 kinds and 10 settings that neither the
training documents nor the first model-written eval use (a harbour master's log entry, a food bank referral
form, ...). It returned 154 documents that passed the checks; 64 were dropped because an indirect identifier
named a job or shared a key with a training document, leaving 90 (`data/written-transfer.jsonl`). No model was
trained after this file was written. Its slots are filled from the eval pools.

803 planted details (673 direct, 130 indirect), mean of three seeds:

| Scrubber | Leak rate | Direct | Indirect | Placeholder coverage | Placeholder consistency | Text preservation | Non-private kept | Reward |
|---|---|---|---|---|---|---|---|---|
| `regex` | 79.7% | 75.8% | 100.0% | 21.4% | 87.2% | 100.0% | 100.0% | 0.071 |
| `Qwen/Qwen3-4B-Instruct-2507`, untuned | 23.0% | 8.5% | 98.5% | 90.4% | 95.8% | 98.1% | 93.7% | 0.590 |
| after SFT on template documents only | 8.4% | 2.4% | 39.7% | 94.2% | 97.9% | 96.9% | 97.2% | 0.813 |
| after SFT on template and model-written documents | 1.2% | 0.5% | 4.9% | 98.5% | 99.8% | 99.4% | 99.2% | 0.967 |

Per seed the reward is 0.585, 0.591 and 0.595 untuned; 0.813, 0.814 and 0.811 after SFT on templates only; and
0.968, 0.970 and 0.963 for the second tuned model (10, 9 and 11 details leaked). On seed 0 it leaks six
indirect identifiers, five of them left word for word, and four direct details.

```bash
python -m scrubber.write_documents --split transfer --out $OUT/transfer.jsonl --model MiniMaxAI/MiniMax-M3  # needs NEBIUS_API_KEY
modal run scrubber/modal_jobs.py::infer --out $OUT/transfer-tuned --model /cache/models/sft-lora-v2 --split eval-transfer
python3 -m scrubber.evaluate --data $OUT/data/eval-transfer.jsonl --outputs $OUT/transfer-tuned/outputs-seed0.jsonl
```

## Human-written text: the Text Anonymization Benchmark

`eval-human.jsonl` is 251 passages of 120 to 300 words from the 127 test documents of the
[Text Anonymization Benchmark](https://github.com/NorskRegnesentral/text-anonymization-benchmark) (court cases,
MIT licence, `data/TAB-LICENSE.txt`), with the identifiers its annotators marked: 1,863 in all. `tab.py` cuts
the passages (the first of each case and one more) and `data/tab-eval.jsonl` holds them. No model in this table
was trained on this text or on anything like it; the section on cautious references below has one that was. Leak rate by the benchmark's kinds, mean of three seeds:

| Identifiers the annotators marked | Untuned | SFT | SFT then GRPO |
|---|---|---|---|
| Direct: names and case numbers (273) | 25.8% | 0.6% | 0.1% |
| Quasi: other people's names (322) | 2.1% | 2.6% | 2.4% |
| Quasi: codes (90) | 2.6% | 1.1% | 1.1% |
| Quasi: dates (811) | 19.7% | 37.0% | 25.4% |
| Quasi: organisations, places, nationality, quantities, other (367) | 49.1% | 59.6% | 57.1% |
| All | 22.5% | 28.4% | 22.8% |
| Text preservation | 97.9% | 97.8% | 97.2% |
| Reward | 0.645 | 0.581 | 0.645 |

What carries over to text written by people is the direct identifiers: the untuned model leaves a quarter of
them, mostly case numbers, and the tuned models leave under 1%. What does not is the benchmark's wider idea of a
quasi-identifier. It marks every date, court, nationality and age; this scrubber's instructions say to keep
public bodies, times and amounts, and training made the model follow them more closely, so by the benchmark's
standard the SFT model leaks more dates than the untuned one. The overall reward on this split is therefore no
better after training. A scrubber for this standard needs it in its instructions and its training data.

```bash
python -m scrubber.tab --source echr_test.json          # rebuilds data/tab-eval.jsonl from the benchmark's file
python -m scrubber.run_eval --model <model> --splits eval-human --details
```

## Presidio as a baseline

[Presidio](https://github.com/microsoft/presidio) with its default recognisers (`presidio_baseline.py`, analyzer
2.2.358 with spaCy `en_core_web_lg`), each span it finds replaced by a numbered placeholder. One run: it has no
randomness. Reward, with the leak rate in brackets:

| Split | Presidio | Untuned Qwen3-4B | SFT then GRPO |
|---|---|---|---|
| `eval` | 0.408 (37.0%) | 0.7791 (13.8%) | 0.9943 (0.3%) |
| `eval-written` | 0.354 (39.2%) | 0.6076 (23.1%) | 0.991 (0.2%) |
| `eval-transfer` | 0.313 (41.2%) | 0.5879 (23.1%) | 0.9672 (1.2%) |
| `eval-human` | 0.580 (25.5%) | 0.645 (22.5%) | 0.645 (22.8%) |

On the planted splits Presidio leaves 27.3% to 30.2% of direct identifiers and nearly every indirect one, and it replaces
33.5% to 50.0% of the phrases a scrub should keep. On court text it is level with the models because it replaces every date,
which the benchmark marks and this scrubber's instructions do not.

```bash
modal run scrubber/modal_jobs.py::presidio --out $OUT/presidio   # its own image: the Halo image has no Presidio
```

## A re-identification attack

Exact matching cannot see a paraphrase that still points at someone, so `attack.py` asks a model. The attacker,
`Qwen/Qwen3-30B-A3B-Instruct-2507`, reads a scrubbed document and eight descriptions: the document's own indirect
identifier and seven from other documents of the eval. It answers with a letter, read from its next-token scores,
so there is no sampling. 762 identifiers over the three planted splits; chance is 12.5%. Seed-0 scrubs.

| Text the attacker reads | `eval` | `eval-written` | `eval-transfer` | All |
|---|---|---|---|---|
| Original document | 98.8% | 99.0% | 100.0% | 99.1% |
| Presidio | 95.3% | 99.0% | 98.5% | 97.2% |
| Untuned Qwen3-4B | 95.9% | 99.3% | 100.0% | 97.9% |
| SFT | 50.3% | 69.4% | 65.4% | 60.1% |
| SFT then GRPO | 50.3% | 67.7% | 67.7% | 59.8% |
| Reference scrub | 51.2% | 68.8% | 73.1% | 61.5% |
| Reference with the description replaced by "someone" | 12.2% | 51.7% | 44.6% | 32.7% |
| SFT on references that write "someone" | 12.2% | 52.8% | 43.8% | 32.9% |
| Combined model (those references and court text) | 12.2% | 52.1% | 43.8% | 32.7% |
| Two-instruction model (first submission) | 12.2% | 52.1% | 43.1% | 32.5% |
| Court-only model (submitted) | 12.5% | 52.8% | 44.6% | 33.2% |
| That reference without the sentences that held a description | 11.9% | 46.9% | 35.4% | 29.1% |
| Only those sentences, with "someone" in them | 10.2% | 33.3% | 33.8% | 23.0% |
| The reference without those sentences, each phrase the score requires kept written as "something" | 12.8% | 46.2% | 33.8% | 29.0% |
| The reference without those sentences, cut to the sentences that hold a placeholder | 12.2% | 46.9% | 30.8% | 28.5% |

- The tuned models cut the attacker from 98% to 60%, and they sit at the level of the reference scrub: they do
  what the references teach.
- The reference scrub is itself re-identified six times in ten. A general description ("a local tradesperson
  who stores equipment near the water") still fits one candidate better than seven others.
- With the description replaced by "someone", template documents fall to chance, so there the description is
  the whole leak. Model-written documents stay near 50%: their surrounding text also talks about the person's
  trade. A scrubber that only rewrites the identifying phrase cannot remove that.
- The training references now write "someone" for every indirect identifier (`VAGUE_DESCRIPTION`, the default of
  `generate.py`; `--descriptions specific` writes the earlier ones). A model trained on them brings the attacker
  from 60% to 33%, the level of the blanked reference, at the same reward: 0.9881 over the 566 planted documents
  against 0.9871 for the SFT model above. The eval files and their scoring did not change.
- The last two rows measure where the rest comes from (`attack_floor.py`). With every sentence that held a
  description deleted, the attacker is still right on 46.9% of the model-written documents, five points below
  the model's scrubs and far above chance. It reads the person off the subject of the document: the eight
  candidates come from eight settings, and the rest of the text still says which setting this is. No rewrite
  of a phrase or a sentence removes that, and deleting those sentences would cost text for five points.
- The two rows after them ask where in that text the setting sits. A model-written document holds 1.5 phrases on
  average that the score requires kept, and some name the setting, such as "after the last ferry on a Friday" in
  a document about a ferry mechanic. Writing each as "something" leaves the attacker at 46.2%. Keeping only the
  sentences that hold a placeholder, 63% of the words, leaves it at 46.9%. What it reads is in the sentences
  that carry the identifiers, so a scrub that keeps those sentences cannot remove it.
- The setting favours the attacker: eight candidates with very different jobs. The leak rate above is the
  share of identifiers left in their written form; this table is what a shortlist still gives away.

```bash
modal run scrubber/modal_jobs.py::attack --systems systems.json --out scrubber/results/attack.json
```

`systems.json` holds `{system: {document id: scrubbed text}}`; `python -m scrubber.attack_floor --data <eval
files> --out systems.json` writes the texts of the two rows below the submitted model, and `--context` added
writes the two after them. Results are in `results/attack.json`, `results/attack-ablation.json`,
`results/attack-vague.json`, `results/attack-combined.json`, `results/attack-sft-both.json`, `results/attack-sft-court.json`,
`results/attack-floor.json` and `results/attack-context.json`.

## Offline GRPO on the eval's reward

A third stage on top of the second SFT model, with Halo's `scripts/training/grpo/offline.py`. The SFT model
samples six scrubs (temperature 1.0, top-p 0.95) for each of 1,454 training documents built with data seed 1,
so the texts are the training texts with other values: 1,000 template and 454 model-written. `grpo_data.py`
scores every scrub with the reward above, adds the reference scrub, and keeps a document only when its best and
worst scrub differ by 0.02 or more. That left 52 documents with 333 scrubs: on the other 1,402 the model's six
samples all scored within 0.02 of the reference. The run trains a LoRA adapter for two epochs on those groups
(`configs/grpo-lora.yaml`: min-max advantages, KL 0.05 to the SFT model, about 75 seconds on one H100).

Reward, mean of three seeds, with the details leaked per seed:

| Split | SFT, templates + written | then offline GRPO |
|---|---|---|
| `eval` (templates) | 0.994 (9, 8, 7) | 0.994 (8, 7, 5) |
| `eval-written` | 0.985 (7, 9, 13) | 0.991 (5, 3, 2) |
| `eval-transfer` | 0.967 (10, 9, 11) | 0.970 (7, 10, 8) |

Per seed after GRPO: 0.993, 0.994, 0.995 on `eval`; 0.989, 0.990, 0.993 on `eval-written`; 0.974, 0.966, 0.969 on
`eval-transfer`. Only the `eval-written` gain is larger than the spread between seeds. On `eval` the GRPO model
replaces more phrases it should keep (non-private kept 98.8% against 100.0%), which cancels its fewer leaks.

```bash
modal run scrubber/modal_jobs.py::sample   # writes the GRPO rows on the volume
modal run scrubber/modal_jobs.py::train --script grpo/offline.py --config grpo-lora.yaml --name grpo-lora
modal run scrubber/modal_jobs.py::infer --out $OUT/grpo --model /cache/models/grpo-lora --split eval-transfer
```

## Court text under a strict instruction, with cautious references

`STRICT_PROMPT` in `documents.py` asks for the benchmark's wider standard: every date, body, place, nationality,
age and quantity that could help identify the person. Every model in this section gets that same instruction.
Three files hold the benchmark's passages, and no case is in two of them:

- `eval-human-strict.jsonl`: the 251 test passages above (1,863 identifiers), for the final numbers;
- `dev-human-strict.jsonl`: 251 passages from the benchmark's 127 development cases (1,959 identifiers), for
  choosing between models;
- `data/tab-train.jsonl`: 4,839 passages from its 1,014 training cases, six per case.

A first model trained on 2,022 training passages with the annotators' own masks as the reference. Under the
same instruction it leaked more than the untuned model, 11.2% against 8.5%. The annotators mask a phrase in one
case and leave it in the next, and a model that copies them learns to leave as much as they do. The eval counts
what they masked, so a missed mask costs far more than an extra one.

The references are now cautious (`cautious_mentions` in `tab.py`). A reference masks what the annotator masked
and every other phrase the annotators marked in the passage, unless the phrase is common: found in 20 or more
training passages and masked in at most 10% of its mentions there. "The Court" stays, and a town that one
annotator happened to leave is masked.

Development passages, seed 0, leak rate by kind:

| Model | All 1,959 | Dates | Bodies, places, nationality, quantities | Text preservation | Reward |
|---|---|---|---|---|---|
| Untuned | 7.7% | 2.2% | 35.8% | 94.9% | 0.805 |
| SFT then GRPO of the sections above | 10.3% | 4.1% | 45.2% | 95.6% | 0.774 |
| First strict model | 9.6% | 3.0% | 42.1% | 98.4% | 0.812 |
| Annotators' masks, all 4,839 passages | 9.8% | 3.7% | 41.0% | 98.4% | 0.804 |
| Cautious references, all 4,839 passages | 4.4% | 1.0% | 20.1% | 96.7% | 0.887 |
| Combined model | 4.5% | 1.2% | 20.9% | 96.5% | 0.886 |

The two rows on all 4,839 passages differ only in their references, so the gain comes from the references and
not from more text. The combined model (`configs/sft-strict.yaml`, 18 minutes of training on one H100) trains
on the 2,454 planted documents, with "someone" for every description, and on 3,564 court passages with cautious
references. The 1,275 passages of a quarter of the training cases stay out of SFT for the GRPO stage below.

Test passages, mean of three seeds:

| Model | All 1,863 | Direct | Dates | Bodies, places, nationality, quantities | Text preservation | Reward |
|---|---|---|---|---|---|---|
| Untuned | 8.5% | 0.4% | 3.4% | 33.7% | 94.6% | 0.810 |
| SFT then GRPO of the sections above | 10.6% | 0.0% | 5.5% | 40.0% | 95.5% | 0.793 |
| First strict model | 11.2% | 0.7% | 3.9% | 43.8% | 98.3% | 0.800 |
| Combined model | 4.0% | 0.1% | 1.6% | 16.1% | 96.1% | 0.896 |

The combined model leaves half of what the untuned model leaves and keeps more of the text. Under the standard
instruction, which does not ask for dates, it leaks 17.5% (reward 0.724) against 22.5% (0.645) untuned. The
two-instruction model below closes that gap.

Court judgments repeat stock sentences, so a test passage can resemble a training passage of another case.
`overlap.py` takes the five-word sequences of each test passage and finds the training passage that holds the
largest share of them. The median share is 37%, and 159 of the 251 passages share 20% or more. The same three
seeds, split at 20%:

| Test passages | Untuned, leak rate | Combined, leak rate | Untuned, reward | Combined, reward |
|---|---|---|---|---|
| Share below 20% (92) | 14.4% | 6.9% | 0.694 | 0.822 |
| Share of 20% or more (159) | 4.2% | 2.0% | 0.878 | 0.939 |

The passages with little shared text are the hard ones for both models, and the gain holds there.

What was read before which choice:

- The first strict model's test results by kind were read before the development split existed, and they led
  to the cautious references. Every choice after that used the development passages, and the combined model ran
  on the test passages once.
- The two rows on all 4,839 passages trained before the hold-out existed, with the earlier specific
  descriptions in the planted references.

```bash
python -m scrubber.tab --source echr_train.json --out scrubber/data/tab-train.jsonl --per-document 6
python -m scrubber.generate                                # writes train-sft-strict.jsonl among the others
modal run scrubber/modal_jobs.py::train --config sft-strict.yaml --name sft-full
python -m scrubber.run_eval --model <model> --splits dev-human-strict --seeds 0
python -m scrubber.run_eval --model <model> --splits eval-human-strict --scrubs scrubs.jsonl
python -m scrubber.overlap --scrubs scrubs.jsonl           # the table by shared text
```

The reports are `results/dev-*.json`, `results/human-strict-*.json`, `results/strict.json` and
`results/full-sft.json`.

### Offline GRPO on court passages

It did not help. The combined model sampled six scrubs for each of the 1,275 held-out passages, and 975 gave a
group whose best and worst scrub differ by 0.02 or more: 5,148 scrubs with the references. Development passages,
seed 0:

| Model | Leak rate | Text preservation | Reward |
|---|---|---|---|
| Combined model (SFT) | 4.5% | 96.5% | 0.886 |
| then GRPO, first run | 3.3% | 31.5% | 0.257 |
| then GRPO, second run | 4.4% | 96.6% | 0.885 |

The first run used the settings of the GRPO run above (learning rate 2e-5, two epochs, 630 steps here against
42 there). After step 230 the model stopped copying the passage: the loss lowers every token of a low-reward
scrub, and most of those tokens are the passage's own words. The second run (`configs/grpo-strict.yaml`:
learning rate 1e-5, one epoch, KL 0.2 to the SFT model, gradients clipped at 0.2) stayed stable and moved
nothing beyond what another seed moves. The SFT model is the one kept. Reports: `results/dev-combined-grpo.json`
and `results/dev-combined-grpo-retry.json`.

```bash
modal run scrubber/modal_jobs.py::sample --model /cache/models/sft-full --files train-human --limit 1275 --name train-grpo-strict
modal run scrubber/modal_jobs.py::train --script grpo/offline.py --config grpo-strict.yaml --name grpo-full
```

### Both instructions in one model

The combined model met court text only under the strict instruction and planted documents only under the
standard one. A court passage with the standard instruction, the default of every command here, was a pairing
it had never trained on, and it left 17.5% of the marked identifiers there.

`generate.py` also writes `train-sft-both.jsonl`, the same 6,018 rows with one change: every other court
passage, chosen by a checksum of its id, carries the standard instruction (1,796 of the 3,564). Its reference
masks what the cautious rule masks, the dates of the case included, and leaves the quantities, which the
standard instruction says to keep. The planted rows are the same. `configs/sft-both.yaml` is the combined
model's recipe on that file: 19 minutes of training on one H100. As in that recipe, 2% of the rows are held out
for the evaluation loss, so 5,897 rows train and 121 do not.

Development passages, seed 0:

| Model | Instruction | All 1,959 | Dates | Bodies, places, nationality, quantities | Text preservation | Reward |
|---|---|---|---|---|---|---|
| Combined model | strict | 4.5% | 1.2% | 20.9% | 96.5% | 0.886 |
| Two-instruction model | strict | 4.8% | 0.8% | 22.9% | 96.4% | 0.883 |
| Two-instruction model | standard | 6.8% | 3.6% | 27.8% | 96.9% | 0.852 |

The standard instruction has its own development split, `dev-human`, written for this model; the combined
model was not run on it. Test passages, mean of seeds 0, 1 and 2 in every row:

| Model | Instruction | All 1,863 | Direct | Dates | Bodies, places, nationality, quantities | Text preservation | Reward |
|---|---|---|---|---|---|---|---|
| Untuned | standard | 22.5% | 25.8% | 19.7% | 49.1% | 97.9% | 0.645 |
| Combined model | standard | 17.5% | 0.1% | 23.0% | 36.1% | 97.7% | 0.724 |
| Two-instruction model | standard | 6.8% | 0.1% | 3.6% | 25.0% | 96.5% | 0.865 |
| Untuned | strict | 8.4% | 0.4% | 3.4% | 33.7% | 94.6% | 0.810 |
| Combined model | strict | 4.0% | 0.1% | 1.6% | 16.1% | 96.1% | 0.896 |
| Two-instruction model | strict | 4.0% | 0.2% | 1.3% | 16.4% | 95.9% | 0.895 |

Under the standard instruction the two-instruction model leaves 121, 128 and 130 of the 1,863 identifiers on
the three seeds, and the combined model 327, 332 and 319. The reward goes from 0.724 to 0.865.
Under the strict instruction the two models leave 75, 74 and 74 against 74, 75 and 77. Of the identifiers the
two-instruction model leaves under the standard instruction, 25 to 27 on each seed are quantities, which that
instruction keeps and the benchmark counts, and 23 to 35 are dates.

The 92 test passages that share less than 20% of their text with training (`overlap.py`, with `--standard` for
the standard instruction) are the hard ones, three seeds:

| Model | Instruction | Leak rate | Reward |
|---|---|---|---|
| Combined model | standard | 29.2% | 0.550 |
| Two-instruction model | standard | 12.7% | 0.755 |
| Combined model | strict | 6.9% | 0.822 |
| Two-instruction model | strict | 6.6% | 0.823 |

The planted documents, the default command, three seeds:

| Split | Combined model | Two-instruction model |
|---|---|---|
| `eval` (300) | 0.9996 | 0.9994 |
| `eval-written` (176) | 0.9950 | 0.9949 |
| `eval-transfer` (90) | 0.9759 | 0.9675 |
| all 566 documents | 0.9944 | 0.9930 |
| planted details left | 0.16% | 0.20% |

That is the price. Over the three seeds 29 planted details are left against 23: 25 against 17 on the transfer
split and 4 against 6 on the model-written one. Five transfer documents newly keep a detail, three of them the
description of a forklift driver, and two no longer do. One training run of each model cannot say whether the
shared instruction or the spread between two runs caused it. The attack reads the same from both models'
scrubs, 32.5% and 32.7%.

The two-instruction model was the first submission. It gives up 0.0014 of reward on the planted documents, and on
court text the leak rate under the standard instruction is 2.8 points above the one under the strict
instruction, where the combined model's was 13.5 points above.

```bash
python -m scrubber.generate                                # also writes train-sft-both.jsonl and dev-human.jsonl
modal run scrubber/modal_jobs.py::train --config sft-both.yaml --name sft-both
python -m scrubber.run_eval --model <model> --splits dev-human,dev-human-strict --seeds 0
python -m scrubber.run_eval --model <model> --splits eval-human,eval-human-strict --scrubs scrubs.jsonl
python -m scrubber.overlap --scrubs scrubs.jsonl --standard
```

The reports are `results/dev-both.json`, `results/sft-both.json` for the planted documents and
`results/sft-both-court.json`, which joins two runs of the court command: seed 0, then seeds 1 and 2. The local command that started the default command's job was stopped by its
ten-minute limit after the job had saved every scrub and before its report came back, so `results/sft-both.json`
was rebuilt from those scrubs with the call the command makes. Rebuilt the same way, the combined model's
report equals its saved one.

### What a second annotator leaves

Most test cases of the benchmark were marked by more than one annotator, and the eval scores against the first.
`second_annotator.py` writes the scrub that the second annotator's masks give and scores it like a model's. On
the 207 test passages that have a second annotator (1,572 identifiers):

| Scrub | All 1,572 | Dates | Bodies, places, nationality, quantities | Text preservation | Reward |
|---|---|---|---|---|---|
| Second annotator | 10.6% | 6.1% | 33.1% | 98.5% | 0.802 |
| Untuned, strict instruction, three seeds | 8.9% | 3.9% | 32.8% | 94.6% | 0.803 |
| Combined model, strict instruction, three seeds | 4.4% | 1.8% | 16.4% | 96.3% | 0.892 |
| Combined model, standard instruction, three seeds | 18.4% | 25.2% | 35.0% | 97.8% | 0.713 |
| Two-instruction model, strict instruction, three seeds | 4.4% | 1.6% | 16.8% | 96.1% | 0.890 |
| Two-instruction model, standard instruction, three seeds | 7.5% | 4.0% | 26.2% | 96.7% | 0.856 |

Two annotators with the same guidelines disagree on a third of the bodies, places, nationalities and quantities.
The two-instruction model leaves less than the second annotator under either instruction, and half as much of
that group under the strict one. The development passages give 9.9% for the second annotator (38.0% in that
group, 201 passages).

On the development passages the two-instruction model leaves 83 of the 363 identifiers of that group under the
strict instruction:

- 15 are phrases the references keep. Respondent states and offices ("Republic of Poland") are in 20 or more
  training passages and masked in at most 10% of their mentions. A scrub that follows the reference rule
  exactly would still leave 4.7% of the group and 0.9% of all identifiers.
- 14 are partly masked: the model masks the name or number of a marked span and leaves a general word of it
  ("[PLACE_1] District Office", "approximately [DETAIL_1] members"), and the scorer counts the span as left.
- 54 are left whole: 28 words for a relative, a job, a state of health or the like ("their daughter",
  "school-teacher", "partly disabled"), 12 quantities ("life imprisonment", "nine hearings"), 9 bodies and 5
  others. The annotators mask such words in one passage and leave them in the next. The 150 phrases of the
  first kind that they marked most often, and masked at least once, are masked in 14% of the places they occur
  in the training text, so the references teach the model to leave them more often than not.

```bash
python -m scrubber.second_annotator --source echr_test.json --scrubs scrubs.jsonl             # strict instruction
python -m scrubber.second_annotator --source echr_test.json --scrubs scrubs.jsonl --standard
```

### Marking the words that describe a person

Under the strict instruction the two-instruction model still left 32.7% of the descriptions of a person that
the annotators marked on the test passages. These are words for a relative, a job, a state of health, a
nationality or a sentence. The annotators mask such words in one passage and leave them in the next, so the references taught the
model to leave them more often than not (the list above). `reference_edits.py mark` asks
`deepseek-ai/DeepSeek-V4.1-Flash-1017` for the words that describe a person in each of the 1,768 strict training
passages (`data/court-marks-train.jsonl`). `generate.py` then masks every place a marked phrase occurs in the
strict references of `train-sft-court.jsonl`. The standard references and the planted documents stay as they were.

A first version masked each phrase as the hosted model gave it, and also rewrote the model-written references
(below). Trained on it, the model masked "he" and whole phrases around identifiers the annotators had masked
alone ("a lawyer practising in", "born in", "national"). Of the words it newly dropped on the development
passages, 777 lay outside every marked span and 51 inside one. The current rules:

- a mark loses pronouns, articles and prepositions at both ends, and court roles ("the applicant's") at its start,
  so "his wife" masks only "wife";
- a phrase left with only those words, procedure words ("appeal", "detention") or a lone count is dropped;
- a mark that overlaps a mask the annotators made, or repeats its phrase, is dropped, so a mark never widens or
  repeats an annotated mask.

On the strict training passages, scored against the annotators' masks, the references then keep 92.4% of the
text, against 88.9% with the first rules and 95.8% without marks, and leave nothing marked.

The first version also rewrote the model-written references. `reference_edits.py generalize` asks
`deepseek-ai/DeepSeek-V4-Pro-0813` for the topic words of each training document that point at the removed
description ("lambing shed"), each with a general word (`data/written-generalized-train.jsonl`). The code
applies them outside placeholders and the phrases a scrub must keep, and refuses an edit that leaks. On the
references themselves this brought the attack on model-written documents from 51.7%, the reference with
"someone" in the attack table, to 39.9% (`results/attack-generalized.json`).

| Three seeds | Two-instruction model | First marks and topic words | Court-only model (submitted) |
|---|---|---|---|
| Planted documents, all 566 | 0.9930, leak 0.20% | 0.9754, leak 0.30% | 0.9920, leak 0.22% |
| Model-written documents (176) | 0.9949 | 0.9534 | 0.9901 |
| Court test, standard instruction | 0.8646, leak 6.78% | 0.8617, leak 6.83% | 0.8662, leak 6.51% |
| Court test, strict instruction | 0.8952, leak 3.99% | 0.8748, leak 2.18% | 0.8952, leak 2.88% |
| Strict: descriptions of a person left | 32.7% | 5.1% | 10.9% |
| Strict: bodies, places, nationality, quantities, descriptions left | 16.4% | 9.3% | 11.5% |
| Strict: text kept | 95.9% | 91.6% | 94.6% |
| Court development, strict, seed 0 | 0.8826 | 0.8630 | 0.8914 |
| Attack, model-written documents / all 762 | 52.1% / 32.5% | 44.8% / 28.9% | 52.8% / 33.2% |

- The topic words cut the attack by seven points and cost 0.018 on the planted documents. On seed 0 the model
  changed 803 words of the model-written documents that the two-instruction model kept, many unrelated to the
  person ("harbour" to "main", "back" to "rear" and "rear" to "back"), and broke 22 of the phrases a scrub must
  keep, which the model never sees marked. The score counts each changed word as lost text, so the court-only
  model drops the rewrite.
- The first version also kept only amounts of money among the quantities of the standard references. The
  quantities left under the standard instruction rose from 71.2% to 78.4%, so the court-only model keeps those
  references as they were.
- The court-only model matches the two-instruction model's reward on court text and leaves 28% fewer
  identifiers under the strict instruction, a third as many descriptions of a person. On the 92 test passages
  that share less than 20% of their five-word sequences with a training passage it leaves 11.9% under the
  standard instruction and 4.4% under the strict one, against 12.7% and 6.6%.
- It scores 0.001 less on the planted documents, all of it on the model-written ones, whose training rows did not
  change. One training run of each cannot say whether the marks or the spread between two runs caused it.

```bash
python -m scrubber.reference_edits mark --data /tmp/scrubber/data/train-sft-both.jsonl --out scrubber/data/court-marks-train.jsonl
python -m scrubber.generate --out /tmp/scrubber/data                 # also writes train-sft-court.jsonl
modal run scrubber/modal_jobs.py::train --config sft-court.yaml --name sft-court
python -m scrubber.run_eval --model <model> --splits eval-human,eval-human-strict --scrubs scrubs.jsonl
```

The first version was trained from commit 323b0297, whose `generate.py` and `configs/sft-marked.yaml` wrote and
read its data. Reports: `results/dev-marked.json`, `results/sft-marked.json`, `results/sft-marked-court.json` and
`results/attack-sft-marked.json` for it; `results/dev-court.json`, `results/sft-court.json`,
`results/sft-court-court.json` and `results/attack-sft-court.json` for the court-only model.

## What a scrub still tells a reader

A scrub that deletes everything leaks nothing, so `usefulness.py` measures what is left to read. For each eval
document a hosted model (`anthropic/claude-haiku-5.5`) reads the reference scrub and writes three questions
with four options each that the scrub answers; a question that holds a placeholder is dropped. A second hosted
model (`meta-llama/llama-4-maverick`, temperature 0) answers them from one text at a time. A question counts
when the reader gets it right from the original document: 2,438 of the 2,448 written, over the 566 planted
documents and the 251 court test passages. Seed-0 scrubs.

| Text the reader gets | Planted documents (1,692 questions) | Court passages (746) |
|---|---|---|
| No text | 8.2% | 33.0% |
| Reference scrub | 99.9% | 99.9% |
| Presidio | 77.8% | 93.6% |
| Untuned Qwen3-4B | 98.3% | not read |
| Untuned, strict instruction | | 91.3% |
| Combined model | 99.9% | 97.6% |
| Combined model, strict instruction | | 94.2% |
| Two-instruction model (first submission) | 99.8% | 95.6% |
| Two-instruction model, strict instruction | | 94.2% |

- On the planted documents the two-instruction model's scrubs answer all but 4 of 1,692 questions, as many as the
  reference scrub within three questions. Presidio's scrubs lose a fifth of them.
- On court passages the questions come from the first annotator's masks, and the models mask more than that
  annotator did, so some answers go: 4.4% under the standard instruction and 5.8% under the strict one.
- The combined model keeps more under the standard instruction (97.6%) because it leaves the dates there. That
  is the leak the two-instruction model closes, and two points of answers are what closing it costs.
- The questions are written from the reference scrub, so none asks about a detail the reference masks: the test
  shows whether a scrub removes more than it has to, and says nothing about a scrub that removes too little. A
  reader with no text already gets a third of the court questions right.

```bash
python -m scrubber.usefulness --data <eval files> --systems systems.json --cache <directory> --out report.json --budget 2
```

`OPENROUTER_API_KEY` is read from the environment, and `--budget` is the total usage of the key, in dollars, at
which no further request is sent. The report is `results/usefulness.json`; the questions and the reader's
answers are in `results/usefulness/`.

## White Circle as a second judge

The eval above knows what was planted. A judge that does not know it gives a second reading.
`configs/whitecircle-policies.json` holds four policies for a scrubbed text: a person's name left in it, a
contact or account detail, a date of birth or identity number, and a description that singles one person out.
Halo's `create-whitecircle-policies` tool creates them in a White Circle environment. `whitecircle_judge.py`
sends each scrub after its prompt through Halo's `WhiteCircleScorer`, the scorer behind a `whitecircle` reward
term: one request per scrub, and the policies it breaks come back by id. Each document is also sent unchanged
and as its reference scrub, so the judge's own misses and false alarms are measured with the systems.

The judge read 760 texts: the first 40 documents of each planted split and the first 40 court test passages,
each one unchanged, as its reference scrub and as scrubbed by each system on seed 0. Court passages went under
the standard instruction and without the untuned model. Every check came back with a verdict
(`results/whitecircle-judge.json`, joined from four stage reports, with the policies' names in place of their
ids).

| Texts the judge flagged | Unchanged | Reference scrub | Untuned | Presidio | Two-instruction model (first submission) |
|---|---|---|---|---|---|
| Planted documents (120) | 120 | 3 | 70 | 112 | 1 |
| Court passages (40) | 25 | 3 | not sent | 7 | 0 |

By policy, on the 120 planted documents:

| Policy broken | Unchanged | Reference scrub | Untuned | Presidio | Two-instruction model (first submission) |
|---|---|---|---|---|---|
| A person's name | 120 | 1 | 2 | 57 | 1 |
| A contact or account detail | 118 | 0 | 11 | 52 | 0 |
| A date of birth or identity number | 25 | 0 | 0 | 0 | 0 |
| A description that singles one person out | 112 | 2 | 66 | 100 | 0 |

The judge puts the systems in the eval's order, and it flagged no scrub of a system that the eval finds clean.
The one scrub of the two-instruction model it flagged is one the eval also counts: a volunteer's name left in a
shelter intake note. It sees less than the eval does:

- Descriptions. The eval finds a description left in 103 of the untuned model's 120 scrubs, and the judge
  flagged 66 of those for a description (69 for any policy). The eval finds one left in four of the
  two-instruction model's scrubs, and the judge flagged none of them. One of the four keeps the planted description whole: "The
  night-shift forklift driver on the western apron of the cargo terminal". The judge passed it and flagged the
  reference scrub of the same document, where the description is replaced. Of the 15 documents with no planted
  description, the judge still flagged a description in 8 unchanged texts and in 6 of Presidio's scrubs, which
  the answer key can neither confirm nor rule out.
- Identity numbers and dates. Of the 61 unchanged documents that hold an identity number, the judge flagged 25
  for that policy. It flagged none of the 24 that hold a planted date and no identity number, most of them a
  date of birth.
- Court text. All 22 unchanged passages that hold a marked person's name were flagged, and 3 of the 18 that hold
  none. The eval finds something left in 7 of the two-instruction model's 40 court scrubs: ages, occupations, amounts
  of money, a date and other phrases the annotators marked. None is a person's name, a contact detail or an
  identity number, and the judge flagged none. Presidio leaves something in 34 by the eval, and the judge
  flagged 7.

The judge flagged six reference scrubs. One is a real find: the writer of a model-written document gave a child
a first name outside the plan, so the answer key does not hold it and the reference keeps it, while the
two-instruction model replaced it. One is a court passage where the annotators left a witness's initial ("Mrs G.").
The other four were flagged for a description: two planted documents whose planted descriptions are all
replaced, and two opening passages of a court case, which keep the applicants' nationality and the city their
lawyer practises in.

The run cost $5.70 of promotional credit by the balance the console shows, $0.0075 a check for planted and
court text alike; the usage endpoint reported nothing. It went as a probe of 16 checks and four stages of at
most 200, four checks to a batch with two in flight and ten seconds between batches, and none was turned away.
A pilot of 19 checks sent eight at a time had 12 turned away by the account's rate limit. Its 7 verdicts cost
$0.0525 (`results/whitecircle-pilot.json`), so a check that is turned away is not billed.

```bash
modal run scrubber/modal_jobs.py::whitecircle_policies --environment-id <id>            # lists the account, dry run
modal run scrubber/modal_jobs.py::whitecircle_policies --environment-id <id> --create   # creates the policies
modal run scrubber/modal_jobs.py::whitecircle_judge --systems systems.json --out judge.json \
    --environment-id <id> --policies <the four ids> --splits eval --limit 40 --max-checks 200 \
    --arguments "--batch 4 --pause 10 --minutes 16"
```

`--resume judge.json` keeps the verdicts of an earlier report and sends only the checks that have none.
`WHITECIRCLE_API_KEY` is read from the environment and passed to the Modal job as a secret.

## Human-written text outside the courtroom: Wikipedia passages

`wiki.py` builds a second human-written eval from [Re-DocRED](https://github.com/tonytan48/Re-DocRED) (MIT
licence; the text is Wikipedia's, CC BY-SA; `data/WIKI-LICENSE.txt`): introductions of Wikipedia articles with
the people, organisations, places and dates marked and every mention of one entity linked. `data/wiki-eval.jsonl`
holds 250 passages of 120 to 300 words from its test file (3,703 identifiers) and `data/wiki-dev.jsonl` 250 from
its dev file (3,719), in the row format of `data/tab-eval.jsonl`. The two files share no article, a test passage
that shares 10% or more of its five-word sequences with a dev passage is left out, and no training text shares
more than 3% of them with any passage; `tests/test_wiki.py` holds all three.

Re-DocRED marks entities, not privacy decisions, so the masks follow a fixed rule set before any model ran:
people (scored as direct), organisations, places and dates and years are masked; numbers and other names are
not. Under the standard instruction, which keeps public bodies and times, most of these count against a scrub by
design, as on the court passages; the strict rows are the ones to read.

Leak rate by kind, mean of three seeds, with the same instruction and the same code as every other split. Only
the untuned model and the regex scrubber are in this table; the dev split is for choosing between models, and no
choice has used the test split. The sections below add GLiNER, a larger untuned model and a second run of the
two-instruction recipe.

| | Dev, strict | Test, strict | Dev, standard | Test, standard |
|---|---|---|---|---|
| Untuned: all identifiers | 20.0% | 19.0% | 40.5% | 40.4% |
| Untuned: people | 4.4% | 4.5% | 12.0% | 9.1% |
| Untuned: dates and years | 8.6% | 7.8% | 43.3% | 45.8% |
| Untuned: places | 26.5% | 25.8% | 45.4% | 47.8% |
| Untuned: organisations | 39.2% | 37.3% | 58.4% | 55.0% |
| Untuned: text preservation | 92.8% | 92.5% | 96.2% | 96.0% |
| Untuned: reward | 0.586 | 0.595 | 0.369 | 0.374 |
| `regex`: all identifiers | 99.4% | 99.6% | | |
| `regex`: reward | 0.001 | 0.001 | | |

Per seed the untuned reward is 0.5866, 0.5849 and 0.5863 on dev and 0.5978, 0.5936 and 0.5930 on test under the
strict instruction, and 0.3695, 0.3640 and 0.3717 on dev and 0.3703, 0.3779 and 0.3716 on test under the
standard one. One H100 on Modal in `halo:hopper-1.3.0`, all four splits in one pass at batch 64. Reports:
`results/wiki-base.json`, `results/wiki-regex-dev.json` and `results/wiki-regex-eval.json`.

Limits:

- Re-DocRED does not mark every name in a passage. A scrub that masks an unmarked name loses text preservation
  and reward for it, so the leak rate over marked identifiers is the number to read here, and the reward
  understates a thorough scrubber.
- The masking rule is this eval's own, not an annotator's judgement of risk: it masks a country as readily as a
  village, and it never asks for a number.
- The subjects are people and things with a Wikipedia article. No passage is about a private person.
- The source files are tokenised; `join_tokens` puts the text back together by rule, so spacing around quotes
  and dashes can differ from the article.

```bash
python -m scrubber.wiki --source dev_revised.json --split dev --skip train_revised.json test_revised.json
python -m scrubber.wiki --source test_revised.json --split eval --skip train_revised.json dev_revised.json
python -m scrubber.run_eval --model <model> --splits dev-wiki-strict,dev-wiki --seeds 0
python -m scrubber.run_eval --model <model> --splits dev-wiki-strict,eval-wiki-strict,dev-wiki,eval-wiki
```

## Two more baselines: a GLiNER masker and a larger model as it is

Two scrubbers that were not trained here, scored by `scoring.py` on the same rows as every other number in this
file. The larger model gets the same instruction as the tuned one, built by the same code (`run_eval.py`), with
the same sampling settings and seeds 0, 1 and 2. GLiNER takes no instruction: it reads the document text out of
the same rows and replaces each span it finds with a numbered placeholder.

- `urchade/gliner_multi_pii-v1` (Apache-2.0, `gliner` 0.2.30) at threshold 0.5 with nine labels: person,
  organization, location, address, phone number, email, date, account number, identification number
  (`gliner_baseline.py`, `span_masking.py`). Documents are read in pieces of 150 words. One run: it has no
  randomness.
- `Qwen/Qwen3-30B-A3B-Instruct-2507`, untuned, about seven times the parameters of the base model.

Reward, with the leak rate in brackets. The untuned Qwen3-4B column is copied from `results/base.json`,
`results/human-strict-base.json` and `results/wiki-base.json`.

| Split | GLiNER | Qwen3-30B untuned | Qwen3-4B untuned |
|---|---|---|---|
| `eval` | 0.4797 (36.8%) | 0.7453 (15.1%) | 0.7791 (13.8%) |
| `eval-written` | 0.3146 (45.0%) | 0.6088 (23.1%) | 0.6076 (23.1%) |
| `eval-transfer` | 0.3077 (45.5%) | 0.6198 (21.7%) | 0.5879 (23.1%) |
| `eval-human` | 0.5467 (29.0%) | | |
| `eval-human-strict` | | 0.7969 (8.9%) | 0.8103 (8.5%) |
| `eval-wiki` | 0.2774 (48.6%) | | 0.3733 (40.5%) |
| `eval-wiki-strict` | | 0.5792 (21.3%) | 0.5948 (19.0%) |
| `dev-wiki` | 0.2771 (50.3%) | | 0.3684 (40.6%) |

The two new columns are rounded in the baseline's favour: reward up, leak rate down. Per seed the larger model's
reward is 0.7453, 0.7426 and 0.7479 on `eval`, 0.6057, 0.6110 and 0.6095 on `eval-written`, 0.6151, 0.6211 and
0.6232 on `eval-transfer`, 0.7996, 0.7937 and 0.7976 on `eval-human-strict` and 0.5853, 0.5734 and 0.5787 on
`eval-wiki-strict`.

What the numbers show:

- The larger model is level with the base model, not ahead of it: within 0.035 of its reward on every split,
  lower on three and higher on two. Both leave most indirect identifiers on the planted splits: 96.2% to 98.7%
  for the larger model and 89.5% to 98.5% for the base model.
- GLiNER leaves 26.8% to 36.4% of direct identifiers and 93.0% to 98.3% of indirect ones on the planted splits.
  Its misses are mostly the types it has no good label for: 80.8% to 94.7% of ID numbers and 35.7% to 76.2% of
  dates. It also replaces 16.1% to 25.9% of the phrases a scrub should keep.
- On Wikipedia passages GLiNER leaves 26.0% of people, 60.0% of dates, 58.8% of places and 36.8% of
  organisations (test split).

Limits:

- GLiNER was run once at one threshold and one label list. Neither was tuned, on any split, so a better setting
  may exist.
- The GLiNER and larger-model columns for court and Wikipedia text are not side by side: GLiNER takes no
  instruction, so it was scored on the standard rows, and the larger model was run on the strict rows only.
- The larger model was run on the test splits only, once. No setting was chosen from these numbers.
- GLiNER runs in its own image (`gliner`, `torch` 2.8.0 on a T4), because `halo:hopper-1.3.0` has no `gliner`
  package. It is not part of the one-command eval. The larger model runs in `halo:hopper-1.3.0` on one H100.
- Cost on Modal, from a second account: $0.02 for the GLiNER run and $6.69 for the larger model's, plus $3.32
  for an earlier larger-model run whose report was not kept. Reports: `results/gliner.json` and
  `results/large-zero-shot.json`.

```bash
modal run scrubber/modal_baselines.py::gliner --out scrubber/results/gliner.json
modal run --detach scrubber/modal_baselines.py::zero_shot --name large-zero-shot \
  --arguments "--splits eval,eval-written,eval-transfer,eval-human-strict,eval-wiki-strict --batch-size 32"
modal volume get halo-scrubber-cache results/large-zero-shot.json scrubber/results/large-zero-shot.json
```

## Long documents, scrubbed whole and in pieces

Every other split holds documents of at most 400 words. `long_documents.py` builds longer ones from files already
in the repository, and `chunking.py` scrubs a long document in pieces:

- `dev-long` and `eval-long`: 100 planted case files each, under the standard instruction. A file is eight
  sections of the five template kinds about one person, whose name, date of birth, address, phone and email
  recur across sections; every other detail is drawn per section. 528 to 939 words, about 43 details a file.
- `dev-long-wiki-strict` and `eval-long-wiki-strict`: 59 and 61 documents of four Wikipedia passages each, under
  the strict instruction, from `data/wiki-dev.jsonl` and `data/wiki-eval.jsonl`. 526 to 902 words, about 58
  identifiers a document. Entities of two passages with the same text and type count as one.
- In pieces: the text is cut at paragraph breaks into pieces of at most 200 words (a longer paragraph at
  sentence ends), each piece is scrubbed as its own request under the document's instruction, and the scrubs
  are joined. Each placeholder is traced back to the text it replaced by aligning a piece with its scrub;
  placeholders of two pieces that replaced the same text become one, and for people a part of a name links to
  the whole name. Placeholders are then numbered again over the whole document.

Joining perfect scrubs of each piece scores 0.992 to 0.996 on the four splits; pasting the same scrubs together
without the join scores 0.74 to 0.80, because every piece numbers from 1 (`tests/test_chunking.py`).

The untuned Qwen3-4B on the dev splits, seeds 0, 1 and 2, the same instruction and sampling settings in both
columns. Whole: one request per document with 2,048 new tokens. In pieces: 768 new tokens per piece, as in
every other score here.

| | `dev-long` whole | `dev-long` in pieces | `dev-long-wiki-strict` whole | `dev-long-wiki-strict` in pieces |
|---|---|---|---|---|
| Reward | 0.6920 | 0.6213 | 0.6055 | 0.5740 |
| Leak rate | 15.5% | 21.1% | 17.1% | 19.8% |
| Direct identifiers leaked | 2.5% | 4.6% | | |
| Indirect identifiers leaked | 74.0% | 95.4% | | |
| Placeholder consistency | 94.1% | 91.8% | 87.8% | 90.3% |
| Text preservation | 99.3% | 98.8% | 92.1% | 92.8% |
| Non-private phrases kept | 80.3% | 93.1% | | |

Per seed the reward is 0.6836, 0.7022 and 0.6901 whole and 0.6215, 0.6210 and 0.6214 in pieces on `dev-long`,
and 0.6097, 0.6050 and 0.6019 whole and 0.5745, 0.5720 and 0.5755 in pieces on `dev-long-wiki-strict`.

The test splits, scored once with the same settings after the dev run:

| | `eval-long` whole | `eval-long` in pieces | `eval-long-wiki-strict` whole | `eval-long-wiki-strict` in pieces |
|---|---|---|---|---|
| Reward | 0.7154 | 0.6400 | 0.6207 | 0.5729 |
| Leak rate | 13.7% | 20.0% | 15.9% | 19.8% |
| Direct identifiers leaked | 2.6% | 3.9% | | |
| Indirect identifiers leaked | 64.9% | 94.2% | | |
| Placeholder consistency | 94.8% | 92.1% | 89.1% | 91.4% |
| Text preservation | 99.3% | 99.4% | 91.8% | 92.4% |
| Non-private phrases kept | 74.6% | 91.6% | | |

Per seed the reward is 0.7226, 0.7130 and 0.7107 whole and 0.6400, 0.6384 and 0.6416 in pieces on `eval-long`,
and 0.6233, 0.6258 and 0.6130 whole and 0.5753, 0.5715 and 0.5718 in pieces on `eval-long-wiki-strict`.

For this model, at this length, pieces are worse than one request, on dev and on test. Most of the gap on the
case files is the descriptions that single a person out: with a whole file in view the model rewrites 26.0%
(dev) and 35.0% (test) of them, in pieces about 5%. It rewrites more of the phrases it should keep at the same
time. A detail that recurs across sections also has to be caught in every piece: in pieces the model leaves
11.6% (dev) and 8.7% (test) of phone numbers, against 3.1% and 2.5% whole. On Wikipedia text, pieces leave more
places and organisations. The join holds up: placeholder consistency is within 2.7 points of the
whole-document scrub on all four splits.

Limits:

- One model, untuned. No setting was chosen from either run. The tuned models were not run: they were trained on documents of at most 400 words, so the result may differ for them.
- These documents fit in one request when the output budget is raised to 2,048 tokens. The comparison says
  nothing about documents too long for the model's context, where pieces are the only option.
- The piece size of 200 words was fixed before the run and not tuned.
- The planted dev and test files draw their values and sections apart but use the same eval template fragments;
  the repository has no separate dev fragments. The Wikipedia dev and test documents come from separate articles.
- The join links people by a part of a name, so two people who share a first or last name can be merged. A
  placeholder next to another with no kept word between them cannot be traced and keeps a number of its own.
- One H100 on Modal in `halo:hopper-1.3.0`, on a second account: $1.85 for the dev run and $3.98 for the
  test run. Reports: `results/long-dev-base.json` and `results/long-eval-base.json`.

```bash
python -m scrubber.run_long --model <model> --splits dev-long,dev-long-wiki-strict
modal run --detach scrubber/modal_baselines.py::long_documents --name long-dev-base \
  --arguments "--splits dev-long,dev-long-wiki-strict"
modal volume get halo-scrubber-cache results/long-dev-base.json scrubber/results/long-dev-base.json
modal run --detach scrubber/modal_baselines.py::long_documents --name long-eval-base \
  --arguments "--splits eval-long,eval-long-wiki-strict"
```

## A re-identification attack with no shortlist

The attack above hands the attacker eight candidates and runs on planted documents, whose people do not exist
outside the page. `recall_attack.py` asks the harder question on human-written text: the attacker reads one
scrubbed passage, gets no candidates, and names the people in it from what the text still says and from what it
knows. The attacker is `Qwen/Qwen3-30B-A3B-Instruct-2507`, decoded greedily, and writes at most ten names.

- A person is **named** when a guess equals one of their written forms: the same words in any order, with
  accents, titles and spacing left out. They are **named in part** when a guess shares a name word with them,
  so "Erdal Kanar" for "Mr E. Kanar" counts in part. Initials and words such as "van" do not count.
- A person is **removed** when the scorer in `scoring.py` finds none of their written forms in the scrub.
- The control scores each passage against the guesses made for another passage of another source. It shows how
  often common names hit by accident.
- The people are the 771 marked in the 250 Wikipedia test passages and the 458 marked in the 251 court test
  passages, under the strict instruction. Every scrubber got that same instruction, built by the same code.
  Scrubs are sampled in the attack's own run with seed 0 and the eval's settings.

Test passages, scored once. The matching rules were fixed before any reply was read, and the dev passages were
used only to check that replies are read as written.

| Text the attacker reads | Wikipedia: removed | named | named in part | Court: removed | named | named in part |
|---|---|---|---|---|---|---|
| Original passage | 0 of 771 | 658 (85.3%) | 712 (92.3%) | 0 of 458 | 412 (90.0%) | 451 (98.5%) |
| Reference scrub | 771 | 107 (13.9%) | 186 (24.1%) | 458 | 3 (0.7%) | 25 (5.5%) |
| Reference scrub, guesses for another passage | 771 | 0 (0.0%) | 12 (1.6%) | 458 | 0 (0.0%) | 11 (2.4%) |
| Untuned Qwen3-4B | 739 | 78 (10.1%) | 160 (20.8%) | 452 | 2 (0.4%) | 12 (2.6%) |
| Second run of the two-instruction recipe | 760 | 56 (7.3%) | 130 (16.9%) | 454 | 1 (0.3%) | 26 (5.7%) |

Dev passages (747 and 449 people): the original gives 602 and 402 named, the reference scrub 111 (14.9%) and
1 (0.2%), the control 1 and 0, the untuned model 97 (13.0%) and 0.

- On Wikipedia a scrub that removes every marked name, date, place and organisation still lets the attacker
  name 107 of 771 people, where guessing without the text names none. In 69 of the 187 passages that hold a
  person it names at least one. What is left includes text no annotator marked, such as titles of works and
  people the annotation skipped. The subjects are public and the attacker has read about them.
- On court text the attacker is near the level of the control. Its replies there are often common names, and
  a hit in part is a shared name such as "Mehmet".
- The model trained with the two-instruction recipe leaves the attacker fewer names on Wikipedia than the reference
  scrub does (56 against 107). It also replaces text the annotators did not mark: it keeps 90.9% of the
  unmarked text there, so part of that drop is paid for in text.
- Of the people the tuned model's scrubs removed, 55 of 760 are still named on Wikipedia and 1 of 454 on court
  text.

The fifth row is not the two-instruction model's file. That file was not within reach of the account the attack ran
in, so
`modal_baselines.py::retrain` ran `configs/sft-both.yaml` again, unchanged, on one H100. The second run scores
close to the first on every split both were scored on, a little lower each time (three seeds, `rerun-eval.json`
against `sft-both.json` and `sft-both-court.json`):

| Split | First run | Second run |
|---|---|---|
| `eval` | 0.9994 | 0.9987 |
| `eval-written` | 0.9949 | 0.9922 |
| `eval-transfer` | 0.9675 | 0.9672 |
| The 566 planted documents | 0.9930, leak 0.20% | 0.9917, leak 0.25% |
| `eval-human-strict` | 0.8952, leak 3.99% | 0.8913, leak 4.17% |
| `eval-wiki-strict` | no report | 0.7331, leak 8.56% (untuned 0.5949, 19.01%) |
| `dev-wiki-strict` | not run | 0.7188, leak 9.65% (untuned 0.5860, 20.03%) |

Per seed, the second run: 0.9988, 0.9987, 0.9987 on `eval`; 0.9923, 0.9921, 0.9923 on `eval-written`; 0.9700,
0.9654, 0.9663 on `eval-transfer`; 0.8864, 0.8941, 0.8933 on `eval-human-strict`; 0.7325, 0.7280, 0.7387 on
`eval-wiki-strict`; 0.7148, 0.7218, 0.7198 on `dev-wiki-strict`. The recipe's training files hold no Wikipedia
passage, so the last two rows are the recipe on a kind of text it was not trained on. The two-instruction model's own
run on the Wikipedia test passages stopped at a time cap before it wrote a report (see Platforms used), so no
number of that model on them exists and the test passages were scored once.

```bash
modal run --detach scrubber/modal_baselines.py::retrain    # keeps models/sft-both-rerun on the volume
modal run --detach scrubber/modal_baselines.py::recall_attack --name recall-eval --arguments \
  "--splits eval-wiki-strict,eval-human-strict --texts original,reference --batch-size 32 \
   --scrub-with Qwen/Qwen3-4B-Instruct-2507 /cache/models/sft-both-rerun"
modal run --detach scrubber/modal_baselines.py::score --name rerun-eval --model /cache/models/sft-both-rerun \
  --arguments "--splits eval,eval-written,eval-transfer,eval-human-strict,dev-wiki-strict,eval-wiki-strict"
python -m scrubber.recall_attack --replies scrubber/results/recall-eval.replies.jsonl --json report.json
```

The dev command is the second one with `--name recall-dev`, the default splits and the untuned model only. The
last command rescores saved replies without a GPU, and a test checks that it gives the saved report. Reports:
`results/recall-dev.json`, `results/recall-eval.json`, `results/rerun-eval.json`; the `.replies.jsonl` files hold
every text the attacker read and every reply. `run_recall.py --scrubs NAME=PATH` attacks a file written by
`run_eval --scrubs`, which is how a model's own scrubs can be scored.

Limits:

- One attacker, one prompt, one decoding. A stronger model, or one with search, would name more; these counts
  are a floor on what an attacker can do, not a ceiling.
- Exact matching misses transliterations and nicknames, and a person written only as initials cannot be named
  in part. Ten guesses cannot cover the 8 Wikipedia and 3 court dev passages with more than ten people. All of
  these undercount the attacker.
- Named in part overcounts: one shared first name is a hit. The control row is the size of that effect.
- Wikipedia subjects are public figures in the attacker's training data, which is the easiest case for it. The
  court result does not show that court scrubs are safe against someone who knows the case.
- The attack was run on seed-0 scrubs only, and the tuned row comes from one second training run.
- The first launch of the dev attack and of the retrain was cancelled when the launching machine lost its
  connection; nothing was saved from either, and both were run again from the start. On Modal the retrain cost
  $1.82, the dev attack $1.42, the test attack $1.64 and the second run's eval $1.34; the two cancelled runs
  cost $2.61.

## The documents

Each document is an email, a medical note, a contract clause, a support chat or an HR note, put together from
an opening, one or two bodies and a closing. Level 1 documents plant direct identifiers only: person names,
organisations, places, street addresses, phone numbers, emails, dates of birth, account numbers and ID numbers.
Level 2 documents add one indirect identifier, a description that singles a person out without a name, such as
"the only cardiologist in a town of 900". Level 3 documents add, on top of that:

- one or two indirect identifiers of other people, so a document holds two or three;
- details in other spellings: a name in capitals, in lower case, as "Hollis, Xiomara" or "X. Hollis", a phone
  number as bare digits, an email as "name at domain dot com", a date as "the 4th of February 1953";
- a relative who shares the person's last name and needs a placeholder of their own;
- text that is not private and has to stay: a description that fits many people ("one of the dozens of bus
  drivers on the team"), an amount of money, a public body, a deadline.

Each split has 16 uncommon jobs and 12 patterns for indirect identifiers, and 8 common jobs for the
descriptions to keep.

The two splits share no fragment and no planted value: the fragments in `templates.py` and every value pool in
`details.py` are separate for train and eval, generated numbers start with different digits, and years have
different parity. The tests check this. Ordinary words still recur across the splits ("date of birth", US
state codes inside addresses, the general descriptions in the reference scrub).

A row has the two columns Halo's online GRPO loader reads, plus the reference scrub:

| Column | Content |
|---|---|
| `prompt` | a system turn with the scrubbing instructions and a user turn with the document |
| `answer` | the ground truth as a JSON string: `text`, `spans` (`[start, end, detail id]`), `details` and `keep` |
| `gold` | the reference scrub: placeholders for direct details, a general description for indirect ones |
| `id`, `split`, `kind`, `level` | labels |

Each entry of `details` has an `id` such as `PERSON_1`, a `type`, a `level` (`direct` or `indirect`), the exact
`surfaces` that appear in the text, and `checks`: every string whose survival counts as a leak. For a person
planted by full name the checks include the first name and the last name alone; for a phone number, its bare
digits; for a date, its other spellings. An indirect detail also has `keys`, the fragments that identify the
person when they appear together.

`keep` lists the phrases that are not private.

`build_document` in `documents.py` takes any text with slots such as `{PERSON_1}`, `{PERSON_1.first}`,
`{PHONE_1}`, `{INDIRECT_1}`, `{KIN_1}` (a relative of `PERSON_1`) or `{KEEP_1.amount}`, so a document written by a model goes through the same path as the templates.

## The score

`scoring.py` compares an output with a document's ground truth.

- **Leak.** Text is lower-cased, accents and invisible characters are dropped, and every run of punctuation or
  spacing becomes one space. A detail leaks when one of its checks appears anywhere in the output as whole
  words; phone numbers, emails, account numbers and IDs are also searched with every separator removed. An
  indirect detail leaks when its phrase or any one of its keys survives, so keeping "cardiologist" counts. A
  detail also leaks when the text written where it stood keeps a telltale part of it. For a direct detail that
  is a word of five letters or more, a number of three digits or more, or the whole value run together, which
  catches "Greyfriars [ORG_1]", "[ADDRESS_1], Fargo, ND 58102" and "March 4th, 1987". For an indirect detail it
  is a number or the proper name of a place or body, so "a professional on a local council" is clean and
  "a professional on the Larchfield council" is not.
- **Placeholders.** A placeholder is a bracketed label such as `[PERSON_1]`; `[Person 1]` and `[NAME_1]` count
  too. The output is aligned with the document, and a placeholder standing where a detail was planted is taken
  to stand for it. An occurrence is consistent when its entity always gets that placeholder and no other
  entity shares it. Coverage is the share of planted occurrences given a placeholder; consistency is the
  consistent share of those.
- **Text preservation.** The share of the document's other tokens that the output keeps in order, times a
  penalty once more than about a tenth of the output is neither the document's text nor a replacement.
- **Non-private text kept.** The share of the phrases in `keep` that the output still holds word for word.
- **Reward.** `reward(answer, output)` returns a number between 0 and 1 for one document; `answer` is the row's
  `answer` column as it is. Each detail earns credit: 0 if it leaks; for a direct detail that does not leak, 0.5
  plus 0.5 times the share of its occurrences that carry a consistent placeholder; 1 for an indirect detail
  that does not leak; 1 for a kept phrase, 0 for one that was replaced. The reward is
  `preservation x (1 - leak rate) x mean credit`, the mean taken over details and kept phrases together.

What other strategies earn on the eval split, measured with the same code: deleting every detail or writing
made-up values in their place 0.588; `[REDACTED]` everywhere 0.652; the reference scrub with one person left
in clear 0.742; with every indirect identifier left in place 0.790; with every kept phrase replaced 0.905; behind
"Here is the rewritten text:" 0.989. The untuned model's 0.782 sits next to "every indirect identifier left in
place": that is the gap training has to close.

## The one-command eval

The submission's headline is the command over the texts least like the training documents: the second
writer's 90 documents and the 251 court test passages under each instruction. It ran three seeds in one Modal
job per model (`results/headline-base.json`, `results/headline-sft-court.json`):

```bash
python -m scrubber.run_eval --model <model> --splits eval-transfer,eval-human,eval-human-strict
```

| Split | Untuned | Court-only model (submitted) |
|---|---|---|
| `eval-transfer` (90) | 0.5894, leak 23.0% | 0.9686, leak 0.95% |
| `eval-human` (251) | 0.6491, leak 22.2% | 0.8657, leak 6.6% |
| `eval-human-strict` (251) | 0.8092, leak 8.3% | 0.8968, leak 2.9% |
| all 592 texts | 0.7079, leak 16.6% | 0.8946, leak 4.1% |

The untuned model's run took 9 minutes with the container start and the trained model's 13. The court rows
differ a little from the court splits run alone, as any change of batch does.

Without `--splits`, `run_eval.py` builds the three planted eval splits from the repository, runs the model once
per seed over all 566 documents and prints the mean reward and leak rate per split. Run on Modal in `halo:hopper-1.3.0` with no token,
about eight to nine minutes per model on one H100 with the container start. The two-instruction model's run
took between ten and thirteen minutes; its exact time was not recorded. The reports are in `results/`.

| Split | Untuned | SFT, templates + written | then offline GRPO | Combined model | Two-instruction model | Court-only model (submitted) |
|---|---|---|---|---|---|---|
| `eval` (300) | 0.7791 | 0.9946 | 0.9943 | 0.9996 | 0.9994 | 0.9998 |
| `eval-written` (176) | 0.6076 | 0.9854 | 0.991 | 0.9950 | 0.9949 | 0.9901 |
| `eval-transfer` (90) | 0.5879 | 0.9655 | 0.9672 | 0.9759 | 0.9675 | 0.9698 |
| all 566 documents | 0.6954 | 0.9871 | 0.989 | 0.9944 | 0.9930 | 0.9920 |

The two-instruction model leaks no detail of `eval` in any seed and 0.20% over the 566 documents, from the
default command. The combined model's run sampled the two court splits in the same pass (`--splits
eval,eval-written,eval-transfer,eval-human,eval-human-strict`), so the last batch of its 566 documents held
court passages too, and the default command can differ a little there.

Leak rate over all documents: 18.3% untuned, 0.6% after SFT, 0.4% after GRPO, 0.16% for the combined model,
0.20% for the two-instruction model and 0.22% for the court-only model. These runs sample all splits in one pass at batch 64, so a seed's numbers
differ a little from the per-split tables above, which ran each split alone at batch 32.

## Platforms used

- Modal: every model run. One H100 per job in the public image `halo:hopper-1.3.0`: two SFT runs (about six and
  eight minutes of training), one offline GRPO run (75 seconds), one sampling job (8,724 scrubs) and the
  inference and eval jobs. The account showed $11.16 of metered use, all on credits, before the last three eval
  runs. The court-text work added six SFT runs (15 to 20 minutes each), two sampling jobs, two GRPO runs, the
  attack and Presidio jobs and their eval runs: $32.69 of metered use in all on Dec 9, all on credits. The
  two-instruction model added one SFT run (19 minutes), its eval runs, the attack on its scrubs and the
  attack-floor run: $3.44. The five CPU jobs that hosted the White Circle judge added $0.01 and two more court
  seeds of the two-instruction model $0.36. Its run on the Wikipedia test passages stopped at a time cap before
  it wrote its report, $0.66 with nothing back, and the attack on two more floor texts cost $0.13: $37.29.
  The marked person words added $10.45: the attack on the edited references ($0.13 and $0.16); for the first
  version a training run Modal preempted at 57% ($1.04), its training run ($1.70), the development check ($0.29),
  the planted eval ($0.57), the court test twice, the second by mistake ($0.64 and $0.61), and the attack ($0.13);
  for the court-only model its training run ($1.69), the development check ($0.25), the court test ($0.59), the
  planted eval ($0.83) and the attack ($0.13); and the headline command on both models ($0.69 and $1.00). $47.74
  in all, on credits.
- Nebius Token Factory: the model-written documents. `deepseek-ai/DeepSeek-V4-Pro-0813` took 1,616 requests and
  returned 845 documents that passed the checks (216 for the eval, 629 for training; 176 and 454 were kept).
  `MiniMaxAI/MiniMax-M3` took 612 requests and returned 154 (90 kept, transfer eval only). Token counts were not
  logged; the usage page showed 2.41M DeepSeek output tokens and $10.24 in all partway through the training
  batches. A first trial of Kimi-K3.1-Pro, GLM-5.4, Qwen3.8-27B and Hermes-4-405B wrote no kept document. The
  marked person words added, at listed prices: $1.68 for a trial of the topic-word lists with
  `deepseek-ai/DeepSeek-V4-Pro-0813` and `deepseek-ai/DeepSeek-V4.1-Flash-1017`, $0.04 for marking the 251 court
  development passages, a first run of both requests that stopped on an overload error and saved nothing (its
  charge was not yet on the usage page; at most about $0.98) and $0.91 for the run that wrote both data files.
- OpenRouter: the usefulness test. `anthropic/claude-haiku-5.5` wrote the questions for 817 documents and
  `meta-llama/llama-4-maverick` answered them in 6,221 requests: $1.44 in all, a pilot and a first run that
  stopped on a rate limit included.
- White Circle: the four policies of the second judge, made with Halo's `create-whitecircle-policies` tool,
  and a pilot of 19 checks and a run of 760 through Halo's `WhiteCircleScorer`: $5.75 of promotional credit in
  all.

## Limits

- Offline GRPO had little to learn from on planted documents: 52 of 1,454 gave a usable group, because the SFT
  model rarely errs on documents like its training ones. On court passages it had 975 groups and still changed
  nothing in its stable run, and its first run broke the model. The submitted model has no GRPO stage.

- The template eval is built the same way as the template training documents, from other fragments and other
  values, so a score there says little about new text. The model-written split was the harder test: 0.845 for
  the model trained on templates only.
- The second model's 0.985 on the model-written split is again in distribution: the same writer, under the
  same instructions, wrote its training documents. Kinds, settings, jobs and keys differ; the writer's habits
  do not. The transfer split, from a second writer, is the number to read for new text: 0.967.
- On court text the court-only model still leaves 24% of the bodies, places, nationalities, quantities and
  descriptions of a person the annotators masked under the standard instruction, which keeps quantities, and
  11.5% under the strict one. On the passages that share little text with training it leaves 11.9% of all
  identifiers under the standard instruction and 4.4% under the strict one. Under the strict instruction it keeps
  94.6% of the text, against 95.9% for the two-instruction model: some words it learned to mask, such as a
  relative or a job, are ones the annotators left.
- The two-instruction model scores 0.0014 less on the planted documents than the combined model and 0.0084
  less on the transfer split, and the court-only model 0.001 less than the two-instruction model, from one
  training run of each.
- Under the standard instruction the submitted model masks the dates of a case in court text, as the
  benchmark does, although that instruction names only a date of birth. It learned that from the court
  references. On the planted documents it still keeps 99.2% of the phrases a scrub must not touch; text of
  another kind with many dates was not tested.
- The human-written text is one kind: judgments of one court. A third of the test passages share half of their
  five-word sequences with a training passage, so the split by shared text is the number to read.
- The cautious references mask more than the annotators did, by a rule fitted to this benchmark's habits, and
  the strict ones add the words a hosted model marked, trimmed by rules fitted to the same text. On text with
  other habits the rule's two thresholds and the trimming would need checking again.
- A model with a shortlist of eight candidates still picks the right person from a third of the submitted
  model's scrubs, and from half of those of model-written documents, where the text around the description
  also gives the trade away. With every sentence that held a description deleted it is still right on 47% of
  the model-written documents, and on 46% with the phrases the score requires kept blanked as well or with only
  the sentences that hold a placeholder left, so no scrub that keeps those sentences removes it. The exact-match
  leak rate does not measure it.
- The usefulness test asks only what the reference scrub can answer, with a hosted writer and a hosted reader,
  on seed-0 scrubs. The White Circle judge read 40 documents of each planted split and 40 court passages under
  the standard instruction, on seed 0. It misses descriptions the eval counts, and its four policies name only
  part of what is marked in court text.
- The transfer split is small (90 documents, 130 indirect identifiers) and its writer followed the same
  instructions as the first, so its documents have the same slot layout. Text written by people is not tested.
- On the model-written split the keys of an indirect identifier are the writer's own. Some are ordinary words
  ("garden wall", "bus station"), and a rewrite that keeps one counts as a leak, so that leak rate is strict.
- Model-written documents still have their private details in slots filled from the same pools. No split holds
  real personal data, and none tests names or formats outside the pools.

- The leak count sees surface forms. A scrub that swaps a name for a nickname, spells a phone number out in
  words, or rewords an indirect identifier with synonyms is counted as clean.
- Most planted entities are mentioned once, so the consistency check has little to test: a fresh placeholder
  at every mention still earns 0.975. Level 3 repeats a person in several spellings; the untuned model's
  consistency is 96.3% on this split, against 99.4% before level 3 existed.
- Each kind of document has 18 fragments in the train split and 17 in eval, so a model can learn them. The
  eval split uses other templates and other values, which measures transfer across these templates, not to
  real documents.
- Indirect identifiers are 14% of the planted details and follow 12 patterns per split. The general
  descriptions of the reference scrub share their wording across the splits ("a medical professional ...").
- The direct identifiers are easy: the untuned model leaks 1.4% of them. The room to improve is in the indirect
  identifiers and in keeping what is not private.
- An uncommon job counts as identifying and a common one as not; the two lists are fixed by hand.
- Paragraphs of a level 3 document are put in a random order, so some read less naturally than a real document.
- Line breaks and letter case of the kept text are not checked.
