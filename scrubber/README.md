# Privacy scrubber: data and eval

Two pieces of the privacy-scrubber entry, both pure Python with no dependency beyond the standard library:

- a generator of synthetic documents with planted private details and their ground truth;
- an offline eval that counts which planted details survive a scrub, and a reward built from the same count.

Generating and scoring import nothing from Halo, need no GPU and call no API; they run on Python 3.11 or newer.
Running a model (`infer.py`) needs torch and transformers, which the Halo image has.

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
the passages (the first of each case and one more) and `data/tab-eval.jsonl` holds them. No model here was trained
on this text or on anything like it. Leak rate by the benchmark's kinds, mean of three seeds:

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
| `eval-written` | 0.354 (39.2%) | 0.6077 (23.1%) | 0.991 (0.2%) |
| `eval-transfer` | 0.313 (41.2%) | 0.5879 (23.1%) | 0.9671 (1.2%) |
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

- The tuned models cut the attacker from 98% to 60%, and they sit at the level of the reference scrub: they do
  what the references teach.
- The reference scrub is itself re-identified six times in ten. A general description ("a local tradesperson
  who stores equipment near the water") still fits one candidate better than seven others.
- With the description replaced by "someone", template documents fall to chance, so there the description is
  the whole leak. Model-written documents stay near 50%: their surrounding text also talks about the person's
  trade. A scrubber that only rewrites the identifying phrase cannot remove that.
- The setting favours the attacker: eight candidates with very different jobs. The leak rate above is the
  share of identifiers left in their written form; this table is what a shortlist still gives away.

```bash
modal run scrubber/modal_jobs.py::attack --systems systems.json --out scrubber/results/attack.json
```

`systems.json` holds `{system: {document id: scrubbed text}}`. Results are in `results/attack.json` and
`results/attack-ablation.json`.

## A strict mode for the benchmark's standard

`STRICT_PROMPT` in `documents.py` asks for the benchmark's wider standard: every date, body, place, nationality,
age and quantity that could help identify the person. `eval-human-strict.jsonl` is the same 251 passages under
it. `configs/sft-strict.yaml` trains on the 2,454 documents above plus 2,022 passages cut from the benchmark's
1,014 training cases (`data/tab-train.jsonl`, no case shared with the test file), about 15 minutes on one H100.
Leak rate on the court passages, mean of three seeds:

| Model and instruction | All 1,863 | Dates | Bodies, places, nationality, quantities | Text preservation | Reward |
|---|---|---|---|---|---|
| Untuned, standard instruction | 22.5% | 19.7% | 49.1% | 97.9% | 0.645 |
| Untuned, strict instruction | 8.5% | 3.4% | 33.7% | 94.6% | 0.810 |
| Strict-trained, standard instruction | 23.0% | | | 99.2% | 0.680 |
| Strict-trained, strict instruction | 11.2% | 3.9% | 43.8% | 98.3% | 0.800 |

The instruction does most of the work: it alone takes the untuned model from 22.5% to 8.5%. Training on the
benchmark's passages did not beat that. The trained model keeps more of the text and leaks a little more: the
annotators leave many bodies and places unmarked case by case, and the model learned to be as selective. It
keeps the planted splits (0.9951, 0.9854 and 0.9629) and follows the instruction it is given. It is an
experiment and not the submitted model.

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

`run_eval.py` builds the three eval splits from the repository, runs the model once per seed over all 566
documents and prints the mean reward and leak rate per split. Run on Modal in `halo:hopper-1.3.0` with no token,
about eight to nine minutes per model on one H100 with the container start. The reports are in `results/`.

| Split | Untuned | SFT, templates + written | then offline GRPO |
|---|---|---|---|
| `eval` (300) | 0.7791 | 0.9946 | 0.9943 |
| `eval-written` (176) | 0.6077 | 0.9853 | 0.991 |
| `eval-transfer` (90) | 0.5879 | 0.9654 | 0.9671 |
| all 566 documents | 0.6954 | 0.9871 | 0.989 |

Leak rate over all documents: 18.3% untuned, 0.6% after SFT, 0.4% after GRPO. These runs sample all splits in one
pass at batch 64, so a seed's numbers differ a little from the per-split tables above, which ran each split alone
at batch 32.

## Platforms used

- Modal: every model run. One H100 per job in the public image `halo:hopper-1.3.0`: two SFT runs (about six and
  eight minutes of training), one offline GRPO run (75 seconds), one sampling job (8,724 scrubs) and the
  inference and eval jobs. The account showed $11.16 of metered use, all on credits, before the last three eval
  runs.
- Nebius Token Factory: the model-written documents. `deepseek-ai/DeepSeek-V4-Pro-0813` took 1,616 requests and
  returned 845 documents that passed the checks (216 for the eval, 629 for training; 176 and 454 were kept).
  `MiniMaxAI/MiniMax-M3` took 612 requests and returned 154 (90 kept, transfer eval only). Token counts were not
  logged; the usage page showed 2.41M DeepSeek output tokens and $10.24 in all partway through the training
  batches. A first trial of Kimi-K3.1-Pro, GLM-5.4, Qwen3.8-27B and Hermes-4-405B wrote no kept document.

## Limits

- Offline GRPO had little to learn from: 52 of 1,454 documents gave a usable group, because the SFT model
  rarely errs on documents like its training ones. Its gain on the transfer split is inside the seed spread.

- The template eval is built the same way as the template training documents, from other fragments and other
  values, so a score there says little about new text. The model-written split was the harder test: 0.845 for
  the model trained on templates only.
- The second model's 0.985 on the model-written split is again in distribution: the same writer, under the
  same instructions, wrote its training documents. Kinds, settings, jobs and keys differ; the writer's habits
  do not. The transfer split, from a second writer, is the number to read for new text: 0.967.
- On human-written court text the tuned models are no better overall than the untuned one: they remove names
  and case numbers almost completely and keep the dates, courts and nationalities the benchmark also marks.
- A model with a shortlist of eight candidates still picks the right person from a tuned model's scrub 60% of
  the time, the same as from the reference scrub. The exact-match leak rate does not measure that.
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
