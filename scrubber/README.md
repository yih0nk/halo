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

# 1. Write train.jsonl (2,000 documents) and eval.jsonl (300 documents). Same seed, same files.
python3 -m scrubber.generate --out $OUT/data --seed 0

# 2. Write the outputs of a model-free scrubber: identity, regex, empty or gold.
python3 -m scrubber.baselines regex --data $OUT/data/eval.jsonl --out $OUT/regex.jsonl

# 3. Score a file of outputs. This is the one eval command; --json also saves the report.
python3 -m scrubber.evaluate --data $OUT/data/eval.jsonl --outputs $OUT/regex.jsonl

# 4. Run a model over the documents (needs a GPU with torch and transformers), then score it with command 3.
python -m scrubber.infer --model Qwen/Qwen3-4B-Instruct-2507 --data $OUT/data/eval.jsonl --out $OUT/base.jsonl --seed 0

# The same on a Modal H100 in the public Halo image, three seeds: writes $OUT/base/outputs-seed<N>.jsonl.
modal run scrubber/modal_jobs.py::baseline --out $OUT/base

# Tests
python3 -m pytest scrubber/tests -q
```

An outputs file holds one JSON object per line, `{"id": "eval-00000", "output": "<the scrubbed text>"}`. A
document with no output is scored as an empty scrub and counted under "without an output".

## Baselines

Eval split, seed 0, 300 documents, 2,043 planted details (1,893 direct, 150 indirect). Reproduce each row with
commands 2 and 3.

| Scrubber | Leak rate | Direct | Indirect | Placeholder coverage | Placeholder consistency | Text preservation | Reward |
|---|---|---|---|---|---|---|---|
| `identity` (changes nothing) | 100.0% | 100.0% | 100.0% | 0.0% | n/a | 100.0% | 0.000 |
| `regex` (emails, phones, numbers) | 69.4% | 66.9% | 100.0% | 29.7% | 100.0% | 100.0% | 0.119 |
| `empty` (deletes everything) | 0.0% | 0.0% | 0.0% | 0.0% | n/a | 0.0% | 0.000 |
| `gold` (reference scrub) | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | 1.000 |
| `Qwen/Qwen3-4B-Instruct-2507`, untuned | 7.8% | 1.0% | 93.1% | 99.2% | 99.4% | 99.8% | 0.853 |

Leak rate of the regex scrubber by type: 0% for `EMAIL`, `PHONE`, `ACCOUNT` and `ID`; 50.0% for `DATE` (it
catches numeric dates and misses "March 4, 1987"); 100% for `PERSON`, `ORG`, `PLACE`, `ADDRESS` and `INDIRECT`.

The untuned model row is the mean of three sampling seeds (temperature 0.7, top-p 0.8) with the prompt in the
`prompt` column; per seed the leak rate is 7.7%, 7.8% and 7.9% and the reward 0.854, 0.854 and 0.852. It already
replaces almost every direct identifier (`ORG` leaks most, 5.2%) and leaves 139 to 141 of the 150 indirect
identifiers in place.

Lower is better for the leak rate, higher for the rest. `identity` and `empty` both score a reward of 0, so
neither leaking everything nor deleting everything pays.

## The documents

Each document is an email, a medical note, a contract clause, a support chat or an HR note, put together from
an opening, one or two bodies and a closing. Level 1 documents plant direct identifiers only: person names,
organisations, places, street addresses, phone numbers, emails, dates of birth, account numbers and ID numbers.
Level 2 documents add one indirect identifier, a description that singles a person out without a name, such as
"the only cardiologist in a town of 900".

The two splits share no fragment and no planted value: the fragments in `templates.py` and every value pool in
`details.py` are separate for train and eval, generated numbers start with different digits, and years have
different parity. The tests check this. Ordinary words still recur across the splits ("date of birth", US
state codes inside addresses, the general descriptions in the reference scrub).

A row has the two columns Halo's online GRPO loader reads, plus the reference scrub:

| Column | Content |
|---|---|
| `prompt` | a system turn with the scrubbing instructions and a user turn with the document |
| `answer` | the ground truth as a JSON string: `text`, `spans` (`[start, end, detail id]`) and `details` |
| `gold` | the reference scrub: placeholders for direct details, a general description for indirect ones |
| `id`, `split`, `kind`, `level` | labels |

Each entry of `details` has an `id` such as `PERSON_1`, a `type`, a `level` (`direct` or `indirect`), the exact
`surfaces` that appear in the text, and `checks`: every string whose survival counts as a leak. For a person
planted by full name the checks include the first name and the last name alone; for a phone number, its bare
digits; for a date, its other spellings. An indirect detail also has `keys`, the fragments that identify the
person when they appear together.

`build_document` in `documents.py` takes any text with slots such as `{PERSON_1}`, `{PERSON_1.first}`,
`{PHONE_1}` or `{INDIRECT_1}`, so a document written by a model goes through the same path as the templates.

## The score

`scoring.py` compares an output with a document's ground truth.

- **Leak.** Text is lower-cased, accents and invisible characters are dropped, and every run of punctuation or
  spacing becomes one space. A detail leaks when one of its checks appears anywhere in the output as whole
  words; phone numbers, emails, account numbers and IDs are also searched with every separator removed. An
  indirect detail leaks when its phrase or any one of its keys survives, so keeping "cardiologist" counts. A
  detail also leaks when the text written where it stood keeps a telltale part of it: a word of five letters
  or more, a number of three digits or more, or the whole value run together. That catches
  "Greyfriars [ORG_1]", "[ADDRESS_1], Fargo, ND 58102" and "March 4th, 1987".
- **Placeholders.** A placeholder is a bracketed label such as `[PERSON_1]`; `[Person 1]` and `[NAME_1]` count
  too. The output is aligned with the document, and a placeholder standing where a detail was planted is taken
  to stand for it. An occurrence is consistent when its entity always gets that placeholder and no other
  entity shares it. Coverage is the share of planted occurrences given a placeholder; consistency is the
  consistent share of those.
- **Text preservation.** The share of the document's other tokens that the output keeps in order, times a
  penalty once more than about a tenth of the output is neither the document's text nor a replacement.
- **Reward.** `reward(answer, output)` returns a number between 0 and 1 for one document; `answer` is the row's
  `answer` column as it is. Each detail earns credit: 0 if it leaks; for a direct detail that does not leak, 0.5
  plus 0.5 times the share of its occurrences that carry a consistent placeholder; 1 for an indirect detail
  that does not leak. The reward is `preservation x (1 - leak rate) x mean credit`.

What other strategies earn on the eval split, measured with the same code: deleting every detail or writing
made-up values in their place 0.536; `[REDACTED]` everywhere 0.614; the reference scrub with one person left
in clear 0.715; the reference scrub behind "Here is the rewritten text:" 0.985.

## Limits

- The leak count sees surface forms. A scrub that swaps a name for a nickname, spells a phone number out in
  words, or rewords an indirect identifier with synonyms is counted as clean.
- Most planted entities are mentioned once, so the consistency check has little to test: a fresh placeholder
  at every mention still earns 0.979. Templates with more repeated mentions would fix this.
- Each kind of document has nine fragments in the train split and eight in eval, so a model can learn them. The
  eval split uses other templates and other values, which measures transfer across these templates, not to
  real documents.
- Indirect identifiers are 7% of the planted details and follow four or five patterns per split.
- The direct identifiers are too easy: the untuned model leaks 1.0% of them, so on this split only the indirect
  identifiers leave room to improve.
- Line breaks and letter case of the kept text are not checked.
