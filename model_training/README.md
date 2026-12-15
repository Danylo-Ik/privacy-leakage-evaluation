# Model training: masking

Rule-based, NER and LLM maskers plus degradation conditions. Output `masked_docs.jsonl` per docs/SCHEMA.md (offsets into the original text). Start from `seed_tools.apply_masking()` and `gold_conditions()`.

Note: build the name gazetteer from a generic Ukrainian name list, not from population.csv.

## Controlled conditions

```
python model_training/conditions.py data/seed            # or data/sample, data/full
python model_training/conditions.py data/full --seeds 3  # extra drop-out runs
```

Writes every gold condition to `DATA_DIR/masked_docs.jsonl` and lists the rows that turned out identical to `gold_full`. Run `python seed_tools.py validate DATA_DIR` afterwards. Note that `python seed_tools.py build` rewrites the seed file with only the first four conditions; rerun this script after it.

RQ3 morphology conditions (also in `conditions.py`): `gold_nominative_only` masks names only in the nominative and leaves every oblique-case name span open; `gold_keep_diminutive` leaves diminutives open. To add them to a file that already has system rows, regenerate the conditions without touching the systems:

```
uv run model_training/run_all.py data/full --systems "" --merge
```

## Surrogates (RQ3)

`surrogates.py` turns existing rows into versions with made-up names instead of `ОСОБА_n` (other placeholders stay): `<base>_sur_naive` (random name, any gender, always nominative) and `<base>_sur_aware` (same gender and surname class, every word in the case of the word it replaces). Offsets are the base row's, so recall is unchanged; only the attack changes. Surrogate names never come from the synthetic population.

```
uv run model_training/surrogates.py data/full                     # bases: gold_full and the 5 systems
uv run model_training/surrogates.py data/full --bases gold_full --modes aware
```

Hand check on the real decisions: `surrogate_check.py sample` picks 30 person mentions, one per decision, from `ner13+llm_sur_aware` and writes `data/real/surrogate_check.csv` (gitignored) with the surrogate marked `[[...]]` in its context and the naive version next to it; no original name is written. Fill `ok` (y/n) and, for n, `error` (case, gender, not_a_name, other); `score` prints the counts and a 95% interval. Result: 26 of 30 agree (87%, 70–95%); errors: case 2, gender 1, other 1.

```
uv run model_training/surrogate_check.py sample data/real
uv run model_training/surrogate_check.py score data/real/surrogate_check.csv
```

## Combined masker (RQ4)

`combine.py` builds `ner13+llm` from the finished `ner13` and `llm` rows: every span either system masked, one placeholder per person across both. `run_all.py` and `mask_real.py` rebuild it whenever `ner13` or `llm` is run; to rebuild by hand: `uv run model_training/combine.py data/full`. On `data/full` it hides 0.81 of QI spans (ner13 0.62) and fully protects 12% of targets (every other system ~0%), at 0.10 over-masking.

## Real decisions (RQ4, real data)

`mask_real.py` runs the maskers on any JSONL of texts, e.g. the 240 test decisions; the id and text fields are guessed and printed. Output goes to `data/real/` (gitignored, never committed). Gold annotations are not needed to mask; `score_real.py` scores against the test set's own annotations and prints numbers only. Long texts are sent to the LLM in pieces of about 6,000 characters (`MASK_LLM_CHUNK_CHARS`), cut at paragraph ends.

```
uv run model_training/mask_real.py PATH/TO/court_cases.jsonl --systems rule,spacy,stanza,ner13   # Mac, no GPU
uv run model_training/mask_real.py PATH/TO/court_cases.jsonl --systems llm --merge                # needs the GPU server
```

```
uv run model_training/score_real.py data_drive/test/240-deanonymized-court-decisions_pii-test.jsonl   # writes data/real/scores.csv
```

On the 240 test decisions (share of gold mentions hidden; "persons" = people with every mention hidden; "all persons" = decisions in which every person is fully hidden; 95% bootstrap intervals in `scores.csv`):

| system | mentions | persons | all persons | over-masking |
|---|---|---|---|---|
| rule | 0.81 | 0.99 | 0.93 | 0.56 |
| spacy | 0.91 | 0.94 | 0.79 | 0.71 |
| stanza | 0.91 | 0.97 | 0.86 | 0.75 |
| ner13 | 0.93 | 0.92 | 0.74 | 0.72 |
| llm | 0.96 | 0.96 | 0.86 | 0.70 |
| ner13+llm | 0.99 | 1.00 | 0.98 | 0.74 |

Over-masking is high for every system mostly because the registry leaves dates, courts and judges visible. The LLM run: ok=228, retry=12, failed=0; some names were skipped because the model copied them with a typo (a changed letter, a Latin "a"), so they could not be found in the text.

## Utility (RQ4)

`utility.py` measures how much of the text each version keeps, against the original: chrF (character 6-grams, β = 2, the sacreBLEU definition, 100 = unchanged), the share of characters masked, and over-masking: the share of letters and digits outside gold spans that were masked anyway. Surrogates and the neutral rewrite are scored on their final text, so their edits count. 95% bootstrap intervals over documents in the CSV. It prints numbers only, so it runs on the real decisions too.

```
uv run model_training/utility.py data/full                     # writes data/full/utility.csv
uv run model_training/utility.py data/real --gold data_drive/test/240-deanonymized-court-decisions_pii-test.jsonl
```

Synthetic (146 documents; top-1 at N = 100 from `data/full/results/summary.csv`):

| version | chrF | masked % | over-masking % | top-1 |
|---|---|---|---|---|
| unmasked | 100 | 0 | 0 | 99.3 |
| rule | 77.3 | 19.7 | 0.7 | 61.6 |
| spacy | 76.5 | 20.6 | 0.6 | 59.6 |
| stanza | 76.2 | 20.9 | 0.6 | 56.8 |
| llm | 73.9 | 22.2 | 1.5 | 35.6 |
| ner13 | 73.5 | 22.6 | 2.6 | 38.4 |
| ner13+llm | 70.6 | 25.2 | 3.9 | 25.3 |
| gold_full | 70.3 | 25.9 | 0 | 13.7 |
| gold_full_neutral | 63.3 | 26.2 | 0 | 15.3 |

Text kept and re-identification fall together: no system is clearly better than another on both (llm and ner13 are within each other's intervals on both). ner13+llm keeps as much text as the gold masking (70.6 against 70.3) but spends 3.9% of it on words that needed no hiding, and still leaves quasi-identifiers open. The neutral rewrite costs 7 more chrF points than `gold_full`; chrF counts reworded grammar as lost even where the meaning stays. Surrogates raise chrF by 1.4–3.3 points over placeholders, because invented names share letters with real ones.

Real decisions (240; gold = the test set's annotations, which leave judges, courts and dates open):

| system | chrF | masked % | over-masking % |
|---|---|---|---|
| rule | 86.4 | 12.8 | 7.7 |
| llm | 78.4 | 21.0 | 16.4 |
| spacy | 77.3 | 21.6 | 17.3 |
| ner13 | 76.6 | 22.3 | 18.0 |
| ner13+llm | 74.3 | 24.7 | 20.5 |
| stanza | 74.0 | 24.3 | 20.6 |

The rule masker keeps the most text because it misses most addresses and numbers (recall 0.36 and 0.12 above). ner13+llm hides a fifth of the text that the registry would leave open, half to two thirds of it organisations (mostly courts) and a quarter dates; the LLM alone is the best trade-off of the single systems (mention recall 0.96 at 16.4% over-masking). The over-masking column in the recall table above is a different ratio: the share of masked characters that fall outside gold.

## Gender (RQ3)

`gender_marks.py` counts words that show a masked person's gender (past-tense verbs, feminine role nouns, pronouns) in sentences about a masked person or a first-person narrator. `neutral.py` asks the masking LLM to rewrite `gold_full` without them (prompt `docs/prompts/neutral_v2.md`; v1 lost 2 of 3 pilot rewrites because it counted a placeholder repeated in place of a pronoun as an error); rows `gold_full_neutral` keep the placeholders and the base spans, so the attacker's gender guess on them is the upper bound of what removing grammar can achieve. Rewrites without thinking; a rewrite that still has markers gets up to two fix rounds with thinking (`docs/prompts/neutral_fix_v1.md`), and one that keeps losing a placeholder a last try with thinking. On `data/full`: 137 of 146 usable (9 have `neutral_failed: true`, exclude them), gender markers 5.4 → 1.2 per document, documents with any 0.49. Most of what is left is the court ("суд дійшов", "встановив") or not about a person; 4 pronouns remain. Masculine role nouns ("переможцем") are kept as generic forms.

On the 240 test decisions masked with their own annotations (totals only): 86.2% have a gendered word in a sentence about a masked person, 3.3 per decision; 52.9% have a feminine one (masculine verbs often belong to the court); 82 pronouns. ner13+llm output: 86.7%, 3.4 per decision.

```
uv run model_training/gender_marks.py data/full --systems gold_full,gold_full_neutral
uv run model_training/neutral.py data/full --limit 3     # look at 3 rewrites, writes nothing
uv run model_training/neutral.py data/full
```

## Systems

| system | finds names with | finds codes, dates, amounts, addresses with |
|---|---|---|
| `rule` (`rule_masker.py`) | first-name gazetteer (`resources/first_names_uk.txt`) in all cases via pymorphy3, patronymic and surname suffixes, initials, name-order and trigger-word context, surname propagation | `regex_rules.py` |
| `spacy` (`spacy_masker.py`) | `uk_core_news_trf` NER (PER/LOC/ORG/MISC) | `regex_rules.py` |
| `llm` (`llm_masker.py`) | zero-shot Qwen3-32B (self-hosted vLLM), prompt `docs/prompts/mask_v2.md`, all 8 categories | same prompt |
| `ner13` (`spacy_masker.py`) | `uk_ner_web_trf_13class` (RoBERTa-large on NER-UK 2.0): persons, places, organisations, **jobs** (JOB → DEM), dates, money, quantities; DOC, ART and PCT are left alone | `regex_rules.py` |
| `stanza` (`stanza_masker.py`) | Stanza Ukrainian NER (NER-UK 1.0, 4 types) | `regex_rules.py` |

All three produce plain spans; `common.to_row()` resolves overlaps (longest wins), groups name mentions of one person (`cluster_persons`) and numbers placeholders.

The LLM used for the reported outputs is **Qwen3-32B**, deliberately a different model family from the generator (Gemma 4). Its answers are aligned back to the text by the masker itself (exact and inflected forms, name parts), so offsets are always exact. If an answer is empty or not valid JSON (thinking used up the token budget, or the model looped), it is retried once without thinking and with a mild repetition penalty; a cut-off answer keeps the complete mentions it has. Every `llm` row carries `llm_status` (`ok`, `retry`, `salvaged` or `failed`); a `failed` row is unmasked and also has `llm_failed: true`, so exclude it. On `data/full`: ok=140, retry=7, failed=0.

```
uv sync --group masking                                      # spaCy + uk_core_news_trf, about 1.5 GB
export LLM_BASE_URL=... LLM_API_KEY=... LLM_MODEL=...        # any OpenAI-compatible endpoint
uv run model_training/run_all.py data/sample                 # conditions + all systems
uv run model_training/run_all.py data/seed --systems rule    # quick check
```

Extra NER systems (`ner13`, `stanza`). The `uk_ner_web_trf_13class` wheel has the version `any` in its metadata, which uv and pip refuse, and it declares spaCy <3.8 while the project uses 3.8. So it is not installed: it is unzipped into `.cache/models/` (not in git), where `ner13` finds it by default (`NER13_MODEL` overrides the path):

```
uv sync --group masking --inexact                            # adds stanza
mkdir -p .cache/wheels .cache/models
curl -L -o .cache/wheels/uk_ner_web_trf_13class.whl https://huggingface.co/dchaplinsky/uk_ner_web_trf_13class/resolve/main/uk_ner_web_trf_13class-any-py3-none-any.whl   # 1.3 GB
unzip -q .cache/wheels/uk_ner_web_trf_13class.whl -d .cache/models/uk_ner_web_trf_13class
uv run model_training/run_all.py data/full --systems ner13,stanza --no-conditions --merge
```

`--merge` keeps the rows already in the file (conditions, `rule`, `spacy`, `llm`) and replaces only the systems run now.

`run_all.py` writes `masked_docs.jsonl`, validates it and prints *dev* scores from `common.score()` (span recall by category / DI-QI / case / name part, entity recall, over-masking). If a requested system fails (no model, closed tunnel, no `.env`), it does **not** overwrite the file unless `--allow-missing` is given. LLM answers are cached in `.cache/llm/` (not in git), so a rerun needs no GPU unless the prompt, model or settings change.

Rules were written against the 5 seed docs, so seed scores are optimistic; judge them on the pilot. Known natural misses of `rule`: bare adjectival surnames with no name context, diminutives not in the list, occupations, family and other DEM/MISC facts.
