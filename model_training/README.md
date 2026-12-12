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
