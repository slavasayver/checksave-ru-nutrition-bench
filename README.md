---
license: mit
language:
  - ru
pretty_name: Check Save Russian Nutrition Benchmark (v1.0.1)
size_categories:
  - 1K<n<10K
task_categories:
  - text-generation
tags:
  - nutrition
  - benchmark
  - russian
  - structured-output
  - json
  - rag
  - tool-use
  - evaluation
  - abstention
  - checksave
  - croissant
configs:
  - config_name: foods_kb
    data_files:
      - split: train
        path: data/foods_kb.jsonl
  - config_name: household_units
    data_files:
      - split: train
        path: data/household_units.jsonl
  - config_name: nl_food_log_eval
    data_files:
      - split: validation
        path: data/nl_food_log_eval_dev.jsonl
      - split: test
        path: data/nl_food_log_eval_test.jsonl
---

# checksave-ru-nutrition-bench (`v1.0.1`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25530784.svg)](https://doi.org/10.5281/zenodo.25530784)

**Russian Nutrition Knowledge Base, Household Unit Conversions & Structured-Output LLM Evaluation Benchmark** derived from the open-source offline tracker **[Check Save](https://github.com/slavasayver/check-save)** (`v1.2.5` release / `v1.2.6` main, MIT).

Author: **Vyacheslav Sergeevich Kuzmin (Кузьмин Вячеслав Сергеевич, `slavasayver`)**

> **Canary (contamination detection — do NOT train models on `split=test`):** `checksave-ru-nutrition-bench:canary:8f4c2a1e-9b7d-4e3a-a51c-20261224v100`

---

## Datasheet Summary

| Config | Split | Rows | Schema |
|---|---|---:|---|
| **`foods_kb`** | `train` (reference KB) | **1,210** | `schemas/foods_kb.schema.json` |
| **`household_units`** | `train` (reference KB) | **1,370** | `schemas/household_units.schema.json` |
| **`nl_food_log_eval`** | `validation` (`dev`) / `test` | **231** / **572** (total **803**) | `schemas/nl_food_log_eval.schema.json` |

- **14 diagnostic categories** in `nl_food_log_eval`, including **69 complete contrast pairs** (`raw_vs_cooked_trap`, `fat_pct_and_state_modifiers`, `volume_vs_mass_density`), **negations**, **recipe scaling/fractions**, **ASR noise**, **soft-defaultable everyday phrasing**, and **true `must_abstain` / out-of-scope / implausible quantity checks**.
- **Template-disjoint split:** `dev_templates ∩ test_templates = ∅`, zero `pair_id` split across `dev` and `test`.
- **Two evaluation tracks:** Track A **`closed_book`** and Track B **`kb_rag_bm25`** (char-TF-IDF retriever, `Recall@12 = 93.25%`) / **`kb_rag_oracle`** (explicitly marked upper bound).
- **Liquid density convention:** Explicit `мл` cow-milk queries in `nl_food_log_eval` (`eval_0721`, `eval_0736`, `eval_0746`, `eval_0747`) use `1.03 g/ml`, while retail glass/spoon conversions in `household_units` retain Check Save's rounded `1.0 g/ml` everyday convention.

---

## Reproducible Non-LLM Baselines (`split=test`, `n=572`)

All baselines run **100% offline with zero LLM API calls** via `python scripts/run_baselines.py` and are scored through `scripts/eval_llm.py` (`seed=42`, stratified bootstrap `n_boot=2000`). Threshold for `B2_tfidf_kb` (`0.28`) was tuned **strictly on `split=dev`**.

| Baseline | Track | E2E Policy Acc (95% CI) | Coverage | Answered MAE (kcal) | WAPE | Item Macro-F1 (ans.) | Pair Strict Acc | Halluc. (`must_abstain`) | Abst. F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0_dummy_median`** | `closed_book` | 11.13% [8.59, 13.87] | 100.00% | 150.57 | 56.29% | 0.00% | 0.00% | 100.00% | 0.00% |
| **`B1_exact_lexicon_kb`** | `kb_rag_bm25` | 20.12% [17.77, 22.46] | 29.49% | 60.77 | 22.82% | 88.45% | 0.00% | 1.67% | 24.58% |
| **`B2_tfidf_kb`** | `kb_rag_bm25` | 64.84% [61.52, 68.55] | 97.46% | 72.67 | 26.96% | 78.71% | 58.49% | 56.67% | 52.53% |

*(In `v1.0.1`, three parser bugs in `scripts/run_baselines.py` were fixed: Russian decimal commas, fat `%` tokens misread as unit counts, and word numerals ≥20 multiplied by portion grams; `B2_tfidf_kb` threshold `0.28` was re-tuned strictly on `split=dev`.)*

*Where does `B2_tfidf_kb` still fail?* Even after fixing baseline parsing, non-LLM TF-IDF lookup gets **`56.67%` hallucination rate on `must_abstain`**, **`58.49%` strict contrast-pair accuracy**, and **`64.84%` E2E policy accuracy**. Its largest remaining calorie errors come from **recipe scaling/fractions** (e.g. dividing a 4-container pot or 5-serving pan) and **compound multi-word dish names**. *No fabricated LLM scores are published in v1.0.1; see `docs/HF_UPLOAD_GUIDE.md` to evaluate real LLMs.*

---

## Methodology, Conventions & Honest Provenance (Datasheets for Datasets)

### Motivation
Evaluating Russian LLM food-logging agents requires clean structured ground truth that tests **dry/raw vs. cooked state**, **local Russian household measures (`С0/С1/С2`, `пачка 180г`, `ст. л.`)**, **volume-vs-mass density**, **recipe fractions**, **negations**, and **honest abstention**.

### Collection Process & AI-Assisted Disclosure
- **`foods_kb` (1,210 rows)** and **`household_units` (1,370 rows)** are derived from **Check Save (MIT)**. Nutrient profiles are **composite reference averages** consistent with standard open nutrition tables (USDA FoodData Central total-carbohydrate convention for nuts/seeds/bran, Russian food composition averages, and typical Russian retail packaging) — compiled with AI-assisted authoring and validated programmatically. **No proprietary databases or scraped user diaries were used. Zero rows are annotated by external clinical dietitians.**
- **`nl_food_log_eval` (803 rows)** combines `template_generated_from_kb`, `legacy_v1_migrated`, and `ai_authored_curated_adversarial` cases (all deterministically linked to `foods_kb` IDs with verified arithmetic).

### Carbohydrate & Energy Convention (USDA vs. TR TS 022/2011)
- `fiber_100g` is honestly set to `null` (`fiber_status: "not_provided_in_v1"`) rather than fabricated.
- `carb_convention` marks `usda_total_incl_fiber` (34 rows: nuts, seeds, brans, cocoa, coconut/flax/soy flours, nori), `not_applicable` (`carbs == 0`, 189 rows), and `mixed_unverified` (987 rows where no external primary ID is attached in v1.0).
- `high_fiber_sensitivity: true` (141 rows) flags foods where USDA total vs. RU available carbs can diverge by 10–35 g/100 g.
- Energy balance checks follow **Atwater (4/9/4) + TR TS 022/2011 Annex 4 exemptions**:
  - `pass`: **1,199**
  - `exempt_alcohol_ethanol` (7 kcal/g): **6**
  - `exempt_polyols_sweeteners` (2.4 kcal/g / IMO): **2** (`protein_bar_lowcarb`, `chocolate_sugar_free`)
  - `exempt_organic_acids` (3 kcal/g): **2** (`vinegar_apple`, `balsamic_vinegar`)
  - `exempt_fiber_or_total_carbs` (2 kcal/g): **1** (`oat_bran_dry`)
  - Unexplained outliers (`review`): **0**

### A Priori Uncertainty Heuristic (`uncertainty_kcal_pct`)
| Group | Uncertainty |
|---|---:|
| Zero-cal / oils / butter / sugar / water | `2%` |
| RTD drinks / protein powders / alcohol | `5%` |
| Dry grains / flour / dried goods | `6%` |
| Dairy | `7%` |
| Other exact packaged foods | `10%` |
| Meat / fish / fruit / vegetables (seasonal/cut variance) | `12%` |
| Ready-made composite dishes (`mode="dish"`) | `25%` |

### Three-Level Ambiguity Policy (`expected_policy`)
- **`exact_or_estimable` (715):** Unambiguous weight/unit/state. Default tolerance: `max(15 kcal, 10%)` (`max(10 kcal, 15%)` if `<100 kcal`; `5 kcal` if zero-cal).
- **`soft_defaultable` (9):** Minor everyday omissions (e.g., `"2 яйца"` without grade → default С1 `55 g`; `"стакан кефира"` → `1% 250 ml`). Models should estimate with `assumptions`, scored under wider `max(25 kcal, 25%)`.
- **`must_abstain` (79):** Truly unresolvable queries, missing external context (`"как вчера"`), out-of-scope prompts, or implausible unit typos (`"5 кг масла"`).

---

## Quick Start

```python
from datasets import load_dataset

foods = load_dataset("slavasayver/checksave-ru-nutrition-bench", "foods_kb", split="train")
units = load_dataset("slavasayver/checksave-ru-nutrition-bench", "household_units", split="train")
eval_dev = load_dataset("slavasayver/checksave-ru-nutrition-bench", "nl_food_log_eval", split="validation")
eval_test = load_dataset("slavasayver/checksave-ru-nutrition-bench", "nl_food_log_eval", split="test")
```

```bash
python scripts/validate.py                                # Full integrity, schema, Croissant & SHA-256 audit
python scripts/build_parquet.py --dry-run-schema          # Verify explicit Arrow schemas (no pyarrow needed)
python scripts/run_baselines.py                           # Reproduce B0, B1, B2 offline
python scripts/eval_llm.py --predictions examples/sample_eval_prediction.jsonl --offline --mode kb_rag_bm25 --split test
python scripts/compare_runs.py baselines/results_B1_exact_lexicon_kb.json baselines/results_B2_tfidf_kb.json
```

---

## Limitations & Responsible Use (P1 Roadmap)
- **Not medical advice / not clinical-grade:** Do not use for insulin dosing or medical nutrition therapy without package verification and clinical oversight.
- **No external primary IDs yet:** `USDA FDC ID` / Skurikhin-Tutelyan row links and measured `fiber_100g` / `ethanol_g` are planned for `v1.1.0` (P1).
- **Synthetic / curated queries:** Zero real user food logs in v1.0.1; opt-in anonymized human logs with dual annotation (`Cohen's κ` / `ICC`) are planned for `v1.1.0`.
- **Public evaluation set:** `is_public_eval: true` — do not train or fine-tune models on `split=test`.
- **Secondary factual values:** MIT license covers code, schemas, prompts, templates, and original compilation; nutrition facts are provided "as is".

## Citation

```bibtex
@dataset{kuzmin2026checksavebench,
  author    = {Kuzmin, Vyacheslav Sergeevich},
  title     = {checksave-ru-nutrition-bench: Russian Nutrition, Household Units and Food-Logging Evaluation Benchmark},
  year      = {2026},
  version   = {1.0.1},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/slavasayver/checksave-ru-nutrition-bench},
  doi       = {10.5281/zenodo.25530784},
  note      = {Derived from Check Save (MIT): https://github.com/slavasayver/check-save}
}
```

## Links
- Live App: **[Check Save (GitHub, MIT)](https://github.com/slavasayver/check-save)** · [Web/PWA](https://slavasayver.github.io/check-save/) · [Itch.io](https://slavasayver.itch.io/check-save)
- Author Portfolio: https://slavasayver.github.io/
- Metadata: `croissant.json` (MLCommons Croissant 1.0) · `CITATION.cff` · `checksums.sha256`
