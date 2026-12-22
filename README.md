---
license: mit
language:
  - ru
pretty_name: Check Save Russian Nutrition Benchmark (v1.1.0)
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

# checksave-ru-nutrition-bench (`v1.1.0`)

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

*Where does `B2_tfidf_kb` still fail?* Even after fixing baseline parsing, non-LLM TF-IDF lookup gets **`56.67%` hallucination rate on `must_abstain`**, **`58.49%` strict contrast-pair accuracy**, and **`64.84%` E2E policy accuracy**. Its largest remaining calorie errors come from **recipe scaling/fractions** (e.g. dividing a 4-container pot or 5-serving pan) and **compound multi-word dish names**. The first real LLM run (`qwen2.5:7b-ollama-q4`) is published in the leaderboard below; larger models can be added with the same `scripts/eval_llm.py`.

---

## LLM Leaderboard (`split=test`, `n=572`)

First real LLM runs: **`qwen2.5:7b-ollama-q4`** (`Ollama Q4_K_M`, `temperature=0.0`, `max_tokens=768`, `timeout=120`, Google Colab `Tesla T4`, native prompts and retriever from `scripts/eval_llm.py`, `0` empty responses) on all `572` test cases, scored with `seed=42` stratified bootstrap (`n_boot=2000`). Raw predictions and full metric reports are in `runs/`.

| Model | Track | E2E Policy Acc (95% CI) | Coverage | Answered MAE (kcal) | Median AE | WAPE | Item Macro-F1 (ans.) | Pair Strict Acc | Halluc. (`must_abstain`) | Abst. F1 | `raw_valid_json_rate_pct` | `schema_valid_rate_pct` | `matched_item_grams_mae` | `atwater_self_consistency_rate_pct` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`qwen2.5:7b-ollama-q4`** | `closed_book` | 21.68% [18.16, 25.2] | 80.47% | 78.97 | 52.2 | 29.26% | 89.82% | 3.77% | 11.67% | 49.77% | 99.3% | 97.73% | 3.33 | 73.23% |
| **`qwen2.5:7b-ollama-q4`** | `kb_rag_bm25` | 50.0% [45.9, 53.91] | 96.48% | 77.67 | 18.55 | 29.5% | 95.02% | 37.74% | 70.0% | 37.5% | 97.2% | 97.55% | 5.36 | 65.22% |

**Paired comparisons (`scripts/compare_runs.py`, paired bootstrap `n_boot=2000`, `shared_examples=572`; B − A):**

| Comparison | E2E Policy Acc Δ (pp) | Item Macro-F1 Δ (pp) | Abst. decision acc Δ (pp) | Shared-answered WAPE Δ (pp) |
|---|---:|---:|---:|---:|
| `B2_tfidf_kb` → `qwen2.5:7b` `kb_rag_bm25` | -14.844 [-20.117, -9.57], p=0.0005 (n=512) | +14.971 [11.631, 18.253], p=0.0005 (n=512) | -2.273 [-4.55, 0.175], p=0.082 (n=572) | +1.455 [-4.7, 7.222], p=0.6372 (n=473) |
| `qwen2.5:7b` `closed_book` → `kb_rag_bm25` | +28.32 [22.852, 33.594], p=0.0005 (n=512) | +19.408 [15.322, 23.5], p=0.0005 (n=512) | +8.217 [4.021, 12.587], p=0.001 (n=572) | -0.687 [-5.477, 3.833], p=0.7711 (n=390) |

### Error Analysis (`qwen2.5:7b`, `kb_rag_bm25`, `runs/preds_qwen25_7b_rag.jsonl`)

- **Item extraction and portion weights are strong; scaling arithmetic is not.** `item_macro_f1_pct = 95.02%`, `item_count_exact_match_pct = 99.8%`, `matched_item_grams_mae = 5.36 g` (`93.97%` of matched items within 20% of gold grams), yet answered `kcal_mae = 77.67 kcal` vs `kcal_median_ae = 18.55 kcal` and `kcal_p90_ae = 247.38 kcal`.
- **Typical failure: decimal/scale arithmetic on the per-100 g value.** Verified in `preds_qwen25_7b_rag.jsonl`: `eval_0020` (`100 г` sugar-free chocolate: item/grams right, `47.8` vs `478.0 kcal`), `eval_0013` (`300 г` buckwheat flour: `99.9` vs `1005.0 kcal`), `eval_0722` (`100 мл` olive oil: `88.4` vs `804.4 kcal`), `eval_0726` (`100 мл` sunflower oil: `88.4` vs `813.3 kcal`), `eval_0391` (multi-item breakfast: `cheese_gouda` `8.9` vs `89.0`, `kefir_1` `10` vs `100`, plus wrong `dish_syrniki_pp` variant), `eval_0128` (two whey-isolate scoops: `60 g` right, `744.0` vs `223.2 kcal`). These are arithmetic/portion-scaling errors, not retrieval misses.
- **Abstention trade-off:** with RAG the model hallucinates on `70.0%` of `must_abstain` cases (`abstention_recall_pct = 30.0%`), while `closed_book` over-abstains (`false_abstention_on_exact_pct = 19.41%`, `over_abstention_on_soft_defaultable_pct = 28.57%`, `hallucination_rate_on_must_abstain_pct = 11.67%`).
- **Practical conclusion:** in production the LLM should output only `{food_id, grams}` (plus clarification/abstention decision), while KBZHU and totals are computed deterministically by code from `foods_kb`; this removes the dominant arithmetic failure mode.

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
- **No external primary IDs yet:** `USDA FDC ID` / Skurikhin-Tutelyan row links and measured `fiber_100g` / `ethanol_g` are planned for a future `v1.2.0` (P1).
- **Synthetic / curated queries:** Zero real user food logs in v1.1.0. Check Save itself is 100% offline with no telemetry or log collection, so extending the benchmark to real logs is possible only via independent public datasets or voluntarily donated logs with dual annotation (`Cohen's κ` / `ICC`) — never by collecting data from Check Save.
- **Public evaluation set:** `is_public_eval: true` — do not train or fine-tune models on `split=test`.
- **Secondary factual values:** MIT license covers code, schemas, prompts, templates, and original compilation; nutrition facts are provided "as is".

## Citation

```bibtex
@dataset{kuzmin2026checksavebench,
  author    = {Kuzmin, Vyacheslav Sergeevich},
  title     = {checksave-ru-nutrition-bench: Russian Nutrition, Household Units and Food-Logging Evaluation Benchmark},
  year      = {2026},
  version   = {1.1.0},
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
