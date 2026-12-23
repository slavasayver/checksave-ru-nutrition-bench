# Changelog

## [1.1.1] — 2026-12-23 (Transparency & Naming Audit Fixes)

### Fixed
- **Explicit denominators in `README.md`:** both `Baselines` and `LLM Leaderboard` tables now separate `Overall E2E (n=572)` from `Answerable E2E (n=512)` and label every metric denominator. Overall E2E was computed directly from `per_example`: `B0 57/572 = 9.97%`, `B1 162/572 = 28.32%`, `B2 358/572 = 62.59%`, `qwen2.5:7b closed_book 164/572 = 28.67%`, `qwen2.5:7b kb_rag_tfidf 274/572 = 47.90%`.
- **Honest track name (`scripts/eval_llm.py`):** added canonical `--mode kb_rag_tfidf`; retained `kb_rag_bm25` as a backward-compatible CLI alias to the same char-TF-IDF retriever and scoring path. Existing `runs/*.json` and baseline JSONs were not rewritten; README notes the legacy alias.
- **Retriever recall corrected from run JSON:** `Recall@12 = 93.36%` (from `runs/results_qwen25_7b_rag.json`; previously `93.25%` in README prose).
- **KB wording and canary:** replaced `reference KB` with `composite KB` and added an explicit disclosure that `foods_kb` / `household_units` are an AI-assisted composite base with no external primary FDC IDs and no dietitian verification. Removed the top canary alert and kept one calm technical contamination marker line under Limitations.
- **Zenodo metadata (`.zenodo.json`):** `publication_date` set to `2026-12-23`, affiliation changed to `Independent Developer (Check Save / slavasayver)`, and author ORCID `0009-0001-1451-4550` added.
- **Metadata bump:** `README.md`, `CITATION.cff`, `croissant.json`, `docs/HF_UPLOAD_GUIDE.md`, and `scripts/validate.py` report heading updated to `v1.1.1`; canary preserved.

## [1.1.0] — 2026-12-23 (First Real LLM Runs on `split=test`)

### Added
- **First full LLM evaluation (`qwen2.5:7b-ollama-q4`, `split=test`, `n=572`, `0` empty responses)** on both tracks: `closed_book` and `kb_rag_bm25` (`Ollama Q4_K_M`, `temperature=0.0`, `max_tokens=768`, `timeout=120`, Google Colab `Tesla T4`, native prompts/retriever from `scripts/eval_llm.py`). Artifacts in `runs/`: `preds_qwen25_7b_closed.jsonl`, `preds_qwen25_7b_rag.jsonl`, `results_qwen25_7b_closed.json`, `results_qwen25_7b_rag.json` (`runs/` is intentionally kept outside `data/` to preserve HF Parquet Viewer compatibility).
  - `closed_book`: E2E policy acc `21.68%` [`18.16`, `25.2`], coverage `80.47%`, answered MAE `78.97 kcal`, median AE `52.2`, WAPE `29.26%`, item Macro-F1 `89.82%`, pair strict acc `3.77%`, hallucination on `must_abstain` `11.67%`, abstention F1 `49.77%`, raw/schema valid `99.3%` / `97.73%`, matched-item grams MAE `3.33 g`, Atwater self-consistency `73.23%`.
  - `kb_rag_bm25`: E2E policy acc `50.0%` [`45.9`, `53.91`], coverage `96.48%`, answered MAE `77.67 kcal`, median AE `18.55`, WAPE `29.5%`, item Macro-F1 `95.02%`, pair strict acc `37.74%`, hallucination on `must_abstain` `70.0%`, abstention F1 `37.5%`, raw/schema valid `97.2%` / `97.55%`, matched-item grams MAE `5.36 g`, Atwater self-consistency `65.22%`.
- **Paired comparisons (`scripts/compare_runs.py`, paired bootstrap `n_boot=2000`, `shared_examples=572`, B − A):**
  - `B2_tfidf_kb` vs `qwen2.5:7b kb_rag_bm25`: E2E `-14.844` pp [`-20.117`, `-9.57`] (`p=0.0005`, `n=512`), item Macro-F1 `+14.971` pp [`11.631`, `18.253`] (`p=0.0005`, `n=512`), abstention-decision acc `-2.273` pp [`-4.55`, `0.175`] (`p=0.082`, `n=572`), shared-answered WAPE `+1.455` pp [`-4.7`, `7.222`] (`p=0.6372`, `n=473`).
  - `qwen2.5:7b closed_book` vs `kb_rag_bm25`: E2E `+28.32` pp [`22.852`, `33.594`] (`p=0.0005`, `n=512`), item Macro-F1 `+19.408` pp [`15.322`, `23.5`] (`p=0.0005`, `n=512`), abstention-decision acc `+8.217` pp [`4.021`, `12.587`] (`p=0.001`, `n=572`), shared-answered WAPE `-0.687` pp [`-5.477`, `3.833`] (`p=0.7711`, `n=390`).
- **README:** added `LLM Leaderboard (split=test, n=572)` with full metrics, run conditions and paired comparisons; added Error Analysis from real `preds_qwen25_7b_rag.jsonl` predictions; version bumped to `1.1.0`.

### Changed / Fixed
- **Removed the promise of «opt-in anonymized human logs from Check Save»** from `Limitations & Responsible Use`: Check Save is 100% offline with no telemetry or log collection. Extending the benchmark to real logs is possible only via independent public datasets or voluntarily donated logs with dual annotation (`Cohen's κ` / `ICC`), never by collecting data from Check Save.
- **Metadata bump:** `CITATION.cff` and `croissant.json` updated to `version: "1.1.0"` / `date-released` / `datePublished: "2026-12-23"` (Concept DOI `10.5281/zenodo.25530784` kept; `10.5281/zenodo.25530785` remains the `v1.0.0` archive); `scripts/validate.py` report heading updated; `checksums.sha256` regenerated.

## [1.0.1] — 2026-12-22 (P1 Audit Fixes)

### Fixed
- **Baseline parser bugs (`scripts/run_baselines.py`):**
  - `split_segments()` no longer splits Russian decimal commas (`75,5 г`, `12,5 г`, `45,5 г`).
  - `parse_qty_and_grams()` strips `%` tokens before numeral extraction so fat percentages (`30%`) are never misread as unit multipliers.
  - Compound Russian word numerals ≥20 (`двести грамм`, `сто восемьдесят`) are parsed as grams rather than multiplied by default portion grams (previously caused bogus ~48k kcal error on `eval_0776` and inflated `B2_tfidf_kb` WAPE from `26.96%` to `101.98%`).
  - Re-ran all three offline baselines (`B0`, `B1`, `B2`); `B2` abstention threshold re-tuned strictly on `split=dev` (`0.28`).
- **Bootstrap p-value smoothing (`scripts/compare_runs.py`):** added Phipson–Smyth `+1` smoothing `(k + 1) / (n_boot + 1)` to both `paired_bootstrap_diff` and pairwise WAPE bootstrap so finite-sample p-values never report `0.0000`.
- **Cow milk density consistency (`eval_0721`, `eval_0746`, `eval_0747`):** unified explicit `мл` cow-milk eval queries to `1.03 g/ml` (matching `eval_0736` / `dens_008`), recomputed macros/totals/tolerances across JSONL splits and CSV, and documented `household_units` rounded `1.0 g/ml` retail convention.
- **`salmon_baked` cooking state:** aligned `salmon_baked.cooking_state` from `grilled` to `baked` in `foods_kb` (JSONL/CSV), 16 `nl_food_log_eval` items (all splits + CSV), and 12 `examples/sample_eval_prediction.jsonl` items (matching `pink/chum/coho/sockeye_salmon_baked`).
- **Croissant completeness (`croissant.json`):** added `data/nl_food_log_eval.jsonl` and `data/raw_vs_cooked_pairs.jsonl` to `distribution`, added `nl_food_log_eval_dev` and `nl_food_log_eval_full` `cr:RecordSet` entries, added ORCID (`https://orcid.org/0009-0001-1451-4550`) on `creator.sameAs`, and added Concept DOI (`10.5281/zenodo.25530784`) alongside archived `v1.0.0` DOI (`10.5281/zenodo.25530785`).
- **README accuracy (`README.md`):** replaced old `B2_tfidf_kb` error narrative (which blamed `5 кг масла`) with the real measured top remaining errors (recipe fractions and compound multi-word dish names).

## [1.0.0] — 2026-12-22 (P0 Release Candidate for 2026-12-24)

### Added (additive over internal v1.0.0 prototype)
- **JSON Schema Draft 2020-12** contracts in `schemas/` (`foods_kb`, `household_units`, `nl_food_log_eval`, `model_output`).
- **TR TS 022/2011 Annex 4** energy-check classifications (`exempt_organic_acids`, `exempt_polyols_sweeteners`), honest `fiber_100g: null` (`fiber_status: "not_provided_in_v1"`), `carb_convention`, `high_fiber_sensitivity`, `source_basis`, `uncertainty_kcal_pct`, `macro_sum_g_100g`, `calorie_density_flag`.
- **`household_units` metadata:** stable `unit_id` PK (`u_0001..`), `measurement_type`, `nominal_weight_g`, `nominal_volume_ml`, `density_g_per_ml` (cleaned heaped culinary spoons), `weight_min_g/weight_max_g`, `is_ambiguous_without_size`, `region_convention`.
- **6 adversarial evaluation categories** (`negation_and_exclusions`, `recipe_scaling_fractions`, `volume_vs_mass_density`, `fat_pct_and_state_modifiers`, `asr_noise_and_colloquial_ru`, `invalid_and_out_of_scope`) — total **803** verified cases, **69** complete contrast pairs.
- **3-level ambiguity policy** (`exact_or_estimable`, `soft_defaultable`, `must_abstain`); migrated 4 everyday-default queries (`Выпил стакан кефира`, `Выпил стакан молока`, `Выпил бокал вина`, `Съел протеиновый батончик`) from `must_abstain` to `soft_defaultable`.
- **Template-disjoint stratified splits:** `nl_food_log_eval_dev.jsonl` (`validation`: 231) and `nl_food_log_eval_test.jsonl` (`test`: 572), keeping every `pair_id` intact in one split.
- **Upgraded scorer `scripts/eval_llm.py`** (Tracks A `closed_book`, B1 `kb_rag_bm25`, B2 `kb_rag_oracle`; JSON Schema check; arithmetic & Atwater self-consistency; Hungarian bipartite item F1; strict contrast pair scoring; abstention matrix; stratified bootstrap 95% CI).
- **Paired significance test** `scripts/compare_runs.py` and **3 deterministic non-LLM baselines** (`B0_dummy_median`, `B1_exact_lexicon_kb`, `B2_tfidf_kb`).
- **Explicit-schema Parquet builder** `scripts/build_parquet.py --dry-run-schema`, **MLCommons Croissant 1.0** (`croissant.json`), `checksums.sha256`, `.gitattributes`, `.zenodo.json`, `CITATION.cff`, `docs/HF_UPLOAD_GUIDE.md`, and `docs/REVIEW_CHECKLIST_FOR_ML_ENGINEER.md`.

### Schema Changes vs. internal draft
- `nl_food_log_eval.jsonl` renamed `query` -> `query_ru` and grouped top-level `total_*` into `expected_totals: {grams, kcal, protein_g, fat_g, carbs_g}` to align with uniform Hugging Face Dataset Viewer types and `model_output.schema.json`.
- `expected_items[].protein/fat/carbs` normalized to `protein_g/fat_g/carbs_g` with explicit `unit_id` FK and `quantity_expr`.
