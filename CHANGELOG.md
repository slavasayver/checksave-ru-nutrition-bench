# Changelog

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
