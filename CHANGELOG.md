# Changelog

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
