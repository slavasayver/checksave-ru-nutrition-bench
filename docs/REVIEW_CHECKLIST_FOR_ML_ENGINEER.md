# 15-Minute ML Engineer Review Checklist (`checksave-ru-nutrition-bench` v1.0.0)

## 0–3 min — Automated Integrity & Baselines
- [ ] Run `python scripts/validate.py` (confirm exit code `0` and `[PASS]`).
- [ ] Run `python scripts/build_parquet.py --dry-run-schema` (confirm Arrow column alignment).
- [ ] Skim `reports/quality_audit.md`: verify `0` exact duplicates, `0` template overlap between `dev` and `test`, `0` split `pair_id`, and check `Distinct-2/3/4` & `kb_name_overlap_ratio`.
- [ ] Verify baseline sanity (`B0 < B1 < B2` E2E coverage-aware accuracy; `B2` tuned threshold only on `dev`).

## 3–8 min — Spot-Check 15–20 Eval Rows (`data/nl_food_log_eval.csv`)
Inspect 3–4 rows each from:
- [ ] `negation_and_exclusions` (e.g., egg without yolk, sandwich without butter, Olivier without mayo → abstention).
- [ ] `recipe_scaling_fractions` (e.g., `600g raw chicken / 3 = 200g`, `200g dry buckwheat / 4 = 50g`).
- [ ] `volume_vs_mass_density` (`100 ml olive oil ≈ 91 g` vs `100 ml honey ≈ 140 g`).
- [ ] `raw_vs_cooked_trap` & `fat_pct_and_state_modifiers` (same weight, opposite macros).
- [ ] `soft_defaultable` vs `must_abstain` (verify no reasonable everyday defaults were wrongly flagged as `must_abstain`).
- [ ] `asr_noise_and_colloquial_ru` & `invalid_and_out_of_scope` (no accidental answerable rows inside `must_abstain`).

## 8–12 min — Scorer Audit (`scripts/eval_llm.py` & `scripts/compare_runs.py`)
- [ ] Check Hungarian bipartite matching threshold (`--match-threshold 0.45`) and synonym expansion.
- [ ] Check `arithmetic_consistency_rate_pct` & `atwater_self_consistency_rate_pct` (exempt items skipped).
- [ ] Check stratified bootstrap CI (`seed=42`, `n_boot=2000`; whole `pair_id` resampling for contrast pairs).
- [ ] Check zero-calorie handling (`zero_cal_mae_kcal`, zero division guards in `WAPE` / `sMAPE`).

## 12–15 min — Provenance, Legal & Honesty Audit
- [ ] `README.md` honestly discloses AI-assisted compilation, composite USDA/TR TS 022/2011 averages, `fiber_100g: null`, `0` dietitian labels, medical disclaimer.
- [ ] No fake DOI, no fake LLM benchmark numbers, no external `fdc_id` hallucinations.
- [ ] Mark findings clearly as **Blocker (fix before HF upload)** vs **P1 (v1.1.0 after Dec 24)**.
