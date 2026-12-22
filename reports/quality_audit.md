# Quality Audit Report — `checksave-ru-nutrition-bench` v1.1.0

- **foods_kb:** 1210 rows | Atwater: `{'pass': 1199, 'exempt_fiber_or_total_carbs': 1, 'exempt_alcohol_ethanol': 6, 'exempt_polyols_sweeteners': 2, 'exempt_organic_acids': 2}`
- **household_units:** 1370 rows | Liquid density range (g/ml): `[0.625, 1.0, 1.4]`
- **nl_food_log_eval:** 803 rows (`dev=231`, `test=572`, `69` complete contrast pairs)
- **Exact query duplicates:** `0` | **dev/test template overlap:** `0` | **cross-split Jaccard≥0.85:** `0`
- **Lexical diversity:** Distinct-2 `0.464`, Distinct-3 `0.6089`, Distinct-4 `0.6658`, first-2-token entropy `0.8652`
- **KB coverage in eval:** `29.7%` of foods, `14.0%` of household units
- **Density anomaly flags (`foods_kb`):** `{'ok': 1206, 'watch_dry_low_kcal': 4}` (4 bran/psyllium items legitimately low-kcal high-fiber)
- **Near-dup `foods_kb` pairs (char TF-IDF cosine ≥ 0.88):** `25` (expected variants like fat % / raw vs boiled; top-15 listed in `quality_audit.json`)

## Mean `kb_name_overlap_ratio` by Category
| Category | Mean Overlap |
|---|---:|
| `abstention_ambiguous` | 0.044 |
| `asr_noise_and_colloquial_ru` | 0.674 |
| `dish_portions` | 1.000 |
| `fat_pct_and_state_modifiers` | 0.720 |
| `household_units` | 0.835 |
| `multi_item_meal` | 0.635 |
| `negation_and_exclusions` | 0.461 |
| `raw_vs_cooked_trap` | 0.725 |
| `recipe_scaling_fractions` | 0.685 |
| `single_exact_grams` | 1.000 |
| `synonyms_slang_typos` | 0.642 |
| `volume_vs_mass_density` | 0.800 |
| `zero_and_modifiers` | 0.790 |

## Top-5 Template Sizes
- `tpl_hu_num_short`: 77 rows
- `tpl_meal_dn_pref`: 29 rows
- `tpl_meal_snack`: 28 rows
- `tpl_meal_bare`: 27 rows
- `tpl_meal_bf_pref`: 27 rows
