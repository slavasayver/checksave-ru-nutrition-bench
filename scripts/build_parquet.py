#!/usr/bin/env python3
"""
Convert data/*.jsonl to Apache Parquet with EXPLICIT pyarrow schemas (no fragile auto-inference).
Supports `--dry-run-schema` without requiring pyarrow installed.
"""
import argparse, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')

SCHEMA_SPEC = {
    'foods_kb': [
        ('id', 'string'), ('schema_version', 'string'), ('mode', 'string'), ('category', 'string'),
        ('cooking_state', 'string'), ('name_ru', 'string'), ('name_en', 'string'),
        ('kcal_100g', 'float64'), ('protein_100g', 'float64'), ('fat_100g', 'float64'), ('carbs_100g', 'float64'),
        ('fiber_100g', 'float64'), ('fiber_status', 'string'), ('macro_sum_g_100g', 'float64'),
        ('atwater_kcal_100g', 'float64'), ('atwater_diff_kcal', 'float64'), ('atwater_rel_err_pct', 'float64'),
        ('atwater_status', 'string'), ('energy_check_standard', 'string'),
        ('carb_convention', 'string'), ('high_fiber_sensitivity', 'bool'),
        ('source_basis', 'string'), ('data_origin', 'string'), ('uncertainty_kcal_pct', 'float64'),
        ('is_zero_calorie', 'bool'), ('calorie_density_flag', 'string'),
        ('has_household_units', 'bool'), ('has_dish_portions', 'bool'),
    ],
    'household_units': [
        ('unit_id', 'string'), ('schema_version', 'string'), ('food_id', 'string'),
        ('food_name_ru', 'string'), ('food_name_en', 'string'), ('category', 'string'),
        ('kind', 'string'), ('measurement_type', 'string'),
        ('unit_label_ru', 'string'), ('unit_label_en', 'string'), ('unit_short_ru', 'string'), ('unit_short_en', 'string'),
        ('grams', 'float64'), ('nominal_weight_g', 'float64'), ('nominal_volume_ml', 'float64'), ('density_g_per_ml', 'float64'),
        ('weight_min_g', 'float64'), ('weight_max_g', 'float64'), ('is_ambiguous_without_size', 'bool'),
        ('region_convention', 'string'), ('step', 'float64'),
        ('kcal_per_unit', 'float64'), ('protein_per_unit', 'float64'), ('fat_per_unit', 'float64'), ('carbs_per_unit', 'float64'),
    ],
    'nl_food_log_eval': [
        ('id', 'string'), ('schema_version', 'string'), ('split', 'string'), ('is_public_eval', 'bool'),
        ('category', 'string'), ('difficulty', 'string'), ('expected_policy', 'string'), ('data_origin', 'string'),
        ('template_id', 'string'), ('pair_id', 'string'), ('query_ru', 'string'),
        ('needs_clarification', 'bool'), ('clarification_reason', 'string'),
        ('clarification_questions', 'list<string>'), ('default_assumptions', 'list<string>'),
        ('kb_name_overlap_ratio', 'float64'), ('tolerance_kcal_abs', 'float64'), ('tolerance_kcal_rel_pct', 'float64'),
        ('expected_items', 'list<struct<food_id:string,name_ru:string,cooking_state:string,quantity_expr:string,grams:float64,unit_id:string,kcal:float64,protein_g:float64,fat_g:float64,carbs_g:float64,is_modifier_zero:bool>>'),
        ('expected_totals', 'struct<grams:float64,kcal:float64,protein_g:float64,fat_g:float64,carbs_g:float64>'),
        ('adversarial_tags', 'list<string>'), ('notes', 'string'),
    ]
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run-schema', action='store_true')
    args = ap.parse_args()

    if args.dry_run_schema:
        # Cross-check field lists against actual JSONL headers
        for name, spec in SCHEMA_SPEC.items():
            sample_path = os.path.join(DATA, f'{name}.jsonl')
            with open(sample_path, encoding='utf-8') as f:
                first = json.loads(f.readline())
            spec_cols = [c for c, _ in spec]
            assert set(spec_cols) == set(first.keys()), f"Schema mismatch on {name}: {set(spec_cols) ^ set(first.keys())}"
        print("[DRY-RUN OK] Explicit Arrow schemas match all JSONL files (pyarrow not required).")
        for k, v in SCHEMA_SPEC.items():
            print(f"  {k}: {len(v)} typed columns")
        return

    import pyarrow as pa
    import pyarrow.parquet as pq

    item_struct = pa.struct([
        ('food_id', pa.string()), ('name_ru', pa.string()), ('cooking_state', pa.string()),
        ('quantity_expr', pa.string()), ('grams', pa.float64()), ('unit_id', pa.string()),
        ('kcal', pa.float64()), ('protein_g', pa.float64()), ('fat_g', pa.float64()),
        ('carbs_g', pa.float64()), ('is_modifier_zero', pa.bool_()),
    ])
    totals_struct = pa.struct([
        ('grams', pa.float64()), ('kcal', pa.float64()), ('protein_g', pa.float64()),
        ('fat_g', pa.float64()), ('carbs_g', pa.float64()),
    ])
    tmap = {'string': pa.string(), 'float64': pa.float64(), 'bool': pa.bool_(), 'list<string>': pa.list_(pa.string())}
    pa_schemas = {
        'foods_kb': pa.schema([(c, tmap[t]) for c, t in SCHEMA_SPEC['foods_kb']]),
        'household_units': pa.schema([(c, tmap[t]) for c, t in SCHEMA_SPEC['household_units']]),
        'nl_food_log_eval': pa.schema([
            (c, pa.list_(item_struct) if c == 'expected_items' else (totals_struct if c == 'expected_totals' else tmap[t]))
            for c, t in SCHEMA_SPEC['nl_food_log_eval']
        ]),
    }

    jobs = [
        ('foods_kb', 'foods_kb.jsonl', 'foods_kb.parquet'),
        ('household_units', 'household_units.jsonl', 'household_units.parquet'),
        ('nl_food_log_eval', 'nl_food_log_eval.jsonl', 'nl_food_log_eval.parquet'),
        ('nl_food_log_eval', 'nl_food_log_eval_dev.jsonl', 'nl_food_log_eval_dev.parquet'),
        ('nl_food_log_eval', 'nl_food_log_eval_test.jsonl', 'nl_food_log_eval_test.parquet'),
    ]
    for sname, src_fn, dst_fn in jobs:
        with open(os.path.join(DATA, src_fn), encoding='utf-8') as f:
            rows = [json.loads(line) for line in f if line.strip()]
        table = pa.Table.from_pylist(rows, schema=pa_schemas[sname])
        dst = os.path.join(DATA, dst_fn)
        pq.write_table(table, dst, compression='zstd')
        print(f"Wrote {dst_fn}: {table.num_rows} rows ({os.path.getsize(dst):,} B, zstd)")

if __name__ == '__main__':
    main()
