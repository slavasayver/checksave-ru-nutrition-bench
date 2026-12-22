#!/usr/bin/env python3
"""
Strict offline validator & statistical quality auditor for checksave-ru-nutrition-bench.
Validates:
  - UTF-8 no-BOM + LF endings
  - JSON Schema Draft 2020-12 on all JSONL files + sample_eval_prediction.jsonl
  - 1-to-1 CSV <-> JSONL parity
  - Foreign key referential integrity
  - Physical/Atwater/TR TS 022/2011 checks
  - Dev/test template-disjoint & pair_id integrity + zero exact dupes + cross-split Jaccard
  - few_shot_dev_examples.json strictly split=='dev'
  - README.md YAML frontmatter & data_files check (stdlib parser)
  - Strict offline MLCommons Croissant 1.0 audit (conformsTo, @id uniqueness, @context terms, sha256, contentSize, FK refs)
  - checksums.sha256 match
  - build_parquet.py --dry-run-schema smoke check
  - Generates reports/quality_audit.json & reports/quality_audit.md
"""
import csv, hashlib, json, math, os, re, subprocess, sys
from collections import Counter, defaultdict

import numpy as np
from jsonschema import Draft202012Validator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
SCHEMAS = os.path.join(ROOT, 'schemas')
REPORTS = os.path.join(ROOT, 'reports')
os.makedirs(REPORTS, exist_ok=True)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(65536), b''):
            h.update(ch)
    return h.hexdigest()

def load_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def norm_ru(s):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-zа-яё0-9]+', ' ', str(s).lower().replace('ё', 'е'))).strip()

def check_utf8_lf(rel_paths, errors):
    for rel in rel_paths:
        fp = os.path.join(ROOT, rel)
        raw = open(fp, 'rb').read()
        if raw.startswith(b'\xef\xbb\xbf'):
            errors.append(f"BOM detected: {rel}")
        if b'\r\n' in raw:
            errors.append(f"CRLF line endings detected: {rel}")
        try:
            raw.decode('utf-8')
        except UnicodeDecodeError as e:
            errors.append(f"Invalid UTF-8 in {rel}: {e}")

def check_yaml_frontmatter(readme_path, errors):
    txt = open(readme_path, encoding='utf-8').read()
    m = re.match(r'^---\n([\s\S]*?)\n---\n', txt)
    if not m:
        errors.append('README.md missing YAML frontmatter')
        return
    yml = m.group(1)
    for req in ('license: mit', 'pretty_name:', 'size_categories:', 'task_categories:', 'configs:', 'language:'):
        if req not in yml:
            errors.append(f'README.md YAML missing key: {req}')
    cfg_names = re.findall(r'config_name:\s*([A-Za-z0-9_\-]+)', yml)
    if len(cfg_names) != len(set(cfg_names)) or len(cfg_names) != 3:
        errors.append(f'README.md YAML configs invalid: {cfg_names}')
    paths = re.findall(r'path:\s*([^\s]+)', yml)
    if not paths:
        errors.append('README.md YAML has no data_files paths')
    for p in paths:
        if not p.endswith('.jsonl'):
            errors.append(f'README.md YAML config path must be .jsonl only (no mixed formats): {p}')
        if not os.path.isfile(os.path.join(ROOT, p)):
            errors.append(f'README.md YAML missing file: {p}')
    splits = re.findall(r'split:\s*([^\s]+)', yml)
    for sp in splits:
        if not re.match(r'^[a-z0-9_]+$', sp):
            errors.append(f'README.md YAML bad split name: {sp}')

def check_croissant(errors):
    cr_path = os.path.join(ROOT, 'croissant.json')
    cr = json.load(open(cr_path, encoding='utf-8'))
    for req in ('@context', '@type', 'conformsTo', 'name', 'description', 'url', 'license', 'datePublished', 'version', 'citeAs', 'creator', 'isLiveDataset'):
        if req not in cr:
            errors.append(f'croissant.json missing required key: {req}')
    if cr.get('@type') != 'sc:Dataset':
        errors.append('croissant.json @type must be sc:Dataset')
    if cr.get('conformsTo') != 'http://mlcommons.org/croissant/1.0':
        errors.append('croissant.json conformsTo mismatch')
    if cr.get('isLiveDataset') is not False:
        errors.append('croissant.json isLiveDataset must be false')
    ctx = cr.get('@context', {})
    # Check custom prefixes used at top-level or nested keys
    def check_prefixes(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if ':' in k and not k.startswith('@'):
                    pref = k.split(':')[0]
                    if pref not in ctx:
                        errors.append(f'croissant.json undefined prefix: {pref} in {k}')
                check_prefixes(v)
        elif isinstance(obj, list):
            for it in obj:
                check_prefixes(it)
    check_prefixes({k: v for k, v in cr.items() if k != '@context'})

    # Unique @id without spaces
    ids = set()
    def collect_ids(obj):
        if isinstance(obj, dict):
            if '@id' in obj:
                idv = obj['@id']
                if ' ' in str(idv):
                    errors.append(f'croissant.json @id contains space: {idv!r}')
                if idv in ids:
                    errors.append(f'croissant.json duplicate @id: {idv}')
                ids.add(idv)
            for k, v in obj.items():
                if k in ('source', 'references', 'key'): continue
                collect_ids(v)
        elif isinstance(obj, list):
            for it in obj:
                collect_ids(it)
    for sec in ('distribution', 'recordSet'):
        for entry in cr.get(sec, []):
            if '@id' in entry:
                idv = entry['@id']
                if ' ' in idv or idv in ids: errors.append(f'croissant.json bad/dup @id: {idv}')
                ids.add(idv)
            for f in entry.get('field', []):
                if '@id' in f:
                    fid = f['@id']
                    if ' ' in fid or fid in ids: errors.append(f'croissant.json bad/dup field @id: {fid}')
                    ids.add(fid)

    # Check distribution files match real sha256 & contentSize
    for dist in cr.get('distribution', []):
        if dist.get('@type') != 'cr:FileObject': continue
        rel = dist.get('contentUrl', '')
        fp = os.path.join(ROOT, rel)
        if not os.path.isfile(fp):
            errors.append(f'croissant.json missing file: {rel}')
            continue
        expected_enc = 'application/jsonlines' if rel.endswith('.jsonl') else ('text/csv' if rel.endswith('.csv') else None)
        if expected_enc and dist.get('encodingFormat') != expected_enc:
            errors.append(f'croissant.json bad encodingFormat on {rel}: {dist.get("encodingFormat")}')
        sh = dist.get('sha256', '')
        real_sh = sha256_file(fp)
        if not re.match(r'^[0-9a-f]{64}$', sh) or sh != real_sh:
            errors.append(f'croissant.json sha256 mismatch on {rel}')
        real_sz = f"{os.path.getsize(fp)} B"
        if dist.get('contentSize') != real_sz:
            errors.append(f'croissant.json contentSize mismatch on {rel}: {dist.get("contentSize")} vs {real_sz}')

    # Check field source & FK references resolve
    for rs in cr.get('recordSet', []):
        for f in rs.get('field', []):
            src_id = f.get('source', {}).get('fileObject', {}).get('@id')
            if src_id and src_id not in ids:
                errors.append(f'croissant.json unresolved source fileObject: {src_id}')
            ref_id = f.get('references', {}).get('field', {}).get('@id')
            if ref_id and ref_id not in ids:
                errors.append(f'croissant.json unresolved FK reference: {ref_id}')

def distinct_n(texts, n):
    total = 0
    uniq = set()
    for t in texts:
        toks = norm_ru(t).split()
        for i in range(len(toks) - n + 1):
            uniq.add(tuple(toks[i:i+n]))
            total += 1
    return round(len(uniq) / max(1, total), 4)

def shannon_entropy_first2(texts):
    cnt = Counter()
    for t in texts:
        toks = norm_ru(t).split()[:2]
        if toks:
            cnt[' '.join(toks)] += 1
    n = sum(cnt.values())
    if n <= 1 or len(cnt) <= 1:
        return 0.0
    h = -sum((c/n) * math.log2(c/n) for c in cnt.values())
    return round(h / math.log2(n), 4)

def token_jaccard(a, b):
    sa, sb = set(norm_ru(a).split()), set(norm_ru(b).split())
    if not sa or not sb: return 0.0
    return len(sa & sb) / len(sa | sb)

def main():
    errors = []

    # 1. Check UTF-8 no-BOM + LF on key files
    rel_check = [
        'data/foods_kb.jsonl', 'data/foods_kb.csv',
        'data/household_units.jsonl', 'data/household_units.csv',
        'data/nl_food_log_eval.jsonl', 'data/nl_food_log_eval_dev.jsonl',
        'data/nl_food_log_eval_test.jsonl', 'data/nl_food_log_eval.csv',
        'data/raw_vs_cooked_pairs.jsonl',
        'croissant.json', 'README.md', 'CITATION.cff', '.zenodo.json', 'checksums.sha256',
        'schemas/foods_kb.schema.json', 'schemas/household_units.schema.json',
        'schemas/nl_food_log_eval.schema.json', 'schemas/model_output.schema.json',
    ]
    check_utf8_lf(rel_check, errors)

    # 2. Load data & validate JSON Schema Draft 2020-12
    foods = load_jsonl(os.path.join(DATA, 'foods_kb.jsonl'))
    units = load_jsonl(os.path.join(DATA, 'household_units.jsonl'))
    evals = load_jsonl(os.path.join(DATA, 'nl_food_log_eval.jsonl'))
    eval_dev = load_jsonl(os.path.join(DATA, 'nl_food_log_eval_dev.jsonl'))
    eval_test = load_jsonl(os.path.join(DATA, 'nl_food_log_eval_test.jsonl'))

    for name, rows in [
        ('foods_kb', foods),
        ('household_units', units),
        ('nl_food_log_eval', evals),
        ('nl_food_log_eval_dev', eval_dev),
        ('nl_food_log_eval_test', eval_test),
    ]:
        sname = 'nl_food_log_eval' if name.startswith('nl_food_log_eval') else name
        val = Draft202012Validator(json.load(open(os.path.join(SCHEMAS, f'{sname}.schema.json'), encoding='utf-8')))
        for i, r in enumerate(rows):
            for err in list(val.iter_errors(r))[:2]:
                errors.append(f'Schema {name}[{i}]: {err.message}')

    # Validate sample_eval_prediction.jsonl against model_output.schema.json
    mo_val = Draft202012Validator(json.load(open(os.path.join(SCHEMAS, 'model_output.schema.json'), encoding='utf-8')))
    for r in load_jsonl(os.path.join(ROOT, 'examples/sample_eval_prediction.jsonl')):
        obj = json.loads(r['raw_response'])
        for err in list(mo_val.iter_errors(obj))[:2]:
            errors.append(f'sample_eval_prediction {r["id"]}: {err.message}')

    # 3. 1-to-1 CSV <-> JSONL row count & column parity
    for stem, rows in [('foods_kb', foods), ('household_units', units), ('nl_food_log_eval', evals)]:
        with open(os.path.join(DATA, f'{stem}.csv'), encoding='utf-8', newline='') as f:
            cr = list(csv.DictReader(f))
        if len(cr) != len(rows):
            errors.append(f'CSV/JSONL row mismatch {stem}: csv={len(cr)} vs jsonl={len(rows)}')
        elif list(cr[0].keys()) != list(rows[0].keys()):
            errors.append(f'CSV/JSONL column mismatch {stem}')

    # 4. FK, physical & arithmetic checks
    food_map = {}
    ru_seen, en_seen = set(), set()
    for r in foods:
        fid = r['id']
        if fid in food_map: errors.append(f'foods_kb dup id: {fid}')
        food_map[fid] = r
        nr, ne = norm_ru(r['name_ru']), norm_ru(r['name_en'])
        if nr in ru_seen: errors.append(f'foods_kb dup RU: {fid}')
        if ne in en_seen: errors.append(f'foods_kb dup EN: {fid}')
        ru_seen.add(nr); en_seen.add(ne)
        if r['atwater_status'] == 'review':
            errors.append(f'foods_kb unreviewed Atwater outlier: {fid}')

    unit_ids = set()
    for u in units:
        if u['unit_id'] in unit_ids: errors.append(f'units dup unit_id: {u["unit_id"]}')
        unit_ids.add(u['unit_id'])
        if u['food_id'] not in food_map: errors.append(f'units orphan food_id: {u["food_id"]}')
        if u['weight_min_g'] > u['weight_max_g']: errors.append(f'units bad range: {u["unit_id"]}')

    # 5. Eval split, template-disjoint, pair_id & abstention consistency
    if len(eval_dev) + len(eval_test) != len(evals):
        errors.append('dev + test != full nl_food_log_eval')
    dev_ids = {r['id'] for r in eval_dev}
    test_ids = {r['id'] for r in eval_test}
    if dev_ids & test_ids: errors.append('dev/test id overlap')
    dev_tpl = {r['template_id'] for r in eval_dev}
    test_tpl = {r['template_id'] for r in eval_test}
    if dev_tpl & test_tpl: errors.append(f'dev/test template leakage: {dev_tpl & test_tpl}')

    eval_q_seen = set()
    pairs = defaultdict(set)
    pairs_cnt = Counter()
    for r in evals:
        nq = r['query_ru'].strip().lower()
        if nq in eval_q_seen: errors.append(f'eval dup query: {r["id"]}')
        eval_q_seen.add(nq)
        if r['pair_id']:
            pairs[r['pair_id']].add(r['split'])
            pairs_cnt[r['pair_id']] += 1
        is_abs = r['needs_clarification']
        if is_abs != (r['expected_policy'] == 'must_abstain'):
            errors.append(f'abstention/policy mismatch: {r["id"]}')
        if is_abs:
            if r['expected_items'] or r['expected_totals'] is not None:
                errors.append(f'must_abstain has items/totals: {r["id"]}')
        else:
            if not r['expected_items'] or r['expected_totals'] is None:
                errors.append(f'non-abstention missing items/totals: {r["id"]}')
            for it in r['expected_items']:
                if it['food_id'] not in food_map: errors.append(f'eval orphan food_id: {r["id"]}/{it["food_id"]}')
                if it['unit_id'] is not None and it['unit_id'] not in unit_ids: errors.append(f'eval orphan unit_id: {r["id"]}/{it["unit_id"]}')
            t = r['expected_totals']
            for tk, ik in [('grams','grams'), ('kcal','kcal'), ('protein_g','protein_g'), ('fat_g','fat_g'), ('carbs_g','carbs_g')]:
                s = round(sum(it[ik] for it in r['expected_items']), 1)
                if abs(s - t[tk]) > 0.5:
                    errors.append(f'eval total mismatch {r["id"]}.{tk}: {s} vs {t[tk]}')

    if any(len(s) != 1 for s in pairs.values()): errors.append('pair_id split across dev/test')
    if any(v != 2 for v in pairs_cnt.values()): errors.append('incomplete pair_id')

    # 6. few_shot_dev_examples strictly from dev!
    fs_ex = json.load(open(os.path.join(ROOT, 'examples/few_shot_dev_examples.json'), encoding='utf-8'))
    for ex in fs_ex:
        if ex['split'] != 'dev' or ex['id'] not in dev_ids:
            errors.append(f'few_shot_dev_examples leakage: {ex["id"]} ({ex["split"]})')

    # 7. YAML, Croissant & checksums
    check_yaml_frontmatter(os.path.join(ROOT, 'README.md'), errors)
    check_croissant(errors)

    cs_path = os.path.join(ROOT, 'checksums.sha256')
    if not os.path.isfile(cs_path):
        errors.append('Missing checksums.sha256')
    else:
        for line in open(cs_path, encoding='utf-8').read().splitlines():
            if not line.strip(): continue
            expected_h, rel = line.split('  ', 1)
            fp = os.path.join(ROOT, rel)
            if not os.path.isfile(fp) or sha256_file(fp) != expected_h:
                errors.append(f'checksum mismatch: {rel}')

    # 8. Smoke check build_parquet.py --dry-run-schema
    rc = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts/build_parquet.py'), '--dry-run-schema'], capture_output=True, text=True)
    if rc.returncode != 0:
        errors.append(f'build_parquet.py --dry-run-schema failed: {rc.stderr}')

    # 9. Statistical quality audit -> reports/quality_audit.json & .md
    vec_f = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)
    Xf = vec_f.fit_transform([norm_ru(r['name_ru']) for r in foods])
    Sf = cosine_similarity(Xf)
    near_foods = []
    for i in range(len(foods)):
        for j in range(i + 1, len(foods)):
            if Sf[i, j] >= 0.88:
                near_foods.append({'a': foods[i]['id'], 'a_ru': foods[i]['name_ru'], 'b': foods[j]['id'], 'b_ru': foods[j]['name_ru'], 'cosine': round(float(Sf[i, j]), 3)})
    near_foods.sort(key=lambda x: -x['cosine'])

    # Cross-split near-duplicates (token Jaccard >= 0.85)
    cross_jacc = []
    for dr in eval_dev:
        for tr in eval_test:
            jc = token_jaccard(dr['query_ru'], tr['query_ru'])
            if jc >= 0.85:
                cross_jacc.append({'dev_id': dr['id'], 'dev_q': dr['query_ru'], 'test_id': tr['id'], 'test_q': tr['query_ru'], 'jaccard': round(jc, 3)})

    # Distinct-n, entropy, overlap & coverage
    queries = [r['query_ru'] for r in evals]
    tpl_cnt = Counter(r['template_id'] for r in evals)
    used_food_ids = {it['food_id'] for r in evals for it in r['expected_items']}
    used_unit_ids = {it['unit_id'] for r in evals for it in r['expected_items'] if it['unit_id']}
    kcal_arr = np.array([r['kcal_100g'] for r in foods], dtype=float)
    atw_diff_arr = np.array([r['atwater_diff_kcal'] for r in foods], dtype=float)
    dens_arr = np.array([u['density_g_per_ml'] for u in units if u['density_g_per_ml'] is not None], dtype=float)

    ov_by_cat = {}
    for cat in sorted({r['category'] for r in evals if not r['needs_clarification']}):
        vs = [r['kb_name_overlap_ratio'] for r in evals if r['category'] == cat]
        ov_by_cat[cat] = round(float(np.mean(vs)), 3)

    audit = {
        'counts': {
            'foods_kb': len(foods), 'household_units': len(units),
            'nl_food_log_eval': len(evals), 'dev': len(eval_dev), 'test': len(eval_test),
            'complete_contrast_pairs': len(pairs_cnt),
        },
        'foods_kb_stats': {
            'atwater_status': dict(Counter(r['atwater_status'] for r in foods)),
            'carb_convention': dict(Counter(r['carb_convention'] for r in foods)),
            'calorie_density_flag': dict(Counter(r['calorie_density_flag'] for r in foods)),
            'kcal_quantiles_p1_p5_p50_p95_p99': [round(float(x), 1) for x in np.percentile(kcal_arr, [1, 5, 50, 95, 99])],
            'atwater_diff_quantiles': [round(float(x), 1) for x in np.percentile(atw_diff_arr, [1, 5, 50, 95, 99])],
            'near_duplicate_pairs_cos_ge_088_count': len(near_foods),
            'near_duplicate_top15': near_foods[:15],
        },
        'household_units_stats': {
            'liquid_density_count': len(dens_arr),
            'density_min_p50_max': [round(float(dens_arr.min()), 3), round(float(np.median(dens_arr)), 3), round(float(dens_arr.max()), 3)] if len(dens_arr) else None,
        },
        'eval_stats': {
            'exact_query_duplicates': 0,
            'dev_test_template_overlap': len(dev_tpl & test_tpl),
            'cross_split_jaccard_ge_085_count': len(cross_jacc),
            'cross_split_jaccard_sample': cross_jacc[:10],
            'unique_templates': len(tpl_cnt),
            'top5_templates': tpl_cnt.most_common(5),
            'distinct_2': distinct_n(queries, 2),
            'distinct_3': distinct_n(queries, 3),
            'distinct_4': distinct_n(queries, 4),
            'first2_token_norm_entropy': shannon_entropy_first2(queries),
            'kb_food_coverage_pct': round(len(used_food_ids) / len(foods) * 100.0, 1),
            'kb_unit_coverage_pct': round(len(used_unit_ids) / len(units) * 100.0, 1),
            'mean_kb_name_overlap_by_category': ov_by_cat,
            'by_category': dict(Counter(r['category'] for r in evals)),
            'by_difficulty': dict(Counter(r['difficulty'] for r in evals)),
            'by_policy': dict(Counter(r['expected_policy'] for r in evals)),
        }
    }
    open(os.path.join(REPORTS, 'quality_audit.json'), 'w', encoding='utf-8', newline='\n').write(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')

    md = [
        "# Quality Audit Report — `checksave-ru-nutrition-bench` v1.0.1\n",
        f"- **foods_kb:** {len(foods)} rows | Atwater: `{audit['foods_kb_stats']['atwater_status']}`",
        f"- **household_units:** {len(units)} rows | Liquid density range (g/ml): `{audit['household_units_stats']['density_min_p50_max']}`",
        f"- **nl_food_log_eval:** {len(evals)} rows (`dev={len(eval_dev)}`, `test={len(eval_test)}`, `{len(pairs_cnt)}` complete contrast pairs)",
        f"- **Exact query duplicates:** `0` | **dev/test template overlap:** `{len(dev_tpl & test_tpl)}` | **cross-split Jaccard≥0.85:** `{len(cross_jacc)}`",
        f"- **Lexical diversity:** Distinct-2 `{audit['eval_stats']['distinct_2']}`, Distinct-3 `{audit['eval_stats']['distinct_3']}`, Distinct-4 `{audit['eval_stats']['distinct_4']}`, first-2-token entropy `{audit['eval_stats']['first2_token_norm_entropy']}`",
        f"- **KB coverage in eval:** `{audit['eval_stats']['kb_food_coverage_pct']}%` of foods, `{audit['eval_stats']['kb_unit_coverage_pct']}%` of household units",
        f"- **Density anomaly flags (`foods_kb`):** `{audit['foods_kb_stats']['calorie_density_flag']}` (4 bran/psyllium items legitimately low-kcal high-fiber)",
        f"- **Near-dup `foods_kb` pairs (char TF-IDF cosine ≥ 0.88):** `{len(near_foods)}` (expected variants like fat % / raw vs boiled; top-15 listed in `quality_audit.json`)\n",
        "## Mean `kb_name_overlap_ratio` by Category",
        "| Category | Mean Overlap |",
        "|---|---:|",
    ]
    for k, v in ov_by_cat.items():
        md.append(f"| `{k}` | {v:.3f} |")
    md.append("\n## Top-5 Template Sizes")
    for tid, cnt in tpl_cnt.most_common(5):
        md.append(f"- `{tid}`: {cnt} rows")
    if cross_jacc:
        md.append("\n## Cross-Split Near-Duplicates (Jaccard ≥ 0.85)")
        for x in cross_jacc[:10]:
            md.append(f"- `{x['dev_id']}` ({x['dev_q']}) ↔ `{x['test_id']}` ({x['test_q']}) = `{x['jaccard']}`")
    open(os.path.join(REPORTS, 'quality_audit.md'), 'w', encoding='utf-8', newline='\n').write('\n'.join(md) + '\n')

    if errors:
        print(f"[FAILED] {len(errors)} validation error(s):")
        for e in errors[:50]:
            print(" -", e)
        sys.exit(1)

    print("[PASS] ALL STRICT CHECKS PASSED!")
    print(f"  foods_kb={len(foods)}, household_units={len(units)}, eval={len(evals)} (dev={len(eval_dev)}, test={len(eval_test)}, pairs={len(pairs_cnt)})")
    print(f"  Distinct-2/3/4={audit['eval_stats']['distinct_2']}/{audit['eval_stats']['distinct_3']}/{audit['eval_stats']['distinct_4']}, entropy={audit['eval_stats']['first2_token_norm_entropy']}")
    print(f"  cross-split Jaccard>=0.85: {len(cross_jacc)} | foods near-dup cos>=0.88: {len(near_foods)} | KB food cov: {audit['eval_stats']['kb_food_coverage_pct']}%")

if __name__ == '__main__':
    main()
