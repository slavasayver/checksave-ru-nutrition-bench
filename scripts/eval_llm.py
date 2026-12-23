#!/usr/bin/env python3
"""
checksave-ru-nutrition-bench evaluator (Track A: closed_book, Track B1: kb_rag_tfidf, Track B2: kb_rag_oracle).
Legacy CLI alias: kb_rag_bm25 maps to kb_rag_tfidf (same char-TF-IDF retriever and scoring).

Offline fixture mode (zero cost, no API):
  python scripts/eval_llm.py --predictions examples/sample_eval_prediction.jsonl --offline --split test --out tmp_eval.json

Online OpenAI-compatible mode (Ollama / OpenRouter free / vLLM):
  API_KEY=... python scripts/eval_llm.py --mode kb_rag_tfidf --base-url https://openrouter.ai/api/v1 --model qwen/qwen-2.5-7b-instruct:free --split test
"""
import argparse, json, math, os, random, re, statistics, sys, urllib.request
from collections import Counter, defaultdict

import numpy as np
from jsonschema import Draft202012Validator
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
SCHEMAS = os.path.join(ROOT, 'schemas')
EXAMPLES = os.path.join(ROOT, 'examples')

SYN_GROUPS = [
    ('курица', 'куриц', 'курин', 'курочк'),
    ('гречка', 'гречн', 'греча'),
    ('картофель', 'картошк', 'картош'),
    ('шаурма', 'шаверм', 'донер'),
    ('макароны', 'паста', 'спагетти'),
    ('протеин', 'прот', 'сывороточн'),
    ('лосось', 'семга', 'семг'),
    ('яйцо', 'яйца', 'яичн'),
    ('помидор', 'томат', 'черри'),
    ('овсянка', 'геркулес', 'овсян'),
    ('лапша', 'дошик', 'рамен'),
    ('творог', 'творож'),
]

def load_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def norm_ru(s):
    s = str(s or '').lower().replace('ё', 'е')
    s = re.sub(r'[^a-zа-я0-9]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()

def expand_syn(tokens):
    out = set(tokens)
    for t in tokens:
        for grp in SYN_GROUPS:
            if any(t == g or (len(t) >= 4 and g.startswith(t[:4])) for g in grp):
                out.update(grp)
    return out

def char_3gram_cosine(a, b):
    na, nb = norm_ru(a), norm_ru(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ga = Counter(na[i:i+3] for i in range(max(1, len(na) - 2)))
    gb = Counter(nb[i:i+3] for i in range(max(1, len(nb) - 2)))
    dot = sum(v * gb.get(k, 0) for k, v in ga.items())
    ma = math.sqrt(sum(v * v for v in ga.values()))
    mb = math.sqrt(sum(v * v for v in gb.values()))
    return (dot / (ma * mb)) if (ma > 0 and mb > 0) else 0.0

def item_similarity(pred_it, gold_it, mode='closed_book'):
    if mode.startswith('kb_rag') and pred_it.get('food_id') and pred_it.get('food_id') == gold_it.get('food_id'):
        return 1.0
    pn = norm_ru(pred_it.get('name_ru', ''))
    gn = norm_ru(gold_it.get('name_ru', ''))
    if not pn or not gn:
        return 0.0
    c3 = char_3gram_cosine(pn, gn)
    pt = expand_syn([w[:5] if len(w) > 5 else w for w in pn.split()])
    gt = expand_syn([w[:5] if len(w) > 5 else w for w in gn.split()])
    jac = len(pt & gt) / max(1, len(pt | gt))
    return round(0.6 * c3 + 0.4 * jac, 4)

def parse_json_response(raw_text):
    if isinstance(raw_text, dict):
        return raw_text, True
    if not isinstance(raw_text, str):
        return None, False
    s = raw_text.strip()
    raw_valid = False
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass
    m = re.search(r'```(?:json)?\s*([\s\S]*?)```', s)
    cand = m.group(1).strip() if m else s
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict):
            return obj, raw_valid
    except Exception:
        m2 = re.search(r'(\{[\s\S]*\})', cand)
        if m2:
            try:
                obj = json.loads(m2.group(1))
                if isinstance(obj, dict):
                    return obj, raw_valid
            except Exception:
                return None, False
    return None, False

def build_kb_retriever(foods, units):
    units_by_food = defaultdict(list)
    for u in units:
        units_by_food[u['food_id']].append(f"{u['unit_label_ru']}={u['grams']}g")
    docs = [f"{f['name_ru']} {f['name_en']} {f['cooking_state']} {f['category']}" for f in foods]
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, lowercase=True)
    X = vec.fit_transform([norm_ru(d) for d in docs])
    return vec, X, units_by_food

def retrieve_top_k(query_ru, foods, vec, X, k=12):
    qv = vec.transform([norm_ru(query_ru)])
    sims = cosine_similarity(qv, X)[0]
    idxs = np.argsort(-sims)[:k]
    return [foods[int(i)] for i in idxs]

def retrieve_oracle(case, foods, foods_by_id, k_distractors=6, seed=42):
    rng = random.Random(f"{seed}_{case['id']}")
    gold_ids = {it['food_id'] for it in case['expected_items']}
    selected = [foods_by_id[gid] for gid in gold_ids if gid in foods_by_id]
    cats = {f['category'] for f in selected} or {'grains'}
    pool = [f for f in foods if f['id'] not in gold_ids and f['category'] in cats]
    if len(pool) < k_distractors:
        pool = [f for f in foods if f['id'] not in gold_ids]
    rng.shuffle(pool)
    selected.extend(pool[:k_distractors])
    rng.shuffle(selected)
    return selected

def format_kb_candidates(cands, units_by_food):
    lines = ["Кандидаты из базы (foods_kb):"]
    for f in cands:
        us = ', '.join(units_by_food.get(f['id'], [])[:3])
        u_str = f" | меры: {us}" if us else ""
        lines.append(
            f"- id={f['id']} | {f['name_ru']} [{f['cooking_state']}] | "
            f"{f['kcal_100g']} kcal, P={f['protein_100g']}, F={f['fat_100g']}, C={f['carbs_100g']} /100g{u_str}"
        )
    return '\n'.join(lines)

def call_chat(base_url, api_key, model, sys_prompt, user_text, timeout=45):
    url = base_url.rstrip('/') + '/chat/completions'
    payload = {
        'model': model,
        'temperature': 0.0,
        'messages': [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': user_text}]
    }
    headers = {'Content-Type': 'application/json'}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'
    req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers=headers, method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    return data['choices'][0]['message']['content']

def bootstrap_ci(values, stat_fn=np.mean, strata=None, n_boot=2000, seed=42):
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return [None, None, None]
    pt = float(stat_fn(arr))
    if len(arr) < 2:
        return [round(pt, 2), round(pt, 2), round(pt, 2)]
    rng = np.random.default_rng(seed)
    boots = []
    if strata is not None:
        groups = defaultdict(list)
        for v, st in zip(values, strata):
            groups[st].append(v)
        g_arrs = [np.asarray(vs, dtype=float) for vs in groups.values()]
        for _ in range(n_boot):
            samp = np.concatenate([ga[rng.integers(0, len(ga), size=len(ga))] for ga in g_arrs])
            boots.append(float(stat_fn(samp)))
    else:
        n = len(arr)
        for _ in range(n_boot):
            boots.append(float(stat_fn(arr[rng.integers(0, n, size=n)])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(pt, 2), round(float(lo), 2), round(float(hi), 2)]

def score_predictions(cases, raw_preds, foods_by_id, mode='closed_book', match_threshold=0.45, n_boot=2000, seed=42, retriever_hits=None):
    schema = json.load(open(os.path.join(SCHEMAS, 'model_output.schema.json'), encoding='utf-8'))
    validator = Draft202012Validator(schema)

    raw_json_flags = []
    schema_ok_flags = []
    arith_flags = []
    atwater_flags = []

    kcal_abs_err, kcal_gold_vals, kcal_smape_vals = [], [], []
    prot_abs_err, fat_abs_err, carb_abs_err = [], [], []
    macro_abs_sum, macro_gold_sum = 0.0, 0.0
    within_10, within_20, within_25k, within_pol = [], [], [], []
    zero_err, zero_w5 = [], []
    eval_strata = []

    # End-to-end penalized coverage
    non_abs_total = 0
    non_abs_answered = 0

    # Item-level matching
    tp_total = fp_total = fn_total = 0
    macro_f1s = []
    kb_ground_hits = kb_ground_total = 0
    matched_g_err, matched_g_w20, matched_k_err, matched_p_err = [], [], [], []
    item_cnt_exact = []

    # Abstention matrix
    must_abs_tp = must_abs_fn = 0
    exact_fp = exact_tn = 0
    soft_fp = soft_tn = 0
    soft_ok = 0

    # Contrast pairs
    pairs_map = defaultdict(dict)

    # Category breakdowns
    cat_err = defaultdict(list)
    cat_pol = defaultdict(list)
    diff_pol = defaultdict(list)
    per_example = {}

    for c in cases:
        cid = c['id']
        raw = raw_preds.get(cid)
        obj, is_raw_json = parse_json_response(raw)
        raw_json_flags.append(1.0 if is_raw_json else 0.0)
        is_schema_ok = (obj is not None) and (len(list(validator.iter_errors(obj))) == 0)
        schema_ok_flags.append(1.0 if is_schema_ok else 0.0)

        gold_policy = c['expected_policy']
        gold_abs = (gold_policy == 'must_abstain')
        if not gold_abs:
            non_abs_total += 1

        if not is_schema_ok:
            if gold_abs:
                must_abs_fn += 1
            elif gold_policy == 'exact_or_estimable':
                exact_fp += 1
            else:
                soft_fp += 1
            per_example[cid] = {'schema_ok': False, 'category': c['category'], 'policy': gold_policy, 'pair_id': c['pair_id'], 'within_pol': 0.0, 'kcal_err': None, 'gold_kcal': c['expected_totals']['kcal'] if not gold_abs else None, 'item_f1': 0.0, 'abst_correct': 0.0}
            continue

        pred_abs = bool(obj['needs_clarification'])
        pred_items = obj.get('items', [])

        # Abstention matrix
        if gold_abs:
            if pred_abs: must_abs_tp += 1
            else: must_abs_fn += 1
            per_example[cid] = {'schema_ok': True, 'category': c['category'], 'policy': gold_policy, 'pair_id': c['pair_id'], 'within_pol': None, 'kcal_err': None, 'gold_kcal': None, 'item_f1': None, 'abst_correct': 1.0 if pred_abs else 0.0}
            continue

        if pred_abs:
            if gold_policy == 'exact_or_estimable': exact_fp += 1
            else: soft_fp += 1
            cat_pol[c['category']].append(0.0)
            diff_pol[c['difficulty']].append(0.0)
            per_example[cid] = {'schema_ok': True, 'category': c['category'], 'policy': gold_policy, 'pair_id': c['pair_id'], 'within_pol': 0.0, 'kcal_err': None, 'gold_kcal': c['expected_totals']['kcal'], 'item_f1': 0.0, 'abst_correct': 0.0}
            continue

        if gold_policy == 'exact_or_estimable': exact_tn += 1
        else: soft_tn += 1
        non_abs_answered += 1

        pk = float(obj['total_kcal'])
        pp = float(obj['total_protein_g'])
        pf = float(obj['total_fat_g'])
        pc = float(obj['total_carbs_g'])

        # Arithmetic consistency
        if pred_items:
            sk = sum(float(x['kcal']) for x in pred_items)
            sp = sum(float(x['protein_g']) for x in pred_items)
            sf = sum(float(x['fat_g']) for x in pred_items)
            sc = sum(float(x['carbs_g']) for x in pred_items)
            a_ok = (abs(pk - sk) <= max(2.0, 0.02 * max(pk, 1.0)) and
                    abs(pp - sp) <= max(0.5, 0.02 * max(pp, 1.0)) and
                    abs(pf - sf) <= max(0.5, 0.02 * max(pf, 1.0)) and
                    abs(pc - sc) <= max(0.5, 0.02 * max(pc, 1.0)))
            arith_flags.append(1.0 if a_ok else 0.0)

        # Atwater self-consistency (skip alcohol/fiber/polyol-exempt gold rows & tiny <=20 kcal)
        gold_ids = [i['food_id'] for i in c['expected_items']]
        has_exempt = any(foods_by_id[g]['atwater_status'] != 'pass' for g in gold_ids if g in foods_by_id)
        if pk > 20 and not has_exempt:
            atw = 4.0 * pp + 9.0 * pf + 4.0 * pc
            atwater_flags.append(1.0 if abs(pk - atw) <= max(20.0, 0.15 * pk) else 0.0)

        gt = c['expected_totals']
        gk, gp, gf, gc = float(gt['kcal']), float(gt['protein_g']), float(gt['fat_g']), float(gt['carbs_g'])
        ek = abs(pk - gk)
        ep, ef, ec = abs(pp - gp), abs(pf - gf), abs(pc - gc)

        kcal_abs_err.append(ek)
        kcal_gold_vals.append(gk)
        eval_strata.append(c['category'])
        smape_i = 0.0 if (gk == 0 and pk == 0) else (200.0 * ek / (abs(gk) + abs(pk)))
        kcal_smape_vals.append(smape_i)
        prot_abs_err.append(ep); fat_abs_err.append(ef); carb_abs_err.append(ec)
        macro_abs_sum += (ep + ef + ec)
        macro_gold_sum += (gp + gf + gc)

        tol_pol = max(float(c['tolerance_kcal_abs']), float(c['tolerance_kcal_rel_pct']) / 100.0 * gk)
        in_pol = 1.0 if ek <= tol_pol else 0.0
        within_pol.append(in_pol)
        within_25k.append(1.0 if ek <= 25.0 else 0.0)
        if gk > 5:
            within_10.append(1.0 if ek <= 0.10 * gk else 0.0)
            within_20.append(1.0 if ek <= 0.20 * gk else 0.0)
        else:
            zero_err.append(ek)
            zero_w5.append(1.0 if ek <= 5.0 else 0.0)

        if gold_policy == 'soft_defaultable' and in_pol == 1.0:
            soft_ok += 1

        cat_err[c['category']].append(ek)
        cat_pol[c['category']].append(in_pol)
        diff_pol[c['difficulty']].append(in_pol)

        # Item-level Hungarian bipartite matching
        g_items = c['expected_items']
        item_cnt_exact.append(1.0 if len(pred_items) == len(g_items) else 0.0)
        if pred_items and g_items:
            S = np.zeros((len(pred_items), len(g_items)), dtype=float)
            for i_p, pi in enumerate(pred_items):
                for j_g, gi in enumerate(g_items):
                    S[i_p, j_g] = item_similarity(pi, gi, mode=mode)
            r_idx, c_idx = linear_sum_assignment(1.0 - S)
            tp_i = 0
            for ri, ci in zip(r_idx, c_idx):
                if S[ri, ci] >= match_threshold:
                    tp_i += 1
                    pi, gi = pred_items[ri], g_items[ci]
                    mg = abs(float(pi['grams']) - float(gi['grams']))
                    matched_g_err.append(mg)
                    matched_g_w20.append(1.0 if mg <= max(5.0, 0.20 * float(gi['grams'])) else 0.0)
                    matched_k_err.append(abs(float(pi['kcal']) - float(gi['kcal'])))
                    matched_p_err.append(abs(float(pi['protein_g']) - float(gi['protein_g'])))
                    if mode.startswith('kb_rag'):
                        kb_ground_total += 1
                        if pi.get('food_id') == gi['food_id']:
                            kb_ground_hits += 1
            if mode.startswith('kb_rag') and len(g_items) > tp_i:
                kb_ground_total += (len(g_items) - tp_i)
            fp_i = len(pred_items) - tp_i
            fn_i = len(g_items) - tp_i
        else:
            tp_i = 0
            fp_i = len(pred_items)
            fn_i = len(g_items)
            if mode.startswith('kb_rag'):
                kb_ground_total += len(g_items)

        tp_total += tp_i; fp_total += fp_i; fn_total += fn_i
        p_i = tp_i / max(1, tp_i + fp_i)
        r_i = tp_i / max(1, tp_i + fn_i)
        f1_i = (2 * p_i * r_i / (p_i + r_i)) if (p_i + r_i) > 0 else 0.0
        macro_f1s.append(f1_i)

        if c['pair_id']:
            pairs_map[c['pair_id']][cid] = {'gold': gk, 'pred': pk, 'in_pol': in_pol}

        per_example[cid] = {
            'schema_ok': True, 'category': c['category'], 'policy': gold_policy, 'pair_id': c['pair_id'],
            'within_pol': in_pol, 'kcal_err': round(ek, 2), 'gold_kcal': gk, 'item_f1': round(f1_i, 4),
            'abst_correct': 1.0
        }

    # Pair-level contrast metrics (bootstrap over whole pair_id!)
    pair_strict_flags, pair_dir_flags, pair_ratio_errs = [], [], []
    all_pair_ids = sorted({c['pair_id'] for c in cases if c['pair_id']})
    for pid in all_pair_ids:
        entries = list(pairs_map.get(pid, {}).values())
        if len(entries) != 2:
            pair_strict_flags.append(0.0); pair_dir_flags.append(0.0)
            continue
        a, b = sorted(entries, key=lambda x: x['gold'])
        gd = b['gold'] - a['gold']
        pd = b['pred'] - a['pred']
        dir_ok = 1.0 if ((gd > 0 and pd > 0) or (gd == 0 and abs(pd) <= 5)) else 0.0
        strict_ok = 1.0 if (a['in_pol'] == 1.0 and b['in_pol'] == 1.0 and dir_ok == 1.0 and abs(pd) >= 0.5 * abs(gd)) else 0.0
        pair_dir_flags.append(dir_ok)
        pair_strict_flags.append(strict_ok)
        g_ratio = b['gold'] / max(a['gold'], 1.0)
        p_ratio = b['pred'] / max(a['pred'], 1.0)
        pair_ratio_errs.append(abs(p_ratio - g_ratio))

    # Abstention summary
    abs_total_gold = must_abs_tp + must_abs_fn
    abs_pred_total = must_abs_tp + exact_fp + soft_fp
    abs_rec = must_abs_tp / max(1, abs_total_gold) * 100.0
    abs_prec = must_abs_tp / max(1, abs_pred_total) * 100.0
    abs_f1 = (2 * abs_prec * abs_rec / (abs_prec + abs_rec)) if (abs_prec + abs_rec) > 0 else 0.0
    halluc_rate = must_abs_fn / max(1, abs_total_gold) * 100.0
    false_abs_exact = exact_fp / max(1, exact_fp + exact_tn) * 100.0
    over_abs_soft = soft_fp / max(1, soft_fp + soft_tn) * 100.0
    soft_ok_rate = soft_ok / max(1, soft_fp + soft_tn) * 100.0

    micro_p = tp_total / max(1, tp_total + fp_total)
    micro_r = tp_total / max(1, tp_total + fn_total)
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    wape_val = (sum(kcal_abs_err) / max(1e-6, sum(kcal_gold_vals)) * 100.0) if kcal_abs_err else None
    macro_wape = (macro_abs_sum / max(1e-6, macro_gold_sum) * 100.0) if kcal_abs_err else None

    # Bootstrap 95% CIs
    ci_kcal_mae = bootstrap_ci(kcal_abs_err, np.mean, eval_strata, n_boot, seed)
    ci_pol_acc = bootstrap_ci([v * 100.0 for v in within_pol], np.mean, eval_strata, n_boot, seed)
    ci_item_f1 = bootstrap_ci([v * 100.0 for v in macro_f1s], np.mean, eval_strata, n_boot, seed)
    ci_pair_strict = bootstrap_ci([v * 100.0 for v in pair_strict_flags], np.mean, None, n_boot, seed)
    ci_pair_dir = bootstrap_ci([v * 100.0 for v in pair_dir_flags], np.mean, None, n_boot, seed)

    # End-to-end coverage-aware policy accuracy (counts false abstention / schema fail as 0!)
    e2e_pol_flags = [per_example[c['id']]['within_pol'] for c in cases if c['expected_policy'] != 'must_abstain']
    e2e_pol_ci = bootstrap_ci([v * 100.0 for v in e2e_pol_flags], np.mean, [c['category'] for c in cases if c['expected_policy'] != 'must_abstain'], n_boot, seed)

    summary = {
        'mode': mode,
        'oracle_upper_bound': (mode == 'kb_rag_oracle'),
        'match_threshold': match_threshold,
        'total_cases': len(cases),
        'non_abstention_total': non_abs_total,
        'non_abstention_answered': non_abs_answered,
        'coverage_pct': round(non_abs_answered / max(1, non_abs_total) * 100.0, 2),
        'structural': {
            'raw_valid_json_rate_pct': round(np.mean(raw_json_flags) * 100.0, 2),
            'schema_valid_rate_pct': round(np.mean(schema_ok_flags) * 100.0, 2),
            'arithmetic_consistency_rate_pct': round(np.mean(arith_flags) * 100.0, 2) if arith_flags else None,
            'atwater_self_consistency_rate_pct': round(np.mean(atwater_flags) * 100.0, 2) if atwater_flags else None,
        },
        'nutrition_answered_only': {
            'kcal_mae': round(float(np.mean(kcal_abs_err)), 2) if kcal_abs_err else None,
            'kcal_mae_ci95': ci_kcal_mae,
            'kcal_median_ae': round(float(np.median(kcal_abs_err)), 2) if kcal_abs_err else None,
            'kcal_p90_ae': round(float(np.percentile(kcal_abs_err, 90)), 2) if kcal_abs_err else None,
            'kcal_wape_pct': round(wape_val, 2) if wape_val is not None else None,
            'kcal_smape_pct': round(float(np.mean(kcal_smape_vals)), 2) if kcal_smape_vals else None,
            'kcal_acc_within_10pct': round(float(np.mean(within_10) * 100.0), 2) if within_10 else None,
            'kcal_acc_within_20pct': round(float(np.mean(within_20) * 100.0), 2) if within_20 else None,
            'kcal_acc_within_25kcal': round(float(np.mean(within_25k) * 100.0), 2) if within_25k else None,
            'kcal_acc_policy_tol_pct': round(float(np.mean(within_pol) * 100.0), 2) if within_pol else None,
            'kcal_acc_policy_tol_ci95': ci_pol_acc,
            'protein_mae_g': round(float(np.mean(prot_abs_err)), 2) if prot_abs_err else None,
            'fat_mae_g': round(float(np.mean(fat_abs_err)), 2) if fat_abs_err else None,
            'carbs_mae_g': round(float(np.mean(carb_abs_err)), 2) if carb_abs_err else None,
            'macro_wape_pct': round(macro_wape, 2) if macro_wape is not None else None,
            'zero_cal_mae_kcal': round(float(np.mean(zero_err)), 2) if zero_err else None,
            'zero_cal_within_5kcal_pct': round(float(np.mean(zero_w5) * 100.0), 2) if zero_w5 else None,
        },
        'end_to_end': {
            'kcal_acc_policy_tol_pct': e2e_pol_ci[0],
            'kcal_acc_policy_tol_ci95': e2e_pol_ci,
        },
        'items': {
            'item_micro_precision': round(micro_p * 100.0, 2),
            'item_micro_recall': round(micro_r * 100.0, 2),
            'item_micro_f1_pct': round(micro_f1 * 100.0, 2),
            'item_macro_f1_pct': ci_item_f1[0],
            'item_macro_f1_ci95': ci_item_f1,
            'kb_grounding_acc_pct': round(kb_ground_hits / max(1, kb_ground_total) * 100.0, 2) if mode.startswith('kb_rag') else None,
            'matched_item_grams_mae': round(float(np.mean(matched_g_err)), 2) if matched_g_err else None,
            'matched_item_grams_acc_within_20pct': round(float(np.mean(matched_g_w20) * 100.0), 2) if matched_g_w20 else None,
            'matched_item_kcal_mae': round(float(np.mean(matched_k_err)), 2) if matched_k_err else None,
            'matched_item_protein_mae_g': round(float(np.mean(matched_p_err)), 2) if matched_p_err else None,
            'item_count_exact_match_pct': round(float(np.mean(item_cnt_exact) * 100.0), 2) if item_cnt_exact else None,
        },
        'contrast_pairs': {
            'total_pairs': len(all_pair_ids),
            'pair_strict_acc_pct': ci_pair_strict[0],
            'pair_strict_acc_ci95': ci_pair_strict,
            'pair_direction_acc_pct': ci_pair_dir[0],
            'pair_direction_acc_ci95': ci_pair_dir,
            'pair_median_ratio_error': round(float(np.median(pair_ratio_errs)), 3) if pair_ratio_errs else None,
        },
        'abstention': {
            'must_abstain_total': abs_total_gold,
            'hallucination_rate_on_must_abstain_pct': round(halluc_rate, 2),
            'abstention_recall_pct': round(abs_rec, 2),
            'abstention_precision_pct': round(abs_prec, 2),
            'abstention_f1_pct': round(abs_f1, 2),
            'false_abstention_on_exact_pct': round(false_abs_exact, 2),
            'over_abstention_on_soft_defaultable_pct': round(over_abs_soft, 2),
            'soft_default_ok_rate_pct': round(soft_ok_rate, 2),
        },
        'retriever_recall_at_k_pct': round(float(np.mean(retriever_hits) * 100.0), 2) if retriever_hits else None,
        'by_category_kcal_mae': {k: round(float(np.mean(v)), 1) for k, v in sorted(cat_err.items())},
        'by_category_policy_acc_pct': {k: round(float(np.mean(v) * 100.0), 1) for k, v in sorted(cat_pol.items())},
        'by_difficulty_policy_acc_pct': {k: round(float(np.mean(v) * 100.0), 1) for k, v in sorted(diff_pol.items())},
    }
    return summary, per_example

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['closed_book', 'kb_rag_tfidf', 'kb_rag_bm25', 'kb_rag_oracle'], default='closed_book',
                    help='kb_rag_bm25 is a backward-compatible alias for kb_rag_tfidf')
    ap.add_argument('--split', choices=['test', 'dev', 'all'], default='test')
    ap.add_argument('--predictions', default='', help='Offline JSONL fixture with {id, raw_response}')
    ap.add_argument('--offline', action='store_true')
    ap.add_argument('--base-url', default='')
    ap.add_argument('--model', default='offline-fixture')
    ap.add_argument('--top-k', type=int, default=12)
    ap.add_argument('--match-threshold', type=float, default=0.45)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='eval_results.json')
    args = ap.parse_args()
    if args.mode == 'kb_rag_bm25':
        args.mode = 'kb_rag_tfidf'

    foods = load_jsonl(os.path.join(DATA, 'foods_kb.jsonl'))
    units = load_jsonl(os.path.join(DATA, 'household_units.jsonl'))
    foods_by_id = {f['id']: f for f in foods}
    split_file = {'test': 'nl_food_log_eval_test.jsonl', 'dev': 'nl_food_log_eval_dev.jsonl', 'all': 'nl_food_log_eval.jsonl'}[args.split]
    cases = load_jsonl(os.path.join(DATA, split_file))
    if args.limit > 0:
        cases = cases[:args.limit]

    raw_preds = {}
    retriever_hits = None

    if args.offline or args.predictions:
        for row in load_jsonl(args.predictions):
            raw_preds[row['id']] = row['raw_response']
        if args.mode == 'kb_rag_tfidf':
            vec, X, _ = build_kb_retriever(foods, units)
            retriever_hits = []
            for c in cases:
                if c['needs_clarification']: continue
                cands = retrieve_top_k(c['query_ru'], foods, vec, X, args.top_k)
                cids = {x['id'] for x in cands}
                gids = {i['food_id'] for i in c['expected_items']}
                retriever_hits.append(len(cids & gids) / max(1, len(gids)))
        elif args.mode == 'kb_rag_oracle':
            retriever_hits = [1.0 for c in cases if not c['needs_clarification']]
    else:
        if not args.base_url:
            raise SystemExit('--base-url required when not using --offline/--predictions')
        api_key = os.environ.get('API_KEY', '')
        sys_p_file = 'system_prompt_ru.txt' if args.mode == 'closed_book' else 'system_prompt_kb_rag_ru.txt'
        sys_prompt = open(os.path.join(EXAMPLES, sys_p_file), encoding='utf-8').read()
        vec = X = units_by_food = None
        if args.mode.startswith('kb_rag'):
            vec, X, units_by_food = build_kb_retriever(foods, units)
            retriever_hits = []
        for idx, c in enumerate(cases, 1):
            if args.mode == 'closed_book':
                user_msg = c['query_ru']
            elif args.mode == 'kb_rag_tfidf':
                cands = retrieve_top_k(c['query_ru'], foods, vec, X, args.top_k)
                if not c['needs_clarification']:
                    cids = {x['id'] for x in cands}
                    gids = {i['food_id'] for i in c['expected_items']}
                    retriever_hits.append(len(cids & gids) / max(1, len(gids)))
                user_msg = f"{format_kb_candidates(cands, units_by_food)}\n\nЗапрос пользователя: {c['query_ru']}"
            else:
                cands = retrieve_oracle(c, foods, foods_by_id, k_distractors=6, seed=args.seed)
                if not c['needs_clarification']:
                    retriever_hits.append(1.0)
                user_msg = f"{format_kb_candidates(cands, units_by_food)}\n\nЗапрос пользователя: {c['query_ru']}"
            try:
                raw_preds[c['id']] = call_chat(args.base_url, api_key, args.model, sys_prompt, user_msg)
            except Exception as e:
                print(f"[{idx}/{len(cases)}] {c['id']} ERROR: {e}", file=sys.stderr)
                raw_preds[c['id']] = None
            if idx % 25 == 0 or idx == len(cases):
                print(f"Progress: {idx}/{len(cases)}")

    summary, per_example = score_predictions(
        cases, raw_preds, foods_by_id, mode=args.mode,
        match_threshold=args.match_threshold, n_boot=args.n_boot,
        seed=args.seed, retriever_hits=retriever_hits
    )
    out_obj = {'model': args.model, 'split': args.split, 'summary': summary, 'per_example': per_example}
    with open(args.out, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
