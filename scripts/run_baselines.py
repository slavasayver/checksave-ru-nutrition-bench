#!/usr/bin/env python3
"""
Deterministic, zero-LLM, zero-internet baselines scored through eval_llm.py on split=test:
  - B0_dummy_median: median kcal/P/F/C from split=dev, always answers 1 generic item.
  - B1_exact_lexicon_kb: regex splitter + exact/normalized substring lookup in foods_kb + household_units.
  - B2_tfidf_kb: char (3,5)-gram TF-IDF fitted ONLY on foods_kb + household_units, simple state/fraction heuristics,
                 abstention threshold tuned STRICTLY on split=dev!
"""
import json, os, re, sys
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import eval_llm

DATA = os.path.join(ROOT, 'data')
BASELINES = os.path.join(ROOT, 'baselines')

WORD_NUMS = {
    'пол': 0.5, 'половина': 0.5, 'половинка': 0.5, 'полпачки': 0.5,
    'треть': 1/3, 'четверть': 0.25, 'полтора': 1.5, 'полторы': 1.5,
    'один': 1.0, 'одна': 1.0, 'одно': 1.0, 'два': 2.0, 'две': 2.0, 'пару': 2.0, 'пара': 2.0,
    'три': 3.0, 'четыре': 4.0, 'пять': 5.0, 'шесть': 6.0,
    'двадцать': 20.0, 'тридцать': 30.0, 'сорок': 40.0, 'пятьдесят': 50.0,
    'шестьдесят': 60.0, 'семьдесят': 70.0, 'восемьдесят': 80.0, 'девяносто': 90.0,
    'сто': 100.0, 'полтораста': 150.0, 'двести': 200.0,
    'триста': 300.0, 'четыреста': 400.0, 'пятьсот': 500.0,
}
_HUNDREDS_TENS = {
    'сто', 'двести', 'триста', 'четыреста', 'пятьсот', 'полтораста',
    'двадцать', 'тридцать', 'сорок', 'пятьдесят', 'шестьдесят',
    'семьдесят', 'восемьдесят', 'девяносто',
}

def parse_qty_and_grams(seg, food, units_for_food):
    sl = seg.lower().replace(',', '.').replace('ё', 'е')
    # Explicit grams / ml
    mg = re.search(r'(\d+(?:\.\d+)?)\s*(?:г|гр|грамм(?:а|ов)?|мл|ml|g)\b', sl)
    if mg:
        val = float(mg.group(1))
        if 'мл' in mg.group(0) or 'ml' in mg.group(0):
            # B1/B2 naive 1 ml = 1 g baseline (intentional limitation vs density trap!)
            return val
        return val
    mk = re.search(r'(\d+(?:\.\d+)?)\s*кг\b', sl)
    if mk:
        return float(mk.group(1)) * 1000.0
    ml = re.search(r'(\d+(?:\.\d+)?)\s*л\b', sl)
    if ml:
        return float(ml.group(1)) * 1000.0
    # Strip fat/alcohol percentages (e.g. "30%", "2.5 %") so they are never misread as unit counts
    sl_nopct = re.sub(r'\d+(?:\.\d+)?\s*%', ' ', sl)
    # Word numerals (supports compound Russian gram counts like "сто восемьдесят")
    cnt = None
    mnum = re.search(r'(\d+(?:\.\d+)?)', sl_nopct)
    if mnum:
        cnt = float(mnum.group(1))
    else:
        toks = re.findall(r'[а-яa-z]+', sl_nopct)
        gram_sum = sum(WORD_NUMS[t] for t in toks if t in _HUNDREDS_TENS)
        if gram_sum > 0:
            cnt = gram_sum
        else:
            for w, v in WORD_NUMS.items():
                if re.search(rf'\b{w}\b', sl_nopct):
                    cnt = v
                    break
    # Explicit gram/ml word without digits (e.g. "двести грамм макарошек") -> treat as grams, not portions
    if cnt is not None and cnt >= 20 and re.search(r'\b(?:г|гр|грамм(?:а|ов)?|мл|ml|g)\b', sl_nopct):
        return cnt
    if units_for_food:
        for u in units_for_food:
            ul = u['unit_label_ru'].lower()
            us = u['unit_short_ru'].lower()
            if (us and len(us) >= 2 and us in sl_nopct) or any(tok in sl_nopct for tok in ul.split() if len(tok) >= 3):
                if cnt is not None and cnt >= 20:
                    continue
                return (cnt if cnt is not None else 1.0) * float(u['grams'])
        if cnt is not None and cnt >= 20:
            return cnt
        return (cnt if cnt is not None else 1.0) * float(units_for_food[0]['grams'])
    if cnt is not None and cnt >= 20:
        return cnt
    return 100.0

def make_abstain_resp():
    return json.dumps({
        'needs_clarification': True, 'clarification_question': 'Уточните продукт, способ приготовления и вес.',
        'items': [], 'total_kcal': None, 'total_protein_g': None, 'total_fat_g': None, 'total_carbs_g': None,
        'assumptions': [], 'confidence': 'low'
    }, ensure_ascii=False)

def make_items_resp(items):
    return json.dumps({
        'needs_clarification': False, 'clarification_question': None, 'items': items,
        'total_kcal': round(sum(x['kcal'] for x in items), 1),
        'total_protein_g': round(sum(x['protein_g'] for x in items), 1),
        'total_fat_g': round(sum(x['fat_g'] for x in items), 1),
        'total_carbs_g': round(sum(x['carbs_g'] for x in items), 1),
        'assumptions': [], 'confidence': 'low'
    }, ensure_ascii=False)

def split_segments(query_ru):
    q = re.sub(r'^(?:на завтрак|завтрак:|утром съел|на обед|обед:|днем поел:|на ужин|ужин:|вечером|перекус:|перекусил:|после тренировки|запиши|съел|выпил|поел|взвесил)\s*', '', query_ru.strip(), flags=re.I)
    parts = re.split(r'\s*(?:,(?!\d)|\+|\s+и\s+)\s*', q)
    return [p.strip() for p in parts if len(p.strip()) >= 2]

def predict_b0(dev_rows, test_rows):
    vals_k = [r['expected_totals']['kcal'] for r in dev_rows if not r['needs_clarification']]
    vals_p = [r['expected_totals']['protein_g'] for r in dev_rows if not r['needs_clarification']]
    vals_f = [r['expected_totals']['fat_g'] for r in dev_rows if not r['needs_clarification']]
    vals_c = [r['expected_totals']['carbs_g'] for r in dev_rows if not r['needs_clarification']]
    med_k, med_p, med_f, med_c = float(np.median(vals_k)), float(np.median(vals_p)), float(np.median(vals_f)), float(np.median(vals_c))
    it = [{'name_ru': 'Типовой приём пищи (медиана dev)', 'food_id': None, 'grams': 200.0, 'cooking_state': None, 'kcal': round(med_k, 1), 'protein_g': round(med_p, 1), 'fat_g': round(med_f, 1), 'carbs_g': round(med_c, 1)}]
    resp = make_items_resp(it)
    return {r['id']: resp for r in test_rows}

def predict_b1(rows, foods, units_by_food):
    # Exact/normalized lexicon lookup only (no TF-IDF, no negation/fraction math)
    norm_index = [(eval_llm.norm_ru(f['name_ru']), f) for f in foods]
    norm_index.sort(key=lambda x: -len(x[0]))
    preds = {}
    for r in rows:
        segs = split_segments(r['query_ru'])
        matched = []
        for s in segs:
            ns = eval_llm.norm_ru(s)
            hit = None
            for nf, f in norm_index:
                if nf and nf in ns:
                    hit = f; break
            if hit:
                g = parse_qty_and_grams(s, hit, units_by_food.get(hit['id'], []))
                k = g / 100.0
                matched.append({
                    'name_ru': hit['name_ru'], 'food_id': hit['id'], 'grams': round(g, 1),
                    'cooking_state': hit['cooking_state'],
                    'kcal': round(hit['kcal_100g'] * k, 1),
                    'protein_g': round(hit['protein_100g'] * k, 1),
                    'fat_g': round(hit['fat_100g'] * k, 1),
                    'carbs_g': round(hit['carbs_100g'] * k, 1),
                })
        preds[r['id']] = make_items_resp(matched) if matched else make_abstain_resp()
    return preds

def build_b2_model(foods, units_by_food):
    docs = []
    for f in foods:
        ul = ' '.join(u['unit_label_ru'] for u in units_by_food.get(f['id'], [])[:3])
        docs.append(eval_llm.norm_ru(f"{f['name_ru']} {f['name_en']} {ul}"))
    vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)
    X = vec.fit_transform(docs)
    return vec, X

def state_bonus(seg_l, f):
    st = f['cooking_state']
    b = 0.0
    if ('сух' in seg_l) and st == 'dry': b += 0.12
    if ('сыр' in seg_l and 'сырок' not in seg_l and 'сыр ' not in seg_l) and st == 'raw': b += 0.12
    if ('вар' in seg_l or 'отвар' in seg_l) and st == 'boiled_or_cooked': b += 0.10
    if ('жар' in seg_l) and st == 'fried': b += 0.10
    if ('гриль' in seg_l) and st == 'grilled': b += 0.10
    if ('запеч' in seg_l or 'печен' in seg_l) and st == 'baked': b += 0.10
    if ('без сахара' in seg_l or 'б/с' in seg_l or 'зеро' in seg_l) and ('без сахара' in f['name_ru'].lower() or 'зеро' in f['name_ru'].lower() or 'б/с' in f['name_ru'].lower()):
        b += 0.12
    if ('без масла' in seg_l) and 'без масла' in f['name_ru'].lower():
        b += 0.15
    if ('шаверм' in seg_l) and 'шаурм' in f['name_ru'].lower():
        b += 0.25
    if ('греч' in seg_l) and 'греч' in f['name_ru'].lower():
        b += 0.08
    if ('прот' in seg_l) and 'протеин' in f['name_ru'].lower():
        b += 0.10
    return b

def predict_b2(rows, foods, units_by_food, vec, X, threshold):
    preds = {}
    for r in rows:
        q = r['query_ru']
        ql = q.lower()
        # Reject absurd unit words trivially ONLY if clearly implausible (> 50 kg)? No, keep B2 pure TF-IDF + simple qty!
        segs = split_segments(q)
        matched = []
        for s in segs:
            sl = s.lower()
            # Expand basic slang token for TF-IDF query
            sq = sl.replace('шаверм', 'шаурм').replace('гречи', 'гречка').replace('греча', 'гречка').replace('картошка', 'картофель').replace('прота', 'протеин').replace('прот ', 'протеин ')
            qv = vec.transform([eval_llm.norm_ru(sq)])
            sims = cosine_similarity(qv, X)[0]
            # Check top-15 with state bonus
            top_idx = np.argsort(-sims)[:15]
            best_score, best_f = -1.0, None
            for ti in top_idx:
                f = foods[int(ti)]
                sc = float(sims[int(ti)]) + state_bonus(sl, f)
                if sc > best_score:
                    best_score = sc; best_f = f
            if best_f is not None and best_score >= threshold:
                g = parse_qty_and_grams(s, best_f, units_by_food.get(best_f['id'], []))
                k = g / 100.0
                matched.append({
                    'name_ru': best_f['name_ru'], 'food_id': best_f['id'], 'grams': round(g, 1),
                    'cooking_state': best_f['cooking_state'],
                    'kcal': round(best_f['kcal_100g'] * k, 1),
                    'protein_g': round(best_f['protein_100g'] * k, 1),
                    'fat_g': round(best_f['fat_100g'] * k, 1),
                    'carbs_g': round(best_f['carbs_100g'] * k, 1),
                })
        preds[r['id']] = make_items_resp(matched) if matched else make_abstain_resp()
    return preds

def main():
    foods = eval_llm.load_jsonl(os.path.join(DATA, 'foods_kb.jsonl'))
    units = eval_llm.load_jsonl(os.path.join(DATA, 'household_units.jsonl'))
    foods_by_id = {f['id']: f for f in foods}
    units_by_food = defaultdict(list)
    for u in units:
        units_by_food[u['food_id']].append(u)

    dev_rows = eval_llm.load_jsonl(os.path.join(DATA, 'nl_food_log_eval_dev.jsonl'))
    test_rows = eval_llm.load_jsonl(os.path.join(DATA, 'nl_food_log_eval_test.jsonl'))

    # 1. B0_dummy_median
    p_b0 = predict_b0(dev_rows, test_rows)
    s_b0, pe_b0 = eval_llm.score_predictions(test_rows, p_b0, foods_by_id, mode='closed_book', n_boot=2000, seed=42)
    with open(os.path.join(BASELINES, 'results_B0_dummy_median.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump({'model': 'B0_dummy_median', 'split': 'test', 'summary': s_b0, 'per_example': pe_b0}, f, ensure_ascii=False, indent=2)

    # 2. B1_exact_lexicon_kb
    p_b1 = predict_b1(test_rows, foods, units_by_food)
    s_b1, pe_b1 = eval_llm.score_predictions(test_rows, p_b1, foods_by_id, mode='kb_rag_bm25', n_boot=2000, seed=42)
    with open(os.path.join(BASELINES, 'results_B1_exact_lexicon_kb.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump({'model': 'B1_exact_lexicon_kb', 'split': 'test', 'summary': s_b1, 'per_example': pe_b1}, f, ensure_ascii=False, indent=2)

    # 3. B2_tfidf_kb — tune abstention threshold STRICTLY on split=dev!
    vec, X = build_b2_model(foods, units_by_food)
    best_th, best_obj = 0.35, -1.0
    for th in (0.28, 0.32, 0.36, 0.40, 0.44, 0.48, 0.52, 0.56):
        pd = predict_b2(dev_rows, foods, units_by_food, vec, X, th)
        sd, _ = eval_llm.score_predictions(dev_rows, pd, foods_by_id, mode='kb_rag_bm25', n_boot=200, seed=42)
        obj = sd['end_to_end']['kcal_acc_policy_tol_pct'] + 0.35 * sd['abstention']['abstention_f1_pct']
        if obj > best_obj:
            best_obj = obj; best_th = th
    print(f"[B2] Best dev-tuned abstention threshold = {best_th} (dev obj = {best_obj:.2f})")

    p_b2 = predict_b2(test_rows, foods, units_by_food, vec, X, best_th)
    s_b2, pe_b2 = eval_llm.score_predictions(test_rows, p_b2, foods_by_id, mode='kb_rag_bm25', n_boot=2000, seed=42)
    s_b2['dev_tuned_threshold'] = best_th
    with open(os.path.join(BASELINES, 'results_B2_tfidf_kb.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump({'model': 'B2_tfidf_kb', 'split': 'test', 'summary': s_b2, 'per_example': pe_b2}, f, ensure_ascii=False, indent=2)

    print("\n=== BASELINE COMPARISON (split=test, n=" + str(len(test_rows)) + ") ===")
    for name, s in [('B0_dummy_median', s_b0), ('B1_exact_lexicon_kb', s_b1), ('B2_tfidf_kb', s_b2)]:
        print(f"  {name:22s} | E2E tol={s['end_to_end']['kcal_acc_policy_tol_pct']}% {s['end_to_end']['kcal_acc_policy_tol_ci95'][1:]} "
              f"| cov={s['coverage_pct']}% | MAE={s['nutrition_answered_only']['kcal_mae']} | WAPE={s['nutrition_answered_only']['kcal_wape_pct']}% "
              f"| ItemF1={s['items']['item_macro_f1_pct']}% | PairStrict={s['contrast_pairs']['pair_strict_acc_pct']}% "
              f"| Halluc={s['abstention']['hallucination_rate_on_must_abstain_pct']}% | AbstF1={s['abstention']['abstention_f1_pct']}%")

if __name__ == '__main__':
    main()
