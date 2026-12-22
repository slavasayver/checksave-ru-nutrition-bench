#!/usr/bin/env python3
"""Paired bootstrap significance test comparing two eval_llm.py / run_baselines.py result JSON files."""
import argparse, json
import numpy as np

def paired_bootstrap_diff(vals_a, vals_b, n_boot=2000, seed=42):
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    assert len(a) == len(b)
    if len(a) == 0:
        return None
    diff = b - a
    pt = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    boots = np.array([float(np.mean(diff[rng.integers(0, n, size=n)])) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Two-sided bootstrap p-value around H0: delta = 0 with +1 Phipson-Smyth smoothing
    centered = boots - pt
    p_val = float((np.sum(np.abs(centered) >= abs(pt)) + 1) / (n_boot + 1))
    return {'delta_b_minus_a': round(pt, 3), 'ci95': [round(float(lo), 3), round(float(hi), 3)], 'p_value': round(p_val, 4), 'n': n}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_a')
    ap.add_argument('run_b')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    ra = json.load(open(args.run_a, encoding='utf-8'))
    rb = json.load(open(args.run_b, encoding='utf-8'))
    pa, pb = ra['per_example'], rb['per_example']
    ids = sorted(set(pa) & set(pb))

    # 1. End-to-end policy accuracy (x100%)
    e2e_ids = [i for i in ids if pa[i]['policy'] != 'must_abstain']
    res_e2e = paired_bootstrap_diff(
        [pa[i]['within_pol'] * 100.0 for i in e2e_ids],
        [pb[i]['within_pol'] * 100.0 for i in e2e_ids], args.n_boot, args.seed
    )

    # 2. Item F1 (x100%)
    f1_ids = [i for i in ids if pa[i]['item_f1'] is not None and pb[i]['item_f1'] is not None]
    res_f1 = paired_bootstrap_diff(
        [pa[i]['item_f1'] * 100.0 for i in f1_ids],
        [pb[i]['item_f1'] * 100.0 for i in f1_ids], args.n_boot, args.seed
    )

    # 3. Abstention accuracy across all rows (x100%)
    res_abst = paired_bootstrap_diff(
        [pa[i]['abst_correct'] * 100.0 for i in ids],
        [pb[i]['abst_correct'] * 100.0 for i in ids], args.n_boot, args.seed
    )

    # 4. Pairwise WAPE difference (total abs err / sum gold kcal) on shared answered rows
    w_ids = [i for i in ids if pa[i]['kcal_err'] is not None and pb[i]['kcal_err'] is not None and pa[i]['gold_kcal']]
    if w_ids:
        rng = np.random.default_rng(args.seed)
        ea = np.array([pa[i]['kcal_err'] for i in w_ids])
        eb = np.array([pb[i]['kcal_err'] for i in w_ids])
        gk = np.array([pa[i]['gold_kcal'] for i in w_ids])
        pt = float((eb.sum() - ea.sum()) / gk.sum() * 100.0)
        boots = []
        n = len(w_ids)
        for _ in range(args.n_boot):
            idx = rng.integers(0, n, size=n)
            boots.append(float((eb[idx].sum() - ea[idx].sum()) / gk[idx].sum() * 100.0))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        pv = float((np.sum(np.abs(np.array(boots) - pt) >= abs(pt)) + 1) / (len(boots) + 1))
        res_wape = {'delta_b_minus_a_pct': round(pt, 3), 'ci95': [round(float(lo), 3), round(float(hi), 3)], 'p_value': round(pv, 4), 'n': n}
    else:
        res_wape = None

    report = {
        'run_a': ra.get('model', args.run_a),
        'run_b': rb.get('model', args.run_b),
        'shared_examples': len(ids),
        'metrics_b_minus_a': {
            'e2e_kcal_acc_policy_tol_pct': res_e2e,
            'item_macro_f1_pct': res_f1,
            'overall_abst_decision_acc_pct': res_abst,
            'kcal_wape_shared_answered': res_wape,
        }
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
