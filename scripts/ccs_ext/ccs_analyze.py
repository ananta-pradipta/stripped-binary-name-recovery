#!/usr/bin/env python3
"""Study 1 analysis (instructions §8–§18): T1 (TargetExt) vs T0 (NoTargetExt), paired per seed.
Regimes: ID (seen/in-distribution held-out builds), XPROJ (official test), XPROJ-RST, XPROJ-FT.
Metrics: function F1, EM, package F1; seen/novel name F1. Paired deltas d = T1 - T0 with
  - function-level: cluster bootstrap (resample packages, then functions within packages)
  - package-level: package bootstrap
Stratification by target ext-call count (0 / 1 / 2-3 / 4+); ext-call novelty (all target calls seen in training
vs >=1 unseen); call-signature collision (distinct training names per exact target ext-call set).
Usage: python3 ccs_analyze.py [pairs...]  default pairs: T1_cg:T0_cg ; seeds auto-detected.
Output: results/ccs_ext/CCS_EXTCALL_REPLICATION_RESULTS.json + per_seed.csv + per_package.csv + strata.csv"""
import csv, json, math, os, sys
from collections import Counter, defaultdict
import numpy as np
WS = '/project/hz79/_shared/cs785/dh2'; OUT = f'{WS}/results/ccs_ext'
PAIRS = sys.argv[1:] or ['T1_cg:T0_cg']
ext = {}
for l in open(f'{OUT}/row_extcalls.jsonl'):
    r = json.loads(l); ext[(r['split'], r['key'])] = r['ext']
# training ext-call vocabulary and signature -> names
key2name = {}
for l in open(f'{OUT}/T1_cg/train.jsonl'):
    r = json.loads(l); key2name[r['key']] = r['name']
tr_vocab = Counter(); sig_names = defaultdict(set)
for (s, k), e in ext.items():
    if s == 'train':
        tr_vocab.update(e); sig_names[tuple(e)].add(key2name.get(k, ''))
pkg_of = {}
for s in ('id', 'test'):
    for l in open(f'{OUT}/T1_cg/{s}.jsonl'):
        r = json.loads(l); pkg_of[(s, r['binary'], r['addr'])] = r['package']

def load(tag):
    d = f'{WS}/results/a4_{tag}_eval'
    p = [x for x in os.listdir(d) if x.endswith('_preds.tsv')] if os.path.isdir(d) else []
    if not p: return None
    out = {}
    for r in csv.DictReader(open(f'{d}/{p[0]}'), delimiter='\t'):
        split = 'id' if r['tier'] == 'id' else 'test'
        key = f"{r['binary']}_{r['entry_addr']}"
        out[(split, r['binary'], r['entry_addr'])] = {'f1': float(r['f1_v2']), 'em': 1.0 if r['pred'] == r['true'] else 0.0, 'regime': r['regime'],
                                                     'seen': r['name_seen'] == '1', 'pkg': pkg_of.get((split, r['binary'], r['entry_addr']), '?'),
                                                     'ext': ext.get((split, key), [])}
    return out

def regime_keys(rows, reg):
    if reg == 'ID': return [k for k in rows if k[0] == 'id']
    if reg == 'XPROJ': return [k for k in rows if k[0] == 'test']
    return [k for k in rows if k[0] == 'test' and rows[k]['regime'] == ('NCT' if reg == 'RST' else 'FT')]

def pkg_mean(rows, keys, m):
    g = defaultdict(list)
    for k in keys: g[rows[k]['pkg']].append(rows[k][m])
    return {p: float(np.mean(v)) for p, v in g.items()}

def boot(a, b, keys, m, n_boot=2000, seed=0):
    """paired deltas a-b: function-level via cluster bootstrap over packages (then functions), package-level via package bootstrap"""
    rng = np.random.default_rng(seed)
    byp = defaultdict(list)
    for k in keys: byp[a[k]['pkg']].append(a[k][m] - b[k][m])
    P = sorted(byp); arr = {p: np.array(v) for p, v in byp.items()}
    fn = float(np.mean(np.concatenate([arr[p] for p in P]))); pk = float(np.mean([arr[p].mean() for p in P]))
    bf, bp = [], []
    for _ in range(n_boot):
        ps = [P[i] for i in rng.integers(0, len(P), len(P))]
        vals = [arr[p][rng.integers(0, len(arr[p]), len(arr[p]))] for p in ps]
        bf.append(float(np.mean(np.concatenate(vals)))); bp.append(float(np.mean([arr[p].mean() for p in ps])))
    q = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
    return {'delta_fn': round(fn, 4), 'ci_fn': q(bf), 'delta_pkg': round(pk, 4), 'ci_pkg': q(bp), 'n': len(keys), 'n_pkg': len(P)}

REP = {'pairs': {}}
per_seed_rows, per_pkg_rows, strata_rows = [], [], []
for pair in PAIRS:
    v1, v0 = pair.split(':')
    seeds = sorted({int(x.split('_s')[-1].split('_')[0]) for x in os.listdir(f'{WS}/results') if x.startswith(f'a4_ccs_{v1}_s') and x.endswith('_eval')})
    REP['pairs'][pair] = {}
    for sd in seeds:
        A, B = load(f'ccs_{v1}_s{sd}'), load(f'ccs_{v0}_s{sd}')
        if A is None or B is None: continue
        keys = sorted(set(A) & set(B)); A = {k: A[k] for k in keys}; B = {k: B[k] for k in keys}
        res = {}
        for reg in ('ID', 'XPROJ', 'RST', 'FT'):
            ks = regime_keys(A, reg)
            if not ks: continue
            r = {'n': len(ks)}
            for m in ('f1', 'em'):
                r[f'T1_{m}_fn'] = round(float(np.mean([A[k][m] for k in ks])), 4); r[f'T0_{m}_fn'] = round(float(np.mean([B[k][m] for k in ks])), 4)
                r[f'T1_{m}_pkg'] = round(float(np.mean(list(pkg_mean(A, ks, m).values()))), 4); r[f'T0_{m}_pkg'] = round(float(np.mean(list(pkg_mean(B, ks, m).values()))), 4)
                r[f'd_{m}'] = boot(A, B, ks, m, seed=sd)
            for cat, cond in (('seen', True), ('novel', False)):
                kc = [k for k in ks if A[k]['seen'] == cond]
                if kc: r[f'{cat}_f1'] = {'T1': round(float(np.mean([A[k]['f1'] for k in kc])), 4), 'T0': round(float(np.mean([B[k]['f1'] for k in kc])), 4), 'n': len(kc)}
            # ext-call count strata
            st = {}
            for lab, lo, hi in (('0', 0, 0), ('1', 1, 1), ('2-3', 2, 3), ('4+', 4, 10 ** 9)):
                kc = [k for k in ks if lo <= len(A[k]['ext']) <= hi]
                if kc: st[lab] = {'n': len(kc), 'T0': round(float(np.mean([B[k]['f1'] for k in kc])), 4), 'T1': round(float(np.mean([A[k]['f1'] for k in kc])), 4),
                                  'delta': round(float(np.mean([A[k]['f1'] - B[k]['f1'] for k in kc])), 4)}
            r['by_ext_count'] = st
            # novelty of target calls
            nv = {}
            for lab, f in (('all_calls_seen_in_train', lambda e: e and all(tr_vocab[c] > 0 for c in e)), ('some_call_unseen', lambda e: e and any(tr_vocab[c] == 0 for c in e))):
                kc = [k for k in ks if f(A[k]['ext'])]
                if kc: nv[lab] = {'n': len(kc), 'delta': round(float(np.mean([A[k]['f1'] - B[k]['f1'] for k in kc])), 4)}
            r['by_ext_novelty'] = nv
            # collision: distinct training names sharing the exact target call signature
            col = {}
            for lab, lo, hi in (('unique_sig(<=1 name)', 0, 1), ('2-9 names', 2, 9), ('10-99 names', 10, 99), ('100+ names', 100, 10 ** 9)):
                kc = [k for k in ks if A[k]['ext'] and lo <= len(sig_names.get(tuple(A[k]['ext']), ())) <= hi]
                if kc: col[lab] = {'n': len(kc), 'T0': round(float(np.mean([B[k]['f1'] for k in kc])), 4), 'T1': round(float(np.mean([A[k]['f1'] for k in kc])), 4),
                                   'delta': round(float(np.mean([A[k]['f1'] - B[k]['f1'] for k in kc])), 4)}
            r['by_signature_collision'] = col
            res[reg] = r
            per_seed_rows.append([pair, sd, reg, r['n'], r['T0_f1_fn'], r['T1_f1_fn'], r['d_f1']['delta_fn'], *r['d_f1']['ci_fn'], r['T0_f1_pkg'], r['T1_f1_pkg'], r['d_f1']['delta_pkg'], *r['d_f1']['ci_pkg'],
                                  r['T0_em_fn'], r['T1_em_fn'], r['d_em']['delta_fn'], *r['d_em']['ci_fn']])
            for lab, s in st.items(): strata_rows.append([pair, sd, reg, lab, s['n'], s['T0'], s['T1'], s['delta']])
        # interaction ID vs XPROJ (function F1), bootstrap over packages of both regimes independently
        if 'ID' in res and 'XPROJ' in res:
            res['interaction_ID_minus_XPROJ_fn'] = round(res['ID']['d_f1']['delta_fn'] - res['XPROJ']['d_f1']['delta_fn'], 4)
            res['interaction_ID_minus_XPROJ_pkg'] = round(res['ID']['d_f1']['delta_pkg'] - res['XPROJ']['d_f1']['delta_pkg'], 4)
        # per-package (XPROJ)
        for p in sorted({A[k]['pkg'] for k in keys if k[0] == 'test'}):
            ks = [k for k in keys if k[0] == 'test' and A[k]['pkg'] == p]
            per_pkg_rows.append([pair, sd, p, A[ks[0]]['regime'].replace('NCT', 'RST'), len(ks), round(float(np.mean([B[k]['f1'] for k in ks])), 4), round(float(np.mean([A[k]['f1'] for k in ks])), 4),
                                 round(float(np.mean([A[k]['f1'] - B[k]['f1'] for k in ks])), 4)])
        REP['pairs'][pair][f's{sd}'] = res
        print(f'== {pair} seed {sd}')
        for reg in ('ID', 'XPROJ', 'RST', 'FT'):
            if reg in res:
                r = res[reg]; d = r['d_f1']; e = r['d_em']
                print(f"  {reg:6s} n {r['n']:6d} F1 T0 {r['T0_f1_fn']:.4f} T1 {r['T1_f1_fn']:.4f} d {d['delta_fn']:+.4f} {d['ci_fn']} | pkg d {d['delta_pkg']:+.4f} {d['ci_pkg']} | EM d {e['delta_fn']:+.4f} {e['ci_fn']}")
        print('  interaction ID-XPROJ fn', res.get('interaction_ID_minus_XPROJ_fn'), 'pkg', res.get('interaction_ID_minus_XPROJ_pkg'))
json.dump(REP, open(f'{OUT}/CCS_EXTCALL_REPLICATION_RESULTS.json', 'w'), indent=1)
with open(f'{OUT}/per_seed.csv', 'w') as fh:
    w = csv.writer(fh); w.writerow(['pair', 'seed', 'regime', 'n', 'T0_f1', 'T1_f1', 'd_f1', 'd_f1_lo', 'd_f1_hi', 'T0_f1_pkg', 'T1_f1_pkg', 'd_f1_pkg', 'd_pkg_lo', 'd_pkg_hi', 'T0_em', 'T1_em', 'd_em', 'd_em_lo', 'd_em_hi']); w.writerows(per_seed_rows)
with open(f'{OUT}/per_package.csv', 'w') as fh:
    w = csv.writer(fh); w.writerow(['pair', 'seed', 'package', 'transfer', 'n', 'T0_f1', 'T1_f1', 'delta']); w.writerows(per_pkg_rows)
with open(f'{OUT}/strata.csv', 'w') as fh:
    w = csv.writer(fh); w.writerow(['pair', 'seed', 'regime', 'target_ext_calls', 'n', 'T0_f1', 'T1_f1', 'delta']); w.writerows(strata_rows)
print('EFFECT: ccs_analyze done', flush=True)
