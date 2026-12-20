#!/usr/bin/env python3
"""Novelty analyses (2026-09-29 instruction doc, items 1-2) from the frozen LineageBench dumps of the caller/callee system.
 1. matched-name FT vs RST retrieval analysis (seen names occurring in both settings; macro-by-name, paired bootstrap)
 2. retrieval-similarity crossover (s1 deciles: R / G / routed F1, share routed to R)
Router refit locally with the final_system_tables.py recipe (seed 42) and checked against the paper's routed F1."""
import csv, json, re, subprocess, collections, sys
import numpy as np
D = '/home/apradipta/cs785-project/results/dualhead_v2/final_cg'
def my_split(name):
    n = name.replace(' ', '').strip('_.'); n = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', n); n = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', n)
    return [t.lower() for t in re.split(r'[_.\-]+', n) if t]
_D = {}
def demangle(names):
    todo = sorted({n for n in names if n and n.startswith('_Z') and n not in _D})
    for i in range(0, len(todo), 5000):
        ch = todo[i:i + 5000]; r = subprocess.run(['c++filt'], input='\n'.join(ch), capture_output=True, text=True); _D.update(dict(zip(ch, r.stdout.splitlines())))
def canon(n):
    n = _D.get(n, n); n = re.sub(r'\(.*\)$', '', n); n = re.sub(r'<[^<>]*>', '', n); n = re.sub(r'<[^<>]*>', '', n)
    parts = n.split('::')[-2:] if '::' in n else [n]; return '_'.join(p for p in parts if p)
def load(p):
    d = {}
    for x in csv.DictReader(open(p), delimiter='\t'): d[(x['tier'], x['binary'], x['entry_addr'])] = x
    return d
R = load(f'{D}/predictions/lineagebench_retrieval_head_preds.tsv'); A = load(f'{D}/predictions/lineagebench_generation_head_preds.tsv')
keys = sorted(set(R) & set(A)); val = [k for k in keys if k[0] == 'val']; test = [k for k in keys if k[0] == 'test']
demangle([R[k]['true'] for k in keys] + [R[k]['pred'] for k in keys])
fR = {k: float(R[k]['f1_v2']) for k in keys}; fA = {k: float(A[k]['f1_v2']) for k in keys}
X = {k: [float(R[k]['conf']), float(R[k]['margin']), float(A[k]['conf']), float(R[k]['conf']) - float(A[k]['conf'])] for k in keys}
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
Xv = np.array([X[k] for k in val]); Xt = np.array([X[k] for k in test])
yv = np.array([1 if fR[k] >= fA[k] else 0 for k in val]); wv = np.abs(np.array([fR[k] - fA[k] for k in val])) + 1e-3
sc = StandardScaler().fit(Xv); rng = np.random.default_rng(42); idx = rng.choice(len(val), size=min(len(val) * 3, 60000), p=wv / wv.sum())
m = MLPClassifier((64, 32), max_iter=800, early_stopping=True, random_state=42).fit(sc.transform(Xv[idx]), yv[idx])
ut = m.predict(sc.transform(Xt)).astype(bool); USE = dict(zip(test, ut))
fS = {k: fR[k] if USE[k] else fA[k] for k in test}
def pkg(k): return k[1].rsplit('_', 2)[0] if k[1].count('_') >= 2 else k[1].split('_')[0]
def pkgmean(f, ks):
    g = collections.defaultdict(list)
    for k in ks: g[pkg(k)].append(f[k])
    return float(np.mean([np.mean(v) for v in g.values()]))
REP = {'check': {'n_test': len(test), 'routed_fn': round(float(np.mean([fS[k] for k in test])), 4), 'routed_pkg': round(pkgmean(fS, test), 4), 'route_R': round(float(ut.mean()), 4),
                 'R_fn': round(float(np.mean([fR[k] for k in test])), 4), 'G_fn': round(float(np.mean([fA[k] for k in test])), 4)}}
print('CHECK', REP['check'], flush=True)

# ------------------------------------------------ 1. matched-name analysis
seen = [k for k in test if R[k]['name_seen'] == '1']
by = collections.defaultdict(lambda: {'FT': [], 'NCT': []})
for k in seen: by[canon(R[k]['true'])][R[k]['regime']].append(k)
shared = {n: v for n, v in by.items() if v['FT'] and v['NCT']}
def stats(ks):
    return {'f1': np.mean([fR[k] for k in ks]), 'em': np.mean([canon(R[k]['pred']) == canon(R[k]['true']) for k in ks]),
            's1': np.mean([float(R[k]['conf']) for k in ks]), 'margin': np.mean([float(R[k]['margin']) for k in ks]),
            'g_f1': np.mean([fA[k] for k in ks]), 'routed_f1': np.mean([fS[k] for k in ks]), 'to_R': np.mean([USE[k] for k in ks])}
names = sorted(shared); per = {n: {s: stats(shared[n][s]) for s in ('FT', 'NCT')} for n in names}
mets = ['f1', 'em', 's1', 'margin', 'g_f1', 'routed_f1', 'to_R']
M1 = {'n_names': len(names), 'n_fn_FT': sum(len(shared[n]['FT']) for n in names), 'n_fn_NCT': sum(len(shared[n]['NCT']) for n in names),
      'n_pkg_FT': len({pkg(k) for n in names for k in shared[n]['FT']}), 'n_pkg_NCT': len({pkg(k) for n in names for k in shared[n]['NCT']}),
      'seen_total': len(seen), 'seen_FT': sum(R[k]['regime'] == 'FT' for k in seen), 'seen_NCT': sum(R[k]['regime'] == 'NCT' for k in seen)}
rng = np.random.default_rng(0)
for mt in mets:
    ft = np.array([per[n]['FT'][mt] for n in names]); rs = np.array([per[n]['NCT'][mt] for n in names]); d = rs - ft
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    fw_ft = np.mean([fR[k] if mt == 'f1' else per[n]['FT'][mt] for n in names for k in shared[n]['FT']]) if mt == 'f1' else None
    M1[mt] = {'FT_macro': round(float(ft.mean()), 4), 'RST_macro': round(float(rs.mean()), 4), 'delta_macro': round(float(d.mean()), 4), 'delta_median': round(float(np.median(d)), 4),
              'ci95': [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
              'share_RST_gt_FT': round(float((d > 0).mean()), 4), 'share_tie': round(float((d == 0).mean()), 4),
              'FT_fnweighted': round(float(np.mean([stats([k])[mt] for n in names for k in shared[n]['FT']])), 4),
              'RST_fnweighted': round(float(np.mean([stats([k])[mt] for n in names for k in shared[n]['NCT']])), 4)}
# top shared names by count for illustration
M1['examples'] = [(n, len(shared[n]['FT']), len(shared[n]['NCT']), round(per[n]['FT']['f1'], 3), round(per[n]['NCT']['f1'], 3), round(per[n]['FT']['s1'], 3), round(per[n]['NCT']['s1'], 3))
                  for n in sorted(names, key=lambda n: -(len(shared[n]['FT']) + len(shared[n]['NCT'])))[:15]]
# package-level bootstrap (secondary): per-package macro over shared names
REP['matched_name'] = M1
print('MATCHED', json.dumps({k: v for k, v in M1.items() if k != 'examples'}, indent=0), flush=True)
for e in M1['examples']: print('  ', e)

# ------------------------------------------------ 2. similarity crossover
s1 = np.array([float(R[k]['conf']) for k in test]); order = np.argsort(s1, kind='stable')
bins = np.empty(len(test), int); bins[order] = np.arange(len(test)) * 10 // len(test)
fRt = np.array([fR[k] for k in test]); fAt = np.array([fA[k] for k in test]); fSt = np.array([fS[k] for k in test]); seen_t = np.array([R[k]['name_seen'] == '1' for k in test]); rst_t = np.array([R[k]['regime'] == 'NCT' for k in test])
rows = []
for b in range(10):
    z = bins == b
    rows.append({'decile': b + 1, 'n': int(z.sum()), 's1_lo': round(float(s1[z].min()), 3), 's1_hi': round(float(s1[z].max()), 3), 's1_mean': round(float(s1[z].mean()), 3),
                 'R_f1': round(float(fRt[z].mean()), 3), 'G_f1': round(float(fAt[z].mean()), 3), 'routed_f1': round(float(fSt[z].mean()), 3), 'delta_R_minus_G': round(float((fRt[z] - fAt[z]).mean()), 3),
                 'to_R': round(float(ut[z].mean()), 3), 'oracle_f1': round(float(np.maximum(fRt[z], fAt[z]).mean()), 3), 'seen_share': round(float(seen_t[z].mean()), 3), 'rst_share': round(float(rst_t[z].mean()), 3),
                 'R_better_share': round(float((fRt[z] > fAt[z]).mean()), 3), 'G_better_share': round(float((fAt[z] > fRt[z]).mean()), 3)})
REP['crossover_deciles'] = rows
print('CROSSOVER'); print('dec  n      s1range        R     G     routed  dR-G   toR   oracle seen  rst   R>G   G>R')
for r in rows: print(f"{r['decile']:>2} {r['n']:>6} [{r['s1_lo']:.3f},{r['s1_hi']:.3f}] {r['R_f1']:.3f} {r['G_f1']:.3f} {r['routed_f1']:.3f} {r['delta_R_minus_G']:+.3f} {r['to_R']:.3f} {r['oracle_f1']:.3f} {r['seen_share']:.3f} {r['rst_share']:.3f} {r['R_better_share']:.3f} {r['G_better_share']:.3f}")
# same within seen-only and within FT-only (does the crossover hold without the seen/novel confound?)
for lab, mask in (('seen_only', seen_t), ('novel_only', ~seen_t), ('FT_only', ~rst_t), ('RST_only', rst_t)):
    sub = []
    for b in range(10):
        z = (bins == b) & mask
        if z.sum() < 50: sub.append(None); continue
        sub.append({'n': int(z.sum()), 'R_f1': round(float(fRt[z].mean()), 3), 'G_f1': round(float(fAt[z].mean()), 3), 'routed_f1': round(float(fSt[z].mean()), 3), 'to_R': round(float(ut[z].mean()), 3)})
    REP[f'crossover_{lab}'] = sub
    print(lab, [(s['n'], s['R_f1'], s['G_f1'], s['to_R']) if s else None for s in sub])
# 2D diagnostic: which head wins by (s1, c_gen) grid
cg = np.array([float(A[k]['conf']) for k in test]); grid = {}
for i, (lo, hi) in enumerate([(0, .8), (.8, .9), (.9, .95), (.95, 1.01)]):
    for j, (glo, ghi) in enumerate([(0, .2), (.2, .5), (.5, .8), (.8, 1.01)]):
        z = (s1 >= lo) & (s1 < hi) & (cg >= glo) & (cg < ghi)
        if z.sum(): grid[f's1[{lo},{hi}) cgen[{glo},{ghi})'] = {'n': int(z.sum()), 'R_f1': round(float(fRt[z].mean()), 3), 'G_f1': round(float(fAt[z].mean()), 3), 'to_R': round(float(ut[z].mean()), 3)}
REP['grid_2d'] = grid
for k, v in grid.items(): print('  ', k, v)
json.dump(REP, open(f'{D}/novelty_analyses.json', 'w'), indent=1)
print('WROTE', f'{D}/novelty_analyses.json')
