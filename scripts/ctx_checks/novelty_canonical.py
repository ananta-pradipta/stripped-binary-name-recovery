#!/usr/bin/env python3
"""Novelty analyses (2026-09-29 doc items 1-2) on the CANONICAL per-function records written by final_system_tables.py
(DUMP_ONLY=1 -> {OUT}_fnrecords.tsv: canonical categories, packages, settings, s1/margin/c_gen, head F1/EM, seed-42 router choice).
Usage: python3 novelty_canonical.py <fnrecords.tsv> <out.json>"""
import csv, json, sys, collections
import numpy as np
SRC, OUT = sys.argv[1], sys.argv[2]
rows = [x for x in csv.DictReader(open(SRC), delimiter='\t') if x['tier'] == 'test']
for x in rows:
    for c in ('s1', 'margin', 'c_gen', 'f1_R', 'f1_A'): x[c] = float(x[c])
    for c in ('em_R', 'em_A', 'use_R'): x[c] = int(x[c])
    x['f1_S'] = x['f1_R'] if x['use_R'] else x['f1_A']; x['em_S'] = x['em_R'] if x['use_R'] else x['em_A']
REP = {'n_test': len(rows), 'routed_fn': round(float(np.mean([x['f1_S'] for x in rows])), 4), 'route_R': round(float(np.mean([x['use_R'] for x in rows])), 4),
       'seen_n': {s: sum(1 for x in rows if x['setting'] == s and x['category'] == 'seen') for s in ('FT', 'NCT')}}
pk = collections.defaultdict(list)
for x in rows: pk[x['package']].append(x['f1_S'])
REP['routed_pkg'] = round(float(np.mean([np.mean(v) for v in pk.values()])), 4)
print('CHECK', REP, flush=True)

# ---------------- 1. matched-name analysis (seen names in both settings)
by = collections.defaultdict(lambda: {'FT': [], 'NCT': []})
for x in rows:
    if x['category'] == 'seen': by[x['canon_true']][x['setting']].append(x)
shared = {n: v for n, v in by.items() if v['FT'] and v['NCT']}; names = sorted(shared)
mets = {'f1_R': 'retrieval F1', 'em_R': 'retrieval EM', 's1': 'top-1 similarity', 'margin': 'similarity margin', 'f1_A': 'generation F1', 'f1_S': 'routed F1', 'use_R': 'share routed to R'}
M1 = {'n_names': len(names), 'n_fn_FT': sum(len(shared[n]['FT']) for n in names), 'n_fn_NCT': sum(len(shared[n]['NCT']) for n in names),
      'n_pkg_FT': len({x['package'] for n in names for x in shared[n]['FT']}), 'n_pkg_NCT': len({x['package'] for n in names for x in shared[n]['NCT']})}
rng = np.random.default_rng(0)
for mt, lab in mets.items():
    ft = np.array([np.mean([x[mt] for x in shared[n]['FT']]) for n in names]); rs = np.array([np.mean([x[mt] for x in shared[n]['NCT']]) for n in names]); d = rs - ft
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    # package-level secondary bootstrap: per-package mean of per-name means, resample packages within each setting
    M1[mt] = {'label': lab, 'FT_macro': round(float(ft.mean()), 4), 'RST_macro': round(float(rs.mean()), 4), 'delta_macro': round(float(d.mean()), 4), 'delta_median': round(float(np.median(d)), 4),
              'ci95': [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
              'n_RST_gt_FT': int((d > 0).sum()), 'n_tie': int((d == 0).sum()), 'n_FT_gt_RST': int((d < 0).sum()),
              'share_RST_gt_FT': round(float((d > 0).mean()), 4), 'share_tie': round(float((d == 0).mean()), 4),
              'FT_fnweighted': round(float(np.mean([x[mt] for n in names for x in shared[n]['FT']])), 4), 'RST_fnweighted': round(float(np.mean([x[mt] for n in names for x in shared[n]['NCT']])), 4)}
# package-weighted secondary (retrieval F1): per package, mean over its matched-name functions; then mean over packages per setting
for mt in ('f1_R',):
    pkm = {s: collections.defaultdict(list) for s in ('FT', 'NCT')}
    for n in names:
        for s in ('FT', 'NCT'):
            for x in shared[n][s]: pkm[s][x['package']].append(x[mt])
    M1[mt]['FT_pkgweighted'] = round(float(np.mean([np.mean(v) for v in pkm['FT'].values()])), 4); M1[mt]['RST_pkgweighted'] = round(float(np.mean([np.mean(v) for v in pkm['NCT'].values()])), 4)
M1['examples'] = [(n, len(shared[n]['FT']), len(shared[n]['NCT']), round(float(np.mean([x['f1_R'] for x in shared[n]['FT']])), 3), round(float(np.mean([x['f1_R'] for x in shared[n]['NCT']])), 3))
                  for n in sorted(names, key=lambda n: -(len(shared[n]['FT']) + len(shared[n]['NCT'])))[:12]]
REP['matched_name'] = M1
print('MATCHED', json.dumps({k: v for k, v in M1.items() if k != 'examples'}, indent=0), flush=True); print(M1['examples'])

# ---------------- 2. similarity crossover (s1 deciles)
s1 = np.array([x['s1'] for x in rows]); order = np.argsort(s1, kind='stable'); bins = np.empty(len(rows), int); bins[order] = np.arange(len(rows)) * 10 // len(rows)
fR = np.array([x['f1_R'] for x in rows]); fA = np.array([x['f1_A'] for x in rows]); fS = np.array([x['f1_S'] for x in rows]); uR = np.array([x['use_R'] for x in rows]); seen = np.array([x['category'] == 'seen' for x in rows]); rst = np.array([x['setting'] == 'NCT' for x in rows])
dec = []
for b in range(10):
    z = bins == b
    dec.append({'decile': b + 1, 'n': int(z.sum()), 's1_lo': round(float(s1[z].min()), 3), 's1_hi': round(float(s1[z].max()), 3), 's1_mean': round(float(s1[z].mean()), 3),
                'R_f1': round(float(fR[z].mean()), 3), 'G_f1': round(float(fA[z].mean()), 3), 'routed_f1': round(float(fS[z].mean()), 3), 'delta': round(float((fR[z] - fA[z]).mean()), 3),
                'to_R': round(float(uR[z].mean()), 3), 'oracle_f1': round(float(np.maximum(fR[z], fA[z]).mean()), 3), 'seen_share': round(float(seen[z].mean()), 3), 'rst_share': round(float(rst[z].mean()), 3)})
REP['crossover_deciles'] = dec
print('dec      n   s1 range        R     G   routed  R-G   toR  oracle seen  rst')
for r in dec: print(f"{r['decile']:>2} {r['n']:>7} [{r['s1_lo']:.3f},{r['s1_hi']:.3f}] {r['R_f1']:.3f} {r['G_f1']:.3f} {r['routed_f1']:.3f} {r['delta']:+.3f} {r['to_R']:.3f} {r['oracle_f1']:.3f} {r['seen_share']:.3f} {r['rst_share']:.3f}")
for lab, mask in (('seen_only', seen), ('novel_only', ~seen), ('FT_only', ~rst), ('RST_only', rst)):
    sub = []
    for b in range(10):
        z = (bins == b) & mask
        sub.append(None if z.sum() < 50 else {'n': int(z.sum()), 'R_f1': round(float(fR[z].mean()), 3), 'G_f1': round(float(fA[z].mean()), 3), 'routed_f1': round(float(fS[z].mean()), 3), 'to_R': round(float(uR[z].mean()), 3)})
    REP[f'crossover_{lab}'] = sub; print(lab, [(s['n'], s['R_f1'], s['G_f1'], s['to_R']) if s else None for s in sub])
edges = [0, 0.90, 0.94, 0.96, 0.97, 0.98, 0.99, 1.001]; fine = []
for lo, hi in zip(edges, edges[1:]):
    z = (s1 >= lo) & (s1 < hi); fine.append({'lo': lo, 'hi': hi, 'n': int(z.sum()), 'R_f1': round(float(fR[z].mean()), 3), 'G_f1': round(float(fA[z].mean()), 3), 'routed_f1': round(float(fS[z].mean()), 3), 'to_R': round(float(uR[z].mean()), 3)})
REP['crossover_fine'] = fine; print('fine', [(f['lo'], f['n'], f['R_f1'], f['G_f1'], f['to_R']) for f in fine])
cg = np.array([x['c_gen'] for x in rows]); grid = {}
for lo, hi in [(0, .8), (.8, .9), (.9, .95), (.95, 1.01)]:
    for glo, ghi in [(0, .2), (.2, .5), (.5, .8), (.8, 1.01)]:
        z = (s1 >= lo) & (s1 < hi) & (cg >= glo) & (cg < ghi)
        if z.sum(): grid[f's1[{lo},{hi}) cgen[{glo},{ghi})'] = {'n': int(z.sum()), 'R_f1': round(float(fR[z].mean()), 3), 'G_f1': round(float(fA[z].mean()), 3), 'to_R': round(float(uR[z].mean()), 3)}
REP['grid_2d'] = grid
for k, v in grid.items(): print('  ', k, v)
json.dump(REP, open(OUT, 'w'), indent=1); print('WROTE', OUT)
