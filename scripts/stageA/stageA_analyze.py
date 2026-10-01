#!/usr/bin/env python3
"""Stage A analysis (plan §6–§7): per fold and variant, dev-tier F1 (function, package), EM, by regime (RST/FT) and
name category (seen / novel); paired package bootstrap for
  Delta_E^RST = pkgF1(calls,RST) - pkgF1(empty,RST),  Delta_E^FT likewise,  I_E = Delta_E^RST - Delta_E^FT
and the same for strings and callgraph vs empty; pooled over folds (packages pooled, fold-tagged). Also Stage 0
knockout summary if present. CPU. Output: results/stageA/stageA_analysis.json (+ printed tables)."""
import csv, json, os, random, sys
from collections import defaultdict
import numpy as np
WS = '/project/hz79/_shared/cs785/dh2'; OUT = f'{WS}/results/stageA'
VARIANTS = ['empty', 'strings', 'calls', 'callgraph']; FOLDS = ['f1', 'f2', 'f3']
folds = json.load(open(f'{OUT}/folds.json'))['folds']

def load(fk, v):
    d = f'{WS}/results/a4_stageA_{fk}_{v}_dev'
    if not os.path.isdir(d): return None
    p = [x for x in os.listdir(d) if x.endswith('_preds.tsv')]
    if not p: return None
    rows = list(csv.DictReader(open(f'{d}/{p[0]}'), delimiter='\t'))
    pk50 = {p: ('RST' if (v['family_in_train'] or v['name_share_in_train'] >= 0.5) else 'FT') for p, v in folds[fk]['packages']['dev'].items()}
    # package from folds.json via binary prefix: dev rows carry package in the jsonl; recover from dev.jsonl
    key2pkg = {}
    for l in open(f'{OUT}/{fk}/{v}/dev.jsonl'):
        j = json.loads(l); key2pkg[(j['binary'], j['addr'])] = j['package']
    out = []
    for r in rows:
        p_ = key2pkg.get((r['binary'], r['entry_addr']))
        if p_ is None: continue
        out.append({'pkg': p_, 'regime': r['regime'], 'regime50': pk50[p_], 'seen': r['name_seen'] == '1', 'f1': float(r['f1_v2']), 'em': 1.0 if float(r['f1_v2']) >= 1.0 and r['pred'] == r['true'] else 0.0, 'pred': r['pred'], 'true': r['true']})
    return out

def pkg_means(rows):
    g = defaultdict(list)
    for r in rows: g[r['pkg']].append(r['f1'])
    return {p: float(np.mean(v)) for p, v in g.items()}

def summarize(rows):
    if not rows: return None
    pm = pkg_means(rows); s = {'n': len(rows), 'f1_fn': round(float(np.mean([r['f1'] for r in rows])), 4), 'f1_pkg': round(float(np.mean(list(pm.values()))), 4),
                               'em': round(float(np.mean([r['em'] for r in rows])), 4), 'n_pkg': len(pm)}
    for reg in ('RST', 'FT'):
        sub = [r for r in rows if r['regime'] == reg]
        if sub: pms = pkg_means(sub); s[reg] = {'n': len(sub), 'f1_fn': round(float(np.mean([r['f1'] for r in sub])), 4), 'f1_pkg': round(float(np.mean(list(pms.values()))), 4), 'n_pkg': len(pms)}
    for cat, cond in (('seen', True), ('novel', False)):
        sub = [r for r in rows if r['seen'] == cond]
        if sub: s[cat] = {'n': len(sub), 'f1_fn': round(float(np.mean([r['f1'] for r in sub])), 4), 'em': round(float(np.mean([r['em'] for r in sub])), 4)}
    return s

def paired_boot(a_rows, b_rows, n_boot=10000, seed=0, rk='regime'):
    """package-level paired bootstrap of pkgF1(a) - pkgF1(b) by regime and the interaction; rows keyed by package."""
    pa, pb = pkg_means(a_rows), pkg_means(b_rows); reg = {r['pkg']: r[rk] for r in a_rows}
    common = sorted(set(pa) & set(pb)); rng = np.random.default_rng(seed)
    d = {p: pa[p] - pb[p] for p in common}; R = [p for p in common if reg[p] == 'RST']; F = [p for p in common if reg[p] == 'FT']
    def stat(Rs, Fs):
        dr = float(np.mean([d[p] for p in Rs])) if Rs else float('nan'); df = float(np.mean([d[p] for p in Fs])) if Fs else float('nan'); return dr, df, dr - df
    pt = stat(R, F); bs = []
    for _ in range(n_boot):
        Rs = [R[i] for i in rng.integers(0, len(R), len(R))] if R else []; Fs = [F[i] for i in rng.integers(0, len(F), len(F))] if F else []
        bs.append(stat(Rs, Fs))
    bs = np.array(bs)
    def ci(k): return [round(float(np.nanpercentile(bs[:, k], 2.5)), 4), round(float(np.nanpercentile(bs[:, k], 97.5)), 4)]
    allc = [d[p] for p in common]; bsa = [float(np.mean([allc[i] for i in rng.integers(0, len(allc), len(allc))])) for _ in range(n_boot)]
    return {'n_pkg_RST': len(R), 'n_pkg_FT': len(F), 'delta_RST': round(pt[0], 4), 'ci_RST': ci(0), 'delta_FT': round(pt[1], 4), 'ci_FT': ci(1),
            'interaction': round(pt[2], 4), 'ci_interaction': ci(2), 'delta_all_pkg': round(float(np.mean(allc)), 4), 'ci_all_pkg': [round(float(np.percentile(bsa, 2.5)), 4), round(float(np.percentile(bsa, 97.5)), 4)],
            'pkgs_first_higher': f"{sum(1 for p in common if d[p] > 0)}/{len(common)}"}

REP = {'per_fold': {}, 'pooled': {}}; pooled = {v: [] for v in VARIANTS}
for fk in FOLDS:
    REP['per_fold'][fk] = {}
    data = {v: load(fk, v) for v in VARIANTS}
    for v in VARIANTS:
        if data[v]:
            REP['per_fold'][fk][v] = summarize(data[v])
            for r in data[v]: pooled[v].append({**r, 'pkg': f'{fk}:{r["pkg"]}'})
    for v in ('calls', 'strings', 'callgraph'):
        if data[v] and data['empty']: REP['per_fold'][fk][f'{v}-empty'] = paired_boot(data[v], data['empty'])
    if data.get('callgraph') and data.get('strings'): REP['per_fold'][fk]['callgraph-strings'] = paired_boot(data['callgraph'], data['strings'])
    for v in ('calls', 'strings', 'callgraph'):
        if data[v] and data['empty']: REP['per_fold'][fk][f'{v}-empty@50'] = paired_boot(data[v], data['empty'], rk='regime50')
    if data.get('calls') and data.get('strings'): REP['per_fold'][fk]['calls-strings'] = paired_boot(data['calls'], data['strings'])
for v in VARIANTS:
    if pooled[v]: REP['pooled'][v] = summarize(pooled[v])
for v in ('calls', 'strings', 'callgraph'):
    if pooled[v] and pooled['empty']: REP['pooled'][f'{v}-empty'] = paired_boot(pooled[v], pooled['empty'])
if pooled['callgraph'] and pooled['strings']: REP['pooled']['callgraph-strings'] = paired_boot(pooled['callgraph'], pooled['strings'])
for v in ('calls', 'strings', 'callgraph'):
    if pooled[v] and pooled['empty']: REP['pooled'][f'{v}-empty@50'] = paired_boot(pooled[v], pooled['empty'], rk='regime50')
# stage 0
s0 = {}
for v in ('callgraph', 'strings', 'calls', 'empty', 'bodymask'):
    d = f'{WS}/results/a4_stage0_{v}'
    if os.path.isdir(d):
        p = [x for x in os.listdir(d) if x.endswith('_eval.json')]
        if p:
            e = json.load(open(f'{d}/{p[0]}'))['tiers']; t = next(iter(e.values()))
            s0[v] = {'f1_fn': round(t['scored']['f1'], 4), 'f1_pkg': round(t['macro_pkg']['f1'], 4), 'by_regime': {k: {'fn': round(x['micro']['f1'], 4), 'pkg': round(x['macro_pkg']['f1'], 4)} for k, x in t['by_regime'].items()}}
REP['stage0_val_knockout'] = s0
json.dump(REP, open(f'{OUT}/stageA_analysis.json', 'w'), indent=1)
print('STAGE0', json.dumps(s0, indent=0))
for fk in FOLDS:
    print('==', fk)
    for v in VARIANTS:
        s = REP['per_fold'][fk].get(v)
        if s: print(f"  {v:10s} fn {s['f1_fn']:.4f} pkg {s['f1_pkg']:.4f} em {s['em']:.4f} | RST pkg {s.get('RST',{}).get('f1_pkg','-')} FT pkg {s.get('FT',{}).get('f1_pkg','-')} | seen {s.get('seen',{}).get('f1_fn','-')} novel {s.get('novel',{}).get('f1_fn','-')}")
    for k in ('calls-empty', 'strings-empty', 'callgraph-empty', 'callgraph-strings', 'calls-empty@50', 'strings-empty@50'):
        b = REP['per_fold'][fk].get(k)
        if b: print(f"  {k:18s} dRST {b['delta_RST']:+.4f} {b['ci_RST']} dFT {b['delta_FT']:+.4f} {b['ci_FT']} I {b['interaction']:+.4f} {b['ci_interaction']} all {b['delta_all_pkg']:+.4f} {b['ci_all_pkg']}")
print('== pooled')
for k, b in REP['pooled'].items():
    if 'delta_RST' in b: print(f"  {k:18s} dRST {b['delta_RST']:+.4f} {b['ci_RST']} dFT {b['delta_FT']:+.4f} {b['ci_FT']} I {b['interaction']:+.4f} {b['ci_interaction']} all {b['delta_all_pkg']:+.4f} {b['ci_all_pkg']}")
print('EFFECT: stageA_analyze done', flush=True)
