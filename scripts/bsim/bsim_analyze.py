#!/usr/bin/env python3
"""Package-level comparison of the Ghidra BSim baseline with HyDRA's retrieval head and routed system on identical test keys.
Package-level F1 = mean over packages of per-package mean function F1 (paper default). Paired bootstrap over packages (10k)."""
import csv, json, os, collections, numpy as np
D = os.path.expanduser('~/cs785-project/results/dualhead_v2/final_cg')
B = {(r['binary'], r['entry_addr']): r for r in csv.DictReader(open(f'{D}/bsim_fn_dump.tsv'), delimiter='\t')}
rows = [r for r in csv.DictReader(open(f'{D}/fnrecords_cg.tsv'), delimiter='\t') if r['tier'] == 'test' and (r['binary'], r['entry_addr']) in B]
def sysf(r): return float(r['f1_R'] if r['use_R'] == '1' else r['f1_A'])
H = {'BSim': lambda r: float(B[(r['binary'], r['entry_addr'])]['bsim_f1']), 'HyDRA-R': lambda r: float(r['f1_R']),
     'HyDRA-G': lambda r: float(r['f1_A']), 'HyDRA': sysf}
def pk(rs):
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rs:
        for h, f in H.items(): d[r['package']][h].append(f(r))
    return {p: {h: np.mean(v) for h, v in hs.items()} for p, hs in d.items()}
def summ(rs):
    P = pk(rs); out = {h: round(float(np.mean([P[p][h] for p in P])), 3) for h in H}
    out['fn_level'] = {h: round(float(np.mean([f(r) for r in rs])), 3) for h, f in H.items()}; out['n'] = len(rs); out['pkgs'] = len(P)
    rng = np.random.default_rng(0); ps = list(P)
    for a in ('HyDRA', 'HyDRA-R'):
        d = np.array([P[p][a] - P[p]['BSim'] for p in ps]); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        out[f'{a}-BSim'] = [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    return out
res = {'coverage_with_signature': round(sum(1 for r in rows if B[(r['binary'], r['entry_addr'])]['bsim_name']) / len(rows), 4),
       'all': summ(rows), 'FT': summ([r for r in rows if r['setting'] == 'FT']), 'RST': summ([r for r in rows if r['setting'] == 'NCT'])}
for c in ('seen', 'novel-known', 'novel-OOV'): res[f'cat_{c}'] = summ([r for r in rows if r['category'] == c])
res['RST_seen'] = summ([r for r in rows if r['setting'] == 'NCT' and r['category'] == 'seen'])
res['FT_seen'] = summ([r for r in rows if r['setting'] == 'FT' and r['category'] == 'seen'])
sims = np.array([float(B[(r['binary'], r['entry_addr'])]['bsim_sim']) for r in rows]); bf = np.array([float(B[(r['binary'], r['entry_addr'])]['bsim_f1']) for r in rows])
res['by_similarity'] = {f'>={t}': {'share': round(float((sims >= t).mean()), 3), 'fn_f1': round(float(bf[sims >= t].mean()), 3)} for t in (0.5, 0.7, 0.9, 0.99)}
json.dump(res, open(f'{D}/bsim_baseline.json', 'w'), indent=1); print(json.dumps(res, indent=1))
