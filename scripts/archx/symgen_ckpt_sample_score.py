#!/usr/bin/env python3
"""SymGen best-validation checkpoint (checkpoint-1000) vs. the final adapter used in the paper, on a stratified
test sample (<=100 functions per package, seed 20261001, 4,763 functions), with HyDRA on the same functions.
Same scorer (canon + prf) and SymGen output cleaning as baseline_fn_dump.py. Output: results/ctx_layout/symgen_ckpt_sample.json"""
import csv, json, re, glob, collections, sys
import numpy as np
WS = '/project/hz79/_shared/cs785/dh2'; D = f'{WS}/symgen_v2/ckpt1000_sample'
sys.path.insert(0, f'{WS}/bsim/scripts')
from scorer import prf, demangle, canon
def sg_clean(p):
    p = p.replace('</s>', '').strip(); p = re.sub(r'^The predicted function name is\s*', '', p).strip(); return p.split()[0] if p else ''
FR = {(r['binary'], r['entry_addr']): r for r in csv.DictReader(open(f'{WS}/results/ctx_layout/final_tables_cg_dump.json_fnrecords.tsv'), delimiter='\t') if r['tier'] == 'test'}
BF = {(r['binary'], r['entry_addr']): r for r in csv.DictReader(open(f'{WS}/results/ctx_layout/baseline_fn_dump.tsv'), delimiter='\t')}
rows = []
for k in range(6):
    M = json.load(open(f'{D}/meta_{k}.json')); P = json.load(open(f'{D}/out_{k}/predicted_function_name.json'))
    assert len(M) == len(P)
    for m, p in zip(M, P):
        assert p['ground_truth'] == m['gt_name'], (p['ground_truth'], m['gt_name'])
        rows.append((m, sg_clean(p['predicted_name'])))
demangle([p for _, p in rows])
recs = []
for m, p in rows:
    key = (m['binary'], m['addr'])
    if key not in FR or key not in BF: continue
    r = FR[key]; ct = r['canon_true']
    recs.append(dict(pkg=m['package'], setting=r['setting'], best=prf(canon(p), ct), final=float(BF[key]['symgen_f1']),
                     hydra=float(r['f1_R'] if r['use_R'] == '1' else r['f1_A'])))
pk = collections.defaultdict(list)
for x in recs: pk[x['pkg']].append(x)
def pkg(h, sel=lambda x: True):
    v = [np.mean([x[h] for x in xs if sel(x)]) for xs in pk.values() if any(sel(x) for x in xs)]; return round(float(np.mean(v)), 4)
rng = np.random.default_rng(0); P = list(pk)
def boot(a, b):
    d = np.array([np.mean([x[a] for x in pk[p]]) - np.mean([x[b] for x in pk[p]]) for p in P]); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    return [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
REP = {'functions': len(recs), 'packages': len(pk),
       'pkg_F1': {h: pkg(h) for h in ('best', 'final', 'hydra')},
       'FT_pkg_F1': {h: pkg(h, lambda x: x['setting'] == 'FT') for h in ('best', 'final', 'hydra')},
       'RST_pkg_F1': {h: pkg(h, lambda x: x['setting'] == 'NCT') for h in ('best', 'final', 'hydra')},
       'fn_F1': {h: round(float(np.mean([x[h] for x in recs])), 4) for h in ('best', 'final', 'hydra')},
       'best_minus_final': boot('best', 'final'), 'hydra_minus_best': boot('hydra', 'best'), 'hydra_minus_final': boot('hydra', 'final')}
json.dump(REP, open(f'{WS}/results/ctx_layout/symgen_ckpt_sample.json', 'w'), indent=1); print(json.dumps(REP, indent=1))
