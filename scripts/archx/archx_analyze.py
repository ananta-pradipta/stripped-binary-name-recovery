#!/usr/bin/env python3
"""Score the cross-architecture set with the paper's scorer and the paper's router (MLP (64,32), seed 42, weighted
resampling of validation rows, four features), refit here from the frozen validation records; the refit is checked
against the published test routing decisions. Also: FT/RST classification of each new package under the LineageBench
rules (family Jaccard >= 0.35 on name sets with any training package, or >= 60% verbatim-name overlap), name
categories, context availability, retrieval-similarity profile, and the paired ARM64-vs-x86-64 analysis.
Output: archx/archx_report.json"""
import csv, json, re, subprocess, collections, sys
import numpy as np
WS = '/project/hz79/_shared/cs785/dh2'; X = f'{WS}/archx'
sys.path.insert(0, f'{WS}/bsim/scripts')
from scorer import my_split, prf, demangle, canon, _D
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
# ---- router refit (verbatim recipe of final_system_tables.fit_mlp(42))
FR = [r for r in csv.DictReader(open(f'{WS}/results/ctx_layout/final_tables_cg_dump.json_fnrecords.tsv'), delimiter='\t')]
val = [r for r in FR if r['tier'] == 'val']; test = [r for r in FR if r['tier'] == 'test']
feat = lambda r: [float(r['s1']), float(r['margin']), float(r['c_gen']), float(r['s1']) - float(r['c_gen'])]
Xv = np.array([feat(r) for r in val]); fRv = np.array([float(r['f1_R']) for r in val]); fAv = np.array([float(r['f1_A']) for r in val])
yv = (fRv >= fAv).astype(int); wv = np.abs(fRv - fAv) + 1e-3
sc = StandardScaler().fit(Xv); rng = np.random.default_rng(42); idx = rng.choice(len(val), size=min(len(val) * 3, 60000), p=wv / wv.sum())
mlp = MLPClassifier((64, 32), max_iter=800, early_stopping=True, random_state=42).fit(sc.transform(Xv[idx]), yv[idx])
ut = mlp.predict(sc.transform(np.array([feat(r) for r in test]))).astype(int)
agree = float(np.mean(ut == np.array([int(r['use_R']) for r in test])))
print('router refit agreement with published test routing:', round(agree, 5), flush=True)
# ---- training name sets
trn = [json.loads(l) for l in open(f'{WS}/results/baseline_protocol_v2/train.jsonl')]
demangle([r['name'] for r in trn])
train_canon = {canon(r['name']) for r in trn}; train_sub = set()
for c in train_canon: train_sub.update(my_split(c))
pkg_names = collections.defaultdict(set)
for r in trn: pkg_names[r['package']].add(r['name'])
# ---- predictions
P = list(csv.DictReader(open(f'{X}/preds.tsv'), delimiter='\t'))
demangle([r['name'] for r in P] + [r['pred_R'] for r in P] + [r['pred_G'] for r in P])
use = mlp.predict(sc.transform(np.array([[float(r['s1']), float(r['margin']), float(r['c_gen']), float(r['s1']) - float(r['c_gen'])] for r in P]))).astype(int)
recs = []
for r, u in zip(P, use):
    ct = canon(r['name']); pr_ = canon(r['pred_R']); pg = canon(r['pred_G'])
    cat = 'seen' if ct in train_canon else ('novel-known' if all(t in train_sub for t in my_split(ct)) else 'novel-OOV')
    fR = prf(pr_, ct); fG = prf(pg, ct)
    recs.append(dict(pkg=r['package'], bin=r['binary'], arch=r['arch'], opt=r['opt'], name=r['name'], ct=ct, cat=cat, has_ctx=int(r['has_ctx']),
                     s1=float(r['s1']), useR=int(u), fR=fR, fG=fG, fS=fR if u else fG, eR=int(pr_ == ct), eG=int(pg == ct), eS=int((pr_ if u else pg) == ct)))
# ---- setting per package (same rules as LineageBench)
setting = {}
for p in sorted({x['pkg'] for x in recs}):
    names = {x['name'] for x in recs if x['pkg'] == p}
    jac = max((len(names & s) / len(names | s), q) for q, s in pkg_names.items())
    verb = 100 * np.mean([x['ct'] in train_canon for x in recs if x['pkg'] == p])
    setting[p] = {'max_family_jaccard': round(jac[0], 3), 'nearest_train_pkg': jac[1], 'verbatim_name_pct': round(float(verb), 1),
                  'setting': 'RST' if (jac[0] >= 0.35 or verb >= 60) else 'FT'}
def summ(rs):
    pk = collections.defaultdict(list)
    for x in rs: pk[x['pkg']].append(x)
    o = {'functions': len(rs), 'packages': len(pk)}
    for h in ('G', 'R', 'S'):
        o[f'{h}_pkg'] = round(float(np.mean([np.mean([x['f' + h] for x in v]) for v in pk.values()])), 3)
        o[f'{h}_fn'] = round(float(np.mean([x['f' + h] for x in rs])), 3)
        o[f'{h}_em'] = round(float(np.mean([x['e' + h] for x in rs])), 3)
    o['routed_R'] = round(float(np.mean([x['useR'] for x in rs])), 3); o['with_ctx'] = round(float(np.mean([x['has_ctx'] for x in rs])), 3)
    o['s1_mean'] = round(float(np.mean([x['s1'] for x in rs])), 3); o['s1_ge_0.97'] = round(float(np.mean([x['s1'] >= 0.97 for x in rs])), 3)
    o['cats'] = {c: round(float(np.mean([x['cat'] == c for x in rs])), 3) for c in ('seen', 'novel-known', 'novel-OOV')}
    return o
REP = {'router_refit_agreement': agree, 'settings': setting}
FTp = {p for p, s in setting.items() if s['setting'] == 'FT'}
for a in ('x86_64', 'aarch64'):
    REP[a] = summ([x for x in recs if x['arch'] == a]); REP[a + '_FT'] = summ([x for x in recs if x['arch'] == a and x['pkg'] in FTp])
    for o in ('O0', 'O2'): REP[f'{a}_{o}'] = summ([x for x in recs if x['arch'] == a and x['opt'] == o])
    for c in ('seen', 'novel-known', 'novel-OOV'): REP[f'{a}_cat_{c}'] = summ([x for x in recs if x['arch'] == a and x['cat'] == c])
# ---- paired source functions (same package, program, opt level, symbol name on both architectures)
key = lambda x: (x['pkg'], x['bin'].split('_')[1], x['opt'], x['name'])
k86 = {key(x): x for x in recs if x['arch'] == 'x86_64'}; karm = {key(x): x for x in recs if x['arch'] == 'aarch64'}
common = sorted(set(k86) & set(karm))
pairs = [(k86[k], karm[k]) for k in common]
REP['paired'] = {'functions': len(pairs), 'x86_64': summ([a for a, _ in pairs]), 'aarch64': summ([b for _, b in pairs])}
rng = np.random.default_rng(0); pk = collections.defaultdict(list)
for a, b in pairs: pk[a['pkg']].append((a, b))
P_ = list(pk)
for h in ('G', 'R', 'S'):
    d = np.array([np.mean([b['f' + h] for _, b in pk[p]]) - np.mean([a['f' + h] for a, _ in pk[p]]) for p in P_])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    REP['paired'][f'delta_{h}_pkg'] = [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    REP['paired'][f'per_pkg_{h}'] = {p: [round(float(np.mean([a['f' + h] for a, _ in pk[p]])), 3), round(float(np.mean([b['f' + h] for _, b in pk[p]])), 3)] for p in P_}
REP['paired']['s1_drop'] = round(float(np.mean([a['s1'] - b['s1'] for a, b in pairs])), 4)
REP['paired']['same_pred_G'] = round(float(np.mean([a['fG'] == b['fG'] for a, b in pairs])), 3)
json.dump(REP, open(f'{X}/archx_report.json', 'w'), indent=1)
with open(f'{X}/archx_fnrecords.tsv', 'w') as fh:
    cols = list(recs[0].keys()); fh.write('\t'.join(cols) + '\n')
    for x in recs: fh.write('\t'.join(str(x[c]) for c in cols) + '\n')
print(json.dumps({k: REP[k] for k in ('router_refit_agreement', 'x86_64', 'aarch64', 'x86_64_FT', 'aarch64_FT')}, indent=0), flush=True)
print(json.dumps(REP['paired'], indent=0)); print(json.dumps(setting, indent=0))
