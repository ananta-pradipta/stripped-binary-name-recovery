#!/usr/bin/env python3
"""Expanded zero-shot ARM64 evaluation: Cohort A (10 packages, archx/) and Cohort B (32 independently selected packages,
archxB/, eligibility pre-registered), x86-64 vs ARM64 builds of the same source with the same compiler, frozen
x86-64-trained system (router refit with the paper recipe, verified against the published routing).
Primary analysis: functions matched across x86-64 and ARM64 (package, program, opt, symbol); package is the bootstrap
unit. Tie threshold |delta_p| < 0.005 package-level F1, fixed before results were computed.
Outputs: archxB/arm64_cohorts_report.json, archxB/arm64_package_scatter.pdf"""
import csv, json, collections, sys
import numpy as np
WS = '/project/hz79/_shared/cs785/dh2'
sys.path.insert(0, f'{WS}/bsim/scripts')
from scorer import my_split, prf, demangle, canon
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
FR = [r for r in csv.DictReader(open(f'{WS}/results/ctx_layout/final_tables_cg_dump.json_fnrecords.tsv'), delimiter='\t')]
val = [r for r in FR if r['tier'] == 'val']; test = [r for r in FR if r['tier'] == 'test']
feat = lambda r: [float(r['s1']), float(r['margin']), float(r['c_gen']), float(r['s1']) - float(r['c_gen'])]
Xv = np.array([feat(r) for r in val]); fRv = np.array([float(r['f1_R']) for r in val]); fAv = np.array([float(r['f1_A']) for r in val])
yv = (fRv >= fAv).astype(int); wv = np.abs(fRv - fAv) + 1e-3
sc = StandardScaler().fit(Xv); rng = np.random.default_rng(42); idx = rng.choice(len(val), size=min(len(val) * 3, 60000), p=wv / wv.sum())
mlp = MLPClassifier((64, 32), max_iter=800, early_stopping=True, random_state=42).fit(sc.transform(Xv[idx]), yv[idx])
agree = float(np.mean(mlp.predict(sc.transform(np.array([feat(r) for r in test]))).astype(int) == np.array([int(r['use_R']) for r in test])))
trn = [json.loads(l) for l in open(f'{WS}/results/baseline_protocol_v2/train.jsonl')]
demangle([r['name'] for r in trn]); train_canon = {canon(r['name']) for r in trn}; train_sub = set()
for c in train_canon: train_sub.update(my_split(c))
def load(path, cohort):
    P = [r for r in csv.DictReader(open(path), delimiter='\t') if r['arch'] in ('x86_64', 'aarch64')]
    demangle([r['name'] for r in P] + [r['pred_R'] for r in P] + [r['pred_G'] for r in P])
    use = mlp.predict(sc.transform(np.array([[float(r['s1']), float(r['margin']), float(r['c_gen']), float(r['s1']) - float(r['c_gen'])] for r in P]))).astype(int)
    out = []
    for r, u in zip(P, use):
        ct = canon(r['name']); pr_ = canon(r['pred_R']); pg = canon(r['pred_G'])
        cat = 'seen' if ct in train_canon else ('novel-known' if all(t in train_sub for t in my_split(ct)) else 'novel-OOV')
        fR = prf(pr_, ct); fG = prf(pg, ct)
        out.append(dict(cohort=cohort, pkg=r['package'], prog=r['binary'].split('_')[1], arch=r['arch'], opt=r['opt'], name=r['name'], cat=cat, s1=float(r['s1']),
                        useR=int(u), pR=pr_, pG=pg, fR=fR, fG=fG, fS=fR if u else fG, eR=int(pr_ == ct), eG=int(pg == ct), eS=int((pr_ if u else pg) == ct), ctx=int(r['has_ctx'])))
    return out
recs = load(f'{WS}/archx/preds.tsv', 'A') + load(f'{WS}/archxB/preds.tsv', 'B')
key = lambda x: (x['pkg'], x['prog'], x['opt'], x['name'])
def summ(rs):
    pk = collections.defaultdict(list)
    for x in rs: pk[x['pkg']].append(x)
    o = {'functions': len(rs), 'packages': len(pk)}
    for h in ('G', 'R', 'S'):
        o[h + '_pkg'] = round(float(np.mean([np.mean([x['f' + h] for x in v]) for v in pk.values()])), 4)
        o[h + '_fn'] = round(float(np.mean([x['f' + h] for x in rs])), 4); o[h + '_em'] = round(float(np.mean([x['e' + h] for x in rs])), 4)
    o['to_R'] = round(float(np.mean([x['useR'] for x in rs])), 4); o['ctx'] = round(float(np.mean([x['ctx'] for x in rs])), 4); o['s1_mean'] = round(float(np.mean([x['s1'] for x in rs])), 4)
    return o
REP = {'router_refit_agreement': agree, 'tie_threshold': 0.005}
rngb = np.random.default_rng(0); per_pkg_all = {}
for coh in ('A', 'B', 'combined'):
    rs = [x for x in recs if coh == 'combined' or x['cohort'] == coh]
    X = {key(x): x for x in rs if x['arch'] == 'x86_64'}; Ar = {key(x): x for x in rs if x['arch'] == 'aarch64'}
    common = sorted(set(X) & set(Ar)); pk = collections.defaultdict(list)
    for k in common: pk[k[0]].append(k)
    P = sorted(pk); R = {'raw': {a: summ([x for x in rs if x['arch'] == a]) for a in ('x86_64', 'aarch64')},
                         'matched_functions': len(common), 'matched': {'x86_64': summ([X[k] for k in common]), 'aarch64': summ([Ar[k] for k in common])}}
    for h in ('G', 'R', 'S'):
        d = np.array([np.mean([Ar[k]['f' + h] for k in pk[p]]) - np.mean([X[k]['f' + h] for k in pk[p]]) for p in P])
        bs = [d[rngb.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        R['delta_' + h] = {'mean': round(float(d.mean()), 4), 'ci': [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                           'median': round(float(np.median(d)), 4), 'q25': round(float(np.percentile(d, 25)), 4), 'q75': round(float(np.percentile(d, 75)), 4),
                           'median_abs': round(float(np.median(np.abs(d))), 4), 'arm_better': int((d >= 0.005).sum()), 'x86_better': int((d <= -0.005).sum()), 'ties': int((np.abs(d) < 0.005).sum()),
                           'within_0.02': int((np.abs(d) < 0.02).sum())}
    R['agreement'] = {'same_gen_pred': round(float(np.mean([Ar[k]['pG'] == X[k]['pG'] for k in common])), 3), 'same_gen_f1': round(float(np.mean([Ar[k]['fG'] == X[k]['fG'] for k in common])), 3),
                      'same_ret_pred': round(float(np.mean([Ar[k]['pR'] == X[k]['pR'] for k in common])), 3), 'same_route': round(float(np.mean([Ar[k]['useR'] == X[k]['useR'] for k in common])), 3),
                      'same_em': round(float(np.mean([Ar[k]['eS'] == X[k]['eS'] for k in common])), 3)}
    R['per_package_S'] = {p: [round(float(np.mean([X[k]['fS'] for k in pk[p]])), 4), round(float(np.mean([Ar[k]['fS'] for k in pk[p]])), 4), len(pk[p])] for p in P}
    seen = [k for k in common if X[k]['cat'] == 'seen']
    R['seen_matched'] = {'n': len(seen), 'R_em_x86': round(float(np.mean([X[k]['eR'] for k in seen])), 4) if seen else None, 'R_em_arm': round(float(np.mean([Ar[k]['eR'] for k in seen])), 4) if seen else None}
    REP[coh] = R
    if coh == 'combined': per_pkg_all = R['per_package_S']
json.dump(REP, open(f'{WS}/archxB/arm64_cohorts_report.json', 'w'), indent=1)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(3.4, 3.2))
coh_of = {x['pkg']: x['cohort'] for x in recs}
for p, (a, b, n) in per_pkg_all.items():
    ax.scatter(a, b, s=14, c='#1f77b4' if coh_of[p] == 'A' else '#ff7f0e', label=None)
m = max(max(v[0], v[1]) for v in per_pkg_all.values()) * 1.05
ax.plot([0, m], [0, m], 'k--', lw=0.8); ax.set_xlim(0, m); ax.set_ylim(0, m)
ax.set_xlabel('x86-64 package F1'); ax.set_ylabel('ARM64 package F1')
ax.scatter([], [], c='#1f77b4', s=14, label='Cohort A'); ax.scatter([], [], c='#ff7f0e', s=14, label='Cohort B'); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f'{WS}/archxB/arm64_package_scatter.pdf')
for coh in ('A', 'B', 'combined'):
    R = REP[coh]; print(coh, 'pkgs', R['matched']['x86_64']['packages'], 'matched', R['matched_functions'], 'x86', {h: R['matched']['x86_64'][h + '_pkg'] for h in 'GRS'}, 'arm', {h: R['matched']['aarch64'][h + '_pkg'] for h in 'GRS'})
    for h in 'GRS': print('  delta', h, R['delta_' + h])
    print('  agreement', R['agreement'], 'seen', R['seen_matched'], 'toR', R['matched']['x86_64']['to_R'], R['matched']['aarch64']['to_R'], 'ctx', R['matched']['x86_64']['ctx'], R['matched']['aarch64']['ctx'])
print('router agreement', agree)
