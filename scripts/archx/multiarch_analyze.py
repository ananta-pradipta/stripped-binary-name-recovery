#!/usr/bin/env python3
"""Zero-shot multi-ISA transfer: x86-64 (reference) vs ARM64, RISC-V64, MIPS64 (little-endian) builds of the same ten
held-out packages, scored with the frozen x86-64-trained system (checkpoint, x86-64 training index, router recipe
refit exactly as in the paper and verified against the published routing). Primary comparison: functions matched
across all four ISAs (package, program, opt level, symbol name). Per-ISA paired package bootstrap vs x86-64 (not pooled).
Output: archx2/multiarch_report.json"""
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
P = list(csv.DictReader(open(f'{WS}/archx/preds.tsv'), delimiter='\t')) + list(csv.DictReader(open(f'{WS}/archx2/preds.tsv'), delimiter='\t'))
demangle([r['name'] for r in P] + [r['pred_R'] for r in P] + [r['pred_G'] for r in P])
use = mlp.predict(sc.transform(np.array([[float(r['s1']), float(r['margin']), float(r['c_gen']), float(r['s1']) - float(r['c_gen'])] for r in P]))).astype(int)
recs = []
for r, u in zip(P, use):
    ct = canon(r['name']); pr_ = canon(r['pred_R']); pg = canon(r['pred_G'])
    cat = 'seen' if ct in train_canon else ('novel-known' if all(t in train_sub for t in my_split(ct)) else 'novel-OOV')
    fR = prf(pr_, ct); fG = prf(pg, ct)
    recs.append(dict(pkg=r['package'], prog=r['binary'].split('_')[1], arch=r['arch'], opt=r['opt'], name=r['name'], cat=cat, s1=float(r['s1']), m=float(r['margin']),
                     useR=int(u), pR=pr_, pG=pg, fR=fR, fG=fG, fS=fR if u else fG, eR=int(pr_ == ct), eG=int(pg == ct), eS=int((pr_ if u else pg) == ct), ctx=int(r['has_ctx'])))
ARCH = ['x86_64', 'aarch64', 'riscv64', 'mips64el']
key = lambda x: (x['pkg'], x['prog'], x['opt'], x['name'])
by = {a: {key(x): x for x in recs if x['arch'] == a} for a in ARCH}
common = sorted(set.intersection(*[set(by[a]) for a in ARCH]))
def summ(rs):
    pk = collections.defaultdict(list)
    for x in rs: pk[x['pkg']].append(x)
    o = {'functions': len(rs), 'packages': len(pk)}
    for h in ('G', 'R', 'S'):
        o[h + '_pkg'] = round(float(np.mean([np.mean([x['f' + h] for x in v]) for v in pk.values()])), 4)
        o[h + '_fn'] = round(float(np.mean([x['f' + h] for x in rs])), 4); o[h + '_em'] = round(float(np.mean([x['e' + h] for x in rs])), 4)
    o['to_R'] = round(float(np.mean([x['useR'] for x in rs])), 4); o['s1_mean'] = round(float(np.mean([x['s1'] for x in rs])), 4)
    o['margin_mean'] = round(float(np.mean([x['m'] for x in rs])), 4); o['ctx'] = round(float(np.mean([x['ctx'] for x in rs])), 4)
    seen = [x for x in rs if x['cat'] == 'seen']
    o['seen'] = {'n': len(seen), 'R_f1': round(float(np.mean([x['fR'] for x in seen])), 4) if seen else None, 'R_em': round(float(np.mean([x['eR'] for x in seen])), 4) if seen else None,
                 's1': round(float(np.mean([x['s1'] for x in seen])), 4) if seen else None}
    return o
REP = {'router_refit_agreement': agree, 'raw': {a: summ([x for x in recs if x['arch'] == a]) for a in ARCH},
       'matched_functions': len(common), 'matched': {a: summ([by[a][k] for k in common]) for a in ARCH}}
pk = collections.defaultdict(list)
for k in common: pk[k[0]].append(k)
Pk = sorted(pk); rng = np.random.default_rng(0)
REP['delta_vs_x86'] = {}; REP['retention'] = {}; REP['agreement_vs_x86'] = {}
for a in ARCH[1:]:
    REP['delta_vs_x86'][a] = {}
    for h in ('G', 'R', 'S'):
        d = np.array([np.mean([by[a][k]['f' + h] for k in pk[p]]) - np.mean([by['x86_64'][k]['f' + h] for k in pk[p]]) for p in Pk])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        REP['delta_vs_x86'][a][h] = [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
    REP['retention'][a] = {h: round(REP['matched'][a][h + '_pkg'] / REP['matched']['x86_64'][h + '_pkg'], 3) for h in ('G', 'R', 'S')}
    REP['agreement_vs_x86'][a] = {
        'same_gen_pred': round(float(np.mean([by[a][k]['pG'] == by['x86_64'][k]['pG'] for k in common])), 3),
        'same_ret_pred': round(float(np.mean([by[a][k]['pR'] == by['x86_64'][k]['pR'] for k in common])), 3),
        'same_route': round(float(np.mean([by[a][k]['useR'] == by['x86_64'][k]['useR'] for k in common])), 3),
        'same_em': round(float(np.mean([by[a][k]['eS'] == by['x86_64'][k]['eS'] for k in common])), 3)}
REP['per_package_matched_S'] = {p: {a: round(float(np.mean([by[a][k]['fS'] for k in pk[p]])), 3) for a in ARCH} for p in Pk}
json.dump(REP, open(f'{WS}/archx2/multiarch_report.json', 'w'), indent=1)
print(json.dumps({k: REP[k] for k in ('router_refit_agreement', 'matched_functions', 'delta_vs_x86', 'retention', 'agreement_vs_x86')}, indent=1))
for a in ARCH: print(a, 'RAW', {k: v for k, v in REP['raw'][a].items()}); print(a, 'MATCHED', REP['matched'][a])
