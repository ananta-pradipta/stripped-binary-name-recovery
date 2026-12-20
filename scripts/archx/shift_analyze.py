#!/usr/bin/env python3
"""Zero-shot shift analysis: reference = Linux x86-64 O2 builds of the held-out packages (archx/, archxB/); target =
another build of the same source (e.g. -Os in archxOs/, Windows PE in archxW2/). Frozen system; router refit with the
paper recipe (verified against published routing). Functions matched by (package, program, symbol). Package bootstrap
(10k), tie threshold |delta| < 0.005 fixed before results. Evidence audit from the decompiled text of matched functions.
usage: shift_analyze.py TARGET_DIR TARGET_ARCH TARGET_OPT LABEL"""
import csv, json, collections, sys, re
import numpy as np
WS = '/project/hz79/_shared/cs785/dh2'; TD, TA, TO, LAB = sys.argv[1:5]
sys.path.insert(0, f'{WS}/bsim/scripts'); sys.path.insert(0, f'{WS}/scripts/ctx_checks')
from scorer import prf, demangle, canon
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
def load(dirs, arch, opt):
    P = [r for d in dirs for r in csv.DictReader(open(f'{WS}/{d}/preds.tsv'), delimiter='\t') if r['arch'] == arch and r['opt'] == opt]
    demangle([r['name'] for r in P] + [r['pred_R'] for r in P] + [r['pred_G'] for r in P])
    use = mlp.predict(sc.transform(np.array([[float(r['s1']), float(r['margin']), float(r['c_gen']), float(r['s1']) - float(r['c_gen'])] for r in P]))).astype(int)
    out = {}
    for r, u in zip(P, use):
        ct = canon(r['name']); pr_, pg = canon(r['pred_R']), canon(r['pred_G']); fR, fG = prf(pr_, ct), prf(pg, ct)
        out[(r['package'], r['binary'].split('_')[1], r['name'])] = dict(pkg=r['package'], bin=r['binary'], addr=r['entry_addr'], s1=float(r['s1']), u=int(u), pR=pr_, pG=pg,
            fR=fR, fG=fG, fS=fR if u else fG, eR=int(pr_ == ct), eG=int(pg == ct), eS=int((pr_ if u else pg) == ct), ctx=int(r['has_ctx']))
    return out
REF = load(['archx', 'archxB'], 'x86_64', 'O2'); TGT = load([TD], TA, TO)
pk_t = {k[0] for k in TGT}; REF = {k: v for k, v in REF.items() if k[0] in pk_t}
common = sorted(set(REF) & set(TGT)); pk = collections.defaultdict(list)
for k in common: pk[k[0]].append(k)
P = sorted(pk)
def summ(D, ks):
    g = collections.defaultdict(list)
    for k in ks: g[k[0]].append(D[k])
    o = {'functions': len(ks), 'packages': len(g)}
    for h in 'GRS':
        o[h + '_pkg'] = round(float(np.mean([np.mean([x['f' + h] for x in v]) for v in g.values()])), 4); o[h + '_fn'] = round(float(np.mean([D[k]['f' + h] for k in ks])), 4)
        o[h + '_em'] = round(float(np.mean([D[k]['e' + h] for k in ks])), 4)
    o['to_R'] = round(float(np.mean([D[k]['u'] for k in ks])), 4); o['ctx'] = round(float(np.mean([D[k]['ctx'] for k in ks])), 4); o['s1'] = round(float(np.mean([D[k]['s1'] for k in ks])), 4)
    return o
REP = {'label': LAB, 'router_refit_agreement': agree, 'tie_threshold': 0.005, 'raw_ref_functions': len(REF), 'raw_target_functions': len(TGT),
       'matched_functions': len(common), 'matched_coverage_jaccard': round(len(common) / len(set(REF) | set(TGT)), 4),
       'reference': summ(REF, common), 'target': summ(TGT, common)}
rngb = np.random.default_rng(0)
for h in 'GRS':
    d = np.array([np.mean([TGT[k]['f' + h] for k in pk[p]]) - np.mean([REF[k]['f' + h] for k in pk[p]]) for p in P]); bs = [d[rngb.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    REP['delta_' + h] = {'mean': round(float(d.mean()), 4), 'ci': [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], 'median': round(float(np.median(d)), 4),
                         'median_abs': round(float(np.median(np.abs(d))), 4), 'target_better': int((d >= 0.005).sum()), 'ref_better': int((d <= -0.005).sum()), 'ties': int((np.abs(d) < 0.005).sum()), 'within_0.02': int((np.abs(d) < 0.02).sum())}
REP['retention'] = {h: round(REP['target'][h + '_pkg'] / REP['reference'][h + '_pkg'], 3) for h in 'GRS'}
REP['agreement'] = {'same_gen_f1': round(float(np.mean([TGT[k]['fG'] == REF[k]['fG'] for k in common])), 3), 'same_route': round(float(np.mean([TGT[k]['u'] == REF[k]['u'] for k in common])), 3),
                    'same_em': round(float(np.mean([TGT[k]['eS'] == REF[k]['eS'] for k in common])), 3)}
STR = re.compile(r'"((?:[^"\\\n]|\\.){3,200})"'); CALL = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(')
SKIP = ('FUN_', 'sub_', '_', 'PTR_', 'DAT_', 'code', 'if', 'while', 'for', 'return', 'switch', 'sizeof', 'undefined', 'swi', 'SUB', 'CONCAT', 'ZEXT', 'SEXT', 'ABS', 'NAN', 'case', 'block', 'pshuf', 'CARRY', 'SCARRY', 'SBORROW', 'POPCOUNT', 'LZCOUNT', 'halt')
def audit(D, dirs, ks):
    dec = {}; s = c = n = 0
    for k in ks:
        x = D[k]; b = x['bin']
        if b not in dec:
            for d in dirs:
                try: dec[b] = json.load(open(f'{WS}/{d}/decomp/{b}.json')); break
                except FileNotFoundError: pass
        code = dec[b].get(x['addr'], {}).get('code', '')
        if not code: continue
        n += 1; s += bool(STR.search(code)); c += any(not m.startswith(SKIP) for m in CALL.findall(code))
    return {'string': round(s / n, 3), 'named_call': round(c / n, 3), 'n': n}
REP['evidence'] = {'reference': audit(REF, ['archx', 'archxB'], common), 'target': audit(TGT, [TD], common)}
REP['per_package_S'] = {p: [round(float(np.mean([REF[k]['fS'] for k in pk[p]])), 4), round(float(np.mean([TGT[k]['fS'] for k in pk[p]])), 4), len(pk[p])] for p in P}
json.dump(REP, open(f'{WS}/{TD}/shift_report.json', 'w'), indent=1)
print(json.dumps({k: REP[k] for k in REP if k != 'per_package_S'}, indent=1))
