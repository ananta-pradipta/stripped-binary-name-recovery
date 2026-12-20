#!/usr/bin/env python3
"""Point 4 (2026-09-29): apply the LineageBench-trained router and quality regressor to Punstrip WITHOUT refitting.
Fit on LineageBench validation (caller/callee system, same recipe as final_system_tables.py, seed 42), apply to Punstrip test
features from results/system_cg/system_preds.tsv (confR = s1, margin, confA = c_gen). Outputs:
  punstrip/results/system_cg_transfer/system_preds.tsv  (same format; pred/head from the transferred router) -> punstrip_score.py
  dh2/results/ctx_layout/router_transfer_punstrip.json  (our-scorer F1 micro/pkg, route share, selective curve transferred vs Punstrip-fitted)
CPU."""
import csv, json, os, re, subprocess, collections, random
import numpy as np, torch
W = '/project/hz79/_shared/cs785/dh2'; P = '/project/hz79/_shared/cs785/punstrip'
OUTD = f'{P}/results/system_cg_transfer'; os.makedirs(OUTD, exist_ok=True)
def my_split(name):
    n = name.replace(' ', '').strip('_.'); n = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', n); n = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', n)
    return [t.lower() for t in re.split(r'[_.\-]+', n) if t]
def f1(pred, true):
    p, t = my_split(pred) if pred else [], my_split(true)
    if not p and not t: return 1.0
    if not p or not t: return 0.0
    pc, tc = collections.Counter(p), collections.Counter(t); tp = sum(min(pc[k], tc[k]) for k in pc)
    if not tp: return 0.0
    pr, rc = tp / len(p), tp / len(t); return 2 * pr * rc / (pr + rc)
_D = {}
def demangle(names):
    todo = sorted({n for n in names if n and n.startswith('_Z') and n not in _D})
    for i in range(0, len(todo), 5000):
        ch = todo[i:i + 5000]; r = subprocess.run(['c++filt'], input='\n'.join(ch), capture_output=True, text=True); _D.update(dict(zip(ch, r.stdout.splitlines())))
def canon(n):
    n = _D.get(n, n); n = re.sub(r'\(.*\)$', '', n); n = re.sub(r'<[^<>]*>', '', n); n = re.sub(r'<[^<>]*>', '', n)
    parts = n.split('::')[-2:] if '::' in n else [n]; return '_'.join(p for p in parts if p)

# ---------------- LineageBench validation features (caller/callee system)
proto = {}
for l in open(f'{W}/results/baseline_protocol_v2/val.jsonl'):
    r = json.loads(l); proto[('val', r['binary'], r['entry_addr'])] = r
def lp(p):
    d = {}
    for x in csv.DictReader(open(p), delimiter='\t'):
        if x['tier'] == 'val': d[('val', x['binary'], x['entry_addr'])] = (x['pred'], float(x['conf']))
    return d
R = lp(f'{W}/results/c_lmemb_knn_cg/preds.tsv'); A = lp(f'{W}/results/a4_codet5p220m_ctxcallgraph_dm_v1/val_test_preds.tsv')
val = sorted(set(R) & set(A) & set(proto))
demangle([proto[k]['name'] for k in val] + [R[k][0] for k in val] + [A[k][0] for k in val])
Etr = torch.nn.functional.normalize(torch.load(f'{W}/results/c_lmemb_knn_cg/train_emb.pt', weights_only=True).float(), dim=1); torch.set_num_threads(8)
rows = [json.loads(l) for l in open(f'{W}/results/a4_ctx_callgraph_dm/val.jsonl')]; E = torch.nn.functional.normalize(torch.load(f'{W}/results/c_lmemb_knn_cg/val_emb.pt', weights_only=True).float(), dim=1)
M = {}
for i in range(0, E.shape[0], 2048):
    v, _ = (E[i:i + 2048] @ Etr.T).topk(2, dim=1)
    for j in range(v.shape[0]): r = rows[i + j]; M[('val', r['binary'], r['addr'])] = float(v[j, 0] - v[j, 1])
val = [k for k in val if k in M]
fR = {k: f1(canon(R[k][0]), canon(proto[k]['name'])) for k in val}; fA = {k: f1(canon(A[k][0]), canon(proto[k]['name'])) for k in val}
Xv = np.array([[R[k][1], M[k], A[k][1], R[k][1] - A[k][1]] for k in val]); yv = np.array([1 if fR[k] >= fA[k] else 0 for k in val]); wv = np.abs(np.array([fR[k] - fA[k] for k in val])) + 1e-3
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
sc = StandardScaler().fit(Xv); rng = np.random.default_rng(42); idx = rng.choice(len(val), size=min(len(val) * 3, 60000), p=wv / wv.sum())
mlp = MLPClassifier((64, 32), max_iter=800, early_stopping=True, random_state=42).fit(sc.transform(Xv[idx]), yv[idx])
uv = mlp.predict(sc.transform(Xv)).astype(bool); fv = np.array([fR[k] if u else fA[k] for k, u in zip(val, uv)])
reg = MLPRegressor((64, 32), max_iter=800, early_stopping=True, random_state=42).fit(np.hstack([sc.transform(Xv), uv[:, None]]), fv)
print('LB val fit done; val routed F1', round(float(fv.mean()), 4), 'route_R', round(float(uv.mean()), 4), flush=True)

# ---------------- Punstrip test features (from the Punstrip-fitted system dump; heads identical, only the choice changes)
prow = list(csv.DictReader(open(f'{P}/results/system_cg/system_preds.tsv'), delimiter='\t'))
test = [x for x in prow if x['tier'] == 'test']
Xt = np.array([[float(x['confR']), float(x['margin']), float(x['confA']), float(x['confR']) - float(x['confA'])] for x in test])
ut = mlp.predict(sc.transform(Xt)).astype(bool); qt = reg.predict(np.hstack([sc.transform(Xt), ut[:, None]]))
demangle([x['true'] for x in test] + [x['predR'] for x in test] + [x['predA'] for x in test])
fRt = np.array([f1(canon(x['predR']), canon(x['true'])) for x in test]); fAt = np.array([f1(canon(x['predA']), canon(x['true'])) for x in test])
def pkg(x): return x['binpath'].split('/dbg_elf_bins/')[1].split('/')[0]
def summarize(use):
    f = np.where(use, fRt, fAt); pk = collections.defaultdict(list)
    for x, v in zip(test, f): pk[pkg(x)].append(v)
    return {'micro': round(float(f.mean()), 4), 'macro_pkg': round(float(np.mean([np.mean(v) for v in pk.values()])), 4), 'route_R': round(float(np.mean(use)), 4), 'n': len(test)}
punstrip_fit = np.array([x['head'] == 'R' for x in test])
rep = {'transferred_router': summarize(ut), 'punstrip_fitted_router': summarize(punstrip_fit), 'agreement': round(float(np.mean(ut == punstrip_fit)), 4),
       'G_only': summarize(np.zeros(len(test), bool)), 'R_only': summarize(np.ones(len(test), bool)), 'oracle': summarize(fRt >= fAt)}
# selective curves: transferred regressor vs Punstrip-fitted regressor (fit on Punstrip val with the Punstrip router choices)
ft = np.where(ut, fRt, fAt); order = np.argsort(-qt)
rep['selective_transferred'] = {f'F1@{int(c*100)}': round(float(ft[order[:max(1, int(round(c * len(test))))]].mean()), 4) for c in (0.05, 0.1, 0.2, 0.3, 0.5)}
bins = np.clip((qt * 10).astype(int), 0, 9); rep['selective_transferred']['ECE'] = round(float(sum((bins == b).mean() * abs(qt[bins == b].mean() - ft[bins == b].mean()) for b in range(10) if (bins == b).sum())), 4)
pval = [x for x in prow if x['tier'] == 'val']
demangle([x['true'] for x in pval] + [x['predR'] for x in pval] + [x['predA'] for x in pval])
Xpv = np.array([[float(x['confR']), float(x['margin']), float(x['confA']), float(x['confR']) - float(x['confA'])] for x in pval]); upv = np.array([x['head'] == 'R' for x in pval])
fpv = np.array([f1(canon(x['predR'] if u else x['predA']), canon(x['true'])) for x, u in zip(pval, upv)])
sc2 = StandardScaler().fit(Xpv); reg2 = MLPRegressor((64, 32), max_iter=800, early_stopping=True, random_state=42).fit(np.hstack([sc2.transform(Xpv), upv[:, None]]), fpv)
q2 = reg2.predict(np.hstack([sc2.transform(Xt), punstrip_fit[:, None]])); f2 = np.where(punstrip_fit, fRt, fAt); o2 = np.argsort(-q2)
rep['selective_punstrip_fitted'] = {f'F1@{int(c*100)}': round(float(f2[o2[:max(1, int(round(c * len(test))))]].mean()), 4) for c in (0.05, 0.1, 0.2, 0.3, 0.5)}
bins = np.clip((q2 * 10).astype(int), 0, 9); rep['selective_punstrip_fitted']['ECE'] = round(float(sum((bins == b).mean() * abs(q2[bins == b].mean() - f2[bins == b].mean()) for b in range(10) if (bins == b).sum())), 4)
# write transferred system dump for punstrip_score.py (BLens evaluator)
with open(f'{OUTD}/system_preds.tsv', 'w') as fh:
    w = csv.DictWriter(fh, fieldnames=list(prow[0].keys()), delimiter='\t'); w.writeheader()
    ti = 0
    for x in prow:
        y = dict(x)
        if x['tier'] == 'test':
            u = bool(ut[ti]); ti += 1; y['head'] = 'R' if u else 'A'; y['pred'] = x['predR'] if u else x['predA']
        w.writerow(y)
json.dump(rep, open(f'{W}/results/ctx_layout/router_transfer_punstrip.json', 'w'), indent=1)
print('EFFECT: router_transfer', json.dumps(rep), flush=True)
