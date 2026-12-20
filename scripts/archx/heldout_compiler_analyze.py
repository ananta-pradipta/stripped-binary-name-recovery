#!/usr/bin/env python3
"""Held-out compiler: HyDRA retrained with every Clang binary removed from the training tier (GCC-only training;
validation is GCC-only in both models), scored on the Clang test binaries and, as a control for the 20% smaller
training set, on the GCC test binaries of the same nine packages. Same scorer, same router recipe (refit on the
GCC-only model's validation features). Output: results/ctx_layout/heldout_compiler.json"""
import csv, json, collections, sys, torch
import numpy as np
WS = '/project/hz79/_shared/cs785/dh2'
sys.path.insert(0, f'{WS}/bsim/scripts')
from scorer import my_split, prf, demangle, canon
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
TAG = 'codet5p220m_ctxcallgraph_gcconly_v1'; KNN = f'{WS}/results/c_lmemb_knn_gcconly'
FR = {(r['tier'], r['binary'], r['entry_addr']): r for r in csv.DictReader(open(f'{WS}/results/ctx_layout/final_tables_cg_dump.json_fnrecords.tsv'), delimiter='\t')}
# generation head of the GCC-only model
G = {}
for x in csv.DictReader(open(f'{WS}/results/a4_{TAG}/val_test_preds.tsv'), delimiter='\t'):
    G[(x['tier'], x['binary'], x['entry_addr'])] = (x['pred'], float(x['conf']))
# retrieval head: top-2 cosine over the GCC-only index
names = [json.loads(l)['name'] for l in open(f'{WS}/results/a4_ctx_callgraph_gcconly_dm/train.jsonl')]
Etr = torch.nn.functional.normalize(torch.load(f'{KNN}/train_emb.pt', weights_only=True).float(), dim=1)
assert Etr.shape[0] == len(names)
R = {}
for tier in ('val', 'test'):
    rows = [json.loads(l) for l in open(f'{WS}/results/a4_ctx_callgraph_dm/{tier}.jsonl')]
    E = torch.nn.functional.normalize(torch.load(f'{KNN}/{tier}_emb.pt', weights_only=True).float(), dim=1); assert E.shape[0] == len(rows)
    for s in range(0, len(rows), 4096):
        v, ix = (E[s:s + 4096] @ Etr.T).topk(2, dim=1)
        for j in range(v.shape[0]):
            r = rows[s + j]; R[(tier, r['binary'], r['addr'])] = (names[int(ix[j, 0])], float(v[j, 0]), float(v[j, 0] - v[j, 1]))
keys = sorted(set(G) & set(R) & set(FR))
demangle([G[k][0] for k in keys] + [R[k][0] for k in keys])
rec = {}
for k in keys:
    ct = FR[k]['canon_true']; pr_, pg = canon(R[k][0]), canon(G[k][0])
    rec[k] = dict(fR=prf(pr_, ct), fG=prf(pg, ct), eR=int(pr_ == ct), eG=int(pg == ct), s1=R[k][1], m=R[k][2], c=G[k][1])
val = [k for k in keys if k[0] == 'val']; test = [k for k in keys if k[0] == 'test']
X = lambda k: [rec[k]['s1'], rec[k]['m'], rec[k]['c'], rec[k]['s1'] - rec[k]['c']]
Xv = np.array([X(k) for k in val]); fRv = np.array([rec[k]['fR'] for k in val]); fAv = np.array([rec[k]['fG'] for k in val])
yv = (fRv >= fAv).astype(int); wv = np.abs(fRv - fAv) + 1e-3
sc = StandardScaler().fit(Xv); rng = np.random.default_rng(42); idx = rng.choice(len(val), size=min(len(val) * 3, 60000), p=wv / wv.sum())
mlp = MLPClassifier((64, 32), max_iter=800, early_stopping=True, random_state=42).fit(sc.transform(Xv[idx]), yv[idx])
use = dict(zip(test, mlp.predict(sc.transform(np.array([X(k) for k in test]))).astype(int)))
for k in test:
    u = use[k]; rec[k]['fS'] = rec[k]['fR'] if u else rec[k]['fG']; rec[k]['eS'] = rec[k]['eR'] if u else rec[k]['eG']; rec[k]['u'] = u
full = {k: dict(fR=float(FR[k]['f1_R']), fG=float(FR[k]['f1_A']), fS=float(FR[k]['f1_R'] if FR[k]['use_R'] == '1' else FR[k]['f1_A']),
                eR=int(FR[k]['em_R']), eG=int(FR[k]['em_A']), eS=int(FR[k]['em_R'] if FR[k]['use_R'] == '1' else FR[k]['em_A']), u=int(FR[k]['use_R'])) for k in test}
clang = [k for k in test if 'clang' in k[1]]; cpk = {FR[k]['package'] for k in clang}
gcc_same = [k for k in test if 'clang' not in k[1] and FR[k]['package'] in cpk]; gcc_all = [k for k in test if 'clang' not in k[1]]
def summ(ks, D):
    pk = collections.defaultdict(list)
    for k in ks: pk[FR[k]['package']].append(k)
    o = {'functions': len(ks), 'packages': len(pk)}
    for h in ('G', 'R', 'S'):
        o[h + '_pkg'] = round(float(np.mean([np.mean([D[k]['f' + h] for k in v]) for v in pk.values()])), 4)
        o[h + '_fn'] = round(float(np.mean([D[k]['f' + h] for k in ks])), 4); o[h + '_em'] = round(float(np.mean([D[k]['e' + h] for k in ks])), 4)
    o['routed_R'] = round(float(np.mean([D[k]['u'] for k in ks])), 4)
    if D is rec: o['s1_mean'] = round(float(np.mean([rec[k]['s1'] for k in ks])), 4)
    return o, pk
REP = {}
for nm, ks in (('clang_test', clang), ('gcc_test_same_pkgs', gcc_same), ('gcc_test_all', gcc_all)):
    REP[nm] = {'full_model': summ(ks, full)[0], 'gcc_only_model': summ(ks, rec)[0]}
# difference-in-differences over the nine packages: drop on Clang minus drop on GCC builds of the same package
rng = np.random.default_rng(0); P = sorted(cpk); dd = {}
for h in ('G', 'R', 'S'):
    d = []
    for p in P:
        kc = [k for k in clang if FR[k]['package'] == p]; kg = [k for k in gcc_same if FR[k]['package'] == p]
        if not kc or not kg: continue
        dc = np.mean([full[k]['f' + h] for k in kc]) - np.mean([rec[k]['f' + h] for k in kc])
        dg = np.mean([full[k]['f' + h] for k in kg]) - np.mean([rec[k]['f' + h] for k in kg])
        d.append(dc - dg)
    d = np.array(d); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    dd[h] = [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4), len(d)]
REP['extra_drop_on_clang_vs_gcc_pkg'] = dd
REP['val_functions'] = len(val); REP['test_functions'] = len(test)
json.dump(REP, open(f'{WS}/results/ctx_layout/heldout_compiler.json', 'w'), indent=1); print(json.dumps(REP, indent=1))
