#!/usr/bin/env python3
"""Ghidra BSim practitioner baseline on the LineageBench test tier.
Index: BSim (medium_nosize, Ghidra 11.2.1) signature of every training-tier protocol function (stripped training binaries,
names from the training protocol). Query: each test-tier protocol function's BSim signature; prediction = name of the training
function with the highest BSim similarity (exact search; bsimvec.parse reproduces LSHCosineVector.compare to <1e-6).
Ghidra entries map to protocol entries at the same address or 4 bytes earlier (ENDBR64). Scored with the paper scorer
(canon + prf, as baseline_fn_dump.py) on the test keys of the caller/callee system's records.
Output: results/ctx_layout/bsim_fn_dump.tsv"""
import csv, json, os, sys, time, collections
import numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, '/project/hz79/_shared/cs785/dh2/scripts/ctx_checks')
from bsimvec import parse
WS = '/project/hz79/_shared/cs785/dh2'; BS = f'{WS}/bsim'; PROTO = f'{WS}/results/baseline_protocol_v2'
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:7.1f}s]', *a, flush=True)
import importlib.util
spec = importlib.util.spec_from_file_location('bfd_helpers', __file__.replace('bsim_query.py', 'scorer.py')); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
def load_vecs(b):
    p = f'{BS}/vecs/{b}.tsv'; out = {}
    if not os.path.exists(p): return out
    for l in open(p):
        if l.startswith('#'): continue
        f = l.rstrip('\n').split('\t')
        if len(f) < 4 or not f[3]: continue
        out[int(f[0], 16)] = (f[3], float(f[2]))
    return out
def lookup(V, a):
    return V.get(a) or V.get(a - 4)
feat = {}
def row(field):
    ents, L = parse(field); idx, val = [], []
    for k, v in ents:
        j = feat.get(k)
        if j is None: j = feat[k] = len(feat)
        idx.append(j); val.append(v)
    return idx, val
# training index
tr = collections.defaultdict(dict)
for l in open(f'{PROTO}/train.jsonl'):
    r = json.loads(l); tr[r['binary']][int(r['entry_addr'], 16)] = r['name']
S.demangle([n for d in tr.values() for n in d.values()])
ind, dat, ptr, names = [], [], [0], []
miss_tr = 0
for b in sorted(tr):
    V = load_vecs(b)
    for a, n in tr[b].items():
        v = lookup(V, a)
        if not v: miss_tr += 1; continue
        i, x = row(v[0]); ind += i; dat += x; ptr.append(len(ind)); names.append(S.canon(n))
log('train indexed', len(names), 'missing', miss_tr)
# test queries
rows = [r for r in csv.DictReader(open(f'{WS}/results/ctx_layout/final_tables_cg_dump.json_fnrecords.tsv'), delimiter='\t') if r['tier'] == 'test']
qi, qd, qp, qkeys, miss_te = [], [], [0], [], 0
cache = {}
for r in rows:
    b = r['binary']
    if b not in cache: cache.clear(); cache[b] = load_vecs(b)
    v = lookup(cache[b], int(r['entry_addr'], 16))
    if not v: miss_te += 1; continue
    i, x = row(v[0]); qi += i; qd += x; qp.append(len(qi)); qkeys.append((r, v[1]))
log('test queries', len(qkeys), 'missing', miss_te, 'features', len(feat))
D = len(feat)
X = sp.csr_matrix((np.array(dat, np.float32), np.array(ind, np.int64), np.array(ptr, np.int64)), shape=(len(names), D))
Q = sp.csr_matrix((np.array(qd, np.float32), np.array(qi, np.int64), np.array(qp, np.int64)), shape=(len(qkeys), D))
XT = X.T.tocsr()
best = np.zeros(len(qkeys), np.int64); bsim = np.zeros(len(qkeys), np.float32)
CH = 2000
for s in range(0, Q.shape[0], CH):
    M = (Q[s:s + CH] @ XT).toarray()
    best[s:s + CH] = M.argmax(1); bsim[s:s + CH] = M.max(1)
    if (s // CH) % 10 == 0: log('query', s)
found = {(r['binary'], r['entry_addr']): (names[best[i]], float(bsim[i]), ss) for i, (r, ss) in enumerate(qkeys)}
n = 0
with open(f'{WS}/results/ctx_layout/bsim_fn_dump.tsv', 'w') as fh:
    fh.write('binary\tentry_addr\tbsim_name\tbsim_sim\tself_sig\tbsim_f1\tbsim_em\n')
    for r in rows:
        k = (r['binary'], r['entry_addr']); ct = r['canon_true']
        nm, sim, ss = found.get(k, ('', 0.0, 0.0))
        fh.write(f"{k[0]}\t{k[1]}\t{nm}\t{sim:.4f}\t{ss:.2f}\t{S.prf(nm, ct):.4f}\t{int(nm == ct)}\n"); n += 1
log('EFFECT: bsim_fn_dump rows', n, 'with signature', len(qkeys), 'train index', len(names))
