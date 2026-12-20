#!/usr/bin/env python3
"""E4 near-duplicate audit (FSE revision plan W4). Model-independent: BAP instruction-type token 5-gram shingles per function,
MinHash (128 permutations) + LSH (32 bands x 4 rows) between every test function and every training function; for each test
function we record the highest estimated Jaccard similarity to any training function (0 if no LSH candidate) and its name.
Output: results/ctx_layout/neardup_maxjac.tsv (binary, entry_addr, setting, max_jaccard, n_shingles, nn_name). CPU."""
import json, os, sys, collections, time
import numpy as np
WS = '/project/hz79/_shared/cs785/dh2'; PROTO = f'{WS}/results/baseline_protocol_v2'
K = 5; P = 128; B = 32; R = P // B
MASK = (1 << 61) - 1
rng = np.random.default_rng(12345)
A = rng.integers(1, MASK, P, dtype=np.uint64); Bc = rng.integers(0, MASK, P, dtype=np.uint64)
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:7.1f}s]', *a, flush=True)
mi = json.load(open(f'{WS}/data/match_index_v2.json'))
gpath = {(r['binary'], r['entry_addr']): r['graph'] for r in mi}; del mi
log('match index', len(gpath))
def shingles(path):
    try: g = json.load(open(os.path.join(WS, path)))
    except Exception: return None
    toks = [t for b in g.get('blocks', []) for t in b.get('tokens', [])]
    if len(toks) < K: return {hash(tuple(toks)) & MASK} if toks else None
    return {hash(tuple(toks[i:i + K])) & MASK for i in range(len(toks) - K + 1)}
def minhash(sh):
    x = np.fromiter(sh, dtype=np.uint64, count=len(sh))
    # (a*x + b) mod (2^61-1), vectorised in float-free uint64 arithmetic via Python ints would be slow; use modular trick
    h = (np.outer(x % 4294967291, A % 4294967291) + Bc % 4294967291) % 4294967291
    return h.min(axis=0).astype(np.uint32)
def load(tier, keep=None):
    rows = [json.loads(l) for l in open(f'{PROTO}/{tier}.jsonl')]
    if keep: rows = [r for r in rows if keep(r)]
    keys, sigs, ns, names, sets = [], [], [], [], []
    for i, r in enumerate(rows):
        k = (r['binary'], r['entry_addr']); p = gpath.get(k)
        sh = shingles(p) if p else None
        if not sh: continue
        keys.append(k); sigs.append(minhash(sh)); ns.append(len(sh)); names.append(r['name']); sets.append(r.get('regime', 'train'))
        if i % 50000 == 0: log(tier, i, len(rows))
    return keys, np.stack(sigs), ns, names, sets
tr_k, tr_s, tr_n, tr_names, _ = load('train'); log('train sigs', tr_s.shape)
te_k, te_s, te_n, _, te_set = load('test'); log('test sigs', te_s.shape)
# LSH index on training
buckets = [collections.defaultdict(list) for _ in range(B)]
for j in range(tr_s.shape[0]):
    for b in range(B):
        buckets[b][tr_s[j, b * R:(b + 1) * R].tobytes()].append(j)
log('lsh built')
with open(f'{WS}/results/ctx_layout/neardup_maxjac.tsv', 'w') as fh:
    fh.write('binary\tentry_addr\tsetting\tmax_jaccard\tn_shingles\tnn_name\n')
    for i in range(te_s.shape[0]):
        cand = set()
        for b in range(B): cand.update(buckets[b].get(te_s[i, b * R:(b + 1) * R].tobytes(), ()))
        best, bj = 0.0, -1
        if cand:
            c = np.fromiter(cand, dtype=np.int64); est = (tr_s[c] == te_s[i]).mean(axis=1); m = int(est.argmax()); best, bj = float(est[m]), int(c[m])
        fh.write(f"{te_k[i][0]}\t{te_k[i][1]}\t{te_set[i]}\t{best:.4f}\t{te_n[i]}\t{tr_names[bj] if bj >= 0 else ''}\n")
        if i % 50000 == 0: log('query', i)
log('EFFECT: neardup done', te_s.shape[0])
