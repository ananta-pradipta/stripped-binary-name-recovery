#!/usr/bin/env python3
"""Refinement plan §9, §11, §13: compare the caller/callee representation variants B1–B4 with B0, the address head and the
no-context head on the LineageBench test tier. Package-level paired bootstrap (10,000 resamples, 50 packages) and
binary-cluster bootstrap on function-level F1; strata by context availability (empty / non-empty digest, neither /
caller-only / callee-only / both) for every variant. Wulver, CPU, after the four predict jobs.
Output: results/ctx_layout/cg_variants_analysis.json"""
import csv, json, os, random, re
from collections import defaultdict
WS = '/project/hz79/_shared/cs785/dh2'
CTX = re.compile(r'^/\* (?:module|call) context: ?(.*?) \*/', re.S)
HEADS = {'none': ('a4_codet5p220m_v1', 'val_test_symgen_holdout_preds.tsv'),
         'address': ('a4_codet5p220m_modctx_dm_v1', 'val_test_preds.tsv'),
         'B0 flat callers+callees': ('a4_codet5p220m_ctxcallgraph_dm_v1', 'val_test_preds.tsv'),
         'B1 role markers': ('a4_codet5p220m_ctxb1_role_dm_v1', 'val_test_preds.tsv'),
         'B2 balanced 20+20': ('a4_codet5p220m_ctxb2_bal_dm_v1', 'val_test_preds.tsv'),
         'B3 signatures': ('a4_codet5p220m_ctxb3_sig_dm_v1', 'val_test_preds.tsv'),
         'B4 typed signatures': ('a4_codet5p220m_ctxb4_typed_dm_v1', 'val_test_preds.tsv')}
ROWS = {'B0 flat callers+callees': 'a4_ctx_callgraph_dm', 'B1 role markers': 'a4_ctx_b1_role_dm', 'B2 balanced 20+20': 'a4_ctx_b2_bal_dm',
        'B3 signatures': 'a4_ctx_b3_sig_dm', 'B4 typed signatures': 'a4_ctx_b4_typed_dm'}


def rd(path, tier='test'):
    out = {}
    for r in csv.DictReader(open(path), delimiter='\t'):
        if r['tier'] != tier: continue
        out[f"{r['binary']}_{r['entry_addr']}"] = (float(r['f1_v2']), r['binary'].split('_')[0], r['binary'], 1.0 if r['true'] == r['pred'] else 0.0)
    return out


def mean(xs): return round(sum(xs) / len(xs), 4) if xs else None


def main():
    P = {}
    for n, (d, f) in HEADS.items():
        p = f'{WS}/results/{d}/{f}'
        if os.path.exists(p): P[n] = rd(p)
        else: print('missing', n, p)
    keys = [k for k in P['B0 flat callers+callees'] if all(k in v for v in P.values())]
    ntok = {}
    for n, d in ROWS.items():
        p = f'{WS}/results/{d}/test.jsonl'
        if not os.path.exists(p): continue
        ntok[n] = {}
        for line in open(p):
            r = json.loads(line); m = CTX.match(r['code']); ntok[n][r['key']] = len((m.group(1) if m else '').split())
    lay = json.load(open(f'{WS}/results/ctx_layout/test_layout.json'))
    rel = {}
    for b, L in lay.items():
        callers = defaultdict(set)
        for i, cs in enumerate(L['callees']):
            for j in cs: callers[j].add(i)
        for i, a in enumerate(L['addrs']):
            c, e = len(callers[i]), len(L['callees'][i])
            rel[f'{b}_{a}'] = 'neither' if c + e == 0 else 'caller only' if e == 0 else 'callee only' if c == 0 else 'both'
    out = {'n_functions': len(keys), 'n_packages': len({P['none'][k][1] for k in keys}), 'table': {}, 'bootstrap_pkg': {}, 'bootstrap_binary_fn': {}, 'strata': {}}
    print(f"test: {len(keys)} functions, {out['n_packages']} packages")
    def pk(h):
        g = defaultdict(list)
        for k in keys: g[h[k][1]].append(h[k][0])
        return {p: sum(v) / len(v) for p, v in g.items()}
    PK = {n: pk(h) for n, h in P.items()}; pkgs = sorted(PK['none'])
    for n, h in P.items():
        cov = None
        if n in ntok: cov = round(sum(1 for k in keys if ntok[n].get(k, 0) > 0) / len(keys), 4)
        out['table'][n] = {'f1_fn': mean([h[k][0] for k in keys]), 'f1_pkg': round(sum(PK[n].values()) / len(pkgs), 4), 'em': mean([h[k][3] for k in keys]), 'non_empty_context': cov}
        print(f"TABLE {n:26s} fn {out['table'][n]['f1_fn']} pkg {out['table'][n]['f1_pkg']} EM {out['table'][n]['em']} non-empty {cov}")
    rng = random.Random(0)
    byb = defaultdict(list)
    for k in keys: byb[P['none'][k][2]].append(k)
    bins = sorted(byb); w = [len(byb[b]) for b in bins]
    pairs = [('B3 signatures', 'B0 flat callers+callees'), ('B2 balanced 20+20', 'B0 flat callers+callees'), ('B1 role markers', 'B0 flat callers+callees'), ('B4 typed signatures', 'B0 flat callers+callees'),
             ('B3 signatures', 'address'), ('B3 signatures', 'none'), ('B3 signatures', 'B2 balanced 20+20'), ('B0 flat callers+callees', 'address')]
    for a, b in pairs:
        if a not in P or b not in P: continue
        d = [PK[a][p] - PK[b][p] for p in pkgs]; bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000))
        out['bootstrap_pkg'][f'{a} - {b}'] = {'delta_pkg': round(sum(d) / len(d), 4), 'ci95': [round(bs[250], 4), round(bs[9749], 4)], 'first_higher': f'{sum(1 for x in d if x > 0)}/{len(d)}'}
        db = [sum(P[a][k][0] - P[b][k][0] for k in byb[x]) / len(byb[x]) for x in bins]; fn = sum(P[a][k][0] - P[b][k][0] for k in keys) / len(keys)
        bb = []
        for _ in range(5000):
            idx = [rng.randrange(len(bins)) for _ in bins]; bb.append(sum(db[i] * w[i] for i in idx) / sum(w[i] for i in idx))
        bb.sort(); out['bootstrap_binary_fn'][f'{a} - {b}'] = {'delta_fn': round(fn, 4), 'ci95': [round(bb[125], 4), round(bb[4874], 4)], 'first_higher': f'{sum(1 for x in db if x > 0)}/{len(db)}'}
        print(f"BOOT {a} - {b}: pkg {sum(d)/len(d):+.4f} [{bs[250]:+.4f},{bs[9749]:+.4f}] {sum(1 for x in d if x>0)}/{len(d)} | fn {fn:+.4f} [{bb[125]:+.4f},{bb[4874]:+.4f}]")
    for st in ('neither', 'caller only', 'callee only', 'both'):
        ks = [k for k in keys if rel.get(k) == st]
        out['strata'][st] = {'n': len(ks), **{n: mean([P[n][k][0] for k in ks]) for n in P}}
        print(f"STRATA {st:12s} n={len(ks):6d} " + ' | '.join(f"{n.split()[0]} {out['strata'][st][n]}" for n in P))
    for n in ('B0 flat callers+callees', 'B3 signatures'):
        if n not in ntok: continue
        for lab, cond in (('empty', lambda k: ntok[n].get(k, 0) == 0), ('non-empty', lambda k: ntok[n].get(k, 0) > 0)):
            ks = [k for k in keys if cond(k)]
            out['strata'][f'{n} digest {lab}'] = {'n': len(ks), **{m: mean([P[m][k][0] for k in ks]) for m in P}}
            print(f"STRATA {n} digest {lab}: n={len(ks)} " + ' | '.join(f"{m.split()[0]} {out['strata'][f'{n} digest {lab}'][m]}" for m in P))
    json.dump(out, open(f'{WS}/results/ctx_layout/cg_variants_analysis.json', 'w'), indent=1)
    print('EFFECT: cg_variants_analysis written')


if __name__ == '__main__':
    main()
