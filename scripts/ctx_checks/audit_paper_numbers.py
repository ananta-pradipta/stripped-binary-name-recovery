#!/usr/bin/env python3
"""Independent audit of the numbers used in the FSE paper (user request 2026-09-28).
Own scorer (not src.evaluation.metrics), own router/abstention refit on validation, split/provenance/leakage checks.
Everything is recomputed from the raw prediction files and the protocol truth. CPU only.
Output: results/ctx_layout/audit_paper_numbers.json + printed report."""
import csv, json, os, re, random, subprocess, sys, hashlib, collections, glob, time
import numpy as np

WS = '/project/hz79/_shared/cs785/dh2'
PUN = '/project/hz79/_shared/cs785/punstrip'
OUT = f'{WS}/results/ctx_layout/audit_paper_numbers.json'
T0 = time.time()
REPORT = {}
def log(*a):
    print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)

# ----------------------------------------------------------------------------- own scorer
def my_split(name):
    n = name.replace(' ', '').strip('_.')
    n = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', n)
    n = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', n)
    return [t.lower() for t in re.split(r'[_.\-]+', n) if t]

def my_prf(pred, true):
    p, t = my_split(pred) if pred else [], my_split(true)
    if not p and not t: return 1.0, 1.0, 1.0
    if not p or not t: return 0.0, 0.0, 0.0
    pc, tc = collections.Counter(p), collections.Counter(t)
    tp = sum(min(pc[k], tc[k]) for k in pc)
    pr, rc = tp / len(p), tp / len(t)
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)

_DEM = {}
def demangle(names):
    todo = sorted({n for n in names if n and n.startswith('_Z') and n not in _DEM})
    for i in range(0, len(todo), 5000):
        ch = todo[i:i + 5000]
        r = subprocess.run(['c++filt'], input='\n'.join(ch), capture_output=True, text=True)
        _DEM.update(dict(zip(ch, r.stdout.splitlines())))

def canon(n):
    n = _DEM.get(n, n)
    n = re.sub(r'\(.*\)$', '', n)
    n = re.sub(r'<[^<>]*>', '', n); n = re.sub(r'<[^<>]*>', '', n)
    parts = n.split('::')[-2:] if '::' in n else [n]
    return '_'.join(p for p in parts if p)

# ----------------------------------------------------------------------------- load
def load_proto(tier):
    return [json.loads(l) for l in open(f'{WS}/results/baseline_protocol_v2/{tier}.jsonl')]

def load_preds(path):
    d = {}
    with open(path) as fh:
        for x in csv.DictReader(fh, delimiter='\t'):
            if x['tier'] in ('val', 'test'):
                d[(x['tier'], x['binary'], x['entry_addr'])] = (x['pred'], float(x['conf']), float(x['f1_v2']) if x.get('f1_v2') not in (None, '') else None, x['true'])
    return d

log('loading protocol + predictions')
proto = {}
for tier in ('val', 'test'):
    for r in load_proto(tier):
        proto[(tier, r['binary'], r['entry_addr'])] = r
train_proto = load_proto('train')
R = load_preds(f'{WS}/results/c_lmemb_knn/preds.tsv')
A = load_preds(f'{WS}/results/a4_codet5p220m_modctx_dm_v1/val_test_preds.tsv')
CG = load_preds(f'{WS}/results/a4_codet5p220m_ctxcallgraph_dm_v1/val_test_preds.tsv')
NO = load_preds(f'{WS}/results/a4_codet5p220m_v1/val_test_symgen_holdout_preds.tsv')
keys = sorted(set(R) & set(A) & set(proto))
REPORT['counts'] = {'proto_val': sum(1 for k in proto if k[0] == 'val'), 'proto_test': sum(1 for k in proto if k[0] == 'test'),
                    'R_rows': len(R), 'A_rows': len(A), 'CG_rows': len(CG), 'NO_rows': len(NO),
                    'joined_R_A_proto': len(keys), 'joined_test': sum(1 for k in keys if k[0] == 'test'), 'joined_val': sum(1 for k in keys if k[0] == 'val'),
                    'missing_in_A_from_proto_test': sum(1 for k in proto if k[0] == 'test' and k not in A),
                    'CG_covers_joined': sum(1 for k in keys if k in CG), 'NO_covers_joined': sum(1 for k in keys if k in NO)}
log('counts', REPORT['counts'])

# binaries / packages / compilers per tier (scored rows)
def tier_stats(rows):
    b = {r['binary'] for r in rows}; p = {r['package'] for r in rows}
    return {'rows': len(rows), 'binaries': len(b), 'packages': len(p), 'clang_binaries': sum(1 for x in b if 'clang' in x)}
REPORT['tiers'] = {'train': tier_stats(train_proto), 'val': tier_stats([proto[k] for k in proto if k[0] == 'val']),
                   'test': tier_stats([proto[k] for k in proto if k[0] == 'test']),
                   'test_joined': tier_stats([proto[k] for k in keys if k[0] == 'test'])}
trp = {r['package'] for r in train_proto}; trb = {r['binary'] for r in train_proto}
REPORT['disjointness'] = {'pkg_train_val': sorted(trp & {proto[k]['package'] for k in proto if k[0] == 'val'}),
                          'pkg_train_test': sorted(trp & {proto[k]['package'] for k in proto if k[0] == 'test'}),
                          'pkg_val_test': sorted({proto[k]['package'] for k in proto if k[0] == 'val'} & {proto[k]['package'] for k in proto if k[0] == 'test'}),
                          'bin_train_valtest': len(trb & {k[1] for k in proto})}
regs = collections.defaultdict(set)
for k in proto:
    if k[0] == 'test': regs[proto[k]['package']].add(proto[k]['regime'])
REPORT['test_regime_pkgs'] = dict(collections.Counter('/'.join(sorted(v)) for v in regs.values()))
log('tiers', REPORT['tiers'], REPORT['disjointness'], REPORT['test_regime_pkgs'])

# ----------------------------------------------------------------------------- name categories (canonical, train-derived)
log('canonicalising')
demangle([r['name'] for r in train_proto] + [proto[k]['name'] for k in keys] + [R[k][0] for k in keys] + [A[k][0] for k in keys]
         + [CG[k][0] for k in keys if k in CG] + [NO[k][0] for k in keys if k in NO])
train_canon = {canon(r['name']) for r in train_proto}
train_sub = set()
for c in train_canon: train_sub.update(my_split(c))
def category(ct):
    if ct in train_canon: return 'seen'
    return 'novel-known' if all(t in train_sub for t in my_split(ct)) else 'novel-OOV'

# ----------------------------------------------------------------------------- per-row scoring
log('scoring heads with own scorer')
rows = []
for k in keys:
    pr = proto[k]; ct = canon(pr['name'])
    rec = {'tier': k[0], 'pkg': pr['package'], 'binary': k[1], 'regime': pr['regime'], 'cat': category(ct), 'ct': ct,
           'seen_flag': str(pr.get('name_seen_in_train')) == 'True'}
    for nm, H in (('R', R), ('A', A), ('CG', CG), ('NO', NO)):
        if k in H:
            p, r_, f = my_prf(canon(H[k][0]), ct)
            rec[nm] = {'p': p, 'r': r_, 'f1': f, 'em': 1.0 if canon(H[k][0]) == ct else 0.0, 'conf': H[k][1], 'stored_f1': H[k][2]}
    rows.append(rec)
test = [r for r in rows if r['tier'] == 'test']; val = [r for r in rows if r['tier'] == 'val']

# scorer parity: my f1 vs f1_v2 stored in the prediction files
par = {}
for nm in ('R', 'A', 'CG', 'NO'):
    d = [abs(r[nm]['f1'] - r[nm]['stored_f1']) for r in test if nm in r and r[nm]['stored_f1'] is not None]
    par[nm] = {'n': len(d), 'mean_abs_diff': float(np.mean(d)) if d else None, 'rows_diff_gt_0.01': int(sum(1 for x in d if x > 0.01))}
REPORT['scorer_parity_vs_stored_f1_v2'] = par
log('scorer parity', par)
REPORT['category_flag_agreement'] = {'seen_flag_vs_canon_seen_agree': float(np.mean([(r['cat'] == 'seen') == r['seen_flag'] for r in test]))}

def table(rs, head_fn, label):
    """head_fn(row) -> dict(f1, em, p, r) or None."""
    vals = [(r, head_fn(r)) for r in rs]; vals = [(r, v) for r, v in vals if v is not None]
    if not vals: return None
    f1 = np.array([v['f1'] for _, v in vals]); em = np.array([v['em'] for _, v in vals])
    pk = collections.defaultdict(list)
    for r, v in vals: pk[r['pkg']].append(v['f1'])
    out = {'n': len(vals), 'f1_fn': round(float(f1.mean()), 4), 'p_fn': round(float(np.mean([v['p'] for _, v in vals])), 4),
           'r_fn': round(float(np.mean([v['r'] for _, v in vals])), 4), 'em': round(float(em.mean()), 4),
           'f1_pkg': round(float(np.mean([np.mean(x) for x in pk.values()])), 4), 'n_pkgs': len(pk)}
    for reg in ('FT', 'NCT'):
        sub = [(r, v) for r, v in vals if r['regime'] == reg]
        pk2 = collections.defaultdict(list)
        for r, v in sub: pk2[r['pkg']].append(v['f1'])
        out[f'{reg}_fn'] = round(float(np.mean([v['f1'] for _, v in sub])), 4); out[f'{reg}_pkg'] = round(float(np.mean([np.mean(x) for x in pk2.values()])), 4); out[f'{reg}_n'] = len(sub)
    for cat in ('seen', 'novel-known', 'novel-OOV'):
        sub = [v for r, v in vals if r['cat'] == cat]
        out[f'{cat}_f1'] = round(float(np.mean([v['f1'] for v in sub])), 4); out[f'{cat}_em'] = round(float(np.mean([v['em'] for v in sub])), 4); out[f'{cat}_n'] = len(sub)
    sub = [v for r, v in vals if r['cat'] != 'seen']
    out['novel_all_f1'] = round(float(np.mean([v['f1'] for v in sub])), 4)
    log(f'TABLE {label:28s} n={out["n"]} fn {out["f1_fn"]} pkg {out["f1_pkg"]} EM {out["em"]} FT {out["FT_fn"]}/{out["FT_pkg"]} RHT {out["NCT_fn"]}/{out["NCT_pkg"]} seen {out["seen_f1"]} (EM {out["seen_em"]}) novel {out["novel_all_f1"]}')
    return out

REPORT['table1'] = {}
REPORT['table1']['G (A, modctx_dm)'] = table(test, lambda r: r.get('A'), 'G generation head')
REPORT['table1']['R (kNN)'] = table(test, lambda r: r.get('R'), 'R retrieval head')
REPORT['table1']['oracle'] = table(test, lambda r: r['R'] if r['R']['f1'] >= r['A']['f1'] else r['A'], 'oracle head choice')
REPORT['table1']['callgraph head'] = table(test, lambda r: r.get('CG'), 'callgraph head (B0)')
REPORT['table1']['no-context head'] = table(test, lambda r: r.get('NO'), 'no-context head')

# ----------------------------------------------------------------------------- kNN margins + provenance (CPU)
log('loading embeddings')
import torch
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
Etr = torch.load(f'{WS}/results/c_lmemb_knn/train_emb.pt', weights_only=True).float()
train_rows_m = [json.loads(l) for l in open(f'{WS}/results/a4_modctx/train.jsonl')]
REPORT['knn_provenance'] = {'train_emb_rows': int(Etr.shape[0]), 'train_jsonl_rows': len(train_rows_m), 'dim': int(Etr.shape[1]),
                            'train_emb_norm_mean': float(Etr.norm(dim=1).mean()), 'train_emb_norm_std': float(Etr.norm(dim=1).std()),
                            'train_index_pkgs_subset_of_train_tier': set(r['package'] for r in train_rows_m) <= trp,
                            'train_index_binaries_in_valtest': len({r['binary'] for r in train_rows_m} & {k[1] for k in proto})}
Etr_n = torch.nn.functional.normalize(Etr, dim=1)
margins, top1name, top1sim = {}, {}, {}
for tier in ('val', 'test'):
    rows_m = [json.loads(l) for l in open(f'{WS}/results/a4_modctx/{tier}.jsonl')]
    E = torch.load(f'{WS}/results/c_lmemb_knn/{tier}_emb.pt', weights_only=True).float()
    assert E.shape[0] == len(rows_m), (tier, E.shape, len(rows_m))
    En = torch.nn.functional.normalize(E, dim=1)
    for i in range(0, En.shape[0], 2048):
        v, ix = (En[i:i + 2048] @ Etr_n.T).topk(2, dim=1)
        for j in range(v.shape[0]):
            r = rows_m[i + j]; k = (tier, r['binary'], r['addr'])
            margins[k] = float(v[j, 0] - v[j, 1]); top1sim[k] = float(v[j, 0]); top1name[k] = train_rows_m[int(ix[j, 0])]['name']
    log(f'margins {tier} done')
# provenance: does recomputed top-1 name equal the stored kNN prediction?
agree = [top1name[k] == R[k][0] for k in keys if k in top1name]
REPORT['knn_provenance']['recomputed_top1_equals_stored_pred'] = float(np.mean(agree)); REPORT['knn_provenance']['n_checked'] = len(agree)
REPORT['knn_provenance']['stored_conf_vs_recomputed_sim_mean_abs_diff'] = float(np.mean([abs(R[k][1] - top1sim[k]) for k in keys if k in top1sim]))
log('knn provenance', REPORT['knn_provenance'])
# near-duplicates in embedding space (sim>=0.999) test->train
REPORT['knn_provenance']['test_rows_sim_ge_0.999'] = float(np.mean([top1sim[k] >= 0.999 for k in keys if k[0] == 'test' and k in top1sim]))

# ----------------------------------------------------------------------------- router refit (validation only)
log('router refit')
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
for r, k in zip(rows, keys):
    r['X'] = [r['R']['conf'], margins[k], r['A']['conf'], r['R']['conf'] - r['A']['conf']]
Xv = np.array([r['X'] for r in val]); Xt = np.array([r['X'] for r in test])
yv = np.array([1 if r['R']['f1'] >= r['A']['f1'] else 0 for r in val])
wv = np.abs(np.array([r['R']['f1'] - r['A']['f1'] for r in val])) + 1e-3
sc = StandardScaler().fit(Xv)
rng = np.random.default_rng(42)
idx = rng.choice(len(val), size=min(len(val) * 3, 60000), p=wv / wv.sum())
mlp = MLPClassifier((64, 32), max_iter=800, early_stopping=True, random_state=42).fit(sc.transform(Xv[idx]), yv[idx])
useR_t = mlp.predict(sc.transform(Xt)).astype(bool); useR_v = mlp.predict(sc.transform(Xv)).astype(bool)
for r, u in zip(test, useR_t): r['routed'] = r['R'] if u else r['A']
for r, u in zip(val, useR_v): r['routed'] = r['R'] if u else r['A']
REPORT['table1']['routed (MLP refit, val-only)'] = table(test, lambda r: r['routed'], 'routed MLP refit')
REPORT['router'] = {'route_to_R_test': float(useR_t.mean()), 'route_to_R_val': float(useR_v.mean()),
                    'val_routed_f1': float(np.mean([r['routed']['f1'] for r in val])),
                    'disagreement_rows_test': float(np.mean([r['R']['f1'] != r['A']['f1'] for r in test]))}
# sanity: test features never used for fitting -> refit a plain logistic regression as robustness
lr = LogisticRegression(max_iter=2000).fit(sc.transform(Xv), yv, sample_weight=wv)
useR_lr = lr.predict(sc.transform(Xt)).astype(bool)
tmp = [dict(r, routed_lr=(r['R'] if u else r['A'])) for r, u in zip(test, useR_lr)]
REPORT['table1']['routed (logistic, robustness)'] = table(tmp, lambda r: r['routed_lr'], 'routed logistic refit')
# per-package paired bootstrap routed - G, routed - R
def pkg_means(rs, key):
    d = collections.defaultdict(list)
    for r in rs: d[r['pkg']].append(r[key]['f1'])
    return {p: float(np.mean(v)) for p, v in d.items()}
PM = {h: pkg_means(test, h) for h in ('routed', 'A', 'R')}; pk = sorted(PM['routed'])
rb = random.Random(0); REPORT['bootstrap_pkg'] = {}
for a, b in (('routed', 'A'), ('routed', 'R')):
    d = [PM[a][p] - PM[b][p] for p in pk]; bs = sorted(sum(rb.choice(d) for _ in d) / len(d) for _ in range(10000))
    REPORT['bootstrap_pkg'][f'{a} - {b}'] = {'delta': round(float(np.mean(d)), 4), 'ci95': [round(bs[250], 4), round(bs[9749], 4)]}
log('bootstrap', REPORT['bootstrap_pkg'])

# ----------------------------------------------------------------------------- selective prediction (validation-fit regressor)
log('abstention refit')
Fv = np.hstack([sc.transform(Xv), useR_v[:, None]]); Ft = np.hstack([sc.transform(Xt), useR_t[:, None]])
fv = np.array([r['routed']['f1'] for r in val]); ft = np.array([r['routed']['f1'] for r in test])
reg = MLPRegressor((64, 32), max_iter=800, early_stopping=True, random_state=42).fit(Fv, fv)
pt = reg.predict(Ft); order = np.argsort(-pt)
sel = {}
for c in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
    kk = max(1, int(round(c * len(test)))); sel[f'F1@{int(c*100)}%'] = round(float(ft[order[:kk]].mean()), 4)
bins = np.clip((pt * 10).astype(int), 0, 9); ece = 0.0
for b in range(10):
    m = bins == b
    if m.sum(): ece += m.mean() * abs(pt[m].mean() - ft[m].mean())
sel['ECE_10bins'] = round(float(ece), 4)
# robustness: rank by generation confidence only / by max(conf) only
conf_only = np.array([max(r['R']['conf'] if u else 0.0, r['A']['conf'] if not u else 0.0) for r, u in zip(test, useR_t)])
o2 = np.argsort(-conf_only); sel['F1@5%_rank_by_head_conf_only'] = round(float(ft[o2[:int(0.05 * len(test))]].mean()), 4)
REPORT['selective'] = sel; log('selective', sel)

# ----------------------------------------------------------------------------- input leakage census + Ghidra-text dedup + controlled-comparison check
log('loading inputs (modctx_dm, callgraph_dm, train)')
PFX = re.compile(r'^/\* (?:module|call) context: ?(.*?) \*/\s*', re.S)
def body_and_digest(code):
    m = PFX.match(code)
    return (code[m.end():], m.group(1)) if m else (code, '')
def norm_hash(s):
    return hashlib.md5(re.sub(r'\s+', ' ', s).strip().encode()).hexdigest()
train_body_hash = set(); train_within = collections.Counter()
for l in open(f'{WS}/results/a4_modctx_dm/train.jsonl'):
    r = json.loads(l); h = norm_hash(body_and_digest(r['code'])[0]); train_body_hash.add(h); train_within[h] += 1
REPORT['ghidra_text_dedup'] = {'train_rows': sum(train_within.values()), 'train_unique_bodies': len(train_body_hash)}
inp = {}
for l in open(f'{WS}/results/a4_modctx_dm/test.jsonl'):
    r = json.loads(l); inp[('test', r['binary'], r['addr'])] = r['code']
cg_inp = {}
for l in open(f'{WS}/results/a4_ctx_callgraph_dm/test.jsonl'):
    r = json.loads(l); cg_inp[('test', r['binary'], r['addr'])] = r['code']
# controlled comparison: same body under both context sources?
same_body = [norm_hash(body_and_digest(inp[k])[0]) == norm_hash(body_and_digest(cg_inp[k])[0]) for k in inp if k in cg_inp]
REPORT['controlled_comparison'] = {'keys_modctx': len(inp), 'keys_callgraph': len(cg_inp), 'common': len(same_body), 'same_body_share': float(np.mean(same_body))}
log('controlled comparison', REPORT['controlled_comparison'])

def visible(ct, code):
    lc = code.lower(); body, dig = body_and_digest(code); bl, dl = body.lower(), dig.lower()
    toks = [t for t in my_split(ct) if len(t) >= 3]
    whole = ct.lower() if len(ct) >= 4 else None
    return {'whole_in_input': bool(whole and whole in lc), 'whole_in_body': bool(whole and whole in bl), 'whole_in_digest': bool(whole and whole in dl),
            'subtok_cov': (np.mean([t in lc for t in toks]) if toks else 0.0), 'subtok_cov_body': (np.mean([t in bl for t in toks]) if toks else 0.0)}
hist = collections.Counter(); dup_test = 0; within_test = collections.Counter()
for r, k in zip(test, [k for k in keys if k[0] == 'test']):
    code = inp.get(k)
    if code is None: r['vis'] = None; continue
    r['vis'] = visible(r['ct'], code)
    if k in cg_inp: r['vis_cg'] = visible(r['ct'], cg_inp[k])
    h = norm_hash(body_and_digest(code)[0]); r['dup_train'] = h in train_body_hash; within_test[h] += 1; r['h'] = h
tv = [r for r in test if r.get('vis')]
def share(f): return round(float(np.mean([f(r) for r in tv])), 4)
REPORT['name_in_input'] = {
    'n': len(tv),
    'whole_name_in_input': share(lambda r: r['vis']['whole_in_input']),
    'whole_name_in_body': share(lambda r: r['vis']['whole_in_body']),
    'whole_name_in_digest_only': share(lambda r: r['vis']['whole_in_digest'] and not r['vis']['whole_in_body']),
    'subtok_cov_ge_0.5': share(lambda r: r['vis']['subtok_cov'] >= 0.5),
    'subtok_cov_eq_1': share(lambda r: r['vis']['subtok_cov'] == 1.0),
    'callgraph_whole_name_in_input': round(float(np.mean([r['vis_cg']['whole_in_input'] for r in tv if 'vis_cg' in r])), 4),
}
for lab, cond in (('whole_name_visible', lambda r: r['vis']['whole_in_input']), ('not_visible', lambda r: not r['vis']['whole_in_input']),
                  ('digest_only_visible', lambda r: r['vis']['whole_in_digest'] and not r['vis']['whole_in_body'])):
    sub = [r for r in tv if cond(r)]
    REPORT['name_in_input'][f'F1_{lab}'] = {'n': len(sub), **{h: round(float(np.mean([r[h]['f1'] for r in sub])), 4) for h in ('A', 'R', 'routed')},
                                            'A_em': round(float(np.mean([r['A']['em'] for r in sub])), 4), 'R_em': round(float(np.mean([r['R']['em'] for r in sub])), 4)}
# seen-EM hits: share with name visible in input
hits = [r for r in tv if r['R']['em'] == 1.0]
REPORT['name_in_input']['share_of_R_EM_hits_with_whole_name_visible'] = round(float(np.mean([r['vis']['whole_in_input'] for r in hits])), 4)
hitsA = [r for r in tv if r['A']['em'] == 1.0]
REPORT['name_in_input']['share_of_A_EM_hits_with_whole_name_visible'] = round(float(np.mean([r['vis']['whole_in_input'] for r in hitsA])), 4)
REPORT['name_in_input']['A_em_excluding_visible'] = round(float(np.mean([r['A']['em'] for r in tv if not r['vis']['whole_in_input']])), 4)
log('name in input', REPORT['name_in_input'])
dt = [r for r in tv if r.get('dup_train')]
REPORT['ghidra_text_dedup'].update({'test_rows_body_identical_to_train': len(dt), 'share': round(len(dt) / len(tv), 4),
                                    'test_rows_body_duplicated_within_test': round(float(np.mean([within_test[r['h']] > 1 for r in tv])), 4),
                                    'F1_on_train_dup_rows': {h: round(float(np.mean([r[h]['f1'] for r in dt])), 4) for h in ('A', 'R', 'routed')} if dt else None,
                                    'F1_on_non_dup_rows': {h: round(float(np.mean([r[h]['f1'] for r in tv if not r.get('dup_train')])), 4) for h in ('A', 'R', 'routed')},
                                    'dup_rows_by_regime': dict(collections.Counter(r['regime'] for r in dt)),
                                    'dup_rows_seen_share': round(float(np.mean([r['cat'] == 'seen' for r in dt])), 4) if dt else None})
log('ghidra dedup', REPORT['ghidra_text_dedup'])

# ----------------------------------------------------------------------------- linker-visible names + stripped-ness (sampled ELF check)
log('ELF checks (sampled)')
byb = collections.defaultdict(list)
for k in keys:
    if k[0] == 'test': byb[k[1]].append(k[2])
sb = random.Random(1).sample(sorted(byb), min(60, len(byb)))
elf = {'binaries_checked': 0, 'binaries_with_symtab': 0, 'binaries_missing_file': 0, 'test_fns_checked': 0, 'test_fns_in_dynsym': 0, 'dynsym_funcs_total': 0}
for b in sb:
    f = f'{WS}/data/stripped_v2/{b}'
    if not os.path.exists(f): elf['binaries_missing_file'] += 1; continue
    elf['binaries_checked'] += 1
    secs = subprocess.run(['readelf', '-S', '-W', f], capture_output=True, text=True).stdout
    if '.symtab' in secs: elf['binaries_with_symtab'] += 1
    dyn = subprocess.run(['readelf', '--dyn-syms', '-W', f], capture_output=True, text=True).stdout
    dyn_addrs = set()
    for line in dyn.splitlines():
        p = line.split()
        if len(p) >= 8 and p[3] == 'FUNC' and p[1] != '0' * 16:
            try: dyn_addrs.add(int(p[1], 16))
            except ValueError: pass
    elf['dynsym_funcs_total'] += len(dyn_addrs)
    for a in byb[b]:
        elf['test_fns_checked'] += 1
        if int(a, 16) in dyn_addrs: elf['test_fns_in_dynsym'] += 1
REPORT['elf_checks'] = elf; log('elf', elf)

# ----------------------------------------------------------------------------- baselines as stored (SymGen/BLens JSON) for cross-reading
try:
    sg = json.load(open(f'{WS}/results/score_symgen_full_modctx_dm.json'))
    REPORT['baselines_stored'] = {'joined': sg.get('joined'), 'SymGen_all': sg['strata']['all'].get('SymGen'), 'BLens_all': sg['strata']['all'].get('BLens'),
                                  'SymGen_FT': sg['strata'].get('FT', {}).get('SymGen'), 'SymGen_NCT': sg['strata'].get('NCT', {}).get('SymGen')}
except Exception as e:
    REPORT['baselines_stored'] = {'error': str(e)}
log('baselines stored', REPORT['baselines_stored'])

# ----------------------------------------------------------------------------- Punstrip system: own scorer + name-in-input
log('Punstrip checks')
try:
    prow = list(csv.DictReader(open(f'{PUN}/results/system/system_preds.tsv'), delimiter='\t'))
    pt_rows = [x for x in prow if x['tier'] == 'test']
    demangle([x['true'] for x in pt_rows] + [x['pred'] for x in pt_rows] + [x['predA'] for x in pt_rows] + [x['predR'] for x in pt_rows])
    def pkg_of(x): return x['binpath'].split('/dbg_elf_bins/')[1].split('/')[0]
    res = {}
    for h in ('pred', 'predA', 'predR'):
        f = [my_prf(canon(x[h]), canon(x['true']))[2] for x in pt_rows]
        pk_ = collections.defaultdict(list)
        for x, v in zip(pt_rows, f): pk_[pkg_of(x)].append(v)
        res[h] = {'micro': round(float(np.mean(f)), 4), 'macro_pkg': round(float(np.mean([np.mean(v) for v in pk_.values()])), 4), 'n': len(f), 'pkgs': len(pk_)}
    res['head_share_R'] = round(float(np.mean([x['head'] == 'R' for x in pt_rows])), 4)
    res['dynsym_visible_share'] = round(float(np.mean([x['dynsym_visible'] == '1' for x in pt_rows])), 4)
    res['name_seen_share'] = round(float(np.mean([x['name_seen'] == '1' for x in pt_rows])), 4)
    # name-in-input on Punstrip test inputs (address-context build used by the system)
    pin = {}
    for l in open(f'{PUN}/data_ctx/test.jsonl'):
        r = json.loads(l); pin[(r['binary'], r['addr'])] = r['code']
    vis = [canon(x['true']).lower() in pin[(x['binary'], x['addr'])].lower() for x in pt_rows if (x['binary'], x['addr']) in pin and len(canon(x['true'])) >= 4]
    res['whole_name_in_input'] = round(float(np.mean(vis)), 4); res['n_with_input'] = len(vis)
    # Punstrip masking: ALL occurrences masked -> count rows whose input still contains the raw true name token
    raw_vis = [x['true'].lower() in pin[(x['binary'], x['addr'])].lower() for x in pt_rows if (x['binary'], x['addr']) in pin and len(x['true']) >= 4]
    res['raw_true_name_in_input'] = round(float(np.mean(raw_vis)), 4)
    REPORT['punstrip'] = res
except Exception as e:
    REPORT['punstrip'] = {'error': repr(e)}
log('punstrip', REPORT['punstrip'])

json.dump(REPORT, open(OUT, 'w'), indent=1, default=str)
log('EFFECT: audit_paper_numbers written', OUT)
