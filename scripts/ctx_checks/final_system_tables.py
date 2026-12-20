#!/usr/bin/env python3
"""Every LineageBench number the paper reports for one single-backbone system, from raw prediction files.
Env: R_DIR (kNN dir with preds.tsv, train/val/test_emb.pt), A_PREDS (generation head val_test_preds.tsv), IN_DIR (jsonl dir the
embeddings were computed on: train/val/test.jsonl with key/binary/addr/name/code), OUT (json path), TAG.
Sections: table1, bootstrap_pkg, strata (category), cross (setting x category), router, selective (5 seeds), compiler, case_binaries,
examples (Table 2 rows), running_example_candidates, evidence_strata, misc. CPU."""
import csv, json, os, re, sys, glob, pickle, subprocess, collections, random, time
import numpy as np, torch
WS = '/project/hz79/_shared/cs785/dh2'
R_DIR = os.environ['R_DIR']; A_PREDS = os.environ['A_PREDS']; IN_DIR = os.environ['IN_DIR']; OUT = os.environ['OUT']; TAG = os.environ.get('TAG', 'sys')
T0 = time.time(); REP = {'tag': TAG, 'R_DIR': R_DIR, 'A_PREDS': A_PREDS, 'IN_DIR': IN_DIR}
def log(*a): print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)
def r4(x): return round(float(x), 4)

def my_split(name):
    n = name.replace(' ', '').strip('_.'); n = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', n); n = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', n)
    return [t.lower() for t in re.split(r'[_.\-]+', n) if t]
def prf(pred, true):
    p, t = my_split(pred) if pred else [], my_split(true)
    if not p and not t: return 1.0, 1.0, 1.0
    if not p or not t: return 0.0, 0.0, 0.0
    pc, tc = collections.Counter(p), collections.Counter(t); tp = sum(min(pc[k], tc[k]) for k in pc)
    if not tp: return 0.0, 0.0, 0.0
    pr, rc = tp / len(p), tp / len(t); return pr, rc, 2 * pr * rc / (pr + rc)
_D = {}
def demangle(names):
    todo = sorted({n for n in names if n and n.startswith('_Z') and n not in _D})
    for i in range(0, len(todo), 5000):
        ch = todo[i:i + 5000]; r = subprocess.run(['c++filt'], input='\n'.join(ch), capture_output=True, text=True); _D.update(dict(zip(ch, r.stdout.splitlines())))
def canon(n):
    n = _D.get(n, n); n = re.sub(r'\(.*\)$', '', n); n = re.sub(r'<[^<>]*>', '', n); n = re.sub(r'<[^<>]*>', '', n)
    parts = n.split('::')[-2:] if '::' in n else [n]; return '_'.join(p for p in parts if p)

# ---------------------------------------------------------------- load
proto = {}
for tier in ('val', 'test'):
    for l in open(f'{WS}/results/baseline_protocol_v2/{tier}.jsonl'):
        r = json.loads(l); proto[(tier, r['binary'], r['entry_addr'])] = r
train_names = [json.loads(l)['name'] for l in open(f'{WS}/results/baseline_protocol_v2/train.jsonl')]
def load_preds(path):
    d = {}
    for x in csv.DictReader(open(path), delimiter='\t'):
        if x['tier'] in ('val', 'test'): d[(x['tier'], x['binary'], x['entry_addr'])] = (x['pred'], float(x['conf']))
    return d
R = load_preds(f'{R_DIR}/preds.tsv'); A = load_preds(A_PREDS)
keys = sorted(set(R) & set(A) & set(proto)); val = [k for k in keys if k[0] == 'val']; test = [k for k in keys if k[0] == 'test']
demangle(train_names + [proto[k]['name'] for k in keys] + [R[k][0] for k in keys] + [A[k][0] for k in keys])
train_canon = {canon(n) for n in train_names}; train_sub = set()
for c in train_canon: train_sub.update(my_split(c))
CT = {k: canon(proto[k]['name']) for k in keys}
def cat(k):
    ct = CT[k]
    return 'seen' if ct in train_canon else ('novel-known' if all(t in train_sub for t in my_split(ct)) else 'novel-OOV')
CAT = {k: cat(k) for k in keys}; PKG = {k: proto[k]['package'] for k in keys}; REG = {k: proto[k]['regime'] for k in keys}
S = {}  # per head per key: (p, r, f1, em)
for nm, H in (('R', R), ('A', A)):
    S[nm] = {}
    for k in keys:
        cp = canon(H[k][0]); p, r_, f = prf(cp, CT[k]); S[nm][k] = (p, r_, f, 1.0 if cp == CT[k] else 0.0)
log('scored', len(keys), 'val', len(val), 'test', len(test))
REP['counts'] = {'joined': len(keys), 'test': len(test), 'val': len(val), 'test_novel_share': r4(np.mean([CAT[k] != 'seen' for k in test]))}

# ---------------------------------------------------------------- margins from embeddings (index provenance check)
Etr = torch.nn.functional.normalize(torch.load(f'{R_DIR}/train_emb.pt', weights_only=True).float(), dim=1)
train_rows = [json.loads(l) for l in open(f'{IN_DIR}/train.jsonl')]
assert Etr.shape[0] == len(train_rows), (Etr.shape, len(train_rows))
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
M, S1, TOP = {}, {}, {}
for tier in ('val', 'test'):
    rows = [json.loads(l) for l in open(f'{IN_DIR}/{tier}.jsonl')]; E = torch.nn.functional.normalize(torch.load(f'{R_DIR}/{tier}_emb.pt', weights_only=True).float(), dim=1)
    assert E.shape[0] == len(rows)
    for i in range(0, E.shape[0], 2048):
        v, ix = (E[i:i + 2048] @ Etr.T).topk(2, dim=1)
        for j in range(v.shape[0]):
            r = rows[i + j]; k = (tier, r['binary'], r['addr']); M[k] = float(v[j, 0] - v[j, 1]); S1[k] = float(v[j, 0]); TOP[k] = train_rows[int(ix[j, 0])]['name']
REP['knn_provenance'] = {'index_rows': int(Etr.shape[0]), 'top1_matches_stored_pred': r4(np.mean([TOP[k] == R[k][0] for k in keys if k in TOP])),
                         'index_binaries_in_valtest': len({r['binary'] for r in train_rows} & {k[1] for k in keys})}
log('margins', REP['knn_provenance'])

# ---------------------------------------------------------------- router + regressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
X = {k: [R[k][1], M[k], A[k][1], R[k][1] - A[k][1]] for k in keys}
fR = {k: S['R'][k][2] for k in keys}; fA = {k: S['A'][k][2] for k in keys}
Xv = np.array([X[k] for k in val]); Xt = np.array([X[k] for k in test])
yv = np.array([1 if fR[k] >= fA[k] else 0 for k in val]); wv = np.abs(np.array([fR[k] - fA[k] for k in val])) + 1e-3
sc = StandardScaler().fit(Xv)
def fit_mlp(seed, Xv_=None, Xt_=None):
    Xv_ = Xv if Xv_ is None else Xv_; Xt_ = Xt if Xt_ is None else Xt_
    sc_ = StandardScaler().fit(Xv_); rng = np.random.default_rng(seed); idx = rng.choice(len(val), size=min(len(val) * 3, 60000), p=wv / wv.sum())
    m = MLPClassifier((64, 32), max_iter=800, early_stopping=True, random_state=seed).fit(sc_.transform(Xv_[idx]), yv[idx])
    return m.predict(sc_.transform(Xv_)).astype(bool), m.predict(sc_.transform(Xt_)).astype(bool), sc_
uv, ut, _ = fit_mlp(42)
USE = {k: u for k, u in zip(val, uv)}; USE.update({k: u for k, u in zip(test, ut)})
S['routed'] = {k: (S['R'][k] if USE[k] else S['A'][k]) for k in keys}
S['oracle'] = {k: (S['R'][k] if fR[k] >= fA[k] else S['A'][k]) for k in keys}
# ---------------------------------------------------------------- per-function canonical records (novelty analyses run locally on this dump)
with open(f'{OUT}_fnrecords.tsv', 'w') as fh:
    fh.write('tier\tbinary\tentry_addr\tpackage\tsetting\tcategory\tcanon_true\ts1\tmargin\tc_gen\tf1_R\tem_R\tf1_A\tem_A\tuse_R\n')
    for k in keys:
        fh.write('\t'.join(map(str, [k[0], k[1], k[2], PKG[k], REG[k], CAT[k], CT[k], R[k][1], M[k], A[k][1], S['R'][k][2], int(S['R'][k][3]), S['A'][k][2], int(S['A'][k][3]), int(USE[k])])) + '\n')
log('fnrecords written', f'{OUT}_fnrecords.tsv')
if os.environ.get('DUMP_ONLY'): sys.exit(0)

def table(H, ks, label=None):
    v = [H[k] for k in ks]
    pk = collections.defaultdict(list)
    for k in ks: pk[PKG[k]].append(H[k][2])
    out = {'n': len(ks), 'p_fn': r4(np.mean([x[0] for x in v])), 'r_fn': r4(np.mean([x[1] for x in v])), 'f1_fn': r4(np.mean([x[2] for x in v])), 'em': r4(np.mean([x[3] for x in v])),
           'f1_pkg': r4(np.mean([np.mean(x) for x in pk.values()])), 'n_pkgs': len(pk)}
    for reg in ('FT', 'NCT'):
        s = [k for k in ks if REG[k] == reg]; pk2 = collections.defaultdict(list)
        for k in s: pk2[PKG[k]].append(H[k][2])
        out[f'{reg}_fn'] = r4(np.mean([H[k][2] for k in s])); out[f'{reg}_pkg'] = r4(np.mean([np.mean(x) for x in pk2.values()])); out[f'{reg}_em'] = r4(np.mean([H[k][3] for k in s]))
    for c in ('seen', 'novel-known', 'novel-OOV'):
        s = [k for k in ks if CAT[k] == c]; out[f'{c}_f1'] = r4(np.mean([H[k][2] for k in s])); out[f'{c}_em'] = r4(np.mean([H[k][3] for k in s])); out[f'{c}_n'] = len(s)
    s = [k for k in ks if CAT[k] != 'seen']; out['novel_f1'] = r4(np.mean([H[k][2] for k in s])); out['novel_em'] = r4(np.mean([H[k][3] for k in s]))
    if label: log(f'TABLE {label:10s} fn {out["f1_fn"]} pkg {out["f1_pkg"]} EM {out["em"]} FT {out["FT_fn"]}/{out["FT_pkg"]} RST {out["NCT_fn"]}/{out["NCT_pkg"]} seen {out["seen_f1"]}/{out["seen_em"]} nk {out["novel-known_f1"]} oov {out["novel-OOV_f1"]}')
    return out
REP['table1'] = {h: table(S[h], test, h) for h in ('A', 'R', 'routed', 'oracle')}
REP['table1']['val'] = {h: {'f1_fn': r4(np.mean([S[h][k][2] for k in val]))} for h in ('A', 'R', 'routed', 'oracle')}
REP['router'] = {'route_R_test': r4(ut.mean()), 'route_R_val': r4(uv.mean()), 'disagree_test': r4(np.mean([fR[k] != fA[k] for k in test]))}
# route share by category / setting
REP['router']['route_R_by_cat'] = {c: r4(np.mean([USE[k] for k in test if CAT[k] == c])) for c in ('seen', 'novel-known', 'novel-OOV')}
REP['router']['route_R_by_setting'] = {c: r4(np.mean([USE[k] for k in test if REG[k] == c])) for c in ('FT', 'NCT')}

# ---------------------------------------------------------------- baselines on common keys
def sg_clean(p):
    p = p.replace('</s>', '').strip(); p = re.sub(r'^The predicted function name is\s*', '', p).strip(); return p.split()[0] if p else ''
sg = {}
for mp in sorted(glob.glob(f'{WS}/symgen_v2/fulltest_shards/meta_*.json')):
    k_ = os.path.basename(mp)[5:-5]; pp = f'{WS}/symgen_v2/results_fulltest/shard_{k_}/predicted_function_name.json'
    if not os.path.exists(pp): continue
    for m, p in zip(json.load(open(mp)), json.load(open(pp))):
        if p['ground_truth'] != m['gt_name']: continue
        sg[('test', m['binary'], int(m['addr'], 16))] = sg_clean(p['predicted_name'])
blens = {}
try:
    logf = sorted(glob.glob(f'{WS}/blens_ours_v2/xp/ours-v2/LORD-inference-logs-test-*.txt'), key=os.path.getmtime)[-1]
    lines = open(logf, errors='ignore').read().splitlines(); pairs = [(l[8:].strip(), lines[i + 1][8:].strip()) for i, l in enumerate(lines) if l.startswith('target: ') and i + 1 < len(lines) and lines[i + 1].startswith('output: ')]
    testp = pickle.load(open(f'{WS}/blens_ours_v2/xflBlensXProjectData', 'rb'))[2]
    for (t, o), e in zip(pairs, testp):
        b = os.path.basename(e[0]); b = b[:-9] if b.endswith('_stripped') else b; blens[('test', b, int(e[1]))] = o
except Exception as e:
    REP['blens_error'] = repr(e)
def ik(k): return ('test', k[1], int(k[2], 16))
common = [k for k in test if ik(k) in sg and (not blens or ik(k) in blens)]
demangle([sg[ik(k)] for k in common] + [blens.get(ik(k), '') for k in common])
for nm, src in (('SymGen', sg), ('BLens', blens)):
    if not src: continue
    S[nm] = {}
    for k in common:
        cp = canon(src[ik(k)]); p, r_, f = prf(cp, CT[k]); S[nm][k] = (p, r_, f, 1.0 if cp == CT[k] else 0.0)
REP['common_keys'] = len(common)
REP['table1_common'] = {h: table(S[h], common, h + '@common') for h in S}
# bootstraps (package-level, 10k)
def pm(H, ks):
    d = collections.defaultdict(list)
    for k in ks: d[PKG[k]].append(H[k][2])
    return {p: float(np.mean(v)) for p, v in d.items()}
rb = random.Random(0); REP['bootstrap_pkg'] = {}
PMc = {h: pm(S[h], common) for h in S}; pk = sorted(PMc['routed'])
for a, b in (('routed', 'SymGen'), ('routed', 'BLens'), ('routed', 'A'), ('routed', 'R')):
    if a not in PMc or b not in PMc: continue
    d = [PMc[a][p] - PMc[b][p] for p in pk]; bs = sorted(sum(rb.choice(d) for _ in d) / len(d) for _ in range(10000))
    REP['bootstrap_pkg'][f'{a} - {b}'] = {'delta': r4(np.mean(d)), 'ci95': [r4(bs[250]), r4(bs[9749])]}
log('bootstrap', REP['bootstrap_pkg'])
# seen-name EM claim
seen = [k for k in common if CAT[k] == 'seen']
REP['seen_em'] = {h: r4(np.mean([S[h][k][3] for k in seen])) for h in S if h in ('R', 'A', 'SymGen', 'BLens')}

# ---------------------------------------------------------------- cross table
REP['cross'] = {}
for reg in ('FT', 'NCT'):
    for c in ('seen', 'novel-known', 'novel-OOV'):
        ks = [k for k in test if REG[k] == reg and CAT[k] == c]
        REP['cross'][f'{reg}|{c}'] = {'n': len(ks), **{h: r4(np.mean([S[h][k][2] for k in ks])) for h in ('R', 'A', 'routed')}, 'to_R': r4(np.mean([USE[k] for k in ks]))}

# ---------------------------------------------------------------- router variants
REP['router_variants'] = {}
def sysf1(use_t):
    f = np.array([fR[k] if u else fA[k] for k, u in zip(test, use_t)]); pkd = collections.defaultdict(list)
    for k, x in zip(test, f): pkd[PKG[k]].append(x)
    return r4(f.mean()), r4(np.mean([np.mean(v) for v in pkd.values()])), r4(np.mean(use_t))
seeds = []
for sd in (42, 43, 44, 45, 46):
    _, u, _ = fit_mlp(sd); seeds.append(sysf1(u))
REP['router_variants']['mlp_seeds'] = seeds; REP['router_variants']['mlp_mean_fn'] = r4(np.mean([s[0] for s in seeds])); REP['router_variants']['mlp_mean_pkg'] = r4(np.mean([s[1] for s in seeds]))
gbt = GradientBoostingClassifier(random_state=42).fit(sc.transform(Xv), yv, sample_weight=wv); REP['router_variants']['gbt'] = sysf1(gbt.predict(sc.transform(Xt)).astype(bool))
lr = LogisticRegression(max_iter=2000).fit(sc.transform(Xv), yv, sample_weight=wv); REP['router_variants']['logistic'] = sysf1(lr.predict(sc.transform(Xt)).astype(bool))
unw = MLPClassifier((64, 32), max_iter=800, early_stopping=True, random_state=42).fit(sc.transform(Xv), yv); REP['router_variants']['mlp_unweighted'] = sysf1(unw.predict(sc.transform(Xt)).astype(bool))
Xv2 = Xv[:, 2:3]; Xt2 = Xt[:, 2:3]; _, u2, _ = fit_mlp(42, Xv2, Xt2); REP['router_variants']['no_sim_features(conf only)'] = sysf1(u2)
# oracle seen flag as extra feature
Xv3 = np.hstack([Xv, np.array([[1.0 if CAT[k] == 'seen' else 0.0] for k in val])]); Xt3 = np.hstack([Xt, np.array([[1.0 if CAT[k] == 'seen' else 0.0] for k in test])])
_, u3, _ = fit_mlp(42, Xv3, Xt3); REP['router_variants']['with_true_seen_flag'] = sysf1(u3)
REP['router_variants']['regime_rule(RST->R)'] = sysf1(np.array([REG[k] == 'NCT' for k in test]))
REP['router_variants']['sim_threshold_0.95'] = sysf1(np.array([R[k][1] >= 0.95 for k in test]))
log('router variants', REP['router_variants'])

# ---------------------------------------------------------------- selective prediction (5 seeds)
sel_runs = []; ft_main = None; pt_main = None
for sd in (42, 43, 44, 45, 46):
    uv_, ut_, sc_ = fit_mlp(sd)
    fv = np.array([fR[k] if u else fA[k] for k, u in zip(val, uv_)]); ft = np.array([fR[k] if u else fA[k] for k, u in zip(test, ut_)])
    reg = MLPRegressor((64, 32), max_iter=800, early_stopping=True, random_state=sd).fit(np.hstack([sc_.transform(Xv), uv_[:, None]]), fv)
    pt = reg.predict(np.hstack([sc_.transform(Xt), ut_[:, None]])); order = np.argsort(-pt)
    run = {f'F1@{int(c*100)}': r4(ft[order[:max(1, int(round(c * len(test))))]].mean()) for c in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)}
    bins = np.clip((pt * 10).astype(int), 0, 9); run['ECE'] = r4(sum((bins == b).mean() * abs(pt[bins == b].mean() - ft[bins == b].mean()) for b in range(10) if (bins == b).sum()))
    run['corr'] = r4(np.corrcoef(pt, ft)[0, 1]); sel_runs.append(run)
    if sd == 42: ft_main, pt_main, ut_main = ft, pt, ut_
REP['selective'] = {'runs': sel_runs, **{key: {'mean': r4(np.mean([r[key] for r in sel_runs])), 'min': min(r[key] for r in sel_runs), 'max': max(r[key] for r in sel_runs)} for key in sel_runs[0]}}
log('selective', {k: v for k, v in REP['selective'].items() if k != 'runs'})

# ---------------------------------------------------------------- compiler breakdown + case binaries (seed-42 system, quality from seed-42 regressor)
Q = {k: float(q) for k, q in zip(test, pt_main)}; USE42 = {k: bool(u) for k, u in zip(test, ut_main)}
S42 = {k: (S['R'][k] if USE42[k] else S['A'][k]) for k in test}
def comp(k): return 'clang' if 'clang' in k[1] else 'gcc'
REP['compiler'] = {}
for c in ('gcc', 'clang'):
    ks = [k for k in test if comp(k) == c]; pkd = collections.defaultdict(list)
    for k in ks: pkd[PKG[k]].append(S42[k][2])
    REP['compiler'][c] = {'n': len(ks), 'binaries': len({k[1] for k in ks}), 'routed_fn': r4(np.mean([S42[k][2] for k in ks])), 'R_fn': r4(np.mean([S['R'][k][2] for k in ks])), 'A_fn': r4(np.mean([S['A'][k][2] for k in ks])),
                          'FT_fn': r4(np.mean([S42[k][2] for k in ks if REG[k] == 'FT'])), 'NCT_fn': r4(np.mean([S42[k][2] for k in ks if REG[k] == 'NCT']))}
paired = {p for p in {PKG[k] for k in test if comp(k) == 'clang'} if any(PKG[k] == p and comp(k) == 'gcc' for k in test)}
REP['compiler']['paired_pkgs'] = sorted(paired)
for c in ('gcc', 'clang'):
    ks = [k for k in test if comp(k) == c and PKG[k] in paired]; pkd = collections.defaultdict(list)
    for k in ks: pkd[PKG[k]].append(S42[k][2])
    REP['compiler'][f'paired_{c}'] = {'n': len(ks), 'routed_fn': r4(np.mean([S42[k][2] for k in ks])), 'routed_pkg': r4(np.mean([np.mean(v) for v in pkd.values()])), 'R_fn': r4(np.mean([S['R'][k][2] for k in ks])), 'A_fn': r4(np.mean([S['A'][k][2] for k in ks])),
                                      'per_pkg': {p: r4(np.mean(v)) for p, v in pkd.items()}}
for p in ('nginx118',):
    for c in ('gcc', 'clang'):
        ks = [k for k in test if PKG[k] == p and comp(k) == c]
        if ks: REP['compiler'][f'{p}_{c}'] = {'R_fn': r4(np.mean([S['R'][k][2] for k in ks])), 'A_fn': r4(np.mean([S['A'][k][2] for k in ks])), 'routed_fn': r4(np.mean([S42[k][2] for k in ks]))}
log('compiler', {k: v for k, v in REP['compiler'].items() if k in ('gcc', 'clang', 'paired_gcc', 'paired_clang')})
REP['case_binaries'] = {}
for b in ('cvs_cvs_O0', 'lighttpd_lighttpd_O2', 'nginx118_nginx118_O2'):
    ks = [k for k in test if k[1] == b]
    if not ks: continue
    order = sorted(ks, key=lambda k: -Q[k]); rec = {'n': len(ks), 'setting': REG[ks[0]], 'seen_share': r4(np.mean([CAT[k] == 'seen' for k in ks])), 'to_R': r4(np.mean([USE42[k] for k in ks])),
                                                   'F1': r4(np.mean([S42[k][2] for k in ks])), 'EM': r4(np.mean([S42[k][3] for k in ks]))}
    for c in (0.1, 0.2, 0.5):
        top = order[:max(1, int(round(c * len(ks))))]; rec[f'F1@{int(c*100)}'] = r4(np.mean([S42[k][2] for k in top])); rec[f'EM@{int(c*100)}'] = r4(np.mean([S42[k][3] for k in top]))
    REP['case_binaries'][b] = rec
log('case binaries', REP['case_binaries'])

# ---------------------------------------------------------------- example table rows + running-example candidates
WANT = [('tm_year_str', 'tar'), ('makedirs', 'patch'), ('juliandayFunc', 'fossil'), ('json_object_size', 'jansson'), ('sodium_crit_enter', 'libsodium'),
        ('ssl_server_hello_is_hrr', 'mbedtls'), ('free_query', 'mutt'), ('mbedtls_des3_set3key_enc', 'mbedtls'), ('__ham_metagroup_log', 'bdb')]
byname = collections.defaultdict(list)
for k in test: byname[(CT[k], PKG[k])].append(k)
REP['examples'] = []
for nm, pk_ in WANT:
    ks = sorted(byname.get((nm, pk_), []))
    if not ks: REP['examples'].append({'name': nm, 'pkg': pk_, 'missing': True}); continue
    k = ks[0]
    REP['examples'].append({'name': nm, 'pkg': pk_, 'key': list(k), 'setting': REG[k], 'cat': CAT[k], 'R_pred': R[k][0], 's1': r4(R[k][1]), 'R_ok': S['R'][k][3] == 1.0, 'G_pred': A[k][0], 'c': r4(A[k][1]), 'G_ok': S['A'][k][3] == 1.0, 'routed_R': USE42[k], 'q': r4(Q[k]),
                            'alternatives': [{'key': list(x), 'R_ok': S['R'][x][3] == 1.0, 'G_ok': S['A'][x][3] == 1.0} for x in ks[1:6]]})
# running-example candidates: FT, novel, G exact, R wrong, non-empty context, short body
inp = {}
for l in open(f'{IN_DIR}/test.jsonl'):
    r = json.loads(l); inp[('test', r['binary'], r['addr'])] = r['code']
PFX = re.compile(r'^/\* (?:module|call) context: ?(.*?) \*/\s*', re.S)
cands = []
for k in test:
    if REG[k] != 'FT' or CAT[k] == 'seen' or S['A'][k][3] != 1.0 or S['R'][k][3] == 1.0: continue
    code = inp.get(k, ''); m = PFX.match(code); dig = m.group(1).strip() if m else ''; body = code[m.end():] if m else code
    if not dig or len(body) > 520 or len(body) < 80: continue
    toks = set(dig.split()); hit = [t for t in my_split(CT[k]) if t in toks]
    if not hit: continue
    cands.append({'key': list(k), 'name': CT[k], 'pkg': PKG[k], 'digest': dig[:300], 'body': body[:520], 'R_pred': R[k][0], 's1': r4(R[k][1]), 'c': r4(A[k][1]), 'hit_tokens': hit, 'q': r4(Q[k])})
cands.sort(key=lambda x: (-len(x['hit_tokens']), x['pkg'] != 'jansson', len(x['body'])))
REP['running_example_candidates'] = cands[:12]; REP['n_running_candidates'] = len(cands)
log('running candidates', len(cands), [c['name'] for c in cands[:8]])
# evidence stratification on novel names: share of GT sub-tokens present in input (all / none) and G vs SymGen F1
ev = {'all': [], 'none': [], 'n': 0}
for k in common:
    if CAT[k] == 'seen': continue
    code = inp.get(k, '').lower(); toks = [t for t in my_split(CT[k]) if len(t) >= 2]
    if not toks: continue
    pres = [t in code for t in toks]; ev['n'] += 1
    if all(pres): ev['all'].append(k)
    elif not any(pres): ev['none'].append(k)
REP['evidence_strata'] = {'n_novel': ev['n'], 'all_present_share': r4(len(ev['all']) / ev['n']), 'none_present_share': r4(len(ev['none']) / ev['n']),
                          'all_present': {h: r4(np.mean([S[h][k][2] for k in ev['all']])) for h in ('A', 'SymGen') if h in S}, 'none_present': {h: r4(np.mean([S[h][k][2] for k in ev['none']])) for h in ('A', 'SymGen') if h in S}}
log('evidence', REP['evidence_strata'])

# ---------------------------------------------------------------- name visible in input (disclosure paragraph)
vis = {}
for k in test:
    code = inp.get(k)
    if code is None: continue
    m = PFX.match(code); body = code[m.end():] if m else code; ct = CT[k]
    vis[k] = len(ct) >= 4 and ct.lower() in body.lower()
vk = [k for k in test if k in vis]; V = [k for k in vk if vis[k]]; NV = [k for k in vk if not vis[k]]
REP['name_in_input'] = {'share_whole_name_in_body': r4(len(V) / len(vk)), 'n': len(vk),
                        **{f'{h}_f1_visible': r4(np.mean([S[h][k][2] for k in V])) for h in ('A', 'R')}, **{f'{h}_f1_not_visible': r4(np.mean([S[h][k][2] for k in NV])) for h in ('A', 'R')},
                        'routed_f1_visible': r4(np.mean([S42[k][2] for k in V])), 'routed_f1_not_visible': r4(np.mean([S42[k][2] for k in NV])),
                        'share_of_A_EM_hits_visible': r4(np.mean([vis[k] for k in vk if S['A'][k][3] == 1.0])), 'share_of_R_EM_hits_visible': r4(np.mean([vis[k] for k in vk if S['R'][k][3] == 1.0]))}
log('name in input', REP['name_in_input'])
json.dump(REP, open(OUT, 'w'), indent=1, default=str)
log('EFFECT: final_system_tables written', OUT)
