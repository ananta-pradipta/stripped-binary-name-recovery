#!/usr/bin/env python3
"""Audit follow-up (2026-09-28): (a) LineageBench name-in-body breakdown by occurrence kind; (b) 5-seed variance of the
MLP router + quality regressor (system F1, selective F1@5/10/20%, ECE); (c) SymGen-34B and BLens rows re-scored with the
audit's own scorer on the common test keys (settles EM 2.9% vs 3.4%). CPU. Output: results/ctx_layout/audit_followup.json"""
import csv, json, os, re, glob, pickle, subprocess, collections, time, random
import numpy as np
WS = '/project/hz79/_shared/cs785/dh2'
OUT = f'{WS}/results/ctx_layout/audit_followup.json'
T0 = time.time(); REPORT = {}
def log(*a): print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)

def my_split(name):
    n = name.replace(' ', '').strip('_.')
    n = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', n); n = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', n)
    return [t.lower() for t in re.split(r'[_.\-]+', n) if t]
def my_f1(pred, true):
    p, t = my_split(pred) if pred else [], my_split(true)
    if not p and not t: return 1.0
    if not p or not t: return 0.0
    pc, tc = collections.Counter(p), collections.Counter(t); tp = sum(min(pc[k], tc[k]) for k in pc)
    if not tp: return 0.0
    pr, rc = tp / len(p), tp / len(t); return 2 * pr * rc / (pr + rc)
_DEM = {}
def demangle(names):
    todo = sorted({n for n in names if n and n.startswith('_Z') and n not in _DEM})
    for i in range(0, len(todo), 5000):
        ch = todo[i:i + 5000]; r = subprocess.run(['c++filt'], input='\n'.join(ch), capture_output=True, text=True)
        _DEM.update(dict(zip(ch, r.stdout.splitlines())))
def canon(n):
    n = _DEM.get(n, n); n = re.sub(r'\(.*\)$', '', n); n = re.sub(r'<[^<>]*>', '', n); n = re.sub(r'<[^<>]*>', '', n)
    parts = n.split('::')[-2:] if '::' in n else [n]; return '_'.join(p for p in parts if p)

proto = {}
for tier in ('val', 'test'):
    for l in open(f'{WS}/results/baseline_protocol_v2/{tier}.jsonl'):
        r = json.loads(l); proto[(tier, r['binary'], r['entry_addr'])] = r
def load_preds(path):
    d = {}
    for x in csv.DictReader(open(path), delimiter='\t'):
        if x['tier'] in ('val', 'test'): d[(x['tier'], x['binary'], x['entry_addr'])] = (x['pred'], float(x['conf']))
    return d
R = load_preds(f'{WS}/results/c_lmemb_knn/preds.tsv'); A = load_preds(f'{WS}/results/a4_codet5p220m_modctx_dm_v1/val_test_preds.tsv')
keys = sorted(set(R) & set(A) & set(proto)); tkeys = [k for k in keys if k[0] == 'test']
demangle([proto[k]['name'] for k in keys] + [R[k][0] for k in keys] + [A[k][0] for k in keys])
CT = {k: canon(proto[k]['name']) for k in keys}
fR = {k: my_f1(canon(R[k][0]), CT[k]) for k in keys}; fA = {k: my_f1(canon(A[k][0]), CT[k]) for k in keys}
log('scored', len(keys))

# ---------------------------------------------------------------- (a) name-in-body breakdown (LineageBench test inputs)
PFX = re.compile(r'^/\* (?:module|call) context: ?(.*?) \*/\s*', re.S)
kinds = collections.defaultdict(list); ex = collections.defaultdict(list); n_in = 0
for l in open(f'{WS}/results/a4_modctx_dm/test.jsonl'):
    r = json.loads(l); k = ('test', r['binary'], r['addr'])
    if k not in CT: continue
    n_in += 1; ct = CT[k]
    if len(ct) < 4: kinds['name_shorter_than_4'].append(k); continue
    m = PFX.match(r['code']); body = r['code'][m.end():] if m else r['code']
    if not re.search(re.escape(ct), body, re.I): kinds['absent'].append(k); continue
    instr = re.search(r'"[^"\n]*' + re.escape(ct) + r'[^"\n]*"', body, re.I) is not None
    ident = re.search(r'(?<![A-Za-z0-9_])' + re.escape(ct) + r'\s*\(', body) is not None
    exact_tok = re.search(r'(?<![A-Za-z0-9_])' + re.escape(ct) + r'(?![A-Za-z0-9_])', body) is not None
    kind = 'string_literal' if instr else ('identifier_call' if ident else ('whole_token' if exact_tok else 'substring_only'))
    kinds[kind].append(k)
    if len(ex[kind]) < 3:
        mm = re.search(r'.{0,70}' + re.escape(ct) + r'.{0,40}', body, re.I | re.S); ex[kind].append((ct, mm.group(0).replace('\n', ' ')[:140]))
REPORT['lb_name_in_body'] = {'n_test_with_input': n_in}
for kd, ks in kinds.items():
    REPORT['lb_name_in_body'][kd] = {'n': len(ks), 'share': round(len(ks) / n_in, 4), 'A_f1': round(float(np.mean([fA[k] for k in ks])), 4), 'R_f1': round(float(np.mean([fR[k] for k in ks])), 4),
                                     'A_em': round(float(np.mean([canon(A[k][0]) == CT[k] for k in ks])), 4), 'regime_FT_share': round(float(np.mean([proto[k]['regime'] == 'FT' for k in ks])), 4)}
REPORT['lb_name_in_body']['examples'] = {k: v for k, v in ex.items()}
log('name in body', json.dumps(REPORT['lb_name_in_body'], default=str)[:1500])

# ---------------------------------------------------------------- (b) 5-seed router / regressor variance
import torch
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
Etr = torch.nn.functional.normalize(torch.load(f'{WS}/results/c_lmemb_knn/train_emb.pt', weights_only=True).float(), dim=1)
margins = {}
for tier in ('val', 'test'):
    rows_m = [json.loads(l) for l in open(f'{WS}/results/a4_modctx/{tier}.jsonl')]
    E = torch.nn.functional.normalize(torch.load(f'{WS}/results/c_lmemb_knn/{tier}_emb.pt', weights_only=True).float(), dim=1)
    for i in range(0, E.shape[0], 2048):
        v, _ = (E[i:i + 2048] @ Etr.T).topk(2, dim=1)
        for j in range(v.shape[0]):
            r = rows_m[i + j]; margins[(tier, r['binary'], r['addr'])] = float(v[j, 0] - v[j, 1])
log('margins done')
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
val = [k for k in keys if k[0] == 'val']
X = {k: [R[k][1], margins[k], A[k][1], R[k][1] - A[k][1]] for k in keys}
Xv = np.array([X[k] for k in val]); Xt = np.array([X[k] for k in tkeys])
yv = np.array([1 if fR[k] >= fA[k] else 0 for k in val]); wv = np.abs(np.array([fR[k] - fA[k] for k in val])) + 1e-3
sc = StandardScaler().fit(Xv)
pkg_of = {k: proto[k]['package'] for k in tkeys}
runs = []
for seed in (42, 43, 44, 45, 46):
    rng = np.random.default_rng(seed); idx = rng.choice(len(val), size=min(len(val) * 3, 60000), p=wv / wv.sum())
    mlp = MLPClassifier((64, 32), max_iter=800, early_stopping=True, random_state=seed).fit(sc.transform(Xv[idx]), yv[idx])
    uv = mlp.predict(sc.transform(Xv)).astype(bool); ut = mlp.predict(sc.transform(Xt)).astype(bool)
    fv = np.array([fR[k] if u else fA[k] for k, u in zip(val, uv)]); ft = np.array([fR[k] if u else fA[k] for k, u in zip(tkeys, ut)])
    pk = collections.defaultdict(list)
    for k, f in zip(tkeys, ft): pk[pkg_of[k]].append(f)
    reg = MLPRegressor((64, 32), max_iter=800, early_stopping=True, random_state=seed).fit(np.hstack([sc.transform(Xv), uv[:, None]]), fv)
    pt = reg.predict(np.hstack([sc.transform(Xt), ut[:, None]])); order = np.argsort(-pt)
    sel = {f'F1@{int(c*100)}': round(float(ft[order[:max(1, int(round(c * len(tkeys))))]].mean()), 4) for c in (0.05, 0.1, 0.2)}
    bins = np.clip((pt * 10).astype(int), 0, 9); ece = sum((bins == b).mean() * abs(pt[bins == b].mean() - ft[bins == b].mean()) for b in range(10) if (bins == b).sum())
    runs.append({'seed': seed, 'system_fn': round(float(ft.mean()), 4), 'system_pkg': round(float(np.mean([np.mean(v) for v in pk.values()])), 4), 'route_R': round(float(ut.mean()), 4), **sel, 'ECE': round(float(ece), 4)})
    log('seed', runs[-1])
def ms(key): v = [r[key] for r in runs]; return {'mean': round(float(np.mean(v)), 4), 'min': min(v), 'max': max(v)}
REPORT['router_regressor_seeds'] = {'runs': runs, **{key: ms(key) for key in ('system_fn', 'system_pkg', 'F1@5', 'F1@10', 'F1@20', 'ECE')}}

# ---------------------------------------------------------------- (c) SymGen + BLens re-scored on common keys
def sg_clean(p):
    p = p.replace('</s>', '').strip(); p = re.sub(r'^The predicted function name is\s*', '', p).strip(); return p.split()[0] if p else ''
sg = {}
for mp in sorted(glob.glob(f'{WS}/symgen_v2/fulltest_shards/meta_*.json')):
    k_ = os.path.basename(mp)[5:-5]; pp = f'{WS}/symgen_v2/results_fulltest/shard_{k_}/predicted_function_name.json'
    if not os.path.exists(pp): continue
    meta = json.load(open(mp)); preds = json.load(open(pp))
    for m, p in zip(meta, preds):
        if p['ground_truth'] != m['gt_name']: continue
        sg[('test', m['binary'], int(m['addr'], 16))] = sg_clean(p['predicted_name'])
blens = {}
try:
    logf = sorted(glob.glob(f'{WS}/blens_ours_v2/xp/ours-v2/LORD-inference-logs-test-*.txt'), key=os.path.getmtime)[-1]
    lines = open(logf, errors='ignore').read().splitlines(); pairs = []
    for i, l in enumerate(lines):
        if l.startswith('target: ') and i + 1 < len(lines) and lines[i + 1].startswith('output: '): pairs.append((l[8:].strip(), lines[i + 1][8:].strip()))
    testp = pickle.load(open(f'{WS}/blens_ours_v2/xflBlensXProjectData', 'rb'))[2]
    for (t, o), e in zip(pairs, testp):
        b = os.path.basename(e[0]); b = b[:-9] if b.endswith('_stripped') else b
        blens[('test', b, int(e[1]))] = o
except Exception as e:
    REPORT['blens_error'] = repr(e)
def ik(k): return ('test', k[1], int(k[2], 16))
common = [k for k in tkeys if ik(k) in sg and ik(k) in blens] if blens else [k for k in tkeys if ik(k) in sg]
demangle([sg[ik(k)] for k in common] + [blens.get(ik(k), '') for k in common])
def score(pred_fn, ks, label):
    f = {k: my_f1(canon(pred_fn(k)), CT[k]) for k in ks}; em = {k: float(canon(pred_fn(k)) == CT[k]) for k in ks}
    pk = collections.defaultdict(list)
    for k in ks: pk[pkg_of[k]].append(f[k])
    out = {'n': len(ks), 'f1_fn': round(float(np.mean(list(f.values()))), 4), 'f1_pkg': round(float(np.mean([np.mean(v) for v in pk.values()])), 4), 'em': round(float(np.mean(list(em.values()))), 4),
           'em_raw_string_equality': round(float(np.mean([pred_fn(k) == proto[k]['name'] for k in ks])), 4)}
    for reg in ('FT', 'NCT'):
        s = [k for k in ks if proto[k]['regime'] == reg]; pk2 = collections.defaultdict(list)
        for k in s: pk2[pkg_of[k]].append(f[k])
        out[f'{reg}_fn'] = round(float(np.mean([f[k] for k in s])), 4); out[f'{reg}_pkg'] = round(float(np.mean([np.mean(v) for v in pk2.values()])), 4)
    log('BASELINE', label, out); return out
REPORT['baselines_common_keys'] = {'n_common': len(common), 'symgen_rows': len(sg), 'blens_rows': len(blens),
                                   'SymGen-34B': score(lambda k: sg[ik(k)], common, 'SymGen'),
                                   'G (ours)': score(lambda k: A[k][0], common, 'G'), 'R (ours)': score(lambda k: R[k][0], common, 'R')}
if blens:
    REPORT['baselines_common_keys']['BLens'] = score(lambda k: blens[ik(k)], common, 'BLens')
    REPORT['baselines_common_keys']['BLens_empty_output_share'] = round(float(np.mean([blens[ik(k)] == '' for k in common])), 4)
# seen-name EM for SymGen vs R (the 7% vs 81% claim)
train_canon = {canon(json.loads(l)['name']) for l in open(f'{WS}/results/baseline_protocol_v2/train.jsonl')}
seen = [k for k in common if CT[k] in train_canon]
REPORT['seen_name_em'] = {'n_seen': len(seen), 'SymGen_em': round(float(np.mean([canon(sg[ik(k)]) == CT[k] for k in seen])), 4), 'R_em': round(float(np.mean([canon(R[k][0]) == CT[k] for k in seen])), 4),
                          'G_em': round(float(np.mean([canon(A[k][0]) == CT[k] for k in seen])), 4),
                          'SymGen_em_on_R_hits': round(float(np.mean([canon(sg[ik(k)]) == CT[k] for k in seen if canon(R[k][0]) == CT[k]])), 4)}
log('seen-name EM', REPORT['seen_name_em'])
json.dump(REPORT, open(OUT, 'w'), indent=1, default=str)
log('EFFECT: audit_followup written')
