#!/usr/bin/env python3
"""Per-function SymGen-34B and BLens scores on the LineageBench test tier (same loading, canonicalisation and scorer as
final_system_tables.py), joined to the caller/callee system's canonical per-function records, so package-level tables
by name category / transfer setting can be computed for every system.
Output: results/ctx_layout/baseline_fn_dump.tsv (key, symgen_f1, symgen_em, blens_f1, blens_em). CPU."""
import csv, glob, json, os, pickle, re, subprocess, collections
WS = '/project/hz79/_shared/cs785/dh2'
def my_split(name):
    n = name.replace(' ', '').strip('_.'); n = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', n); n = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', n)
    return [t.lower() for t in re.split(r'[_.\-]+', n) if t]
def prf(pred, true):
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
def sg_clean(p):
    p = p.replace('</s>', '').strip(); p = re.sub(r'^The predicted function name is\s*', '', p).strip(); return p.split()[0] if p else ''
sg = {}
for mp in sorted(glob.glob(f'{WS}/symgen_v2/fulltest_shards/meta_*.json')):
    k_ = os.path.basename(mp)[5:-5]; pp = f'{WS}/symgen_v2/results_fulltest/shard_{k_}/predicted_function_name.json'
    if not os.path.exists(pp): continue
    for m, p in zip(json.load(open(mp)), json.load(open(pp))):
        if p['ground_truth'] != m['gt_name']: continue
        sg[(m['binary'], int(m['addr'], 16))] = sg_clean(p['predicted_name'])
blens = {}
logf = sorted(glob.glob(f'{WS}/blens_ours_v2/xp/ours-v2/LORD-inference-logs-test-*.txt'), key=os.path.getmtime)[-1]
lines = open(logf, errors='ignore').read().splitlines(); pairs = [(l[8:].strip(), lines[i + 1][8:].strip()) for i, l in enumerate(lines) if l.startswith('target: ') and i + 1 < len(lines) and lines[i + 1].startswith('output: ')]
testp = pickle.load(open(f'{WS}/blens_ours_v2/xflBlensXProjectData', 'rb'))[2]
for (t, o), e in zip(pairs, testp):
    b = os.path.basename(e[0]); b = b[:-9] if b.endswith('_stripped') else b; blens[(b, int(e[1]))] = o
rows = [r for r in csv.DictReader(open(f'{WS}/results/ctx_layout/final_tables_cg_dump.json_fnrecords.tsv'), delimiter='\t') if r['tier'] == 'test']
demangle([v for v in sg.values()] + [v for v in blens.values()])
n = 0
with open(f'{WS}/results/ctx_layout/baseline_fn_dump.tsv', 'w') as fh:
    fh.write('binary\tentry_addr\tsymgen_f1\tsymgen_em\tblens_f1\tblens_em\n')
    for r in rows:
        k = (r['binary'], int(r['entry_addr'], 16))
        if k not in sg or k not in blens: continue
        ct = r['canon_true']; a, b = canon(sg[k]), canon(blens[k])
        fh.write(f"{r['binary']}\t{r['entry_addr']}\t{prf(a, ct):.4f}\t{int(a == ct)}\t{prf(b, ct):.4f}\t{int(b == ct)}\n"); n += 1
print('EFFECT: baseline_fn_dump rows', n, 'of', len(rows), flush=True)
