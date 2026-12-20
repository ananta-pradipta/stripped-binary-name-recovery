#!/usr/bin/env python3
"""Study 3: impact of external-call evidence on naming F1 (not only the paradox test).
Uses every trained cell available on the Study-1 split (target ext on/off x neighbour context none/str/call/full; seeds pooled
by function mean when several exist) and reports, per regime (ID / RST / FT) and name category (seen / novel):
  1. cell table and source effects: target-ext effect within each neighbour setting; neighbour effects (full, strings, calls)
     within each target setting; interactions (TE x neighbour)
  2. dose-response: F1 and target-ext effect by number of distinct target imports; by optimisation level / compiler
  3. lexical overlap: does a ground-truth sub-token occur in the target's import names (e.g. xmalloc/malloc, safe_read/read)
     or in the neighbour call tokens? effect split by overlap
  4. per-API: for the 40 most frequent imports in the test tier, effect of visibility on functions calling them, and
     specificity (training IDF) vs effect correlation
  5. wrappers: functions whose body calls exactly one import and is short (<= 15 lines)
Output: results/ccs_ext/impact.json (+ printed summary). CPU."""
import csv, json, math, os, re, sys
from collections import Counter, defaultdict
import numpy as np
W = '/project/hz79/_shared/cs785/dh2'; O = f'{W}/results/ccs_ext'
SEEDS = (42, 123, 7)
CELLS = {('T1', 'cg'): 'T1_cg', ('T0', 'cg'): 'T0_cg', ('T1', 'none'): 'T1_none', ('T0', 'none'): 'T0_none',
         ('T1', 'str'): 'T1_str', ('T0', 'str'): 'T0_str', ('T1', 'call'): 'T1_call', ('T0', 'call'): 'T0_call'}
CTX = re.compile(r'^/\* module context: ?(.*?) \*/\n', re.S)
def split_name(n):
    n = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', n.strip('_')); n = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', n)
    return [t.lower() for t in re.split(r'[_.\-]+', n) if t]
# ---- per-function metadata
meta = {}
for s in ('id', 'test'):
    for l in open(f'{O}/T1_cg/{s}.jsonl'):
        r = json.loads(l); m = CTX.match(r['code']); nb = (m.group(1).split() if m else [])
        body = r['code'][m.end():] if m else r['code']
        meta[(s, r['binary'], r['addr'])] = {'pkg': r['package'], 'name': r['name'], 'seen': bool(r.get('name_seen_in_train')), 'nbr': nb,
                                             'lines': body.count('\n'), 'reg': 'ID' if s == 'id' else ('RST' if r.get('regime') == 'NCT' else 'FT'),
                                             'opt': (re.search(r'_(O[0-3s])$', r['binary']) or [None, '?'])[1], 'cc': 'clang' if '_clang_' in r['binary'] else 'gcc'}
ext = {}
for l in open(f'{O}/row_extcalls.jsonl'):
    r = json.loads(l)
    if r['split'] in ('id', 'test'): ext[(r['split'], r['key'])] = r['ext']
for k, v in meta.items():
    v['ext'] = ext.get((k[0], f'{k[1]}_{k[2]}'), [])
    gt = set(split_name(v['name']))
    ext_toks = set(t for e in v['ext'] for t in split_name(e))
    v['ov_ext'] = bool(gt & ext_toks); v['ov_nbr'] = bool(gt & set(v['nbr']))
# training IDF of imports (document = training function)
df = Counter(); ntr = 0
for l in open(f'{O}/row_extcalls.jsonl'):
    r = json.loads(l)
    if r['split'] == 'train': ntr += 1; df.update(set(r['ext']))
idf = {a: math.log((ntr + 1) / (c + 1)) for a, c in df.items()}
# ---- load cells (function F1 averaged over available seeds)
F = {}
for c, v in CELLS.items():
    acc = defaultdict(list); used = []
    for sd in SEEDS:
        p = f'{W}/results/a4_ccs_{v}_s{sd}_eval/id_test_preds.tsv'
        if not os.path.exists(p): continue
        used.append(sd)
        for r in csv.DictReader(open(p), delimiter='\t'): acc[(r['tier'], r['binary'], r['entry_addr'])].append(float(r['f1_v2']))
    if used: F[c] = ({k: float(np.mean(x)) for k, x in acc.items() if len(x) == len(used)}, used)
print('cells available:', {f'{a}_{b}': s for (a, b), (_, s) in F.items()}, flush=True)
keys = sorted(set.intersection(*[set(d) for d, _ in F.values()]) & set(meta))
REGS = {'ID': lambda k: meta[k]['reg'] == 'ID', 'RST': lambda k: meta[k]['reg'] == 'RST', 'FT': lambda k: meta[k]['reg'] == 'FT', 'XPROJ': lambda k: meta[k]['reg'] != 'ID'}
def mf(c, ks): return float(np.mean([F[c][0][k] for k in ks])) if ks else float('nan')
def pk(c, ks):
    g = defaultdict(list)
    for k in ks: g[meta[k]['pkg']].append(F[c][0][k])
    return float(np.mean([np.mean(v) for v in g.values()])) if g else float('nan')
REP = {'cells': {f'{a}_{b}': s for (a, b), (_, s) in F.items()}, 'n_keys': len(keys)}
# 1. cell table + effects
tab = {}
for rg, sel in REGS.items():
    ks = [k for k in keys if sel(k)]
    row = {f'{a}_{b}': {'fn': round(mf((a, b), ks), 4), 'pkg': round(pk((a, b), ks), 4)} for (a, b) in F}
    for cat, cond in (('seen', True), ('novel', False)):
        kc = [k for k in ks if meta[k]['seen'] == cond]
        for (a, b) in F: row[f'{a}_{b}'][cat] = round(mf((a, b), kc), 4)
    eff = {}
    for nb in ('none', 'str', 'call', 'cg'):
        if ('T1', nb) in F and ('T0', nb) in F:
            eff[f'target_ext | nbr={nb}'] = {'fn': round(mf(('T1', nb), ks) - mf(('T0', nb), ks), 4), 'pkg': round(pk(('T1', nb), ks) - pk(('T0', nb), ks), 4)}
    for te in ('T1', 'T0'):
        for nb in ('str', 'call', 'cg'):
            if (te, nb) in F and (te, 'none') in F:
                eff[f'nbr_{nb} | {te}'] = {'fn': round(mf((te, nb), ks) - mf((te, 'none'), ks), 4), 'pkg': round(pk((te, nb), ks) - pk((te, 'none'), ks), 4)}
    tab[rg] = {'n': len(ks), 'cells': row, 'effects': eff}
REP['cells_effects'] = tab
# pick the primary pair for mechanism analyses: target ext effect with the adopted full digest
A, B = ('T1', 'cg'), ('T0', 'cg')
def d(ks): return round(float(np.mean([F[A][0][k] - F[B][0][k] for k in ks])), 4) if ks else None
def strat(fn_key, labels):
    out = {}
    for rg, sel in REGS.items():
        ks = [k for k in keys if sel(k)]; o = {}
        for lab, cond in labels:
            kc = [k for k in ks if cond(meta[k])]
            if len(kc) >= 30: o[lab] = {'n': len(kc), 'T0': round(mf(B, kc), 4), 'T1': round(mf(A, kc), 4), 'delta': d(kc)}
        out[rg] = o
    return out
REP['dose_n_imports'] = strat('n', [('0', lambda m: len(m['ext']) == 0), ('1', lambda m: len(m['ext']) == 1), ('2-3', lambda m: 2 <= len(m['ext']) <= 3), ('4-7', lambda m: 4 <= len(m['ext']) <= 7), ('8+', lambda m: len(m['ext']) >= 8)])
REP['by_opt'] = strat('opt', [(o, (lambda o: lambda m: m['opt'] == o and m['ext'])(o)) for o in ('O0', 'O1', 'O2', 'O3', 'Os')])
REP['by_compiler'] = strat('cc', [(c, (lambda c: lambda m: m['cc'] == c and m['ext'])(c)) for c in ('gcc', 'clang')])
REP['lexical_overlap'] = strat('ov', [('GT subtoken in own import names', lambda m: m['ext'] and m['ov_ext']), ('imports, no GT subtoken in them', lambda m: m['ext'] and not m['ov_ext']),
                                      ('GT subtoken in neighbour tokens', lambda m: m['ov_nbr']), ('no imports', lambda m: not m['ext'])])
REP['wrappers'] = strat('wr', [('1 import, <=15 lines', lambda m: len(m['ext']) == 1 and m['lines'] <= 15), ('1 import, >15 lines', lambda m: len(m['ext']) == 1 and m['lines'] > 15),
                               ('2+ imports', lambda m: len(m['ext']) >= 2)])
REP['by_name_category'] = strat('cat', [('seen', lambda m: m['seen'] and m['ext']), ('novel', lambda m: (not m['seen']) and m['ext'])])
# 4. per-API (XPROJ) + specificity
xk = [k for k in keys if meta[k]['reg'] != 'ID']
api = Counter(a for k in xk for a in meta[k]['ext'])
rows = []
for a, n in api.most_common(60):
    kc = [k for k in xk if a in meta[k]['ext']]
    rows.append({'api': a, 'n': n, 'idf': round(idf.get(a, math.log(ntr + 1)), 2), 'T0': round(mf(B, kc), 4), 'T1': round(mf(A, kc), 4), 'delta': d(kc)})
REP['per_api_xproj'] = rows
x = np.array([r['idf'] for r in rows]); y = np.array([r['delta'] for r in rows])
REP['per_api_spearman_idf_delta'] = round(float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]), 3)
# specificity strata per function (mean IDF of its imports)
REP['by_specificity'] = strat('spec', [('generic (mean IDF < 2)', lambda m: m['ext'] and np.mean([idf.get(a, 12) for a in m['ext']]) < 2),
                                       ('medium (2-4)', lambda m: m['ext'] and 2 <= np.mean([idf.get(a, 12) for a in m['ext']]) < 4),
                                       ('specific (>= 4)', lambda m: m['ext'] and np.mean([idf.get(a, 12) for a in m['ext']]) >= 4)])
# share of functions / of total F1 gain carried by each overlap group
json.dump(REP, open(f'{O}/impact.json', 'w'), indent=1)
def show(title, dct):
    print('==', title)
    for rg, o in dct.items(): print('  ', rg, {k: (v['n'], v['T0'], v['T1'], v['delta']) for k, v in o.items()})
for rg, t in tab.items(): print('== cells', rg, t['n'], t['cells']); print('   effects', t['effects'])
for k in ('dose_n_imports', 'by_opt', 'by_compiler', 'lexical_overlap', 'wrappers', 'by_name_category', 'by_specificity'): show(k, REP[k])
print('== per-API XPROJ (top 25 by n)'); [print('  ', r) for r in rows[:25]]
print('spearman(idf, delta) over top-60 APIs:', REP['per_api_spearman_idf_delta'])
print('EFFECT: ccs_impact done', flush=True)
