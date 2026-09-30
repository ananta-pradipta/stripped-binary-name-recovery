#!/usr/bin/env python3
"""Study 1: CCS target external-call paradox replication in the CodeT5+ HyDRA (instructions 2026-09-30).

Manipulated source: the TARGET function's own named external calls (dynamic imports, FUNC type, from the stripped
ELF's .dynsym UND entries = the CCS paper's PLT/IAT set E_i). Nothing else changes.

  T1 (TargetExt)   : current input (caller/callee digest + masked Ghidra body), import names visible.
  T0 (NoTargetExt) : identical, but every whole-word occurrence of an imported function name in the TARGET BODY is
                     replaced by EXT_CALL (call sites and their positions preserved; internal calls, strings and the
                     caller/callee digest untouched). Applied identically to train, val, ID and test rows.
  Factorial (later): the same pair with an empty digest (B00 = T0_none, B10 = T1_none).

Splits
  train : official training tier minus the ID hold-out builds
  val   : official validation tier (checkpoint selection only, as for the adopted head)
  id    : SEEN / in-distribution = held-out BUILDS (one compiler/optimisation build) of ~30% of training programs;
          other builds of the same program stay in training (the CCS binary-level split); dedup against the
          reduced train (tok_hash) and linker-visible names dropped, as the protocol does for val/test
  test  : official LineageBench test tier = XPROJ (FT / RST tags kept)
Name categories (name_seen_in_train) are recomputed against the reduced training set.
Output: results/ccs_ext/{T1_cg,T0_cg,T1_none,T0_none}/{train,val,id,test}.jsonl, results/ccs_ext/build_report.json,
        results/ccs_ext/imports.json, results/ccs_ext/row_extcalls.jsonl (key -> sorted target import set).
CPU, ~64 GB."""
import json, os, random, re, subprocess, sys
from collections import Counter, defaultdict
WS = '/project/hz79/_shared/cs785/dh2'; PROTO = f'{WS}/results/baseline_protocol_v2'
ELF = '/project/hz79/_shared/cs785/relift_ws/data/stripped_v2'
CG = f'{WS}/results/a4_ctx_callgraph_dm'; OUT = f'{WS}/results/ccs_ext'
SEED = 20260930; ID_PROG_FRAC = 0.30
CTX = re.compile(r'^(/\* module context: ?(.*?) \*/\n)', re.S)
IDENT = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*\b')

def imports(binary):
    r = subprocess.run(['readelf', '--dyn-syms', '-W', f'{ELF}/{binary}'], capture_output=True, text=True)
    out = set()
    for line in r.stdout.splitlines():
        p = line.split()
        if len(p) >= 8 and p[3] == 'FUNC' and p[6] == 'UND':
            out.add(p[7].split('@')[0])
    return out

def split_code(code):
    m = CTX.match(code)
    return (m.group(1), code[m.end():]) if m else ('', code)

STRLIT = re.compile(r'"(?:[^"\\\n]|\\.)*"' + r"|'(?:[^'\\\n]|\\.)*'")

def mask_body(body, imp):
    """replace whole-word imported function names OUTSIDE string/char literals by EXT_CALL"""
    hits = []
    def sub(mm):
        w = mm.group(0)
        if w in imp: hits.append(w); return 'EXT_CALL'
        return w
    out, pos = [], 0
    for m in STRLIT.finditer(body):
        out.append(IDENT.sub(sub, body[pos:m.start()])); out.append(m.group(0)); pos = m.end()
    out.append(IDENT.sub(sub, body[pos:]))
    return ''.join(out), hits

def progname(b): return re.sub(r'(_clang)?_O[0-3s]$', '', b)

def main():
    os.makedirs(OUT, exist_ok=True)
    # ---- imports
    tiers = {}
    for t in ('train', 'val', 'test'):
        tiers[t] = [json.loads(l) for l in open(f'{PROTO}/{t}.jsonl')]
    bins = sorted({r['binary'] for rs in tiers.values() for r in rs})
    IMP = {b: sorted(imports(b)) for b in bins}
    json.dump(IMP, open(f'{OUT}/imports.json', 'w'))
    print('EFFECT: imports for', len(IMP), 'binaries; empty import sets', sum(1 for v in IMP.values() if not v), flush=True)
    # ---- tok_hash / dynsym for train rows
    mi = json.load(open(f'{WS}/data/match_index_v2.json')); meta = {(r['binary'], r['entry_addr']): (r.get('tok_hash', ''), bool(r.get('in_dynsym', False))) for r in mi}; del mi
    # ---- ID hold-out: one build of ~30% of programs that have >= 2 builds in train
    by_prog = defaultdict(set)
    for r in tiers['train']: by_prog[progname(r['binary'])].add(r['binary'])
    rng = random.Random(SEED); progs = sorted(p for p, bs in by_prog.items() if len(bs) >= 2); rng.shuffle(progs)
    id_progs = sorted(progs[:int(round(ID_PROG_FRAC * len(progs)))])
    id_bins = {rng.choice(sorted(by_prog[p])) for p in id_progs}
    train_rows = [r for r in tiers['train'] if r['binary'] not in id_bins]; id_raw = [r for r in tiers['train'] if r['binary'] in id_bins]
    tr_hash = {meta.get((r['binary'], r['entry_addr']), ('', False))[0] for r in train_rows} - {''}
    id_rows, drop = [], Counter()
    for r in id_raw:
        h, dyn = meta.get((r['binary'], r['entry_addr']), ('', False))
        if h and h in tr_hash: drop['body_in_train'] += 1; continue
        if dyn: drop['in_dynsym'] += 1; continue
        id_rows.append(r)
    print('EFFECT: ID hold-out', len(id_bins), 'builds of', len(id_progs), 'programs; train', len(train_rows), 'ID raw', len(id_raw), 'kept', len(id_rows), dict(drop), flush=True)
    # ---- canonical training names (for name_seen) from the adopted digest rows (already canonized)
    cg = {}
    for t in ('train', 'val', 'test'):
        for l in open(f'{CG}/{t}.jsonl'):
            r = json.loads(l); cg[(r['binary'], r['addr'])] = r
    keep_train = {(r['binary'], r['entry_addr']) for r in train_rows}
    seen_names = {cg[k]['name'] for k in keep_train if k in cg}
    splits = {'train': [(r['binary'], r['entry_addr']) for r in train_rows], 'val': [(r['binary'], r['entry_addr']) for r in tiers['val']],
              'id': [(r['binary'], r['entry_addr']) for r in id_rows], 'test': [(r['binary'], r['entry_addr']) for r in tiers['test']]}
    for v in ('T1_cg', 'T0_cg', 'T1_none', 'T0_none'): os.makedirs(f'{OUT}/{v}', exist_ok=True)
    fh = {(v, s): open(f'{OUT}/{v}/{s}.jsonl', 'w') for v in ('T1_cg', 'T0_cg', 'T1_none', 'T0_none') for s in splits}
    ext_out = open(f'{OUT}/row_extcalls.jsonl', 'w'); rep = {'id_builds': sorted(id_bins), 'id_programs': id_progs, 'id_drop': dict(drop), 'splits': {}}
    for s, keys in splits.items():
        n = Counter()
        for k in keys:
            r = cg.get(k)
            if r is None: n['missing_digest_row'] += 1; continue
            head, body = split_code(r['code']); imp = set(IMP.get(r['binary'], ()))
            mbody, hits = mask_body(body, imp)
            base = {kk: vv for kk, vv in r.items() if kk != 'code'}
            base['name_seen_in_train'] = r['name'] in seen_names
            if s == 'id': base['regime'] = 'ID'
            if s == 'id' or s == 'train':
                h, dyn = meta.get(k, ('', False)); base['in_dynsym'] = dyn
            none_head = '/* module context:  */\n'
            for v, code in (('T1_cg', head + body), ('T0_cg', head + mbody), ('T1_none', none_head + body), ('T0_none', none_head + mbody)):
                row = dict(base); row['code'] = code; fh[(v, s)].write(json.dumps(row) + '\n')
            ext_out.write(json.dumps({'split': s, 'key': r['key'], 'ext': sorted(set(hits)), 'n_sites': len(hits)}) + '\n')
            n['rows'] += 1; n['with_ext'] += bool(hits); n['sites'] += len(hits)
        rep['splits'][s] = {'rows': n['rows'], 'missing': n['missing_digest_row'], 'frac_with_target_ext': round(n['with_ext'] / max(1, n['rows']), 4),
                            'mean_sites': round(n['sites'] / max(1, n['rows']), 2), 'seen_share': None}
        print('EFFECT: split', s, rep['splits'][s], flush=True)
    for f in fh.values(): f.close()
    ext_out.close()
    json.dump(rep, open(f'{OUT}/build_report.json', 'w'), indent=1)
    # tripwires (effect, not configuration)
    rc = 0
    for s in splits:
        if rep['splits'][s]['frac_with_target_ext'] < 0.2: print('FATAL: too few target ext calls found in', s); rc = 2
    ntr = sum(1 for _ in open(f'{OUT}/T0_cg/train.jsonl')); ntr1 = sum(1 for _ in open(f'{OUT}/T1_cg/train.jsonl'))
    if ntr != ntr1: print('FATAL: T0/T1 train rows differ'); rc = 3
    ex = [json.loads(l) for _, l in zip(range(3000), open(f'{OUT}/T0_cg/train.jsonl'))]
    if not any('EXT_CALL' in r['code'] for r in ex): print('FATAL: no EXT_CALL in T0 train sample'); rc = 4
    print('EFFECT: ccs_build done rc', rc, flush=True); sys.exit(rc)

if __name__ == '__main__':
    main()
