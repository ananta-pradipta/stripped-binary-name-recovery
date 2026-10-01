#!/usr/bin/env python3
"""Stage A of the ext-call reliability plan (2026-09-29): internal train-only folds + context-source variants.

Part 1: build two new caller/callee digests for the TRAIN and VAL tiers with the same source set as the adopted
        flat digest (direct callers + callees, cap 40 functions) but a single evidence source each:
          strings : identifier tokens from string literals of the neighbours only              (plan Source S)
          calls   : named library/API calls of the neighbours only, decompiler artefacts removed (plan Source E)
        Ranking, TOP=40, comment prefix and masking are identical to a4_build_ctxvar.py ('callgraph' mode).
Part 2: three internal folds from the training tier. Each fold holds out dev packages (related + far cases);
        fold-train = remaining training packages minus a 2% binary slice used only for checkpoint selection (val).
        Dev rows: drop tok_hash present in fold-train (body dedup), drop in_dynsym (linker-visible), tag
        regime = RST if the package shares a family with a fold-train package or >= 60% of its canonical names occur
        in fold-train, else FT; name_seen_in_train relative to fold-train canonical names.
        Variants written per fold: empty (A0), strings (A1), calls (A2), callgraph (A3, the adopted digest verbatim).
Output: results/stageA/{a4_ctx_strings_dm,a4_ctx_calls_dm}/{train,val}.jsonl, results/stageA/f{1,2,3}/{variant}/{train,val,dev}.jsonl,
        results/stageA/folds.json. CPU, ~64 GB (match_index_v2.json is 415 MB).
"""
import json, os, random, re, sys, subprocess
from collections import Counter, defaultdict
sys.path.insert(0, '/project/hz79/_shared/cs785/dh2/scripts/ctx_checks')
from a4_build_ctxvar import toks, STR_RE, CALL_RE, REF_RE, GNAME_RE, STOP, TOP, CALL_FN_CAP, demangle_many, canon
WS = '/project/hz79/_shared/cs785/dh2'; PROTO = f'{WS}/results/baseline_protocol_v2'; OUT = f'{WS}/results/stageA'
ARTEFACT = re.compile(r'^(concat|sub|zext|sext|cast|trunc|carry|sborrow|borrow|sat|abs|round|sqrt|ceil|floor|nan|isnan|float2int|int2float|popcount|lzcount|ptrsub|ptradd)\d*$', re.I)
SEED = 20260929
FOLDS = {  # dev packages per fold (disjoint); regime tags are computed, not assumed
    'f1': ['coreutils2', 'cflow', 'gzip', 'which', 'bash', 'strace', 'jq', 'htop', 'curl', 'nano'],
    'f2': ['binutils2', 'diffutils', 'grep', 'time', 'libarchive', 'groff', 'lua', 'screen', 'wget', 'texinfo'],
    'f3': ['coreutils', 'm4', 'zlib', 'less', 'nginx', 'rcs', 'lz4', 'pcre2', 'gnuchess', 'mailutils'],
}
FAMILIES = json.load(open(f'{WS}/data/split_v2.json'))['meta']['families']

def split_evidence(code):
    ev_s, ev_c = Counter(), Counter()
    for m in STR_RE.findall(code): ev_s.update(toks(m))
    for c in CALL_RE.findall(code):
        if c.startswith(('FUN_', 'sub_', '_')) or c.lower() in STOP or ARTEFACT.match(c): continue
        ev_c.update(toks(c))
    return ev_s, ev_c

def rank(ev, src_idx):
    df = Counter(); tot = Counter()
    for j in src_idx:
        for t in ev[j]: df[t] += 1; tot[t] += ev[j][t]
    return ' '.join(sorted(df, key=lambda t: (-df[t], -tot[t], t))[:TOP])

def build_digests(tiers=('train', 'val')):
    fhs = {}
    for m in ('strings', 'calls', 'empty'):
        os.makedirs(f'{OUT}/a4_ctx_{m}_dm', exist_ok=True)
        for t in tiers: fhs[(m, t)] = open(f'{OUT}/a4_ctx_{m}_dm/{t}.jsonl', 'w')
    stats = {}
    for tier in tiers:
        rows_by_bin = defaultdict(list); n_in = 0
        for line in open(f'{PROTO}/{tier}.jsonl'):
            r = json.loads(line); rows_by_bin[r['binary']].append(r); n_in += 1
        dem = demangle_many([r['name'] for rs in rows_by_bin.values() for r in rs])
        acc = {m: Counter() for m in ('strings', 'calls', 'empty')}
        for b, rs in rows_by_bin.items():
            p = f'{WS}/symgen_v2/decomp/{b}.json'
            if not os.path.exists(p): continue
            dec = json.load(open(p)); addrs = sorted(dec.keys(), key=lambda a: int(a, 16)); idx = {a: i for i, a in enumerate(addrs)}
            evs, evc = zip(*[split_evidence(dec[a].get('code', '')) for a in addrs]) if addrs else ((), ())
            g2i = {}
            for a in addrs:
                mm = GNAME_RE.search(dec[a].get('ghidra_name', '') or '')
                if mm: g2i[int(mm.group(1), 16)] = idx[a]
            callees = defaultdict(set); callers = defaultdict(set)
            for a in addrs:
                i = idx[a]
                for h in REF_RE.findall(dec[a].get('code', '')):
                    j = g2i.get(int(h, 16))
                    if j is not None and j != i: callees[i].add(j); callers[j].add(i)
            for r in rs:
                a = r['entry_addr']; e = dec.get(a)
                if not e or 'code' not in e: continue
                code = e['code'].replace(e['ghidra_name'], '[MASK]', 1)
                if '[MASK]' not in code: continue
                i = idx[a]; src = sorted(callees[i] | callers[i])[:CALL_FN_CAP]; cname = canon(r['name'], dem)
                for m, ev in (('strings', evs), ('calls', evc), ('empty', None)):
                    ctx = rank(ev, src) if (src and ev is not None) else ''
                    if not ctx: acc[m]['empty'] += 1
                    acc[m]['tokens'] += len(ctx.split()); acc[m]['rows'] += 1
                    row = {'key': f'{b}_{a}', 'binary': b, 'package': r['package'], 'addr': a, 'name': cname, 'code': f'/* module context: {ctx} */\n{code}'}
                    for k in ('regime', 'name_seen_in_train', 'in_dynsym'):
                        if k in r: row[k] = r[k]
                    fhs[(m, tier)].write(json.dumps(row) + '\n')
        for m in ('strings', 'calls', 'empty'):
            stats[f'{m}/{tier}'] = {'rows_in': n_in, 'rows_out': acc[m]['rows'], 'empty_ctx': acc[m]['empty'], 'mean_tokens': round(acc[m]['tokens'] / max(1, acc[m]['rows']), 2)}
            print('EFFECT: digest', m, tier, stats[f'{m}/{tier}'], flush=True)
    for fh in fhs.values(): fh.close()
    return stats

def load_digest(path):
    d = {}
    for l in open(path):
        r = json.loads(l); d[r['key']] = r
    return d

def build_folds():
    # hashes / dynsym flags for the training tier
    mi = json.load(open(f'{WS}/data/match_index_v2.json')); meta = {}
    for r in mi: meta[(r['binary'], r['entry_addr'])] = (r.get('tok_hash', ''), bool(r.get('in_dynsym', False)))
    del mi
    proto = [json.loads(l) for l in open(f'{PROTO}/train.jsonl')]
    dem = demangle_many([r['name'] for r in proto])
    for r in proto:
        r['tok_hash'], r['in_dynsym'] = meta.get((r['binary'], r['entry_addr']), ('', False)); r['canon'] = canon(r['name'], dem)
    print('EFFECT: train rows', len(proto), 'missing meta', sum(1 for r in proto if not r['tok_hash']), flush=True)
    variants = {'empty': load_digest(f'{OUT}/a4_ctx_empty_dm/train.jsonl'), 'callgraph': load_digest(f'{WS}/results/a4_ctx_callgraph_dm/train.jsonl'),
                'strings': load_digest(f'{OUT}/a4_ctx_strings_dm/train.jsonl'), 'calls': load_digest(f'{OUT}/a4_ctx_calls_dm/train.jsonl')}
    all_pk = sorted({r['package'] for r in proto}); report = {'seed': SEED, 'folds': {}}
    fam_of = {p: k for k, m in FAMILIES.items() for p in m}
    for fk, dev_pk in FOLDS.items():
        dev_pk = set(dev_pk); assert dev_pk <= set(all_pk), dev_pk - set(all_pk)
        tr_pk = [p for p in all_pk if p not in dev_pk]
        tr_rows = [r for r in proto if r['package'] in tr_pk]; dev_rows = [r for r in proto if r['package'] in dev_pk]
        rng = random.Random(SEED + int(fk[1])); bins = sorted({r['binary'] for r in tr_rows}); rng.shuffle(bins)
        sel_bins = set(bins[:max(1, int(round(0.02 * len(bins))))])
        train_rows = [r for r in tr_rows if r['binary'] not in sel_bins]; sel_rows = [r for r in tr_rows if r['binary'] in sel_bins]
        tr_hash = {r['tok_hash'] for r in train_rows if r['tok_hash']}; tr_canon = {r['canon'] for r in train_rows}
        tr_names_by_pk = defaultdict(set)
        for r in train_rows: tr_names_by_pk[r['package']].add(r['canon'])
        regime = {}
        for p in sorted(dev_pk):
            names = {r['canon'] for r in dev_rows if r['package'] == p}
            share = sum(1 for n in names if n in tr_canon) / max(1, len(names))
            fam = fam_of.get(p); fam_in_train = fam is not None and any(fam_of.get(q) == fam for q in tr_pk)
            regime[p] = {'regime': 'RST' if (fam_in_train or share >= 0.6) else 'FT', 'name_share_in_train': round(share, 3), 'family_in_train': fam_in_train}
        kept = []; drop = Counter()
        for r in dev_rows:
            if r['tok_hash'] and r['tok_hash'] in tr_hash: drop['body_in_train'] += 1; continue
            if r['in_dynsym']: drop['in_dynsym'] += 1; continue
            kept.append(r)
        for v, dig in variants.items():
            od = f'{OUT}/{fk}/{v}'; os.makedirs(od, exist_ok=True); n = Counter()
            for name, rs in (('train', train_rows), ('val', sel_rows), ('dev', kept)):
                with open(f'{od}/{name}.jsonl', 'w') as fh:
                    for r in rs:
                        row = dig.get(f"{r['binary']}_{r['entry_addr']}")
                        if row is None: n[f'{name}_missing'] += 1; continue
                        row = dict(row); row['regime'] = regime[r['package']]['regime'] if name == 'dev' else 'train'
                        row['name_seen_in_train'] = r['canon'] in tr_canon; row['in_dynsym'] = r['in_dynsym']; row['tok_hash'] = r['tok_hash']
                        fh.write(json.dumps(row) + '\n'); n[name] += 1
            report['folds'].setdefault(fk, {})[v] = dict(n)
        report['folds'][fk]['packages'] = {'dev': regime, 'train': tr_pk, 'sel_binaries': sorted(sel_bins)}
        report['folds'][fk]['dev_drop'] = dict(drop)
        report['folds'][fk]['dev_by_regime'] = {reg: {'packages': [p for p in regime if regime[p]['regime'] == reg],
                                                      'functions': sum(1 for r in kept if regime[r['package']]['regime'] == reg),
                                                      'seen_share': round(sum(1 for r in kept if regime[r['package']]['regime'] == reg and r['canon'] in tr_canon) / max(1, sum(1 for r in kept if regime[r['package']]['regime'] == reg)), 3)} for reg in ('RST', 'FT')}
        print('EFFECT: fold', fk, json.dumps(report['folds'][fk]['dev_by_regime']), 'train', len(train_rows), 'sel', len(sel_rows), 'dev', len(kept), dict(drop), flush=True)
    json.dump(report, open(f'{OUT}/folds.json', 'w'), indent=1)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    st = build_digests() if '--skip-digests' not in sys.argv else {}
    build_folds()
    json.dump(st, open(f'{OUT}/digest_stats.json', 'w'), indent=1)
    print('EFFECT: stageA_build done', flush=True)
