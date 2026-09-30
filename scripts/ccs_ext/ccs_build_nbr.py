#!/usr/bin/env python3
"""Study 3 (impact of external-call evidence on F1), extra cells on the Study-1 split.
Neighbour-context variants with the SAME bodies, splits and target-import masking as Study 1:
  T1_str / T0_str   : digest = caller/callee STRING tokens only   (Stage-A 'strings' digest), target imports visible / masked
  T1_call / T0_call : digest = caller/callee LIBRARY-CALL tokens only (Stage-A 'calls' digest), target imports visible / masked
Together with T{0,1}_cg (full digest) and T{0,1}_none (no digest) this gives target-ext {off,on} x neighbour {none, strings,
calls, full} on identical rows. Bodies are copied from results/ccs_ext/T{0,1}_cg/<split>.jsonl; only the digest comment
changes. Test-tier strings/calls digests are built first (stageA_build.build_digests for 'test').
Output: results/ccs_ext/{T1_str,T0_str,T1_call,T0_call}/{train,val,id,test}.jsonl"""
import json, os, re, sys
sys.path.insert(0, '/project/hz79/_shared/cs785/dh2/scripts/stageA')
import stageA_build as SA
WS = '/project/hz79/_shared/cs785/dh2'; OUT = f'{WS}/results/ccs_ext'; SAO = f'{WS}/results/stageA'
CTX = re.compile(r'^(/\* module context: ?(.*?) \*/\n)', re.S)
if not os.path.exists(f'{SAO}/a4_ctx_strings_dm/test.jsonl') or '--rebuild' in sys.argv:
    print('building test-tier strings/calls digests', flush=True); SA.build_digests(tiers=('test',))
heads = {}
for m in ('strings', 'calls'):
    h = {}
    for t in ('train', 'val', 'test'):
        for l in open(f'{SAO}/a4_ctx_{m}_dm/{t}.jsonl'):
            r = json.loads(l); mm = CTX.match(r['code']); h[r['key']] = mm.group(1) if mm else '/* module context:  */\n'
    heads[m] = h; print('EFFECT: heads', m, len(h), flush=True)
rep = {}
for m, tag in (('strings', 'str'), ('calls', 'call')):
    for tv in ('T1', 'T0'):
        od = f'{OUT}/{tv}_{tag}'; os.makedirs(od, exist_ok=True)
        for s in ('train', 'val', 'id', 'test'):
            n = miss = empty = 0
            with open(f'{od}/{s}.jsonl', 'w') as fh:
                for l in open(f'{OUT}/{tv}_cg/{s}.jsonl'):
                    r = json.loads(l); mm = CTX.match(r['code']); body = r['code'][mm.end():] if mm else r['code']
                    hd = heads[m].get(r['key'])
                    if hd is None: miss += 1; hd = '/* module context:  */\n'
                    empty += hd == '/* module context:  */\n'
                    r['code'] = hd + body; fh.write(json.dumps(r) + '\n'); n += 1
            rep[f'{tv}_{tag}/{s}'] = {'rows': n, 'missing_digest': miss, 'empty_digest': empty}
            print('EFFECT:', f'{tv}_{tag}/{s}', rep[f'{tv}_{tag}/{s}'], flush=True)
json.dump(rep, open(f'{OUT}/build_nbr_report.json', 'w'), indent=1)
bad = [k for k, v in rep.items() if v['missing_digest'] > 0.01 * v['rows']]
print('EFFECT: ccs_build_nbr done; >1% missing:', bad, flush=True); sys.exit(1 if bad else 0)
