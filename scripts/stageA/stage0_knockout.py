#!/usr/bin/env python3
"""Stage 0 (diagnostic, no training): the FROZEN caller/callee generation head scored on the official validation tier
with its context rewritten at inference time. Variants (rows built by stageA_build.py for the val tier):
  callgraph : adopted flat digest (reference; must reproduce the stored val score)
  strings   : digest with string-derived tokens only  (= library-call tokens knocked out)
  calls     : digest with library-call tokens only     (= string tokens knocked out)
  empty     : no digest
  bodymask  : adopted digest, but named library calls INSIDE THE TARGET BODY replaced by ext_call (closest analogue of
              the CCS ext-call feature stream)
Writes results/stageA/stage0/<variant>.jsonl and calls a4_predict.py per variant; the analysis script pools the TSVs."""
import json, os, re, subprocess, sys
sys.path.insert(0, '/project/hz79/_shared/cs785/dh2/scripts/ctx_checks'); sys.path.insert(0, '/project/hz79/_shared/cs785/dh2/scripts/stageA')
from a4_build_ctxvar import CALL_RE, STOP
from stageA_build import ARTEFACT
WS = '/project/hz79/_shared/cs785/dh2'; OUT = f'{WS}/results/stageA/stage0'; os.makedirs(OUT, exist_ok=True)
CKPT = f'{WS}/checkpoints/a4_codet5p220m_ctxcallgraph_dm_v1/best'
CTX = re.compile(r'^(/\* module context: ?.*? \*/\n)', re.S)
def mask_body_calls(code):
    m = CTX.match(code); head, body = (m.group(1), code[m.end():]) if m else ('', code)
    def sub(mm):
        c = mm.group(1)
        if c.startswith(('FUN_', 'sub_', '_')) or c.lower() in STOP or ARTEFACT.match(c) or c == 'MASK': return mm.group(0)
        return 'ext_call('
    return head + CALL_RE.sub(sub, body)
src = {'callgraph': f'{WS}/results/a4_ctx_callgraph_dm/val.jsonl', 'strings': f'{WS}/results/stageA/a4_ctx_strings_dm/val.jsonl',
       'calls': f'{WS}/results/stageA/a4_ctx_calls_dm/val.jsonl', 'empty': f'{WS}/results/stageA/a4_ctx_empty_dm/val.jsonl'}
n_masked = 0
for v, p in src.items():
    rows = [json.loads(l) for l in open(p)]
    with open(f'{OUT}/{v}.jsonl', 'w') as fh:
        for r in rows: fh.write(json.dumps(r) + '\n')
    if v == 'callgraph':
        with open(f'{OUT}/bodymask.jsonl', 'w') as fh:
            for r in rows:
                r2 = dict(r); r2['code'] = mask_body_calls(r['code']); n_masked += (r2['code'] != r['code']); fh.write(json.dumps(r2) + '\n')
print('EFFECT: stage0 rows written; bodymask changed', n_masked, 'of', len(rows), flush=True)
for v in ('callgraph', 'strings', 'calls', 'empty', 'bodymask'):
    cmd = ['python3', '-u', f'{WS}/scripts/a4_predict.py', CKPT, '--tag', f'stage0_{v}', '--tiers', '--rows', f'{OUT}/{v}.jsonl', '--max-src', '1280', '--bf16', '--bs', '32']
    print('RUN', ' '.join(cmd), flush=True); rc = subprocess.call(cmd)
    print(f'EFFECT: stage0 {v} rc={rc}', flush=True)
