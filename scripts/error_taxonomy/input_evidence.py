#!/usr/bin/env python3
"""Per test function: does the model input (caller/callee context + masked Ghidra text, truncated exactly as the model sees it,
CodeT5+ tokenizer, max_length 1280) contain the ground-truth name's sub-tokens? Sub-tokens: paper scorer split (my_split),
length >= 3; match = case-insensitive substring. Output results/ctx_layout/input_evidence_test.tsv"""
import json, sys
sys.path.insert(0, '/project/hz79/_shared/cs785/dh2/bsim/scripts')
from scorer import my_split
from transformers import AutoTokenizer
WS = '/project/hz79/_shared/cs785/dh2'
tok = AutoTokenizer.from_pretrained(f'{WS}/checkpoints/a4_codet5p220m_ctxcallgraph_dm_v1/best')
out = open(f'{WS}/results/ctx_layout/input_evidence_test.tsv', 'w'); out.write('binary\tentry_addr\tn_tok\tn_tok_in_input\tfull_in_input\ttruncated\n')
buf = []
def flush():
    enc = tok([r['code'] for r in buf], max_length=1280, truncation=True, return_offsets_mapping=True)
    for r, off in zip(buf, enc['offset_mapping']):
        end = max(e for s, e in off) if off else 0; txt = r['code'][:end].lower(); trunc = int(end < len(r['code']) - 5)
        toks = [t for t in my_split(r['name']) if len(t) >= 3]
        full = r['name'].lower().strip('_')
        out.write(f"{r['binary']}\t{r['addr']}\t{len(toks)}\t{sum(t in txt for t in toks)}\t{int(len(full) >= 4 and full in txt)}\t{trunc}\n")
    buf.clear()
n = 0
for l in open(f'{WS}/results/a4_ctx_callgraph_dm/test.jsonl'):
    buf.append(json.loads(l)); n += 1
    if len(buf) == 2000: flush()
    if n % 50000 == 0: print('rows', n, flush=True)
if buf: flush()
out.close(); print('EFFECT: input evidence rows', n, flush=True)
