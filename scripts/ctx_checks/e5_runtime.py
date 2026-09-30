#!/usr/bin/env python3
"""E5 end-to-end cost of naming a complete stripped binary with HyDRA (FSE revision plan W8).
Stage timings per binary (decompilation is timed by the sbatch wrapper around Ghidra headless and passed in via env):
  context  : caller/callee digest construction from the fresh Ghidra JSON (same recipe as a4_build_ctxvar 'callgraph')
  generate : decoder generation + confidence (bf16, batch 32, greedy, as in a4_predict)
  embed    : encoder mean-pool embedding (bf16, batch 32)
  retrieve : exact cosine top-2 over the 190,133-function training index on GPU (torch matmul; FAISS flat IP equivalent)
  route    : router + quality estimator (four features; negligible)
Also reports peak GPU memory, index size in memory/on disk. Env: BIN, DECOMP_JSON, GHIDRA_SEC. Output: appends a JSON line to
results/ctx_layout/e5_runtime.jsonl"""
import json, os, re, sys, time, collections
import torch
sys.path.insert(0, '/project/hz79/_shared/cs785/dh2/scripts/ctx_checks')
from a4_build_ctxvar import fn_evidence, rank, REF_RE, GNAME_RE, CALL_FN_CAP
WS = '/project/hz79/_shared/cs785/dh2'
CKPT = f'{WS}/checkpoints/a4_codet5p220m_ctxcallgraph_dm_v1/best'; IDX = f'{WS}/results/c_lmemb_knn_cg/train_emb.pt'
BIN = os.environ['BIN']; DJ = os.environ['DECOMP_JSON']; GH = float(os.environ.get('GHIDRA_SEC', 'nan'))
addrs = [l.split()[0] for l in open(f'{WS}/symgen_v2/addrs/{BIN}.addrs') if l.strip()]
T = {}
t = time.time()
dec = json.load(open(DJ)); al = sorted(dec.keys(), key=lambda a: int(a, 16)); idx = {a: i for i, a in enumerate(al)}
ev = [fn_evidence(dec[a].get('code', '')) for a in al]; g2i = {}
for a in al:
    m = GNAME_RE.search(dec[a].get('ghidra_name', '') or '')
    if m: g2i[int(m.group(1), 16)] = idx[a]
callees = collections.defaultdict(set); callers = collections.defaultdict(set)
for a in al:
    i = idx[a]
    for h in REF_RE.findall(dec[a].get('code', '')):
        j = g2i.get(int(h, 16))
        if j is not None and j != i: callees[i].add(j); callers[j].add(i)
inputs = []
for a in al:
    e = dec[a]
    if 'code' not in e: continue
    code = e['code'].replace(e['ghidra_name'], '[MASK]', 1); i = idx[a]
    src = sorted(callees[i] | callers[i])[:CALL_FN_CAP]; ctx = rank(ev, src) if src else ''
    inputs.append(f'/* module context: {ctx} */\n{code}')
T['context'] = time.time() - t; n = len(inputs)
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
t = time.time(); tok = AutoTokenizer.from_pretrained(CKPT); model = AutoModelForSeq2SeqLM.from_pretrained(CKPT).cuda().eval(); torch.cuda.synchronize(); T['load_model'] = time.time() - t
t = time.time(); E = torch.load(IDX, weights_only=True).cuda().half(); E = torch.nn.functional.normalize(E.float(), dim=1).half(); torch.cuda.synchronize(); T['load_index'] = time.time() - t
torch.cuda.reset_peak_memory_stats()
order = sorted(range(n), key=lambda i: len(inputs[i])); BS = 32
t = time.time(); confs = [0.0] * n
with torch.no_grad():
    for s in range(0, n, BS):
        b = [inputs[i] for i in order[s:s + BS]]
        x = tok(b, max_length=1280, truncation=True, padding=True, return_tensors='pt').to('cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            seq = model.generate(input_ids=x.input_ids, attention_mask=x.attention_mask, max_new_tokens=24, num_beams=1)
            labels = seq[:, 1:].clone(); labels[labels == tok.pad_token_id] = -100
            out = model(input_ids=x.input_ids, attention_mask=x.attention_mask, labels=labels)
torch.cuda.synchronize(); T['generate'] = time.time() - t
t = time.time(); Q = torch.empty(n, model.config.d_model, dtype=torch.float16, device='cuda'); enc = model.get_encoder()
with torch.no_grad():
    for s in range(0, n, BS):
        ids = order[s:s + BS]; x = tok([inputs[i] for i in ids], max_length=1280, truncation=True, padding=True, return_tensors='pt').to('cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = enc(input_ids=x.input_ids, attention_mask=x.attention_mask).last_hidden_state
        m = x.attention_mask.unsqueeze(-1); e = (h * m).sum(1) / m.sum(1).clamp(min=1)
        Q[ids] = torch.nn.functional.normalize(e.float(), dim=-1).half()
torch.cuda.synchronize(); T['embed'] = time.time() - t
t = time.time()
with torch.no_grad():
    for s in range(0, n, 1024): v, ix = (Q[s:s + 1024] @ E.T).topk(2, dim=1)
torch.cuda.synchronize(); T['retrieve'] = time.time() - t
peak = torch.cuda.max_memory_allocated() / 2**30
rep = {'binary': BIN, 'functions_decompiled': n, 'protocol_functions': len(addrs), 'ghidra_sec': GH, **{k: round(v, 2) for k, v in T.items()},
       'model_sec_total': round(T['generate'] + T['embed'] + T['retrieve'], 2), 'ms_per_function_model': round(1000 * (T['generate'] + T['embed'] + T['retrieve']) / n, 1),
       'end_to_end_sec_excl_load': round((GH if GH == GH else 0) + T['context'] + T['generate'] + T['embed'] + T['retrieve'], 1),
       'peak_gpu_gib': round(peak, 2), 'index_rows': int(E.shape[0]), 'index_gpu_mib_fp16': round(E.numel() * 2 / 2**20, 1), 'index_disk_mib': round(os.path.getsize(IDX) / 2**20, 1),
       'gpu': torch.cuda.get_device_name(0)}
print('EFFECT:', json.dumps(rep), flush=True)
with open(f'{WS}/results/ctx_layout/e5_runtime.jsonl', 'a') as fh: fh.write(json.dumps(rep) + '\n')
