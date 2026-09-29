#!/usr/bin/env python3
"""Embed rows[START:END] of ROWS (jsonl with 'code') with the fine-tuned encoder (mean-pooled, L2-normalised, fp16). Env: CKPT ROWS START END OUT BS MAX_SRC."""
import json, os, sys, itertools, torch
CKPT=os.environ['CKPT']; ROWS=os.environ['ROWS']; S=int(os.environ['START']); E=int(os.environ['END']); OUT=os.environ['OUT']
BS=int(os.environ.get('BS','16')); MAX_SRC=int(os.environ.get('MAX_SRC','1280'))
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
dev='cuda'
try: tok=AutoTokenizer.from_pretrained(CKPT)
except Exception: tok=AutoTokenizer.from_pretrained('/project/hz79/_shared/cs785/baselines/hf_local/codet5p-220m')
enc=AutoModelForSeq2SeqLM.from_pretrained(CKPT).get_encoder().to(dev).eval()
rows=[json.loads(l)['code'] for l in itertools.islice(open(ROWS), S, E)]
Emb=torch.empty(len(rows), enc.config.d_model, dtype=torch.float16)
with torch.no_grad():
    for i in range(0, len(rows), BS):
        x=tok(rows[i:i+BS], max_length=MAX_SRC, truncation=True, padding=True, return_tensors='pt').to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h=enc(input_ids=x.input_ids, attention_mask=x.attention_mask).last_hidden_state
        m=x.attention_mask.unsqueeze(-1); e=(h*m).sum(1)/m.sum(1).clamp(min=1)
        Emb[i:i+BS]=torch.nn.functional.normalize(e.float(), dim=-1).half().cpu()
        if (i//BS)%200==0: print(f'{S}-{E}: {i}/{len(rows)}', flush=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True); torch.save(Emb, OUT); print('EFFECT: shard written', OUT, tuple(Emb.shape), flush=True)
