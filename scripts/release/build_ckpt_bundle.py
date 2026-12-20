#!/usr/bin/env python3
"""Build the anonymous checkpoint bundle for the replication package and verify it.
For each benchmark (LineageBench, Punstrip): fine-tuned CodeT5+ model (config scrubbed of local paths), retrieval index
(train_emb.pt, one row per training function) with its row -> (binary, entry_addr, name) table, README, SHA256SUMS.
Verification on CPU: re-embed the first N test inputs with the bundled model and compare to the stored test embeddings
(cosine), and greedy-decode them and compare to the released prediction dump."""
import json, os, re, shutil, hashlib, sys, torch, csv
WS = '/project/hz79/_shared/cs785'; OUT = f'{WS}/dh2/release_ckpt'
SETS = {'lineagebench': dict(model=f'{WS}/dh2/checkpoints/a4_codet5p220m_ctxcallgraph_dm_v1/best', index=f'{WS}/dh2/results/c_lmemb_knn_cg',
                             inputs=f'{WS}/dh2/results/a4_ctx_callgraph_dm'),
        'punstrip': dict(model=f'{WS}/dh2/checkpoints/a4_punstrip_ctxcallgraph_v1/best', index=f'{WS}/punstrip/results/knn_cg',
                         inputs=f'{WS}/punstrip/data_ctx/callgraph')}
N = 16
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
report = {}
for name, c in SETS.items():
    d = f'{OUT}/hydra_{name}'; md = f'{d}/model'; ix = f'{d}/index'
    shutil.rmtree(d, ignore_errors=True); os.makedirs(md); os.makedirs(ix)
    for f in os.listdir(c['model']):
        shutil.copy2(f'{c["model"]}/{f}', md)
    for f in ('config.json', 'tokenizer_config.json', 'generation_config.json'):
        p = f'{md}/{f}'
        if os.path.exists(p):
            j = json.load(open(p))
            for k in ('_name_or_path', 'name_or_path'):
                if k in j: j[k] = 'Salesforce/codet5p-220m'
            json.dump(j, open(p, 'w'), indent=2)
    shutil.copy2(f'{c["index"]}/train_emb.pt', f'{ix}/train_emb.pt')
    rows = [json.loads(l) for l in open(f'{c["inputs"]}/train.jsonl')]
    E = torch.load(f'{ix}/train_emb.pt', weights_only=True); assert E.shape[0] == len(rows), (E.shape, len(rows))
    with open(f'{ix}/train_index.tsv', 'w') as fh:
        fh.write('row\tbinary\tentry_addr\tname\n')
        for i, r in enumerate(rows): fh.write(f"{i}\t{r['binary']}\t{r.get('addr', r.get('entry_addr',''))}\t{r['name']}\n")
    # verification
    tok = AutoTokenizer.from_pretrained(md); model = AutoModelForSeq2SeqLM.from_pretrained(md).eval()
    test = [json.loads(l) for _, l in zip(range(N), open(f'{c["inputs"]}/test.jsonl'))]
    Et = torch.load(f'{c["index"]}/test_emb.pt', weights_only=True)[:N].float()
    x = tok([r['code'] for r in test], max_length=1280, truncation=True, padding=True, return_tensors='pt')
    with torch.no_grad():
        h = model.get_encoder()(input_ids=x.input_ids, attention_mask=x.attention_mask).last_hidden_state
        m = x.attention_mask.unsqueeze(-1); e = (h * m).sum(1) / m.sum(1).clamp(min=1)
        cos = torch.nn.functional.cosine_similarity(e, Et, dim=1)
        g = model.generate(input_ids=x.input_ids, attention_mask=x.attention_mask, max_new_tokens=24, num_beams=1)
    preds = [p.strip() for p in tok.batch_decode(g, skip_special_tokens=True)]
    report[name] = {'train_rows': len(rows), 'emb_dim': int(E.shape[1]), 'cos_min': round(float(cos.min()), 4), 'cos_mean': round(float(cos.mean()), 4),
                    'sample_preds': list(zip([r['name'] for r in test][:8], preds[:8])), 'keys': [(r['binary'], r.get('addr', r.get('entry_addr'))) for r in test], 'preds': preds}
    with open(f'{d}/SHA256SUMS', 'w') as fh:
        for root, _, fs in os.walk(d):
            for f in sorted(fs):
                if f == 'SHA256SUMS': continue
                p = os.path.join(root, f); fh.write(f'{sha(p)}  {os.path.relpath(p, d)}\n')
    print('EFFECT', name, json.dumps({k: v for k, v in report[name].items() if k not in ('keys', 'preds')}), flush=True)
json.dump(report, open(f'{OUT}/verify_report.json', 'w'), indent=1)
