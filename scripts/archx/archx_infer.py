#!/usr/bin/env python3
"""Cross-architecture evaluation (ARM64 / matched x86-64 builds of 10 held-out packages, zig-cc clang 21).
Inputs built exactly as the adopted system (a4_build_ctxvar 'callgraph' recipe over the Ghidra export of the protocol
functions), generation = a4_predict recipe (bf16 greedy, max-src 1280, max-tgt 24, teacher-forced mean-log-prob
confidence), retrieval = mean-pooled encoder embedding, cosine top-2 against the LineageBench training index.
No retraining. Output: archx/preds.tsv"""
import json, os, sys, collections, torch
WS = '/project/hz79/_shared/cs785/dh2'; X = os.environ.get('ARCHX_DIR', f'{WS}/archx')
sys.path.insert(0, f'{WS}/scripts/ctx_checks')
from a4_build_ctxvar import fn_evidence, rank, REF_RE, GNAME_RE, CALL_FN_CAP, demangle_many, canon
CKPT = f'{WS}/checkpoints/a4_codet5p220m_ctxcallgraph_dm_v1/best'
gt = collections.defaultdict(list)
for l in open(f'{X}/gt.jsonl'):
    r = json.loads(l); gt[r['binary']].append(r)
dem = demangle_many([r['name'] for rs in gt.values() for r in rs])
rows = []; skipped = collections.Counter(); ctx_any = 0
for b, rs in sorted(gt.items()):
    p = f'{X}/decomp/{b}.json'
    if not os.path.exists(p): skipped['no_decomp'] += len(rs); continue
    dec = json.load(open(p)); addrs = sorted(dec.keys(), key=lambda a: int(a, 16)); idx = {a: i for i, a in enumerate(addrs)}
    ev = [fn_evidence(dec[a].get('code', '')) for a in addrs]; g2i = {}
    for a in addrs:
        m = GNAME_RE.search(dec[a].get('ghidra_name', '') or '')
        if m: g2i[int(m.group(1), 16)] = idx[a]
    callees = collections.defaultdict(set); callers = collections.defaultdict(set)
    for a in addrs:
        i = idx[a]
        for h in REF_RE.findall(dec[a].get('code', '')):
            j = g2i.get(int(h, 16))
            if j is not None and j != i: callees[i].add(j); callers[j].add(i)
    for r in rs:
        a = r['entry_addr']; e = dec.get(a)
        if not e or 'code' not in e: skipped['addr_missing'] += 1; continue
        code = e['code'].replace(e['ghidra_name'], '[MASK]', 1)
        if '[MASK]' not in code: skipped['mask'] += 1; continue
        i = idx[a]; src = sorted(callees[i] | callers[i])[:CALL_FN_CAP]; ctx = rank(ev, src) if src else ''
        ctx_any += bool(ctx)
        rows.append({**r, 'canon': canon(r['name'], dem), 'code': f'/* module context: {ctx} */\n{code}', 'has_ctx': int(bool(ctx))})
print('EFFECT rows', len(rows), 'skipped', dict(skipped), 'with_ctx', round(ctx_any / max(1, len(rows)), 3), flush=True)
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
tok = AutoTokenizer.from_pretrained(CKPT); model = AutoModelForSeq2SeqLM.from_pretrained(CKPT).cuda().eval()
order = sorted(range(len(rows)), key=lambda i: len(rows[i]['code'])); BS = 32
preds = [''] * len(rows); confs = [0.0] * len(rows); Q = torch.empty(len(rows), model.config.d_model)
with torch.no_grad():
    for s in range(0, len(order), BS):
        ids = order[s:s + BS]; x = tok([rows[i]['code'] for i in ids], max_length=1280, truncation=True, padding=True, return_tensors='pt').to('cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            seq = model.generate(input_ids=x.input_ids, attention_mask=x.attention_mask, max_new_tokens=24, num_beams=1)
            labels = seq[:, 1:].clone(); labels[labels == tok.pad_token_id] = -100
            out = model(input_ids=x.input_ids, attention_mask=x.attention_mask, labels=labels)
            lp = torch.log_softmax(out.logits.float(), dim=-1); tgt = labels.clone(); tgt[tgt == -100] = 0
            tl = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1); mk = (labels != -100).float(); conf = torch.exp((tl * mk).sum(1) / mk.sum(1).clamp(min=1))
            h = model.get_encoder()(input_ids=x.input_ids, attention_mask=x.attention_mask).last_hidden_state
        m = x.attention_mask.unsqueeze(-1); e = (h * m).sum(1) / m.sum(1).clamp(min=1)
        Q[ids] = torch.nn.functional.normalize(e.float(), dim=-1).cpu()
        for k, (i, p) in enumerate(zip(ids, tok.batch_decode(seq, skip_special_tokens=True))):
            preds[i] = '_'.join(p.strip().split()); confs[i] = float(conf[k])
E = torch.nn.functional.normalize(torch.load(f'{WS}/results/c_lmemb_knn_cg/train_emb.pt', weights_only=True).float(), dim=1).cuda()
names = [json.loads(l)['name'] for l in open(f'{WS}/results/a4_ctx_callgraph_dm/train.jsonl')]; assert len(names) == E.shape[0]
with open(f'{X}/preds.tsv', 'w') as fh:
    fh.write('binary\tentry_addr\tpackage\tarch\topt\tname\tcanon\thas_ctx\tpred_R\ts1\tmargin\tpred_G\tc_gen\n')
    for s in range(0, len(rows), 2048):
        v, ix = (Q[s:s + 2048].cuda() @ E.T).topk(2, dim=1)
        for j in range(v.shape[0]):
            r = rows[s + j]; i = s + j
            fh.write(f"{r['binary']}\t{r['entry_addr']}\t{r['package']}\t{r['arch']}\t{r['opt']}\t{r['name']}\t{r['canon']}\t{r['has_ctx']}\t{names[int(ix[j,0])]}\t{float(v[j,0]):.4f}\t{float(v[j,0]-v[j,1]):.4f}\t{preds[i]}\t{confs[i]:.4f}\n")
print('EFFECT preds written', len(rows), flush=True)
