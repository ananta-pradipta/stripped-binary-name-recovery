#!/usr/bin/env python3
"""Concatenate embedding shards per tier, run top-2 cosine kNN from val/test to the train index (CPU), write preds.tsv (a4_predict
format + margin) and eval.json. Env: IN_DIR (train/val/test.jsonl), SHARD_DIR (files {tier}_{start:07d}.pt), OUT_DIR."""
import json, os, glob, re, torch, sys
sys.path.insert(0, '/project/hz79/_shared/cs785/dh2')
from src.evaluation.metrics import split_name
IN=os.environ['IN_DIR']; SH=os.environ['SHARD_DIR']; OUT=os.environ['OUT_DIR']; os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','8')))
def f1_pair(pred, true):
    p=[t.lower() for t in split_name(pred)]; t=[x.lower() for x in split_name(true)]
    if not p or not t: return 0.0
    inter=0; tt=list(t)
    for x in p:
        if x in tt: tt.remove(x); inter+=1
    if not inter: return 0.0
    pr,rc=inter/len(p),inter/len(t); return 2*pr*rc/(pr+rc)
def load_tier(tier):
    rows=[json.loads(l) for l in open(f'{IN}/{tier}.jsonl')]
    files=sorted(glob.glob(f'{SH}/{tier}_*.pt'), key=lambda f:int(re.search(r'_(\d+)\.pt$',f).group(1)))
    E=torch.cat([torch.load(f, weights_only=True) for f in files]) if files else None
    assert E is not None and E.shape[0]==len(rows), (tier, None if E is None else E.shape, len(rows), files)
    torch.save(E, f'{OUT}/{tier}_emb.pt'); return rows, E
train, Etr=load_tier('train'); names=[r['name'] for r in train]; Etr=Etr.float()
report={}
with open(f'{OUT}/preds.tsv','w') as fh:
    fh.write('tier\tbinary\tentry_addr\ttrue\tpred\tregime\tname_seen\tf1_raw\tf1_v2\tconf\tmargin\n')
    for tier in ('val','test'):
        rows,E=load_tier(tier); E=E.float(); f1s=[]; ems=[]; strata={}
        for i in range(0, E.shape[0], 2048):
            v,ix=(E[i:i+2048]@Etr.T).topk(2, dim=1)
            for j in range(v.shape[0]):
                r=rows[i+j]; pn=names[int(ix[j,0])]; s=float(v[j,0]); mg=float(v[j,0]-v[j,1])
                f=f1_pair(pn, r['name']); em=pn==r['name']; f1s.append(f); ems.append(em)
                seen=bool(r.get('name_seen_in_train', r.get('name_seen')))
                for key in (r.get('regime','?'), 'seen' if seen else 'novel'): strata.setdefault(key, []).append((f,em))
                fh.write(f"{tier}\t{r['binary']}\t{r['addr']}\t{r['name']}\t{pn}\t{r.get('regime','?')}\t{int(seen)}\t{f:.3f}\t{f:.3f}\t{s:.4f}\t{mg:.4f}\n")
        rep={'n':len(f1s),'micro':sum(f1s)/len(f1s),'EM':sum(ems)/len(ems)}
        for k,v in strata.items(): rep[k]={'micro':sum(a for a,_ in v)/len(v),'EM':sum(b for _,b in v)/len(v),'n':len(v)}
        report[tier]=rep; print(f"EFFECT: merge_knn {tier} micro {rep['micro']:.4f} EM {rep['EM']:.4f}", flush=True)
json.dump(report, open(f'{OUT}/eval.json','w'), indent=1); print('EFFECT: merge done', flush=True)
