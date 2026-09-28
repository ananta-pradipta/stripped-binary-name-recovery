#!/usr/bin/env python3
"""2x3 transfer-setting x identifier-category table for R, G, routed (MLP seed 42, val-fit) on the current (address-head) system."""
import csv, json, re, subprocess, collections, sys
import numpy as np, torch
WS='/project/hz79/_shared/cs785/dh2'
sys.path.insert(0, f'{WS}/scripts/ctx_checks')
def my_split(name):
    n=name.replace(' ','').strip('_.'); n=re.sub(r'([a-z0-9])([A-Z])',r'\1_\2',n); n=re.sub(r'([A-Z]+)([A-Z][a-z])',r'\1_\2',n)
    return [t.lower() for t in re.split(r'[_.\-]+',n) if t]
def my_f1(p,t):
    p,t=(my_split(p) if p else []),my_split(t)
    if not p and not t: return 1.0
    if not p or not t: return 0.0
    pc,tc=collections.Counter(p),collections.Counter(t); tp=sum(min(pc[k],tc[k]) for k in pc)
    if not tp: return 0.0
    pr,rc=tp/len(p),tp/len(t); return 2*pr*rc/(pr+rc)
_D={}
def dem(names):
    todo=sorted({n for n in names if n and n.startswith('_Z') and n not in _D})
    for i in range(0,len(todo),5000):
        ch=todo[i:i+5000]; r=subprocess.run(['c++filt'],input='\n'.join(ch),capture_output=True,text=True); _D.update(dict(zip(ch,r.stdout.splitlines())))
def canon(n):
    n=_D.get(n,n); n=re.sub(r'\(.*\)$','',n); n=re.sub(r'<[^<>]*>','',n); n=re.sub(r'<[^<>]*>','',n)
    parts=n.split('::')[-2:] if '::' in n else [n]; return '_'.join(p for p in parts if p)
proto={}
for t in ('val','test'):
    for l in open(f'{WS}/results/baseline_protocol_v2/{t}.jsonl'):
        r=json.loads(l); proto[(t,r['binary'],r['entry_addr'])]=r
def lp(p):
    d={}
    for x in csv.DictReader(open(p),delimiter='\t'):
        if x['tier'] in ('val','test'): d[(x['tier'],x['binary'],x['entry_addr'])]=(x['pred'],float(x['conf']))
    return d
R=lp(f'{WS}/results/c_lmemb_knn/preds.tsv'); A=lp(f'{WS}/results/a4_codet5p220m_modctx_dm_v1/val_test_preds.tsv')
keys=sorted(set(R)&set(A)&set(proto))
train=[json.loads(l)['name'] for l in open(f'{WS}/results/baseline_protocol_v2/train.jsonl')]
dem(train+[proto[k]['name'] for k in keys]+[R[k][0] for k in keys]+[A[k][0] for k in keys])
tc={canon(n) for n in train}; ts=set()
for c in tc: ts.update(my_split(c))
def cat(ct): return 'seen' if ct in tc else ('novel-known' if all(t in ts for t in my_split(ct)) else 'novel-OOV')
CT={k:canon(proto[k]['name']) for k in keys}; fR={k:my_f1(canon(R[k][0]),CT[k]) for k in keys}; fA={k:my_f1(canon(A[k][0]),CT[k]) for k in keys}
eR={k:float(canon(R[k][0])==CT[k]) for k in keys}; eA={k:float(canon(A[k][0])==CT[k]) for k in keys}
torch.set_num_threads(8)
Etr=torch.nn.functional.normalize(torch.load(f'{WS}/results/c_lmemb_knn/train_emb.pt',weights_only=True).float(),dim=1); M={}
for t in ('val','test'):
    rows=[json.loads(l) for l in open(f'{WS}/results/a4_modctx/{t}.jsonl')]; E=torch.nn.functional.normalize(torch.load(f'{WS}/results/c_lmemb_knn/{t}_emb.pt',weights_only=True).float(),dim=1)
    for i in range(0,E.shape[0],2048):
        v,_=(E[i:i+2048]@Etr.T).topk(2,dim=1)
        for j in range(v.shape[0]): r=rows[i+j]; M[(t,r['binary'],r['addr'])]=float(v[j,0]-v[j,1])
from sklearn.neural_network import MLPClassifier; from sklearn.preprocessing import StandardScaler
val=[k for k in keys if k[0]=='val']; te=[k for k in keys if k[0]=='test']
X={k:[R[k][1],M[k],A[k][1],R[k][1]-A[k][1]] for k in keys}
Xv=np.array([X[k] for k in val]); Xt=np.array([X[k] for k in te]); yv=np.array([1 if fR[k]>=fA[k] else 0 for k in val]); wv=np.abs(np.array([fR[k]-fA[k] for k in val]))+1e-3
sc=StandardScaler().fit(Xv); rng=np.random.default_rng(42); idx=rng.choice(len(val),size=min(len(val)*3,60000),p=wv/wv.sum())
mlp=MLPClassifier((64,32),max_iter=800,early_stopping=True,random_state=42).fit(sc.transform(Xv[idx]),yv[idx]); ut=mlp.predict(sc.transform(Xt)).astype(bool)
out={}
for reg in ('FT','NCT'):
    for c in ('seen','novel-known','novel-OOV'):
        ks=[k for k,u in zip(te,ut) if proto[k]['regime']==reg and cat(CT[k])==c]; us={k:u for k,u in zip(te,ut)}
        if not ks: continue
        out[f'{reg}|{c}']={'n':len(ks),'R_f1':round(float(np.mean([fR[k] for k in ks])),3),'G_f1':round(float(np.mean([fA[k] for k in ks])),3),
            'routed_f1':round(float(np.mean([fR[k] if us[k] else fA[k] for k in ks])),3),'R_em':round(float(np.mean([eR[k] for k in ks])),3),'G_em':round(float(np.mean([eA[k] for k in ks])),3),
            'routed_em':round(float(np.mean([eR[k] if us[k] else eA[k] for k in ks])),3),'to_R':round(float(np.mean([us[k] for k in ks])),3)}
        print(reg,c,out[f'{reg}|{c}'],flush=True)
json.dump(out,open(f'{WS}/results/ctx_layout/cross_setting_category.json','w'),indent=1); print('EFFECT: cross table written')
