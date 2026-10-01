#!/usr/bin/env python3
"""E1: simple selectors (similarity threshold, margin threshold, logistic, GBT, per-binary switch) vs the adopted MLP router, fitted on validation, paired package bootstrap. Output: router_baselines_E1.json
Inputs: results/dualhead_v2/final_cg/ (frozen per-function records and prediction dumps)."""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))  # repo root
import csv, numpy as np, collections, json
R=list(csv.DictReader(open('results/dualhead_v2/final_cg/fnrecords_cg.tsv'),delimiter='\t'))
for r in R:
    for c in ('s1','margin','c_gen','f1_R','f1_A'): r[c]=float(r[c])
    r['use_R']=int(r['use_R'])
val=[r for r in R if r['tier']=='val']; test=[r for r in R if r['tier']=='test']
print(len(val),len(test))
def score(rows,use):
    f=np.array([r['f1_R'] if u else r['f1_A'] for r,u in zip(rows,use)])
    g=collections.defaultdict(list)
    for r,x in zip(rows,f): g[r['package']].append(x)
    pk={p:np.mean(v) for p,v in g.items()}
    out={'fn':f.mean(),'pkg':np.mean(list(pk.values())),'toR':np.mean(use)}
    for s in ('FT','NCT'):
        gg={p:v for p,v in pk.items() if any(rr['setting']==s for rr in rows if rr['package']==p)} if False else None
    return out,pk
setting={r['package']:r['setting'] for r in test}
def full(rows,use):
    o,pk=score(rows,use)
    o['FT_pkg']=np.mean([v for p,v in pk.items() if setting.get(p)=='FT']); o['RST_pkg']=np.mean([v for p,v in pk.items() if setting.get(p)=='NCT'])
    return o,pk
# threshold tuning on val
vs1=np.array([r['s1'] for r in val]); ts1=np.array([r['s1'] for r in test])
grid=np.round(np.arange(0.80,1.0001,0.0025),4)
def valfn(use): return np.mean([r['f1_R'] if u else r['f1_A'] for r,u in zip(val,use)])
def valpkg(use): return score(val,use)[0]['pkg']
best_fn=max(grid,key=lambda t: valfn(vs1>=t)); best_pkg=max(grid,key=lambda t: valpkg(vs1>=t))
vm=np.array([r['margin'] for r in val]); tm=np.array([r['margin'] for r in test])
mgrid=np.quantile(vm,np.linspace(0.5,0.999,200))
best_m=max(mgrid,key=lambda t: valfn(vm>=t))
print('tau s1 (val fn)',best_fn,'tau s1 (val pkg)',best_pkg,'margin tau',best_m)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
Xv=np.array([[r['s1'],r['margin'],r['c_gen'],r['s1']-r['c_gen']] for r in val]); Xt=np.array([[r['s1'],r['margin'],r['c_gen'],r['s1']-r['c_gen']] for r in test])
yv=np.array([1 if r['f1_R']>=r['f1_A'] else 0 for r in val]); wv=np.abs(np.array([r['f1_R']-r['f1_A'] for r in val]))+1e-3
sc=StandardScaler().fit(Xv)
lr=LogisticRegression(max_iter=2000).fit(sc.transform(Xv),yv,sample_weight=wv)
gb=GradientBoostingClassifier(random_state=42).fit(Xv,yv,sample_weight=wv)
cells={'generation only':np.zeros(len(test),bool),'retrieval only':np.ones(len(test),bool),
 f's1 threshold (tau={best_fn}, val fn)':ts1>=best_fn, f's1 threshold (tau={best_pkg}, val pkg)':ts1>=best_pkg,
 f'margin threshold':tm>=best_m,'logistic (weighted, 4 feat)':lr.predict(sc.transform(Xt)).astype(bool),
 'gradient boosting (weighted)':gb.predict(Xt).astype(bool),'MLP (adopted)':np.array([r['use_R']==1 for r in test]),
 'oracle':np.array([r['f1_R']>=r['f1_A'] for r in test])}
res={}; PK={}
for k,u in cells.items():
    o,pk=full(test,u); res[k]=o; PK[k]=pk
    print(f"{k:40s} pkg {o['pkg']:.4f} fn {o['fn']:.4f} FT {o['FT_pkg']:.4f} RST {o['RST_pkg']:.4f} toR {o['toR']:.3f}")
rng=np.random.default_rng(0); pk=sorted(PK['MLP (adopted)'])
def boot(a,b):
    d=np.array([PK[a][p]-PK[b][p] for p in pk]); bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(10000)]
    return round(d.mean(),4),[round(np.percentile(bs,2.5),4),round(np.percentile(bs,97.5),4)], f"{(d>0).sum()}/{len(d)}"
for b in [k for k in cells if k.startswith('s1 threshold') or k.startswith('margin') or k.startswith('logistic') or k.startswith('gradient')]:
    print('MLP -',b, boot('MLP (adopted)',b))
json.dump({'tau_fn':float(best_fn),'tau_pkg':float(best_pkg),'margin_tau':float(best_m),'results':{k:{kk:float(vv) for kk,vv in v.items()} for k,v in res.items()},
           'boot':{b:boot('MLP (adopted)',b) for b in cells if b not in ('MLP (adopted)',)}},open('results/dualhead_v2/final_cg/router_baselines_E1.json','w'),indent=1)
