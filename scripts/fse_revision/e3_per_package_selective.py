#!/usr/bin/env python3
"""E3: selective naming per package (quality-estimator ranking). Output: E3_per_package_selective.json
Inputs: results/dualhead_v2/final_cg/ (frozen per-function records and prediction dumps)."""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))  # repo root
import csv, numpy as np, collections, json
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
R=list(csv.DictReader(open('results/dualhead_v2/final_cg/fnrecords_cg.tsv'),delimiter='\t'))
for r in R:
    for c in ('s1','margin','c_gen','f1_R','f1_A'): r[c]=float(r[c])
    r['use_R']=int(r['use_R']); r['f']=r['f1_R'] if r['use_R'] else r['f1_A']
val=[r for r in R if r['tier']=='val']; test=[r for r in R if r['tier']=='test']
X=lambda rows: np.array([[r['s1'],r['margin'],r['c_gen'],r['s1']-r['c_gen']] for r in rows])
sc=StandardScaler().fit(X(val))
reg=MLPRegressor(hidden_layer_sizes=(64,32),max_iter=800,early_stopping=True,random_state=42).fit(np.hstack([sc.transform(X(val)),np.array([[r['use_R']] for r in val])]),[r['f'] for r in val])
q=reg.predict(np.hstack([sc.transform(X(test)),np.array([[r['use_R']] for r in test])]))
f=np.array([r['f'] for r in test]); o=np.argsort(-q)
print('global', {c:round(f[o[:int(round(c/100*len(f)))]].mean(),3) for c in (5,10,20,30,50,100)})
bins=np.clip((q*10).astype(int),0,9); print('ECE',round(sum((bins==b).mean()*abs(q[bins==b].mean()-f[bins==b].mean()) for b in range(10) if (bins==b).sum()),3))
g=collections.defaultdict(list)
for r,qq,ff in zip(test,q,f): g[r['package']].append((qq,ff,r['setting']))
rows=[]
for p,v in g.items():
    v.sort(key=lambda t:-t[0]); n=len(v); d={'pkg':p,'n':n,'set':'RST' if v[0][2]=='NCT' else 'FT','all':float(np.mean([t[1] for t in v]))}
    for c in (10,20,50): k=max(1,int(round(c/100*n))); d[str(c)]=float(np.mean([t[1] for t in v[:k]]))
    rows.append(d)
def summ(sel):
    rr=[d for d in rows if sel(d)]
    out={'n_pkg':len(rr)}
    for c in ('all','10','20','50'):
        a=np.array([d[c] for d in rr]); out[c]=(round(float(np.median(a)),3),round(float(np.percentile(a,25)),3),round(float(np.percentile(a,75)),3))
    for c in ('10','20','50'): out[f'improved@{c}']=f"{sum(d[c]>d['all'] for d in rr)}/{len(rr)}"
    return out
S={'all':summ(lambda d:True),'FT':summ(lambda d:d['set']=='FT'),'RST':summ(lambda d:d['set']=='RST')}
for k,v in S.items(): print(k,v)
qv=reg.predict(np.hstack([sc.transform(X(val)),np.array([[r['use_R']] for r in val])])); tau=float(np.quantile(qv,0.9))
print('tau(val top10%)',round(tau,3),'test coverage',round((q>=tau).mean(),3),'test F1 kept',round(f[q>=tau].mean(),3))
json.dump({'global':{c:float(f[o[:int(round(c/100*len(f)))]].mean()) for c in (5,10,20,30,50,100)},'per_package':S,'rows':rows},open('results/dualhead_v2/final_cg/E3_per_package_selective.json','w'),indent=1)
