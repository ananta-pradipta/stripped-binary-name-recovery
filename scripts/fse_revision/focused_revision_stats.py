#!/usr/bin/env python3
"""Per-setting bootstrap CIs, per-binary switch, selective naming by setting. Output: focused_revision_stats.json
Inputs: results/dualhead_v2/final_cg/ (frozen per-function records and prediction dumps)."""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))  # repo root
import csv, numpy as np, collections, json
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
D='results/dualhead_v2/final_cg'
R=list(csv.DictReader(open(f'{D}/fnrecords_cg.tsv'),delimiter='\t'))
for r in R:
    for c in ('s1','margin','c_gen','f1_R','f1_A'): r[c]=float(r[c])
    r['use_R']=int(r['use_R']); r['f']=r['f1_R'] if r['use_R'] else r['f1_A']
val=[r for r in R if r['tier']=='val']; test=[r for r in R if r['tier']=='test']
B={(r['binary'],r['entry_addr']):r for r in csv.DictReader(open(f'{D}/baseline_fn_dump.tsv'),delimiter='\t')}
print('counts', collections.Counter(r['category'] for r in test))
# ---- per-binary switch
def pk(rows,vals):
    g=collections.defaultdict(list)
    for r,v in zip(rows,vals): g[r['package']].append(v)
    return {p:np.mean(v) for p,v in g.items()}
tau=0.9675
def binshare(rows):
    g=collections.defaultdict(list)
    for r in rows: g[r['binary']].append(r['s1']>=tau)
    return {b:np.mean(v) for b,v in g.items()}
bv=binshare(val); bt=binshare(test)
best=max(np.linspace(0,1,101),key=lambda th: np.mean([r['f1_R'] if bv[r['binary']]>=th else r['f1_A'] for r in val]))
ub=[bt[r['binary']]>=best for r in test]; vals=[r['f1_R'] if u else r['f1_A'] for r,u in zip(test,ub)]
p=pk(test,vals); setp={r['package']:r['setting'] for r in test}
print('per-binary switch th',round(best,2),'pkg',round(np.mean(list(p.values())),4),'fn',round(np.mean(vals),4),'FT',round(np.mean([v for k,v in p.items() if setp[k]=='FT']),4),'RST',round(np.mean([v for k,v in p.items() if setp[k]=='NCT']),4),'toR',round(np.mean(ub),3))
# ---- per-setting bootstrap
S={'S':[r['f'] for r in test],'G':[r['f1_A'] for r in test],'R':[r['f1_R'] for r in test],'SG':[float(B[(r['binary'],r['entry_addr'])]['symgen_f1']) for r in test],'BL':[float(B[(r['binary'],r['entry_addr'])]['blens_f1']) for r in test]}
P={h:pk(test,v) for h,v in S.items()}; P['switch']=p
rng=np.random.default_rng(0); out={}
for st in ('FT','NCT'):
    pkgs=sorted(k for k in P['S'] if setp[k]==st)
    for b in ('SG','G','R','BL','switch'):
        d=np.array([P['S'][k]-P[b][k] for k in pkgs]); bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(10000)]
        out[f'{st}:S-{b}']=(round(d.mean(),4),[round(np.percentile(bs,2.5),4),round(np.percentile(bs,97.5),4)],f'{(d>0).sum()}/{len(d)}')
pkgs=sorted(P['S']); d=np.array([P['S'][k]-P['switch'][k] for k in pkgs]); bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(10000)]
out['all:S-switch']=(round(d.mean(),4),[round(np.percentile(bs,2.5),4),round(np.percentile(bs,97.5),4)])
for k,v in out.items(): print(k,v)
# ---- selective by setting
X=lambda rows: np.array([[r['s1'],r['margin'],r['c_gen'],r['s1']-r['c_gen']] for r in rows])
sc=StandardScaler().fit(X(val)); reg=MLPRegressor(hidden_layer_sizes=(64,32),max_iter=800,early_stopping=True,random_state=42).fit(np.hstack([sc.transform(X(val)),np.array([[r['use_R']] for r in val])]),[r['f'] for r in val])
q=reg.predict(np.hstack([sc.transform(X(test)),np.array([[r['use_R']] for r in test])])); f=np.array(S['S'])
sel={}
for st,m in (('all',np.ones(len(test),bool)),('FT',np.array([r['setting']=='FT' for r in test])),('RST',np.array([r['setting']=='NCT' for r in test]))):
    qq,ff=q[m],f[m]; o=np.argsort(-qq); bins=np.clip((qq*10).astype(int),0,9)
    sel[st]={**{f'{c}%':round(float(ff[o[:max(1,int(round(c/100*len(ff))))]].mean()),3) for c in (5,10,20,50,100)},'ECE':round(float(sum((bins==b).mean()*abs(qq[bins==b].mean()-ff[bins==b].mean()) for b in range(10) if (bins==b).sum())),3),'n':int(m.sum())}
    print('selective',st,sel[st])
json.dump({'setting_bootstrap':out,'per_binary_switch':{'threshold':float(best),'pkg':float(np.mean(list(p.values())))},'selective_by_setting':sel},open(f'{D}/focused_revision_stats.json','w'),indent=1)
