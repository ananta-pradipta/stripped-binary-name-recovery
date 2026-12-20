#!/usr/bin/env python3
"""E4: near-duplicate audit summary from neardup_maxjac.tsv (scripts/ctx_checks/neardup_audit.py). Output: E4_neardup.json
Inputs: results/dualhead_v2/final_cg/ (frozen per-function records and prediction dumps)."""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))  # repo root
import csv, numpy as np, collections, json
D='results/dualhead_v2/final_cg'
J={(r['binary'],r['entry_addr']):r for r in csv.DictReader(open(f'{D}/neardup_maxjac.tsv'),delimiter='\t')}
R=[r for r in csv.DictReader(open(f'{D}/fnrecords_cg.tsv'),delimiter='\t') if r['tier']=='test']
B={(r['binary'],r['entry_addr']):r for r in csv.DictReader(open(f'{D}/baseline_fn_dump.tsv'),delimiter='\t')}
rows=[]
for r in R:
    k=(r['binary'],r['entry_addr']); j=J.get(k)
    u=r['use_R']=='1'
    rows.append(dict(pkg=r['package'],set='FT' if r['setting']=='FT' else 'RST',jac=float(j['max_jaccard']) if j else np.nan,nsh=int(j['n_shingles']) if j else 0,
        S=float(r['f1_R']) if u else float(r['f1_A']),R=float(r['f1_R']),G=float(r['f1_A']),SG=float(B[k]['symgen_f1']),cat=r['category']))
print('coverage',sum(not np.isnan(x['jac']) for x in rows),len(rows))
out={}
for st in ('FT','RST'):
    j=np.array([x['jac'] for x in rows if x['set']==st and not np.isnan(x['jac'])])
    out[st]={'n':len(j),'median':float(np.median(j)),'>=0.5':float((j>=0.5).mean()),'>=0.8':float((j>=0.8).mean()),'>=0.9':float((j>=0.9).mean()),'>=0.95':float((j>=0.95).mean())}
    print(st,{k:round(v,3) for k,v in out[st].items()})
# small functions caveat
for st in ('FT',):
    sm=[x for x in rows if x['set']==st and x['jac']>=0.9]
    print('FT >=0.9: n',len(sm),'median shingles',np.median([x['nsh'] for x in sm]),'seen share',np.mean([x['cat']=='seen' for x in sm]))
def pk(rows,h,sel):
    g=collections.defaultdict(list)
    for x in rows:
        if sel(x): g[x['pkg']].append(x[h])
    return {p:np.mean(v) for p,v in g.items()}
for th in (0.8,0.9):
    sel=lambda x,th=th: np.isnan(x['jac']) or x['jac']<th
    res={h:pk(rows,h,sel) for h in ('S','R','G','SG')}
    tot={h:np.mean(list(v.values())) for h,v in res.items()}
    ft={h:np.mean([v for p,v in res[h].items() if any(y['set']=='FT' and y['pkg']==p for y in rows[:1])] ) for h in res}
    setp={x['pkg']:x['set'] for x in rows}
    ft={h:np.mean([v for p,v in res[h].items() if setp[p]=='FT']) for h in res}; rst={h:np.mean([v for p,v in res[h].items() if setp[p]=='RST']) for h in res}
    rng=np.random.default_rng(0); ks=sorted(res['S']); d=np.array([res['S'][p]-res['SG'][p] for p in ks]); bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(10000)]
    n_ex=sum(1 for x in rows if not sel(x))
    print(f'excl jac>={th}: removed {n_ex}; pkg', {h:round(v,3) for h,v in tot.items()}, 'FT',{h:round(v,3) for h,v in ft.items()},'RST',{h:round(v,3) for h,v in rst.items()}, 'S-SG',round(d.mean(),3),[round(np.percentile(bs,2.5),3),round(np.percentile(bs,97.5),3)])
    out[f'excl_{th}']={'removed':n_ex,'pkg':tot,'FT':ft,'RST':rst,'S-SG':[float(d.mean()),float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]}
json.dump(out,open(f'{D}/E4_neardup.json','w'),indent=1,default=float)
