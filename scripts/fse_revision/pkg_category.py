#!/usr/bin/env python3
"""Package-level F1 by name category and transfer setting for every system (Fig. 5b, Table 6). Output: pkg_category.json
Inputs: results/dualhead_v2/final_cg/ (frozen per-function records and prediction dumps)."""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))  # repo root
import csv, collections, numpy as np, json
D='results/dualhead_v2/final_cg'
R=[r for r in csv.DictReader(open(f'{D}/fnrecords_cg.tsv'),delimiter='\t') if r['tier']=='test']
B={(r['binary'],r['entry_addr']):r for r in csv.DictReader(open(f'{D}/baseline_fn_dump.tsv'),delimiter='\t')}
rows=[]
for r in R:
    b=B[(r['binary'],r['entry_addr'])]; u=r['use_R']=='1'
    fR,fA=float(r['f1_R']),float(r['f1_A']); eR,eA=int(r['em_R']),int(r['em_A'])
    rows.append(dict(pkg=r['package'],set='RST' if r['setting']=='NCT' else 'FT',cat=r['category'],
      R=(fR,eR),G=(fA,eA),S=(fR,eR) if u else (fA,eA),SG=(float(b['symgen_f1']),int(b['symgen_em'])),BL=(float(b['blens_f1']),int(b['blens_em']))))
def pkg(sel,h,i=0):
    g=collections.defaultdict(list)
    for x in rows:
        if sel(x): g[x['pkg']].append(x[h][i])
    return np.mean([np.mean(v) for v in g.values()]), len(g), sum(len(v) for v in g.values())
out={}
H=['SG','BL','R','G','S']
print('overall pkg', {h:round(pkg(lambda x:True,h)[0],3) for h in H})
for c in ('seen','novel-known','novel-OOV'):
    out[c]={h:(round(pkg(lambda x:x['cat']==c,h)[0],3),round(pkg(lambda x:x['cat']==c,h,1)[0],3)) for h in H}; print(c, pkg(lambda x:x['cat']==c,'S')[1:], out[c])
nov={h:round(pkg(lambda x:x['cat']!='seen',h)[0],3) for h in H}; print('novel(all) pkg',nov)
for s in ('RST','FT'):
    for c in ('seen','novel-known','novel-OOV'):
        sel=lambda x,s=s,c=c:x['set']==s and x['cat']==c
        print(s,c,pkg(sel,'S')[1:],{h:round(pkg(sel,h)[0],3) for h in ('R','G','S')})
json.dump(out,open(f'{D}/pkg_category.json','w'))
