#!/usr/bin/env python3
"""E2: results after excluding functions whose own name is visible in the input. Output: E2_literal_name_exclusion.json
Inputs: results/dualhead_v2/final_cg/ (frozen per-function records and prediction dumps)."""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))  # repo root
import csv, numpy as np, collections, json
D='results/dualhead_v2/final_cg'
R=[r for r in csv.DictReader(open(f'{D}/fnrecords_cg.tsv'),delimiter='\t') if r['tier']=='test']
B={(r['binary'],r['entry_addr']):r for r in csv.DictReader(open(f'{D}/baseline_fn_dump.tsv'),delimiter='\t')}
V={(r['binary'],r['entry_addr']):r for r in csv.DictReader(open(f'{D}/name_visible_flags.tsv'),delimiter='\t')}
rows=[]
for r in R:
    k=(r['binary'],r['entry_addr']); b=B[k]; u=r['use_R']=='1'
    fR,fA=float(r['f1_R']),float(r['f1_A']); eR,eA=int(r['em_R']),int(r['em_A'])
    rows.append(dict(pkg=r['package'],set='RST' if r['setting']=='NCT' else 'FT',cat=r['category'],vis=V[k]['visible_any']=='1',
      R=(fR,eR),G=(fA,eA),S=(fR,eR) if u else (fA,eA),SG=(float(b['symgen_f1']),int(b['symgen_em'])),BL=(float(b['blens_f1']),int(b['blens_em']))))
H=['SG','BL','R','G','S']
def agg(sel):
    ks=[x for x in rows if sel(x)]; out={}
    for h in H:
        g=collections.defaultdict(list)
        for x in ks: g[x['pkg']].append(x[h][0])
        pk={p:np.mean(v) for p,v in g.items()}
        out[h]={'pkg':np.mean(list(pk.values())),'fn':np.mean([x[h][0] for x in ks]),'em':np.mean([x[h][1] for x in ks]),
                'FT':np.mean([v for p,v in pk.items() if any(y['set']=='FT' and y['pkg']==p for y in ks[:0])] or [0])}
        out[h]['_pk']=pk
    return ks,out
setp={x['pkg']:x['set'] for x in rows}
res={}
for lab,sel in (('all',lambda x:True),('excluded (name not visible)',lambda x:not x['vis']),('visible only',lambda x:x['vis'])):
    ks,o=agg(sel); res[lab]=o
    print(f'== {lab}: n={len(ks)}')
    for h in H:
        pk=o[h]['_pk']; ft=np.mean([v for p,v in pk.items() if setp[p]=='FT']); rst=np.mean([v for p,v in pk.items() if setp[p]=='RST'])
        o[h]['FT']=ft; o[h]['RST']=rst
        print(f"  {h:3s} pkg {o[h]['pkg']:.4f} fn {o[h]['fn']:.4f} EM {o[h]['em']*100:.1f}% FT {ft:.4f} RST {rst:.4f}")
# category on excluded
for c in ('seen','novel-known','novel-OOV'):
    ks=[x for x in rows if not x['vis'] and x['cat']==c]
    print('excl',c,len(ks),{h:round(np.mean([x[h][0] for x in ks]),3) for h in H},'EM',{h:round(np.mean([x[h][1] for x in ks])*100,1) for h in ('R','G','S','SG')})
nov=[x for x in rows if not x['vis'] and x['cat']!='seen']; print('excl novel fn',{h:round(np.mean([x[h][0] for x in nov]),3) for h in H})
# bootstrap routed - SG, routed - G, routed - R on excluded (pkg)
rng=np.random.default_rng(0); o=res['excluded (name not visible)']; pk=sorted(o['S']['_pk'])
bo={}
for b in ('SG','BL','G','R'):
    d=np.array([o['S']['_pk'][p]-o[b]['_pk'][p] for p in pk]); bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(10000)]
    bo[b]=(round(d.mean(),4),[round(np.percentile(bs,2.5),4),round(np.percentile(bs,97.5),4)]); print('HyDRA -',b,bo[b])
# share of G EM hits visible
print('share of G EM in visible', round(sum(x['G'][1] for x in rows if x['vis'])/sum(x['G'][1] for x in rows),3), 'SG', round(sum(x['SG'][1] for x in rows if x['vis'])/sum(x['SG'][1] for x in rows),3))
json.dump({lab:{h:{k:float(v) for k,v in o[h].items() if k!='_pk'} for h in H} for lab,o in res.items()}|{'boot_excl':bo},open(f'{D}/E2_literal_name_exclusion.json','w'),indent=1)
