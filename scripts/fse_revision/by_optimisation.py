#!/usr/bin/env python3
"""Package-level F1 by optimisation level on packages built at O0-O3 (RQ6). Output: by_optimisation.json
Inputs: results/dualhead_v2/final_cg/ (frozen per-function records and prediction dumps)."""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))  # repo root
import csv, numpy as np, collections, re, json
D='results/dualhead_v2/final_cg'
R=[r for r in csv.DictReader(open(f'{D}/fnrecords_cg.tsv'),delimiter='\t') if r['tier']=='test']
B={(r['binary'],r['entry_addr']):r for r in csv.DictReader(open(f'{D}/baseline_fn_dump.tsv'),delimiter='\t')}
rows=[]
for r in R:
    m=re.search(r'_(O[0-3s])$',r['binary']); opt=m.group(1) if m else '?'
    u=r['use_R']=='1'; k=(r['binary'],r['entry_addr'])
    rows.append(dict(pkg=r['package'],opt=opt,cc='clang' if '_clang_' in r['binary'] else 'gcc',set=r['setting'],S=float(r['f1_R']) if u else float(r['f1_A']),R=float(r['f1_R']),G=float(r['f1_A']),SG=float(B[k]['symgen_f1']),useR=u))
print(collections.Counter(x['opt'] for x in rows))
# packages present at all four levels (paired)
pk_opts=collections.defaultdict(set)
for x in rows: pk_opts[x['pkg']].add(x['opt'])
paired=[p for p,o in pk_opts.items() if {'O0','O1','O2','O3'}<=o]
out={}
for o in ('O0','O1','O2','O3'):
    res={}
    for h in ('S','R','G','SG'):
        g=collections.defaultdict(list)
        for x in rows:
            if x['opt']==o and x['pkg'] in paired: g[x['pkg']].append(x[h])
        res[h]=float(np.mean([np.mean(v) for v in g.values()]))
    n=sum(1 for x in rows if x['opt']==o and x['pkg'] in paired); toR=np.mean([x['useR'] for x in rows if x['opt']==o and x['pkg'] in paired])
    out[o]={**{h:round(v,3) for h,v in res.items()},'n':n,'toR':round(float(toR),3)}
    print(o,out[o])
print('paired packages',len(paired),'of',len(pk_opts))
# FT only
for o in ('O0','O1','O2','O3'):
    g=collections.defaultdict(list)
    for x in rows:
        if x['opt']==o and x['pkg'] in paired and x['set']=='FT': g[x['pkg']].append(x['S'])
    print('FT',o,round(np.mean([np.mean(v) for v in g.values()]),3), len(g))
json.dump({'paired_packages':len(paired),'by_opt':out},open(f'{D}/by_optimisation.json','w'),indent=1)
