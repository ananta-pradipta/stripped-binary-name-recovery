#!/usr/bin/env python3
"""tcpreplay CVE case + Punstrip name-in-input for the caller/callee system. Env OUT (system dir), DATA (rows dir)."""
import csv, json, os, re, collections
OUT=os.environ['OUT']; DATA=os.environ['DATA']
def split(n):
    n=n.replace(' ','').strip('_.'); n=re.sub(r'([a-z0-9])([A-Z])',r'\1_\2',n); n=re.sub(r'([A-Z]+)([A-Z][a-z])',r'\1_\2',n); return [t.lower() for t in re.split(r'[_.\-]+',n) if t]
def f1(p,t):
    p,t=split(p),split(t)
    if not p or not t: return 0.0
    pc,tc=collections.Counter(p),collections.Counter(t); tp=sum(min(pc[k],tc[k]) for k in pc)
    if not tp: return 0.0
    pr,rc=tp/len(p),tp/len(t); return 2*pr*rc/(pr+rc)
rows=[x for x in csv.DictReader(open(f'{OUT}/system_preds.tsv'),delimiter='\t') if x['tier']=='test']
code={}
for l in open(f'{DATA}/test.jsonl'):
    r=json.loads(l); code[(r['binary'],r['addr'])]=r['code']
rep={}
tcp=[x for x in rows if '/tcpreplay/' in x['binpath']]
def body(c): return re.sub(r'^/\*.*?\*/','',c,flags=re.S)
vis=lambda x: len(x['true'])>=4 and x['true'].lower() in body(code.get((x['binary'],x['addr']),'')).lower()
rep['tcpreplay']={'n':len(tcp),'binaries':sorted({x['binpath'].split('/')[-1] for x in tcp}),'F1':sum(f1(x['pred'],x['true']) for x in tcp)/len(tcp),'EM':sum(x['pred']==x['true'] for x in tcp)/len(tcp),
   'name_in_string_share':sum(vis(x) for x in tcp)/len(tcp)}
nv=[x for x in tcp if not vis(x)]; rep['tcpreplay']['not_visible']={'n':len(nv),'F1':sum(f1(x['pred'],x['true']) for x in nv)/len(nv),'EM':sum(x['pred']==x['true'] for x in nv)/len(nv)}
for fn in ('dlt_en10mb_encode','get_l2len','packet2tree','get_next_packet','get_ipv4','dlt_en10mb_decode'):
    hits=[x for x in tcp if x['true']==fn]
    rep['tcpreplay'][fn]=[{'bin':x['binpath'].split('/')[-1],'pred':x['pred'],'head':x['head'],'confR':x['confR'],'confA':x['confA']} for x in hits]
allv=[vis(x) for x in rows if len(x['true'])>=4]; rep['punstrip_name_in_input']=sum(allv)/len(allv)
rep['head_share_R']=sum(x['head']=='R' for x in rows)/len(rows)
json.dump(rep,open(f'{OUT}/case_tcpreplay.json','w'),indent=1); print(json.dumps(rep,indent=1)[:3000])
