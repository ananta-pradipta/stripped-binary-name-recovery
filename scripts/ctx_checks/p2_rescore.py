import json,csv,re,subprocess,collections,sys
import numpy as np
exec(open("scripts/ctx_checks/baseline_fn_dump.py").read().split("def sg_clean")[0])
mi=json.load(open("data/match_index_v2.json")); m={(r["binary"],r["bap_name"]):r["entry_addr"] for r in mi}; del mi
rows=[r for r in csv.DictReader(open("results/ctx_layout/final_tables_cg_dump.json_fnrecords.tsv"),delimiter="\t") if r["tier"]=="test"]
ct={(r["binary"],r["entry_addr"]):(r["canon_true"],r["package"],r["setting"]) for r in rows}
p2={}
for r in csv.DictReader(open("results/p2_preds_greedy.tsv"),delimiter="\t"):
    if r["tier"]!="test": continue
    a=m.get((r["binary"],r["bap_name"]))
    if a: p2[(r["binary"],a)]=r["pred"]
demangle(list(p2.values()))
print("coverage",sum(k in p2 for k in ct),"of",len(ct))
g=collections.defaultdict(list); fs=[]; em=[]
for k in ct:
    c=canon(p2[k]) if k in p2 else ""; f=prf(c,ct[k][0]) if c else 0.0
    g[ct[k][1]].append(f); fs.append(f); em.append(c==ct[k][0])
pk={p:np.mean(v) for p,v in g.items()}; st={ct[k][1]:ct[k][2] for k in ct}
print("EFFECT: P2 decoder common keys fn %.4f pkg %.4f EM %.4f FT %.4f RST %.4f"%(np.mean(fs),np.mean(list(pk.values())),np.mean(em),np.mean([v for p,v in pk.items() if st[p]=="FT"]),np.mean([v for p,v in pk.items() if st[p]=="NCT"])))
