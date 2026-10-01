#!/usr/bin/env python3
"""Flags test functions whose canonical name occurs literally in the model input (runs in the HPC workspace). Output: name_visible_flags.tsv
Inputs: results/dualhead_v2/final_cg/ (frozen per-function records and prediction dumps)."""
import json,re,csv
PFX=re.compile(r"^/\* (?:module|call) context: ?(.*?) \*/\n", re.S)
ct={}
for r in csv.DictReader(open("results/ctx_layout/final_tables_cg_dump.json_fnrecords.tsv"),delimiter="\t"):
    if r["tier"]=="test": ct[(r["binary"],r["entry_addr"])]=r["canon_true"]
n=v=0
with open("results/ctx_layout/name_visible_flags.tsv","w") as fh:
    fh.write("binary\tentry_addr\tvisible_body\tvisible_any\n")
    for l in open("results/a4_ctx_callgraph_dm/test.jsonl"):
        r=json.loads(l); k=(r["binary"],r["addr"])
        if k not in ct: continue
        c=ct[k]; code=r["code"]; m=PFX.match(code); body=code[m.end():] if m else code
        vb=len(c)>=4 and c.lower() in body.lower(); va=len(c)>=4 and c.lower() in code.lower()
        fh.write(f"{k[0]}\t{k[1]}\t{int(vb)}\t{int(va)}\n"); n+=1; v+=vb
print("rows",n,"visible",v,round(v/n,4))
