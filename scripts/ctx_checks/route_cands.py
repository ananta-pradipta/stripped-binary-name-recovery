import csv,json,re,collections,numpy as np,torch
W="/project/hz79/_shared/cs785/dh2"
def split(n):
    n=n.replace(" ","").strip("_."); n=re.sub(r"([a-z0-9])([A-Z])",r"\1_\2",n); n=re.sub(r"([A-Z]+)([A-Z][a-z])",r"\1_\2",n); return [t.lower() for t in re.split(r"[_.\-]+",n) if t]
def f1(p,t):
    p,t=split(p),split(t)
    if not p or not t: return 0.0
    pc,tc=collections.Counter(p),collections.Counter(t); tp=sum(min(pc[k],tc[k]) for k in pc)
    if not tp: return 0.0
    pr,rc=tp/len(p),tp/len(t); return 2*pr*rc/(pr+rc)
def lp(p):
    d={}
    for x in csv.DictReader(open(p),delimiter="\t"): d[(x["tier"],x["binary"],x["entry_addr"])]=(x["pred"],float(x["conf"]),x["true"],x["regime"],x["name_seen"]=="1")
    return d
R=lp(f"{W}/results/c_lmemb_knn_cg/preds.tsv"); A=lp(f"{W}/results/a4_codet5p220m_ctxcallgraph_dm_v1/val_test_preds.tsv")
PFX=re.compile(r"^/\* (?:module|call) context: ?(.*?) \*/\s*", re.S)
cands={}
for l in open(f"{W}/results/a4_ctx_callgraph_dm/test.jsonl"):
    r=json.loads(l); k=("test",r["binary"],r["addr"])
    if k not in R or k not in A: continue
    pr,cr_,tr,reg,seen=R[k]; pa,ca,_,_,_=A[k]; name=r["name"]
    if reg!="FT" or seen or pa!=name or pr==name: continue
    m=PFX.match(r["code"]); dig=m.group(1).strip() if m else ""; body=r["code"][m.end():] if m else r["code"]
    toks=[t for t in split(name) if len(t)>=3]; bl=body.lower()
    if not dig or not (80<=len(body)<=800) or any(t in bl for t in toks): continue
    hits=[t for t in toks if t in set(dig.split())]
    if len(hits)>=1 and name not in cands: cands[name]=(k,r["package"],hits,dig[:200],body[:500],pr,cr_,ca)
print("candidates",len(cands),flush=True)
Etr=torch.nn.functional.normalize(torch.load(f"{W}/results/c_lmemb_knn_cg/train_emb.pt",weights_only=True).float(),dim=1); torch.set_num_threads(8)
def margins(tier, only=None):
    rows=[json.loads(l) for l in open(f"{W}/results/a4_ctx_callgraph_dm/{tier}.jsonl")]; E=torch.nn.functional.normalize(torch.load(f"{W}/results/c_lmemb_knn_cg/{tier}_emb.pt",weights_only=True).float(),dim=1); M={}
    idx=[i for i,r in enumerate(rows) if only is None or (r["binary"],r["addr"]) in only]
    for j in range(0,len(idx),1024):
        ii=idx[j:j+1024]; v,_=(E[ii]@Etr.T).topk(2,dim=1)
        for a,i in enumerate(ii): M[(tier,rows[i]["binary"],rows[i]["addr"])]=float(v[a,0]-v[a,1])
    return M
Mv=margins("val"); Mt=margins("test", {(v[0][1],v[0][2]) for v in cands.values()})
val=[k for k in Mv if k in R and k in A]
X=lambda k:[R[k][1],Mv.get(k,Mt.get(k)),A[k][1],R[k][1]-A[k][1]]
fR={k:f1(R[k][0],R[k][2]) for k in val}; fA={k:f1(A[k][0],A[k][2]) for k in val}
Xv=np.array([X(k) for k in val]); yv=np.array([1 if fR[k]>=fA[k] else 0 for k in val]); wv=np.abs(np.array([fR[k]-fA[k] for k in val]))+1e-3
from sklearn.neural_network import MLPClassifier, MLPRegressor; from sklearn.preprocessing import StandardScaler
sc=StandardScaler().fit(Xv); rng=np.random.default_rng(42); idx=rng.choice(len(val),size=min(len(val)*3,60000),p=wv/wv.sum())
mlp=MLPClassifier((64,32),max_iter=800,early_stopping=True,random_state=42).fit(sc.transform(Xv[idx]),yv[idx])
uv=mlp.predict(sc.transform(Xv)).astype(bool); fv=np.array([fR[k] if u else fA[k] for k,u in zip(val,uv)])
reg=MLPRegressor((64,32),max_iter=800,early_stopping=True,random_state=42).fit(np.hstack([sc.transform(Xv),uv[:,None]]),fv)
out=[]
for name,(k,pkg,hits,dig,body,pr,cr_,ca) in cands.items():
    x=np.array([X(k)]); u=bool(mlp.predict(sc.transform(x))[0]); q=float(reg.predict(np.hstack([sc.transform(x),[[u]]]))[0])
    out.append((q,name,pkg,k,hits,round(cr_,3),round(ca,3),u,pr,dig,body))
out.sort(key=lambda x:-x[0])
for q,name,pkg,k,hits,s1,c,u,pr,dig,body in out[:15]:
    print("EFFECT q=%.3f %s %s %s hits=%s s1=%s c=%s toR=%s R=%s"%(q,name,pkg,k[1:],hits,s1,c,u,pr)); print("   digest:",dig); print("   body:",body.replace(chr(10)," ")[:360])
json.dump([{"q":o[0],"name":o[1],"pkg":o[2],"key":list(o[3]),"hits":o[4],"s1":o[5],"c":o[6],"toR":o[7],"R":o[8],"digest":o[9],"body":o[10]} for o in out],open(f"{W}/results/ctx_layout/running_candidates_q.json","w"),indent=1)
