import csv,json,re,collections,numpy as np,torch,sys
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
    for x in csv.DictReader(open(p),delimiter="\t"): d[(x["tier"],x["binary"],x["entry_addr"])]=(x["pred"],float(x["conf"]),x["true"])
    return d
R=lp(f"{W}/results/c_lmemb_knn_cg/preds.tsv"); A=lp(f"{W}/results/a4_codet5p220m_ctxcallgraph_dm_v1/val_test_preds.tsv")
Etr=torch.nn.functional.normalize(torch.load(f"{W}/results/c_lmemb_knn_cg/train_emb.pt",weights_only=True).float(),dim=1); torch.set_num_threads(8)
def margins(tier, only=None):
    rows=[json.loads(l) for l in open(f"{W}/results/a4_ctx_callgraph_dm/{tier}.jsonl")]; E=torch.nn.functional.normalize(torch.load(f"{W}/results/c_lmemb_knn_cg/{tier}_emb.pt",weights_only=True).float(),dim=1); M={}
    idx=[i for i,r in enumerate(rows) if only is None or (r["binary"],r["addr"]) in only]
    for j in range(0,len(idx),1024):
        ii=idx[j:j+1024]; v,_=(E[ii]@Etr.T).topk(2,dim=1)
        for a,i in enumerate(ii): M[(tier,rows[i]["binary"],rows[i]["addr"])]=float(v[a,0]-v[a,1])
    return M
Mv=margins("val"); T=[("tar2_tar_O1","0x4370eb"),("patch2_patch_O1","0x40bc4b"),("fossil_fossil_O0","0x407c1a"),("jansson_array_O2","0x8120"),("libsodium_box_O0","0x78ac"),("mbedtls_cert_write_O0","0x4cdca"),("jansson_array_O0","0xc7b9"),("mbedtls_cert_write_O0","0x7a653"),("bdb_db_archive_O0","0x40576d")]; Mt=margins("test", set(T))
val=[k for k in Mv if k in R and k in A]
X=lambda k:[R[k][1],Mv.get(k,Mt.get(k)),A[k][1],R[k][1]-A[k][1]]
fR={k:f1(R[k][0],R[k][2]) for k in val}; fA={k:f1(A[k][0],A[k][2]) for k in val}
Xv=np.array([X(k) for k in val]); yv=np.array([1 if fR[k]>=fA[k] else 0 for k in val]); wv=np.abs(np.array([fR[k]-fA[k] for k in val]))+1e-3
from sklearn.neural_network import MLPClassifier, MLPRegressor; from sklearn.preprocessing import StandardScaler
sc=StandardScaler().fit(Xv); rng=np.random.default_rng(42); idx=rng.choice(len(val),size=min(len(val)*3,60000),p=wv/wv.sum())
mlp=MLPClassifier((64,32),max_iter=800,early_stopping=True,random_state=42).fit(sc.transform(Xv[idx]),yv[idx])
uv=mlp.predict(sc.transform(Xv)).astype(bool); fv=np.array([fR[k] if u else fA[k] for k,u in zip(val,uv)])
reg=MLPRegressor((64,32),max_iter=800,early_stopping=True,random_state=42).fit(np.hstack([sc.transform(Xv),uv[:,None]]),fv)
for b,a in T:
    k=("test",b,a)
    if k not in R: print("missing",k); continue
    x=np.array([X(k)]); u=mlp.predict(sc.transform(x)).astype(bool); q=reg.predict(np.hstack([sc.transform(x),u[:,None]]))
    print("EFFECT", b, a, "true", R[k][2], "features", [round(v,3) for v in X(k)], "route_to_R", bool(u[0]), "q_hat", round(float(q[0]),3), "R", R[k][0], "A", A[k][0], flush=True)
