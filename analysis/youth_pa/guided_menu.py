import os, re, json, zipfile, hashlib, pathlib, requests, pandas as pd, numpy as np
from scipy.stats import spearmanr
import statsmodels.formula.api as smf
ROOT=pathlib.Path("youth_work")
OUT=pathlib.Path("youth_guided_results")
ROOT.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
FILES={"Participants_data.zip":"2fa26d938a615affec3abf0f15a9311e","Physical activity intensity data (10s).zip":"429bd37cb539405d4f90d44556ab76b4","Physical activity intensity data.zip":"340418fe0801d07cf2141ca64e94d6a7","Accelerometry data.zip":"5a586dacc0953d3b3b92acf513c0a8f7"}
def download(name, md5):
    p=ROOT/name
    if not p.exists():
        with requests.get("https://zenodo.org/records/20968390/files/"+requests.utils.quote(name,safe=""),params={"download":1},stream=True,timeout=(30,180)) as r:
            r.raise_for_status()
            with p.open("wb") as f:
                for chunk in r.iter_content(1024*1024): f.write(chunk)
    with p.open("rb") as f: actual=hashlib.file_digest(f,"md5").hexdigest()
    if actual!=md5: raise RuntimeError("Checksum mismatch: "+name)
    return p
def members(z, ext):
    return [n for n in z.namelist() if n.lower().endswith(ext) and "__MACOSX" not in n and not pathlib.PurePosixPath(n).name.startswith("._")]
def norm(x): return re.sub(r"[^a-z0-9\u4e00-\u9fff]","",str(x).lower())
def col(df,names):
    for n in names:
        for c in df.columns:
            if norm(c)==norm(n): return c
    return None
def idnorm(x):
    s=str(x).strip()
    return str(int(float(s))) if re.fullmatch(r"\d+(?:\.0+)?",s) else s.lower()
audit={}
p=download("Participants_data.zip",FILES["Participants_data.zip"])
with zipfile.ZipFile(p) as z:
    ns=members(z,".xlsx"); assert len(ns)==1
    meta=pd.read_excel(z.open(ns[0]))
audit["participant_shape"]=list(meta.shape)
audit["participant_columns"]=list(map(str,meta.columns))
idc=col(meta,["Participand ID","participant_id","participant id","ID","编号","学生编号","序号","subject id","student id","No."])
agec=col(meta,["age","age (years)","age (y)","年龄"])
gradec=col(meta,["grade","grade level","年级"])
sexc=col(meta,["gender","sex","性别"])
# Inspect schema without printing participant values.
if not idc or not agec:
    with zipfile.ZipFile(p) as z:
        book=pd.ExcelFile(z.open(ns[0]))
        for sheet in book.sheet_names:
            for header in range(4):
                candidate=pd.read_excel(book,sheet_name=sheet,header=header)
                ci=col(candidate,["Participand ID","participant_id","participant id","ID","编号","学生编号","序号","subject id","student id","No.","学生ID","受试者编号","被试编号","Participant","Participant number","Student number","ID number","受试者ID"])
                ca=col(candidate,["age","age (years)","age (y)","年龄","年龄（岁）","年龄(岁)","Age(year)","Age(yrs)","Age (years old)","Age (year)","Age (yrs.)"])
                if ci is not None and ca is not None:
                    meta=candidate; idc=ci; agec=ca
                    gradec=col(meta,["grade","grade level","年级"])
                    sexc=col(meta,["gender","sex","性别"])
                    break
            if idc is not None and agec is not None: break
audit["participant_shape"]=list(meta.shape)
audit["participant_columns"]=list(map(str,meta.columns))
audit["mapped_columns"]={"id":idc,"age":agec,"grade":gradec,"sex":sexc}
print("PARTICIPANT_SCHEMA", json.dumps(audit,ensure_ascii=False,default=str),flush=True)
def save():
    (OUT/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2,default=str))
    print("AUDIT",json.dumps(audit,ensure_ascii=False,default=str),flush=True)
save()
if not idc or not agec: raise RuntimeError("Participant schema requires review")
meta=meta.dropna(subset=[idc,agec]).copy()
meta["pid"]=meta[idc].map(idnorm)
meta["age"]=pd.to_numeric(meta[agec],errors="coerce")
assert meta.pid.is_unique and meta.age.between(5,20).all()
meta["sex"]=meta[sexc].astype(str) if sexc else "unknown"
audit["participants"]=len(meta); audit["age_summary"]=meta.age.describe().to_dict()
audit["sex_counts"]=meta.sex.value_counts().to_dict()
save()
ids=set(meta.pid)
def canon(s):
    return re.sub(r"[^a-z0-9]","",idnorm(s))
def key_numeric(s):
    # Accept only a single numeric identifier and an optional alphabetic prefix.
    m=re.fullmatch(r"(?:[a-z]+)?0*(\d+)",canon(s))
    return str(int(m.group(1))) if m else None
def mapping_for_archive(ns):
    global active_mapping, pid_index, activity_index
    active_mapping={}; pid_index=None; activity_index=None
    paths=[pathlib.PurePosixPath(n).parts for n in ns]
    if not paths: return
    candidates=[]
    for i in [-3,-2]:
        if min(map(len,paths))<abs(i): continue
        values=set(p[i] for p in paths)
        for label,func in [("exact",idnorm),("normalized",canon),("numeric",key_numeric)]:
            lookup={func(x):x for x in ids if func(x) is not None}
            if len(lookup)!=len(ids): continue
            match={v:lookup[func(v)] for v in values if func(v) in lookup}
            if len(set(match.values()))!=len(match): continue
            covered=sum(p[i] in match for p in paths)
            other=-2 if i==-3 else -3
            nactivities=len(set(p[other] for p in paths))
            candidates.append((covered,len(match),i,other,label,match,nactivities))
    print("PATH_SCHEMA",json.dumps({"levels":[{"index":i,"unique":len(set(p[i] for p in paths)),"examples":list(dict.fromkeys(re.sub(r"\\d","D",p[i]) for p in paths))[:6]} for i in [-3,-2]],"candidate_counts":[[a,b,i,j,l,k] for a,b,i,j,l,m,k in candidates],"id_shapes":list(dict.fromkeys(re.sub(r"\\d","D",x) for x in sorted(ids)))[:8]},ensure_ascii=False),flush=True)
    good=[x for x in candidates if x[0]==len(paths) and x[1]==125 and x[6]==13]
    if not good: return
    best=good[0]
    if any(x[2]!=best[2] or x[5]!=best[5] for x in good): raise RuntimeError("Ambiguous archive mapping")
    _,_,pid_index,activity_index,label,active_mapping,_=best
    print("MAPPING_ACCEPTED",label,pid_index,activity_index,flush=True)
def resolve(n):
    if pid_index is None: return None
    p=pathlib.PurePosixPath(n).parts
    if p[pid_index] not in active_mapping: return None
    return active_mapping[p[pid_index]],norm(p[activity_index])


from sklearn.model_selection import RepeatedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from itertools import combinations
rng=np.random.default_rng(20261204)
meta["height"]=pd.to_numeric(meta["Height"],errors="coerce")
meta["weight"]=pd.to_numeric(meta["Weight"],errors="coerce")
# Detect cm vs m from the actual distribution, then check plausible bounds.
if meta.height.median()>100: meta["height"]/=100
assert meta.height.between(.8,2.1).all() and meta.weight.between(10,180).all()
meta["bmi"]=meta.weight/meta.height**2
meta["age_band"]=pd.cut(meta.age,[5,9,12,15,18],labels=False)
meta["female"]=(meta.sex=="girl").astype(int)
assert meta.sex.isin(["boy","girl"]).all()
rows=[]
for name in ["Physical activity intensity data.zip","Physical activity intensity data (10s).zip"]:
    p=download(name,FILES[name])
    with zipfile.ZipFile(p) as z:
        ns=members(z,".xlsx"); mapping_for_archive(ns)
        assert len(ns)==1625 and all(resolve(n) is not None for n in ns)
        for n in ns:
            d=pd.read_excel(z.open(n)); pid,act=resolve(n)
            v=pd.to_numeric(d["METs"],errors="coerce")
            assert np.isfinite(v).all() and (v>=0).all()
            rows.append({"pid":pid,"activity":act,"source":"10s" if "(10s)" in name else "raw","met":v.mean()})
m=pd.DataFrame(rows)
assert not m.duplicated(["pid","activity","source"]).any()

from collections import Counter
out=[]; sub=[]; choice=[]
for src,g in m.groupby("source"):
    wide=g.pivot(index="pid",columns="activity",values="met").sort_index()
    assert wide.shape==(125,13) and wide.notna().all().all()
    dem=meta.set_index("pid").loc[wide.index]
    x=wide.to_numpy(); acts=np.array(wide.columns); n,k=x.shape
    X=dem[["age","female","height","bmi"]].to_numpy()
    groups={"girl":dem.female.to_numpy()==1,"boy":dem.female.to_numpy()==0}
    for a in range(4): groups["age_"+str(a)]=dem.age_band.to_numpy()==a
    for label,lo,hi in [("3to6",3,6),("4to6",4,6),("4to7",4,7),("5to7",5,7),("atleast6",6,np.inf)]:
        y=(x>=lo)&(x<hi)
        for scope in ["all","ball"]:
            pool=list(range(k)) if scope=="all" else [i for i,a in enumerate(acts) if a in ["badminton","basketballdribblingthroughcones","basketballshooting","soccerdribblingthroughcones","soccerpassing"]]
            assert len(pool)==(13 if scope=="all" else 5)
            candidates={s:np.array(list(combinations(pool,s))) for s in [1,2,3]}
            # All outcomes are held-out, except the explicitly labeled attainable upper bound.
            scores={s:np.zeros((n,4)) for s in [1,2,3]}; counts=np.zeros(n); menus={s:Counter() for s in scores}
            for tr,te in RepeatedKFold(n_splits=5,n_repeats=10,random_state=20261204).split(X):
                scaler=StandardScaler().fit(X[tr]); xt=scaler.transform(X[tr]); xv=scaler.transform(X[te])
                pred=np.zeros((len(te),k))
                for a in pool:
                    if np.unique(y[tr,a]).size<2: pred[:,a]=(y[tr,a].sum()+1)/(len(tr)+2)
                    else: pred[:,a]=LogisticRegression(C=.1,max_iter=1000).fit(xt,y[tr,a]).predict_proba(xv)[:,1]
                for s,comb in candidates.items():
                    z=y[tr][:,comb]
                    cover=z.any(axis=2).mean(axis=0); mean=z.mean(axis=(0,2))
                    best=comb[np.lexsort((-mean,-cover))[0]]
                    v=y[te][:,best]
                    guided=v[np.arange(len(te)),pred[:,best].argmax(axis=1)]
                    # Training-only demographic guidance versus chance choice and oracle access.
                    scores[s][te]+=np.c_[v.any(axis=1),v.mean(axis=1),guided,v.all(axis=1)]
                    menus[s][tuple(acts[best])]+=1
                counts[te]+=1
            assert (counts==10).all()
            for s in scores:scores[s]/=counts[:,None]
            # Conditional participant bootstrap does not retrain models; descriptive uncertainty only.
            idx=rng.integers(0,n,size=(5000,n))
            for s,z in scores.items():
                d=np.c_[z[:,0]-scores[1][:,0],z[:,2]-scores[1][:,2],z[:,2]-z[:,1]]
                b=d[idx].mean(axis=1)
                row={"source":src,"target":label,"scope":scope,"k":s,"availability":z[:,0].mean(),"random":z[:,1].mean(),"guided":z[:,2].mean(),"all_options":z[:,3].mean(),"delta_access":d[:,0].mean(),"delta_guided_vs_single":d[:,1].mean(),"delta_guided_vs_random":d[:,2].mean(),"conditional_ci":np.quantile(b,[.025,.975],axis=0).T.tolist(),"menu":list(menus[s].most_common(1)[0][0]),"menu_folds":menus[s].most_common(1)[0][1]}
                print("GUIDED",json.dumps(row),flush=True);out.append(row)
                for group,mask in groups.items():
                    q={"source":src,"target":label,"scope":scope,"k":s,"group":group,"n":int(mask.sum()),"availability":z[mask,0].mean(),"random":z[mask,1].mean(),"guided":z[mask,2].mean(),"gain_access":d[mask,0].mean()}
                    sub.append(q);print("SUBGROUP",json.dumps(q),flush=True)
            # Full-sample fixed walking pair is descriptive; exact paired gain and coverage counts.
            if scope=="all":
                pair=[list(acts).index("briskwalking"),list(acts).index("slowwalking")]
                vv=y[:,pair]; table={"source":src,"target":label,"n":n,"brisk_only":int((vv[:,0]&~vv[:,1]).sum()),"slow_only":int((~vv[:,0]&vv[:,1]).sum()),"both":int(vv.all(axis=1).sum()),"neither":int((~vv.any(axis=1)).sum())}
                choice.append(table);print("FIXED_WALK",json.dumps(table),flush=True)
pd.DataFrame(out).to_csv(OUT/"guided_cv.csv",index=False)
pd.DataFrame(sub).to_csv(OUT/"subgroup.csv",index=False)
pd.DataFrame(choice).to_csv(OUT/"fixed_walking.csv",index=False)
