import os, re, json, zipfile, hashlib, pathlib, requests, pandas as pd, numpy as np
from scipy.stats import spearmanr
import statsmodels.formula.api as smf
ROOT=pathlib.Path("youth_work")
OUT=pathlib.Path("youth_equity_calibration_results")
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



# Exploratory validation. All data-dependent choices use training participants only.
from collections import Counter
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
rng=np.random.default_rng(20261206)
results=[]
def report(tag,row):
    results.append({"analysis":tag,**row})
    print(tag,json.dumps(row,default=str),flush=True)
def interval(d):
    b=d[rng.integers(0,len(d),(4000,len(d)))].mean(axis=1)
    return [float(v) for v in np.quantile(b,[.025,.975])]
for src,g in m.groupby("source"):
    wide=g.pivot(index="pid",columns="activity",values="met").sort_index()
    assert wide.shape==(125,13) and wide.notna().all().all()
    dem=meta.set_index("pid").loc[wide.index]
    x=wide.to_numpy(); acts=np.array(wide.columns); n,k=x.shape
    age=dem.age.to_numpy(); female=dem.female.to_numpy()
    band=np.digitize(age,[10,13,16]); groups=[band==i for i in range(4)]+[female==i for i in range(2)]
    labels=["6-9","10-12","13-15","16-18","boys","girls"]
    assert min(v.sum() for v in groups)>=20
    folds=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=20261206).split(x,band))
    for boundary in [15,16]:
        lo=np.where(age<boundary,4.,3.)[:,None]; hi=np.where(age<boundary,7.,6.)[:,None]
        mod=(x>=lo)&(x<=hi); vig=x>hi
        pool=[i for i,a in enumerate(acts) if "leghopping" not in a]
        for target in ["moderate","joint"]:
            for size in [2,3]:
                cs=np.array(list(combinations(pool,size)))
                # Joint requires each individual to have both types of options, not merely group-level coverage.
                cov=mod[:,cs].any(axis=2)
                if target=="joint":cov=cov&vig[:,cs].any(axis=2)
                preds=np.zeros((n,3)); counts=np.zeros(n)
                chosen=[Counter() for _ in range(3)]
                for tr,te in folds:
                    avg=cov[tr].mean(axis=0)
                    rates=np.stack([cov[tr][v[tr]].mean(axis=0) for v in groups])
                    worst=rates.min(axis=0); gap=np.maximum(np.ptp(rates[:4],axis=0),np.ptp(rates[4:],axis=0))
                    # fairness strategy 1: overall coverage; strategy 2: maximin; strategy 3: minimize gap, subject to <= 2pp training loss.
                    eligible=np.flatnonzero(avg>=avg.max()-.02-1e-12)
                    idx=[np.lexsort((-worst,-avg))[0],np.lexsort((-avg,-worst))[0],eligible[np.lexsort((-avg[eligible],gap[eligible]))[0]]]
                    for h,j in enumerate(idx):
                        preds[te,h]+=cov[te,j];chosen[h][tuple(acts[cs[j]])]+=1
                    counts[te]+=1
                assert (counts==10).all();preds/=counts[:,None]
                for h,name in enumerate(["overall","maximin","gap_constrained"]):
                    p=preds[:,h]; rates=np.array([p[v].mean() for v in groups])
                    d=p-preds[:,0]
                    report("EQUITY",{"source":src,"boundary":boundary,"target":target,"k":size,"strategy":name,"overall":float(p.mean()),"worst":float(rates.min()),"age_gap":float(np.ptp(rates[:4])),"sex_gap":float(np.ptp(rates[4:])),"gain":float(d.mean()),"conditional_ci":interval(d),"groups":{lab:{"n":int(v.sum()),"coverage":float(p[v].mean()),"gain":float(d[v].mean()),"conditional_ci":interval(d[v])} for lab,v in zip(labels,groups)},"menu":list(chosen[h].most_common(1)[0][0]),"menu_folds":chosen[h].most_common(1)[0][1]})
        # Candidate pool excludes BOTH calibration activities for every comparator.
        slow=list(acts).index("slowwalking"); brisk=list(acts).index("briskwalking")
        cp=[j for j in pool if j not in [slow,brisk]]
        D=dem[["age","female","height","bmi"]].to_numpy()
        features={"demographics":D,"brisk":x[:,[brisk]],"slow_brisk":x[:,[slow,brisk]],"demographics_brisk":np.c_[D,x[:,brisk]],"demographics_slow_brisk":np.c_[D,x[:,[slow,brisk]]]}
        cs=np.array(list(combinations(cp,3)))
        for target,y in [("moderate",mod),("vigorous",vig)]:
            names=["uniform_best","random_choice",*features.keys(),"oracle"]
            scores=np.zeros((n,len(names))); counts=np.zeros(n); chosen=Counter()
            for tr,te in folds:
                z=y[tr][:,cs]
                menu=cs[np.lexsort((-z.mean(axis=(0,2)),-z.any(axis=2).mean(axis=0)))[0]]
                chosen[tuple(acts[menu])]+=1
                v=y[te][:,menu]
                single=y[tr][:,menu].mean(axis=0).argmax()
                scores[te,0]+=v[:,single];scores[te,1]+=v.mean(axis=1);scores[te,-1]+=v.any(axis=1)
                for h,(name,X) in enumerate(features.items(),2):
                    pp=[]
                    for j in menu:
                        yt=y[tr,j]
                        if np.unique(yt).size<2: p=np.full(len(te),(yt.sum()+1)/(len(tr)+2))
                        else:p=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000)).fit(X[tr],yt).predict_proba(X[te])[:,1]
                        pp.append(p)
                    scores[te,h]+=v[np.arange(len(te)),np.array(pp).T.argmax(axis=1)]
                counts[te]+=1
            assert (counts==10).all();scores/=counts[:,None]
            for h,name in enumerate(names):
                d=scores[:,h]-scores[:,0];dd=scores[:,h]-scores[:,2]
                report("CALIBRATION",{"source":src,"boundary":boundary,"target":target,"model":name,"coverage":float(scores[:,h].mean()),"gain_vs_uniform":float(d.mean()),"ci_uniform":interval(d),"gain_vs_demographics":float(dd.mean()),"ci_demographics":interval(dd),"menu":list(chosen.most_common(1)[0][0]),"menu_folds":chosen.most_common(1)[0][1]})
(OUT/"aggregate_results.json").write_text(json.dumps(results,indent=2))
