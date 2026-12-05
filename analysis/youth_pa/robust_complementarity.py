import os, re, json, zipfile, hashlib, pathlib, requests, pandas as pd, numpy as np
from scipy.stats import spearmanr
import statsmodels.formula.api as smf
ROOT=pathlib.Path("youth_work")
OUT=pathlib.Path("youth_robust_results")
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

# Threshold specification curve, participant-held-out with identical splits.
# The published MET denominator is not documented in released columns; no conversion is assumed.
from scipy.stats import binomtest
from collections import Counter
w={s:g.pivot(index="pid",columns="activity",values="met").sort_index() for s,g in m.groupby("source")}
assert w["raw"].index.equals(w["10s"].index) and w["raw"].columns.equals(w["10s"].columns)
acts=np.array(w["raw"].columns); n=len(w["raw"])
cv=list(RepeatedKFold(n_splits=5,n_repeats=3,random_state=20261206).split(np.arange(n)))
rows=[]; curves=[]
for src in ["raw","10s"]:
    x=w[src].to_numpy()
    for scope in ["all","no_hops"]:
        pool=[i for i,a in enumerate(acts) if scope=="all" or "leghopping" not in a]
        combos={k:np.array(list(combinations(pool,k))) for k in [1,2,3]}
        # Full grid of exploratory intervals, not biological optimality cutoffs.
        for lo in np.arange(2.5,6.01,.5):
            for width in [1.,1.5,2.,2.5,3.]:
                hi=lo+width
                y=(x>=lo)&(x<hi)
                sc=np.zeros((n,3)); cross=np.zeros((n,3)); count=np.zeros(n); menus={k:Counter() for k in [1,2,3]}
                other=w["10s" if src=="raw" else "raw"].to_numpy()
                yy=(other>=lo)&(other<hi)
                for tr,te in cv:
                    for k,cs in combos.items():
                        z=y[tr][:,cs]
                        a=z.any(axis=2).mean(axis=0); b=z.mean(axis=(0,2))
                        best=cs[np.lexsort((-b,-a))[0]]
                        sc[te,k-1]+=y[te][:,best].any(axis=1)
                        cross[te,k-1]+=yy[te][:,best].any(axis=1)
                        menus[k][tuple(acts[best])]+=1
                    count[te]+=1
                sc/=count[:,None];cross/=count[:,None]
                row={"source":src,"scope":scope,"lo":lo,"hi":hi,"one":sc[:,0].mean(),"two":sc[:,1].mean(),"three":sc[:,2].mean(),"gain2":(sc[:,1]-sc[:,0]).mean(),"gain3":(sc[:,2]-sc[:,0]).mean(),"cross_gain3":(cross[:,2]-cross[:,0]).mean(),"menu2":list(menus[2].most_common(1)[0][0]),"menu3":list(menus[3].most_common(1)[0][0])}
                rows.append(row)
                if (lo,hi) in [(3,6),(4,6),(4,7),(5,7)]:print("ROBUST",json.dumps(row),flush=True)
        # Threshold-free within-child coverage in MET space: mean distance to nearest task value
        # over a fixed exploratory target grid. Fit selected menu on training children only.
        targets=np.arange(3,9.01,.25)
        dist=np.abs(x[:,:,None]-targets[None,None,:])
        for k,cs in combos.items():
            sc=np.zeros(n);count=np.zeros(n)
            for tr,te in cv:
                # Compute each candidate separately to cap memory.
                risk=[dist[tr][:,cc,:].min(axis=1).mean() for cc in cs]
                best=cs[np.argmin(risk)]
                sc[te]+=dist[te][:,best,:].min(axis=1).mean(axis=1)
                count[te]+=1
            row={"source":src,"scope":scope,"k":k,"mean_nearest_distance":(sc/count).mean()}
            curves.append(row);print("DISTANCE",json.dumps(row),flush=True)
r=pd.DataFrame(rows);r.to_csv(OUT/"threshold_grid.csv",index=False)
pd.DataFrame(curves).to_csv(OUT/"continuous_target_distance.csv",index=False)
for (s,p),g in r.groupby(["source","scope"]):
    print("GRID_SUMMARY",json.dumps({"source":s,"scope":p,"n_intervals":len(g),"positive_gain3":float((g.gain3>0).mean()),"median_gain3":float(g.gain3.median()),"min_gain3":float(g.gain3.min()),"max_gain3":float(g.gain3.max()),"positive_cross_gain3":float((g.cross_gain3>0).mean())}),flush=True)
# Fixed walking pair: observed paired increment over slow walking in the released MET scale.
for src,df in w.items():
    a=df["slowwalking"].between(3,6,inclusive="left"); b=df["briskwalking"].between(3,6,inclusive="left")
    gain=int((~a&b).sum()); ci=binomtest(gain,n).proportion_ci()
    print("WALK_GAIN",json.dumps({"source":src,"increment":gain/n,"ci":[ci.low,ci.high],"n":n}),flush=True)
