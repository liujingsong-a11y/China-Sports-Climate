import os, re, json, zipfile, hashlib, pathlib, requests, pandas as pd, numpy as np
from scipy.stats import spearmanr
import statsmodels.formula.api as smf
ROOT=pathlib.Path("youth_work")
OUT=pathlib.Path("youth_suitability_results")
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

# Compare the released MET scale descriptively; cutoffs are provisional until the denominator is confirmed.
from scipy.stats import friedmanchisquare
from statsmodels.stats.multitest import multipletests
from itertools import combinations
rng=np.random.default_rng(20261204)
meta["age_band"]=pd.cut(meta.age,[5,9,12,15,18],labels=["6-9","10-12","13-15","16-18"])
from collections import Counter
timeqc=Counter()
def elapsed_seconds(t):
    # Select a unit only when exactly one interpretation matches the documented ~60s bout.
    if t.isna().any() or len(t)<3: return None
    n=pd.to_numeric(t,errors="coerce")
    choices=[]
    if n.notna().all():
        a=n.to_numpy(dtype=float); a=a-a[0]
        for scale in [1.,.001,.000001,.000000001,86400.]:
            b=a*scale
            if 45<=b[-1]<=75 and np.all(np.diff(b)>0): choices.append(b)
    else:
        s=t.astype(str)
        td=pd.to_timedelta(s,errors="coerce")
        if td.notna().all():
            b=td.dt.total_seconds().to_numpy(); b=b-b[0]
            if 45<=b[-1]<=75 and np.all(np.diff(b)>0): choices.append(b)
        if not choices:
            dt=pd.to_datetime(s,errors="coerce",format="mixed")
            if dt.notna().all():
                b=(dt-dt.iloc[0]).dt.total_seconds().to_numpy()
                if 45<=b[-1]<=75 and np.all(np.diff(b)>0): choices.append(b)
    return choices[0] if len(choices)==1 else None
rows=[]
for name in ["Physical activity intensity data (10s).zip","Physical activity intensity data.zip"]:
    p=download(name,FILES[name])
    with zipfile.ZipFile(p) as z:
        ns=members(z,".xlsx")
        mapping_for_archive(ns)
        assert len(ns)==1625 and all(resolve(n) is not None for n in ns)
        for n in ns:
            d=pd.read_excel(z.open(n))
            pid,activity=resolve(n)
            v=pd.to_numeric(d["METs"],errors="coerce")
            # Task means: finite nonnegative readings. Log all exclusions.
            valid=np.isfinite(v)&(v>=0)
            row={"pid":pid,"activity":activity,"source":"10s" if "(10s)" in name else "raw","met":v[valid].mean(),"n_values":int(valid.sum()),"n_invalid":int((~valid).sum())}
            rows.append(row)
            if "(10s)" not in name:
                t=elapsed_seconds(d["time"])
                timeqc["raw_tasks"]+=1
                if t is not None and valid.all() and np.max(np.diff(t))<=15:
                    timeqc["valid_elapsed"]+=1
                    for width in [25,30]:
                        start=t[-1]-width
                        tx=np.r_[start,t[t>start]]
                        yy=np.interp(tx,t,v.to_numpy(dtype=float))
                        avg=np.trapezoid(yy,tx)/width
                        rows.append({**row,"source":"raw_last"+str(width),"met":avg,"n_values":len(tx),"n_invalid":0})
                else:
                    timeqc["invalid_elapsed"]+=1
            # For 10s file, last 3 of exactly 6 recorded bins, ordered only if timestamp increases.
            if "(10s)" in name and len(d)==6 and valid.iloc[-3:].all():
                t=d["time"]
                tn=pd.to_numeric(t,errors="coerce")
                if tn.notna().all(): monotonic=tn.is_monotonic_increasing and tn.is_unique
                else:
                    ts=pd.to_datetime(t.astype(str),errors="coerce",format="mixed")
                    monotonic=ts.notna().all() and ts.is_monotonic_increasing and ts.is_unique
                if monotonic:
                    rows.append({**row,"source":"10s_last3","met":v.iloc[-3:].mean(),"n_values":3,"n_invalid":0})
m=pd.DataFrame(rows).merge(meta[["pid","age","sex","age_band"]],on="pid",validate="many_to_one")
assert not m.duplicated(["source","pid","activity"]).any()
audit["invalid_readings_by_source"]=m.groupby("source").n_invalid.sum().to_dict()
audit["tasks_by_source"]=m.groupby("source").met.count().to_dict()
print("SUITABILITY_QC",json.dumps(audit,default=str),flush=True)
res=[]; comparisons=[]
for src,df in m.groupby("source"):
    for band,g in [("all",df)]+[(str(b),x) for b,x in df.groupby("age_band",observed=True)]:
        wide=g.pivot(index="pid",columns="activity",values="met")
        # Paired complete cases for comparative inference; report coverage.
        wide=wide.dropna()
        if len(wide)<10: continue
        x=wide.to_numpy(); n,k=x.shape
        boot=x[rng.integers(0,n,size=(3000,n))]
        bm=boot.mean(axis=1); bmod=((boot>=3)&(boot<6)).mean(axis=1); bmv=(boot>=3).mean(axis=1)
        # Split ties evenly; probability is bootstrap rank stability, not probability of health benefit.
        def top_share(a):
            ismax=a==a.max(axis=1,keepdims=True); return (ismax/ismax.sum(axis=1,keepdims=True)).mean(axis=0)
        tops=top_share(bmod); tops_mv=top_share(bmv)
        for j,act in enumerate(wide.columns):
            a=x[:,j]
            res.append({"source":src,"age_band":band,"activity":act,"n":n,"mean":a.mean(),"sd":a.std(ddof=1),"median":np.median(a),"q25":np.quantile(a,.25),"q75":np.quantile(a,.75),"mean_lo":np.quantile(bm[:,j],.025),"mean_hi":np.quantile(bm[:,j],.975),"p_lt3":(a<3).mean(),"p_3to6":((a>=3)&(a<6)).mean(),"p_ge6":(a>=6).mean(),"p_ge3":(a>=3).mean(),"moderate_lo":np.quantile(bmod[:,j],.025),"moderate_hi":np.quantile(bmod[:,j],.975),"top_moderate_boot":tops[j],"top_mv_boot":tops_mv[j]})
        from scipy.stats import wilcoxon
        fried=friedmanchisquare(*x.T)
        print("OMNIBUS",src,band,"n",n,"friedman",fried.statistic,"p",fried.pvalue,flush=True)
        if src=="raw" and band!="all":
            tmp=[]
            for i,j in combinations(range(k),2):
                delta=x[:,i]-x[:,j]
                pval=1. if np.all(delta==0) else wilcoxon(delta).pvalue
                diff=bm[:,i]-bm[:,j]
                tmp.append({"source":src,"age_band":band,"activity_a":wide.columns[i],"activity_b":wide.columns[j],"n":n,"mean_diff":delta.mean(),"lo":np.quantile(diff,.025),"hi":np.quantile(diff,.975),"p":pval})
            adj=multipletests([r["p"] for r in tmp],method="holm")[1]
            for r,pv in zip(tmp,adj):r["p_holm_within_band"]=pv
            comparisons.extend(tmp)
r=pd.DataFrame(res)
r.to_csv(OUT/"activity_age_met_summary.csv",index=False)
pd.DataFrame(comparisons).to_csv(OUT/"paired_activity_comparisons.csv",index=False)
for (src,band),g in r.groupby(["source","age_band"]):
    print("RESULT",src,band,g[["activity","n","mean","sd","p_lt3","p_3to6","p_ge6","top_moderate_boot"]].round(4).to_json(orient="records"),flush=True)
# Same people and tasks, raw/10s sensitivity.
piv=m.pivot(index=["pid","activity"],columns="source",values="met")
print("AGGREGATION_AGREEMENT",piv[["raw","10s"]].corr().to_json(),flush=True)

print("TIME_QC",json.dumps(dict(timeqc)),flush=True)
# Compare target bands as sensitivity scenarios, not validated clinical recommendations.
from scipy.stats import binomtest
rng2=np.random.default_rng(871)
threshold_rows=[]; pair_rows=[]
for src,df in m.groupby("source"):
    if src=="10s_last3": continue
    for band,g in [("all",df)]+[(str(b),x) for b,x in df.groupby("age_band",observed=True)]:
        wide=g.pivot(index="pid",columns="activity",values="met").dropna()
        if len(wide)<10 or wide.shape[1]!=13: continue
        x=wide.to_numpy(); n,k=x.shape
        for lo,hi in [(3,6),(4,6),(4,7),(5,7)]:
            y=(x>=lo)&(x<hi)
            scores=y.mean(axis=0)
            boot=y[rng2.integers(0,n,size=(5000,n))].mean(axis=1)
            maxes=boot==boot.max(axis=1,keepdims=True)
            top=(maxes/maxes.sum(axis=1,keepdims=True)).mean(axis=0)
            rr=[]
            for j,a in enumerate(wide.columns):
                rr.append({"activity":a,"coverage":round(float(scores[j]),4),"ci":[round(float(q),4) for q in np.quantile(boot[:,j],[.025,.975])],"cv":round(float(x[:,j].std(ddof=1)/x[:,j].mean()),4),"rank1":round(float(top[j]),4)})
            rr.sort(key=lambda a:-a["coverage"])
            print("TARGET",src,band,n,lo,hi,json.dumps(rr[:4]),flush=True)
            for q in rr: threshold_rows.append({"source":src,"age_band":band,"n":n,"lo":lo,"hi":hi,**q})
            if src=="raw" and lo==3 and hi==6:
                pp=[]
                for i,j in combinations(range(k),2):
                    b=int((y[:,i]&~y[:,j]).sum()); d=int((~y[:,i]&y[:,j]).sum())
                    p=binomtest(b,b+d,.5).pvalue if b+d else 1.
                    delta=boot[:,i]-boot[:,j]
                    pp.append({"band":band,"a":wide.columns[i],"b":wide.columns[j],"difference":float(scores[i]-scores[j]),"ci":[float(q) for q in np.quantile(delta,[.025,.975])],"p":p})
                adj=multipletests([q["p"] for q in pp],method="holm")[1]
                for q,p in zip(pp,adj):q["p_holm"]=float(p)
                pair_rows.extend(pp)
                names={rr[0]["activity"],rr[1]["activity"]}
                print("TOP_PAIR",band,json.dumps([q for q in pp if {q["a"],q["b"]}==names]),flush=True)
pd.DataFrame(threshold_rows).to_csv(OUT/"target_sensitivity.csv",index=False)
pd.DataFrame(pair_rows).to_csv(OUT/"paired_target_coverage.csv",index=False)
