import os, re, json, zipfile, hashlib, pathlib, requests, pandas as pd, numpy as np
from scipy.stats import spearmanr
import statsmodels.formula.api as smf
ROOT=pathlib.Path("youth_work")
OUT=pathlib.Path("youth_sensor_audit")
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

# Availability audit only: no synthetic reconstruction of absent waveforms.
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
p=download("Accelerometry data.zip",FILES["Accelerometry data.zip"])
records=[]
with zipfile.ZipFile(p) as z:
    ns=members(z,".xlsx")
    for name in ns:
        parts=pathlib.PurePosixPath(name).parts
        pid=key_numeric(parts[-3]); act=norm(parts[-2]); site=norm(pathlib.PurePosixPath(name).stem)
        assert pid in ids and act in set(m.activity)
        records.append({"pid":pid,"activity":act,"site":site})
a=pd.DataFrame(records)
print("SENSOR_KEY_QC",json.dumps({"archive_rows":len(a),"expected_archive_rows":11713,"duplicate_keys":int(a.duplicated().sum()),"unique_keys":int(len(a.drop_duplicates()))}),flush=True)
assert len(a)==11713
# Multiple files at one key count as one presence, never as multiple valid waveforms.
a=a.drop_duplicates().copy()
sites=sorted(a.site.unique())
assert len(sites)==9 and sum("damaged" in s for s in sites)==1
print("SENSOR_SITE_COUNTS",a.site.value_counts().to_json(),flush=True)
base=m[m.source=="raw"].merge(meta[["pid","age","female","bmi"]],on="pid",validate="many_to_one")
base["age_band"]=pd.cut(base.age,[5,9,12,15,18],labels=["6-9","10-12","13-15","16-18"])
b=base.merge(a.assign(present=1).pivot(index=["pid","activity"],columns="site",values="present").reset_index(),on=["pid","activity"],how="left",validate="one_to_one")
b[sites]=b[sites].fillna(0).astype(int)
healthy=[s for s in sites if "damaged" not in s]
b["n_present"]=b[healthy].sum(axis=1)
print("SENSOR_COVERAGE",json.dumps({"expected":125*13*9,"actual":len(a),"people_with_any":a.pid.nunique(),"not_marked_damaged":int(b[healthy].sum().sum()),"tasks_all8":int((b.n_present==8).sum()),"tasks_none":int((b.n_present==0).sum()),"people_all_tasks_all8":int(b.groupby("pid").n_present.min().eq(8).sum())}),flush=True)
out=[]; assoc=[]
for label,g in [("all",b)]+[(str(k),v) for k,v in b.groupby("age_band",observed=True)]+[(str(k),v) for k,v in b.groupby("activity")]:
    for s in sites:
        out.append({"group":label,"site":s,"n":len(g),"present":int(g[s].sum()),"coverage":float(g[s].mean())})
for s in healthy:
    # GEE with clustering by child, outcome availability, MET and demographic covariates.
    import statsmodels.api as sm
    d=b.assign(available=b[s])
    try:
        model=smf.gee("available ~ met + age + female + bmi + C(activity)",groups="pid",data=d,family=sm.families.Binomial()).fit()
        assoc.append({"site":s,"met_logOR":float(model.params["met"]),"p":float(model.pvalues["met"]),"ci":model.conf_int().loc["met"].tolist()})
    except Exception as e: print("GEE_FAILED",s,type(e).__name__,flush=True)
pd.DataFrame(out).to_csv(OUT/"site_availability.csv",index=False)
q=pd.DataFrame(assoc)
if len(q):
    ok=np.isfinite(q.p); q.loc[ok,"q_bh"]=multipletests(q.loc[ok,"p"],method="fdr_bh")[1]
    q.to_csv(OUT/"missingness_association.csv",index=False)
    print("MISSINGNESS_ASSOCIATION",q.to_json(orient="records"),flush=True)
# Does restricting to children with complete bilateral walking records at a site alter the fixed pair result?
piv=b.pivot(index="pid",columns="activity",values="met")
y=piv[["slowwalking","briskwalking"]].ge(3)&piv[["slowwalking","briskwalking"]].lt(6)
checks=[]
for s in healthy:
    pres=b.pivot(index="pid",columns="activity",values=s)[["slowwalking","briskwalking"]].eq(1).all(axis=1)
    yy=y.loc[pres]; checks.append({"site":s,"n":len(yy),"slow":float(yy.slowwalking.mean()),"pair":float(yy.any(axis=1).mean()),"gain":float((~yy.slowwalking&yy.briskwalking).mean())})
print("WALK_SENSOR_RESTRICTION",json.dumps(checks),flush=True)
pd.DataFrame(checks).to_csv(OUT/"walking_restriction.csv",index=False)
