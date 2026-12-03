import os, re, json, zipfile, hashlib, pathlib, requests, pandas as pd, numpy as np
from scipy.stats import spearmanr
import statsmodels.formula.api as smf
ROOT=pathlib.Path("youth_work")
OUT=pathlib.Path("youth_results")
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
def resolve(n):
    parts=pathlib.PurePosixPath(n).parts[:-1]
    # Published hierarchy is participant/activity/file.
    if len(parts)<2: return None
    pid=idnorm(parts[-2])
    if pid not in ids: return None
    return pid,norm(parts[-1])
rows=[]
for name in ["Physical activity intensity data (10s).zip","Physical activity intensity data.zip"]:
    p=download(name,FILES[name])
    with zipfile.ZipFile(p) as z:
        ns=members(z,".xlsx")
        print("ARCHIVE_STRUCTURE",name,"xlsx",len(ns),"matched_paths",sum(resolve(n) is not None for n in ns),flush=True)
        audit[name]={"files":len(ns),"path_depths":pd.Series([len(pathlib.PurePosixPath(n).parts) for n in ns]).value_counts().to_dict(),"column_examples":[],"matched":0,"unmapped":0}
        for n in ns:
            d=pd.read_excel(z.open(n)); a=audit[name]
            if len(a["column_examples"])<3: a["column_examples"].append(list(map(str,d.columns)))
            key=resolve(n); mc=col(d,["METs","MET","METs (10s)","METs average","代谢当量","METs (kcal/kg/h)"])
            if key is None or mc is None: a["unmapped"]+=1; continue
            a["matched"]+=1
            v=pd.to_numeric(d[mc],errors="coerce").dropna()
            if len(v):
                rows.append({"pid":key[0],"activity":key[1],"source":name,"met":v.mean(),"n_values":len(v)})
    save()
    print("MET_SCHEMA",json.dumps(audit[name],ensure_ascii=False,default=str),flush=True)
m=pd.DataFrame(rows)
if m.empty: raise RuntimeError("MET schema requires review")
assert not m.duplicated(["pid","activity","source"]).any()
m=m.merge(meta[["pid","age","sex"]],on="pid",validate="many_to_one")
for source,g in m.groupby("source"):
    label="10s" if "(10s)" in source else "raw"
    g=g[g.met.between(0,40)].copy()
    audit[label+"_analysis"]={"participants":g.pid.nunique(),"tasks":len(g),"activities":g.activity.nunique()}
    g.groupby("activity").agg(n=("met","size"),mean=("met","mean"),sd=("met","std")).to_csv(OUT/("met_activity_"+label+".csv"))
    if g.pid.nunique()>=30 and g.activity.nunique()>=2:
        fit=smf.ols("met ~ age + C(activity) + C(sex)",g).fit(cov_type="cluster",cov_kwds={"groups":g.pid})
        lo,hi=fit.conf_int().loc["age"]
        audit[label+"_age_adjusted"]={"beta":fit.params["age"],"p":fit.pvalues["age"],"ci":[lo,hi]}
        fit2=smf.ols("met ~ age*C(activity) + C(sex)",g).fit(cov_type="cluster",cov_kwds={"groups":g.pid})
        terms=[i for i,x in enumerate(fit2.params.index) if "age:C(activity)" in x]
        if terms:
            R=np.eye(len(fit2.params))[terms]; w=fit2.wald_test(R,scalar=True)
            audit[label+"_age_activity_interaction"]={"stat":float(w.statistic),"p":float(w.pvalue)}
    save()
p=download("Accelerometry data.zip",FILES["Accelerometry data.zip"])
with zipfile.ZipFile(p) as z:
    ns=members(z,".txt")
    audit["accelerometry"]={"files":len(ns),"matched":sum(resolve(n) is not None for n in ns),"sites":pd.Series([pathlib.PurePosixPath(n).stem for n in ns]).value_counts().to_dict()}
    # only header; no participant-level data emitted
    audit["accelerometry"]["damaged_count"]=sum("damaged" in n.lower() for n in ns)
save()
