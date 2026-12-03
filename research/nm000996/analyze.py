"""Version-pinned NEMAR derivative ingestion and exploratory fNIRS GLM.
No raw optical density or systemic physiology is available in this BIDS copy.
"""
import hashlib, io, json, re, sqlite3, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.signal import fftconvolve
from scipy.stats import gamma, ttest_ind
from statsmodels.stats.multitest import multipletests

BASE = "https://data.nemar.org/nm000996/v2.0.1"
OUT = Path("results/nm000996")
ROOT = Path("data/nm000996")
OUT.mkdir(parents=True, exist_ok=True)
ROOT.mkdir(parents=True, exist_ok=True)

def download():
    archive = ROOT / "v2.0.1.zip"
    if not archive.exists():
        with urllib.request.urlopen(BASE + ".zip", timeout=120) as response, archive.open("wb") as out:
            while block := response.read(1024*1024):
                out.write(block)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (ROOT / member.filename).resolve()
            if not target.is_relative_to(ROOT.resolve()):
                raise ValueError("Unsafe archive path")
        z.extractall(ROOT)
    return hashlib.file_digest(archive.open("rb"), "sha256").hexdigest()

def decode(x):
    v = np.asarray(x).reshape(-1)[0]
    return v.decode() if isinstance(v, bytes) else str(v)

def read_run(path, events):
    with h5py.File(path, "r") as h:
        d = h["nirs/data1"]
        y = np.asarray(d["dataTimeSeries"], float)
        t = np.asarray(d["time"], float).reshape(-1)
        if len(t) == 2 and y.shape[0] > 2:
            t = t[0] + t[1]*np.arange(y.shape[0])
        if len(t) != y.shape[0]:
            raise ValueError("Time/data length mismatch")
        t -= t[0]
        dt = float(np.median(np.diff(t)))
        if dt <= 0 or not np.all(np.diff(t) > 0) or not np.allclose(np.diff(t), dt, rtol=.02):
            raise ValueError("Nonuniform sampling")
        labels = []
        for i in range(1, y.shape[1]+1):
            m = d[f"measurementList{i}"]
            labels.append((int(np.asarray(m["sourceIndex"]).item()),int(np.asarray(m["detectorIndex"]).item()),decode(m["dataTypeLabel"])))
    onsets = pd.to_numeric(events["onset"], errors="raise").to_numpy()
    if "trial_type" not in events:
        raise ValueError("Missing trial_type")
    cond = events.trial_type.astype(str).str.lower().str.strip()
    cond = cond.replace({"1":"congruent","2":"incongruent"})
    if not set(cond).issubset({"congruent","incongruent"}):
        raise ValueError(f"Unmapped event labels: {set(cond)}")
    if np.any(onsets < 0) or np.any(onsets > t[-1]):
        raise ValueError("Event outside recording")
    # Canonical HRF exploratory model; duration zero = impulse stimulus.
    grid = np.arange(0, 32, dt)
    hrf = gamma.pdf(grid, 6) - gamma.pdf(grid, 16)/6
    hrf /= np.max(hrf)
    regressors = []
    for name in ["congruent","incongruent"]:
        impulses = np.zeros(len(t))
        idx = np.clip(np.rint(onsets[cond == name]/dt).astype(int),0,len(t)-1)
        np.add.at(impulses, idx, 1)
        regressors.append(fftconvolve(impulses, hrf)[:len(t)])
    trend = np.linspace(-1,1,len(t))
    X = np.column_stack([*regressors, np.ones(len(t)),trend,trend**2])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("Rank deficient design")
    rows = []
    for j, (s,d,label) in enumerate(labels):
        a = y[:,j]
        if not np.all(np.isfinite(a)) or np.std(a) == 0:
            continue
        beta = np.linalg.lstsq(X,a,rcond=None)[0]
        rows.append(dict(source=s,detector=d,chromophore=label,beta_congruent=beta[0],beta_incongruent=beta[1],contrast=beta[1]-beta[0],signal_sd=np.std(a)))
    return rows, dict(n_samples=len(t), n_channels=y.shape[1], sample_hz=1/dt, n_congruent=int(sum(cond=="congruent")),n_incongruent=int(sum(cond=="incongruent")),design_condition=float(np.linalg.cond(X)),n_valid_channels=len(rows))

def main():
    archive_sha = download()
    participants = list(ROOT.rglob("participants.tsv"))
    if len(participants) != 1:
        raise ValueError(f"Expected one participants.tsv, got {participants}")
    root = participants[0].parent
    p = pd.read_csv(participants[0],sep="\t")
    if p.participant_id.duplicated().any():
        raise ValueError("Duplicate participant ID")
    manifest=[]; qc=[]; features=[]; event_rows=[]
    for f in sorted(root.rglob("*")):
        if f.is_file():
            with f.open("rb") as stream:
                digest = hashlib.file_digest(stream,"sha256").hexdigest()
            manifest.append(dict(path=str(f.relative_to(root)),bytes=f.stat().st_size,sha256=digest))
    paths = sorted(root.rglob("*_nirs.snirf"))
    for f in paths:
        match = re.search(r"(sub-[^_]+)_(ses-[^_]+)", f.name)
        if not match:
            raise ValueError(f"Unrecognized BIDS path: {f}")
        subject,session=match.groups()
        flag = subject in {"sub-control09","sub-vr13"}
        incomplete = subject=="sub-traditional06" and session=="ses-pre"
        meta=dict(subject=subject,session=session,path=str(f.relative_to(root)),source_event_mismatch=flag,source_missing_trigger=incomplete)
        try:
            evpath=f.with_name(f.name.replace("_nirs.snirf","_events.tsv"))
            ev=pd.read_csv(evpath,sep="\t")
            event_rows.extend(ev.assign(subject=subject,session=session).to_dict("records"))
            rows,stats=read_run(f,ev)
            qc.append(dict(**meta,**stats,status="ok"))
            features.extend(dict(**meta,**r) for r in rows)
        except Exception as exc:
            qc.append(dict(**meta,status="error",error=repr(exc)))
    tables={"participants":p,"manifest":pd.DataFrame(manifest),"recording_qc":pd.DataFrame(qc),"events":pd.DataFrame(event_rows),"glm_features":pd.DataFrame(features)}
    q=tables["recording_qc"]; a=tables["glm_features"]
    for name,frame in tables.items():
        frame.to_csv(OUT/f"{name}.csv",index=False)
    with sqlite3.connect(OUT/"nm000996.sqlite") as db:
        for name,frame in tables.items():
            if len(frame.columns): frame.to_sql(name,db,index=False,if_exists="replace")
    summary={"archive_sha256":archive_sha,"participants":len(p),"recordings":len(paths),"successful_glm":int((q.status=="ok").sum()),"paired_recordings":int((q.groupby("subject").session.nunique()==2).sum()),"errors":q.loc[q.status!="ok",["subject","session","error"]].to_dict("records") if (q.status!="ok").any() else []}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    if a.empty or len(paths)!=81 or len(p)!=42 or (q.status!="ok").any():
        raise RuntimeError("Ingestion or recording QC failed; inspect artifacts")
    tests=[]; paired=[]
    for variant in ["all_paired","exclude_event_flags"]:
        b=a if variant=="all_paired" else a.loc[~a.source_event_mismatch & ~a.source_missing_trigger]
        wide=b.pivot(index=["subject","source","detector","chromophore"],columns="session",values="contrast").dropna(subset=["ses-pre","ses-post"]).reset_index()
        wide["delta"]=wide["ses-post"]-wide["ses-pre"]
        wide["group"]=wide.subject.str.extract(r"sub-(control|traditional|vr)")[0]
        wide["analysis"]=variant
        paired.append(wide)
        for keys,g in wide.groupby(["source","detector","chromophore"]):
            for ref in ["traditional","control"]:
                v=g.loc[g.group=="vr","delta"].to_numpy(); r=g.loc[g.group==ref,"delta"].to_numpy()
                if min(len(v),len(r))<3: continue
                result=ttest_ind(v,r,equal_var=False)
                tests.append(dict(analysis=variant,source=keys[0],detector=keys[1],chromophore=keys[2],comparison="vr-"+ref,n_vr=len(v),n_ref=len(r),mean_difference=v.mean()-r.mean(),p=float(result.pvalue)))
    result=pd.DataFrame(tests)
    if result.empty: raise RuntimeError("No paired statistical tests")
    result["q_bh"]=np.nan
    for _,idx in result.groupby("analysis").groups.items():
        valid=result.loc[idx,"p"].dropna()
        if len(valid): result.loc[valid.index,"q_bh"]=multipletests(valid,method="fdr_bh")[1]
    result.to_csv(OUT/"exploratory_group_tests.csv",index=False)
    pd.concat(paired).to_csv(OUT/"paired_contrasts.csv",index=False)
    with sqlite3.connect(OUT/"nm000996.sqlite") as db:
        result.to_sql("exploratory_group_tests",db,index=False,if_exists="replace")
        pd.concat(paired).to_sql("paired_contrasts",db,index=False,if_exists="replace")

if __name__=="__main__":
    main()
