"""Staged national analysis. Individual rows stay on the ephemeral runner.
Public artifacts contain only aggregate counts and statistical models."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import shutil
import zipfile
from collections import Counter
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import xarray as xr
import national_analysis as n

PRIVATE=Path(os.environ["RUNNER_TEMP"])/"sports_private"
PUBLIC=Path("staged_results")
PRIVATE.mkdir(parents=True,exist_ok=True,mode=0o700)
PUBLIC.mkdir(exist_ok=True)
os.umask(0o077)
def save_json(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str))
def save_private(df,p):
    tmp=p.with_suffix(".tmp")
    df.to_pickle(tmp)
    tmp.replace(p)
def city_task(city,expected):
    qc=Counter(); rows=[]; seen=set()
    with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp:
        p=Path(tmp)/(city+".zip")
        try:
            n.retry_download(n.URL.replace("Lanzhou",city),p)
            with zipfile.ZipFile(p) as z:
                for name in z.namelist():
                    if not name.lower().endswith(".gpx"): continue
                    qc["all_gpx"]+=1
                    sport=next((n.SPORTS[v] for v in Path(name).parts if v in n.SPORTS),None)
                    if not sport: qc["non_target_or_unknown_type"]+=1; continue
                    raw=z.read(name); digest=hashlib.sha256(raw).hexdigest()
                    if digest in seen: qc["duplicate_within_city"]+=1; continue
                    try:
                        if os.environ.get("SPORTS_TRAJECTORY_FEATURES")=="1":
                            from trajectory_features import parse
                        else: parse=n.parse
                        row,reason=parse(raw,sport)
                    except (ET.ParseError,ValueError,OverflowError): row,reason=None,"parse_error"
                    if row is None: qc[reason]+=1; continue
                    seen.add(digest)
                    row["digest"]=digest; row["city"]=city
                    row["sport"]="cycling" if "cycling" in sport else sport
                    rows.append(row);qc["valid"]+=1
            status="ok" if qc["all_gpx"]==expected else "count_mismatch"
        except Exception as e: status="error:"+type(e).__name__
    save_private(pd.DataFrame(rows),PRIVATE/(city+".pkl"))
    audit={"city":city,"expected":expected,"status":status,**dict(qc)}
    save_json(PUBLIC/"tracks"/(city+".json"),audit)
    print(city,status,dict(qc),flush=True)
    return audit
def tracks():
    audits=[]
    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(city_task,c,e):c for c,e in zip(n.CITIES,n.EXPECTED)}
        for job in cf.as_completed(jobs):
            try: audits.append(job.result())
            except Exception as e: audits.append({"city":jobs[job],"status":"worker_error:"+type(e).__name__})
            pd.DataFrame(audits).fillna(0).to_csv(PUBLIC/"tracks"/"city_audit.csv",index=False)
    frames=[pd.read_pickle(PRIVATE/(c+".pkl")) for c in n.CITIES if (PRIVATE/(c+".pkl")).exists()]
    frames=[f for f in frames if not f.empty]
    if not frames: raise RuntimeError("No usable tracks")
    df=pd.concat(frames,ignore_index=True)
    dup=df.duplicated("digest")
    dups=df.loc[dup].groupby("city").size().to_dict()
    df=df.loc[~dup].drop(columns="digest").reset_index(drop=True)
    df["year"]=df.date.dt.year; df["month"]=df.date.dt.month; df["weekday"]=df.date.dt.dayofweek
    df["city_month"]=df.city+"_"+df.month.astype(str)
    df["city_year"]=df.city+"_"+df.year.astype(str)
    df["city_day"]=df.city+"_"+df.date.astype(str)
    for v in n.SOURCES: df[v]=np.nan
    save_private(df,PRIVATE/"base.pkl")
    for c in n.CITIES: (PRIVATE/(c+".pkl")).unlink(missing_ok=True)
    summary={"valid_unique":len(df),"raw_count":sum(a.get("all_gpx",0) for a in audits),
             "expected_raw":sum(n.EXPECTED),"archives_ok":sum(a.get("status")=="ok" for a in audits),
             "cities":int(df.city.nunique()),"cross_city_duplicate":int(dup.sum()),
             "cross_city_duplicates_by_archive":dups,"year_min":int(df.year.min()),"year_max":int(df.year.max()),
             "by_year":df.year.value_counts().sort_index().to_dict(),"by_sport":df.sport.value_counts().to_dict()}
    save_json(PUBLIC/"tracks"/"track_summary.json",summary)
    a=df.groupby(["city","year","sport"]).agg(n=("distance_km","size"),days=("date","nunique"),
        median_km=("distance_km","median"),median_min=("duration_min","median")).reset_index()
    a[a.n>=20].to_csv(PUBLIC/"tracks"/"city_year_sport.csv",index=False)
    print(summary,flush=True)
def match_block(path,df,var,years):
    ix=df.index[df.year.isin(years)&df[var].isna()]
    if not len(ix): return None
    sub=df.loc[ix]
    with xr.open_dataset(path,cache=False) as ds:
        coord=lambda names:next((c for c in names if c in ds.coords),None)
        la,lo,ti=coord(["lat","latitude"]),coord(["lon","longitude"]),coord(["time","date"])
        if not all((la,lo,ti)): raise ValueError("unrecognized coordinates")
        candidates=[v for v in ds.data_vars if {la,lo,ti}.issubset(ds[v].dims)]
        named=[v for v in candidates if v.lower() in n.ALIASES[var]]
        v=named[0] if len(named)==1 else (candidates[0] if len(candidates)==1 else None)
        if v is None: raise ValueError("ambiguous field "+str(candidates))
        da=ds[v].transpose(ti,la,lo)
        units=str(da.attrs.get("units",""))
        dates=pd.DatetimeIndex(da[ti].values).normalize()
        if dates.has_duplicates: raise ValueError("duplicate dates")
        for coord_name in (la,lo):
            coord_values=np.asarray(da[coord_name].values)
            if len(coord_values)<2 or not np.allclose(np.abs(np.diff(coord_values)),.1,atol=.001):
                raise ValueError("grid is not regular 0.1 degrees")
        lati=pd.Index(da[la].values).get_indexer(sub.lat,method="nearest",tolerance=.051)
        loni=pd.Index(da[lo].values).get_indexer(sub.lon,method="nearest",tolerance=.051)
        di=dates.get_indexer(sub.date)
        vals=np.full(len(sub),np.nan)
        ok=(lati>=0)&(loni>=0)&(di>=0)
        if not ok.any(): return {"field":v,"units":units,"n_matched":0}
        # Read contiguous time blocks rather than individual points or repeated daily slices.
        # Aim for <64 MB decoded data; align to file chunk boundaries when possible.
        chunks=da.encoding.get("chunksizes")
        if chunks and da.encoding.get("original_shape"):
            olddims=ds[v].dims
            tc=chunks[olddims.index(ti)]
        else: tc=1
        cap=max(1,64*1024*1024//(da.sizes[la]*da.sizes[lo]*8))
        step=max(1,min(cap,max(tc, min(16,cap))))
        groups=di[ok]//step
        for block in np.unique(groups):
            start=int(block*step); end=min(start+step,len(dates))
            ii=np.flatnonzero(ok&(di>=start)&(di<end))
            arr=np.asarray(da.isel({ti:slice(start,end)}).values)
            vals[ii]=arr[di[ii]-start,lati[ii],loni[ii]]
        # xarray already applies CF scale_factor/add_offset. Never multiply
        # an ambiguous RH unit blindly; record the decoded range and decision.
        audit={"field":v,"units":units,"scale_factor":da.encoding.get("scale_factor"),
               "add_offset":da.encoding.get("add_offset"),"n_spatiotemporal_candidates":int(ok.sum())}
        finite=vals[np.isfinite(vals)]
        if len(finite):
            qs=np.quantile(finite,[0,.01,.5,.95,.99,1])
            audit["decoded_quantiles_0_1_50_95_99_100"]=[float(x) for x in qs]
        if var=="rh" and units.strip().replace(" ","")=="100%":
            if not len(finite): return {**audit,"n_matched":0}
            if qs[3]>1.5 and qs[3]<=100 and qs[2]>1:
                audit["rh_conversion"]="decoded percentage; identity"
            elif qs[3]<=1.000001 and qs[2]>=.10 and qs[3]>=.20 and qs[0]>=0:
                vals=100*vals
                audit["rh_conversion"]="decoded fraction; multiplied by 100"
            else:
                raise ValueError("ambiguous RH 100% scale; decoded quantiles "+str(qs.tolist()))
        else:
            vals=n.convert(vals,units,var)
        lower,upper=n.BOUNDS[var]
        invalid=(vals<lower)|(vals>upper)
        audit["n_out_of_physical_range"]=int(invalid.sum())
        vals[invalid|~np.isfinite(vals)]=np.nan
        df.loc[ix,var]=vals
        return {**audit,"n_matched":int(np.isfinite(vals).sum())}
def weather(var):
    base=pd.read_pickle(PRIVATE/"base.pkl")
    dest=PUBLIC/var; dest.mkdir(exist_ok=True)
    receipt=[]; output=PRIVATE/(var+".pkl")
    df=base[["lat","lon","date","year","city",var]].copy()
    def checkpoint():
        save_private(df[[var]],output)
        save_json(dest/"receipts.json",receipt)
        save_json(dest/"coverage.json",{"variable":var,"n_tracks":len(df),"matched":int(df[var].notna().sum()),
                 "coverage":float(df[var].notna().mean()),"years_with_match":sorted(df.loc[df[var].notna(),"year"].unique().tolist())})
        ag=df.groupby(["city","year"]).agg(n=(var,"size"),matched=(var,"count")).reset_index()
        ag[ag.n>=20].to_csv(dest/"coverage_city_year.csv",index=False)
    checkpoint()
    try:
        version,files=n.get_files(n.SOURCES[var],var)
        years_requested=df.year.unique()
        if os.environ.get("SPORTS_MATCH_YEARS"):
            lo,hi=map(int,os.environ["SPORTS_MATCH_YEARS"].split(":"))
            years_requested=sorted(y for y in years_requested if lo<=y<=hi)
        plans=list(n.file_plan(files,var,years_requested))
        if not plans: raise ValueError("no matching daily weather filenames/years under size cap")
        # Most recent years first: checkpoint immediately after each source file.
        plans.sort(key=lambda x:max(x[1]),reverse=True)
        with tempfile.TemporaryDirectory(dir=PRIVATE) as folder:
            tmp=Path(folder)
            for f,years in plans:
                p=tmp/Path(f["key"]).name
                e={"variable":var,"record":version,"file":f["key"],"years":years,"checksum":f.get("checksum")}
                try:
                    n.retry_download(f["links"]["self"],p,f.get("checksum"))
                    if p.suffix.lower()==".zip":
                        with zipfile.ZipFile(p) as z:
                            nc=[i for i in z.infolist() if i.filename.lower().endswith(".nc")]
                            if not nc: raise ValueError("no NetCDF in ZIP")
                            parts=[]
                            for info in nc:
                                if info.file_size>shutil.disk_usage(tmp).free-512*1024*1024:
                                    raise ValueError("insufficient disk for uncompressed NetCDF")
                                q=tmp/"data.nc"
                                try:
                                    with z.open(info) as src,q.open("wb") as dst: shutil.copyfileobj(src,dst)
                                    m=match_block(q,df,var,years)
                                    if m: parts.append(m)
                                finally: q.unlink(missing_ok=True)
                            e["parts"]=parts
                    else: e["parts"]=[match_block(p,df,var,years)]
                    e["status"]="ok"
                except Exception as exc: e["status"]="error:"+str(exc)[:300]
                finally: p.unlink(missing_ok=True)
                receipt.append(e); checkpoint(); print(var,e["file"],e["status"],int(df[var].notna().sum()),flush=True)
    except Exception as e: receipt.append({"variable":var,"status":"error:"+str(e)[:300]})
    checkpoint()
    if df[var].notna().sum()==0: raise RuntimeError("No valid "+var+" matches")
def models(stage):
    df=pd.read_pickle(PRIVATE/"base.pkl")
    for var in n.SOURCES:
        f=PRIVATE/(var+".pkl")
        if f.exists(): df[var]=pd.read_pickle(f)[var]
    bad=(df.tmin>df.tmean)|(df.tmean>df.tmax)
    df.loc[bad,["tmin","tmax"]]=np.nan
    n.OUT=PUBLIC/stage;n.OUT.mkdir(exist_ok=True)
    n.emit("weather_coverage.json",{"n_tracks":len(df),"counts":{v:int(df[v].notna().sum()) for v in n.SOURCES},
              "complete_7":int(df[list(n.SOURCES)].notna().all(axis=1).sum()),"temperature_order_inconsistent":int(bad.sum())})
    n.analyze(df)
if __name__=="__main__":
    action=sys.argv[1]
    if action=="tracks":
        (PUBLIC/"tracks").mkdir(exist_ok=True)
        tracks()
    elif action in n.SOURCES: weather(action)
    elif action in ("mean_models","final_models"): models(action)
    else: raise ValueError(action)
