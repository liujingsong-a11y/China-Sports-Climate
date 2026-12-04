"""Thirty-city full-period analysis. Only aggregate outputs leave the runner."""
import datetime as dt
import hashlib
import json
import math
import pathlib
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
import numpy as np
import pandas as pd
import requests
import xarray as xr

OUT = pathlib.Path("national_results")
OUT.mkdir(exist_ok=True)
RECORD = 24200603
SPORTS = {"跑步":"running","徒步":"hiking","登山":"mountaineering",
          "骑行":"cycling","公路骑行":"road_cycling","山地骑行":"mountain_biking"}
TZ = dt.timezone(dt.timedelta(hours=8))
URL = "https://github.com/xiaoyangyyy/sixfoot-cn-routes/releases/download/v1/Lanzhou.zip"
session = requests.Session()
session.headers["User-Agent"] = "China-Sports-Climate-research-pilot/1.0"

def download(url, dest, checksum=None):
    h = hashlib.md5()
    with session.get(url, stream=True, timeout=(30,180)) as r:
        r.raise_for_status()
        with open(dest,"wb") as f:
            for chunk in r.iter_content(1024*1024):
                f.write(chunk)
                h.update(chunk)
    if checksum and checksum != "md5:"+h.hexdigest():
        raise ValueError("Source checksum mismatch")

def distance(a,b):
    p,q = np.radians(a[:,0]),np.radians(b[:,0])
    dlat=q-p
    dlon=np.radians(b[:,1]-a[:,1])
    x=np.sin(dlat/2)**2+np.cos(p)*np.cos(q)*np.sin(dlon/2)**2
    return 6371.0088*2*np.arcsin(np.sqrt(np.clip(x,0,1)))

def parse(raw, sport):
    root=ET.fromstring(raw)
    pts=[]
    total=0.
    for seg in root.findall(".//{*}trkseg"):
        local=[]
        for p in seg.findall("{*}trkpt"):
            ts=p.findtext("{*}time")
            if not ts: continue
            try:
                t=dt.datetime.fromisoformat(ts.replace("Z","+00:00"))
                if t.tzinfo is None: continue
                lat,lon=float(p.attrib["lat"]),float(p.attrib["lon"])
                if not (18<=lat<=54 and 72<=lon<=136): continue
                local.append((lat,lon,t.astimezone(TZ)))
            except (ValueError,KeyError): continue
        if len(local)>1:
            arr=np.array([(p[0],p[1]) for p in local])
            sec=np.array([(b[2]-a[2]).total_seconds() for a,b in zip(local,local[1:])])
            d=distance(arr[:-1],arr[1:])
            if np.any(sec<0): return None,"nonmonotonic"
            if np.any((sec==0)&(d>0.05)): return None,"zero_time_jump"
            if np.any((sec>0)&(d*3600/np.maximum(sec,1)>120)): return None,"gps_jump"
            total+=float(d.sum())
        pts.extend(local)
    if len(pts)<10: return None,"few_timed_points"
    if any(b[2]<a[2] for a,b in zip(pts,pts[1:])): return None,"nonmonotonic"
    start,end=pts[0][2],pts[-1][2]
    duration=(end-start).total_seconds()/60
    if start.date()!=end.date(): return None,"cross_day"
    if not (5<=duration<=720 and .2<=total<=200): return None,"duration_distance"
    limit=65 if "cycling" in sport else 25
    if total/duration*60>limit: return None,"mean_speed"
    if not 1961<=start.year<=2025: return None,"outside_chm"
    a=np.array([(p[0],p[1]) for p in pts])
    lat,lon=np.median(a,axis=0)
    # Conservative pilot: urban Lanzhou vicinity; not an administrative boundary.
    return dict(sport=sport,date=pd.Timestamp(start.date()),lat=lat,lon=lon,
                distance_km=total,duration_min=duration),None

def emit(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str))
    print(json.dumps(obj,ensure_ascii=False,default=str),flush=True)


import re
import shutil
import time
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from patsy import build_design_matrices, dmatrix
from linearmodels.iv import AbsorbingLS

CITIES="Beijing Shanghai Guangzhou Shenzhen Hangzhou Chengdu Xian Nanjing Wuhan Chongqing Tianjin Qingdao Dalian Shenyang Changsha Zhengzhou Xiamen Kunming Hefei Harbin Jinan Fuzhou Nanchang Nanning Guiyang Taiyuan Lanzhou Changchun Haikou Ningbo".split()
EXPECTED=[13005,9456,10906,11053,9486,8169,7515,11198,9209,7204,6441,8295,6612,7689,7837,5908,7988,5585,6424,4579,6316,8826,5019,5220,3031,3855,2359,3907,2816,5654]
SOURCES={"tmean":24200603,"tmax":24200447,"tmin":24200629,"prec":20378336,"rh":17465143,"ssd":17471082,"wind":22093257}
ALIASES={"tmean":["tmean","tas","tavg"],"tmax":["tmax","tasmax"],"tmin":["tmin","tasmin"],"prec":["prec","pre","precip","precipitation"],"rh":["rh","rhum","relative_humidity"],"ssd":["ssd","sunshine_duration"],"wind":["wind","ws","wind_speed"]}
BOUNDS={"tmean":(-60,60),"tmax":(-60,65),"tmin":(-70,55),"prec":(0,1000),"rh":(0,100),"ssd":(0,24),"wind":(0,100)}
def retry_download(url,dest,checksum=None):
    for i in range(3):
        try:
            download(url,dest,checksum)
            return
        except Exception:
            dest.unlink(missing_ok=True)
            if i==2: raise
            time.sleep(5*(i+1))

def load_tracks(tmp):
    rows=[]; audits=[]; seen=set()
    for city,expected in zip(CITIES,EXPECTED):
        archive=tmp/(city+".zip")
        qc=Counter()
        try:
            retry_download(URL.replace("Lanzhou",city),archive)
            with zipfile.ZipFile(archive) as z:
                for name in z.namelist():
                    if not name.lower().endswith(".gpx"): continue
                    qc["all_gpx"]+=1
                    sport=next((SPORTS[p] for p in pathlib.PurePosixPath(name).parts if p in SPORTS),None)
                    if sport is None: qc["non_target_or_unknown_type"]+=1; continue
                    raw=z.read(name)
                    digest=hashlib.sha256(raw).digest()
                    if digest in seen: qc["duplicate_bytes"]+=1; continue
                    try: row,reason=parse(raw,sport)
                    except (ET.ParseError,OverflowError,ValueError): row,reason=None,"parse_error"
                    if row is None: qc[reason]+=1; continue
                    seen.add(digest)
                    row["city"]=city
                    row["sport"]="cycling" if "cycling" in row["sport"] else row["sport"]
                    rows.append(row); qc["valid"]+=1
            status="ok" if qc["all_gpx"]==expected else "count_mismatch"
        except Exception as e:
            status="error:"+type(e).__name__
        finally: archive.unlink(missing_ok=True)
        audits.append({"city":city,"expected":expected,"status":status,**dict(qc)})
        pd.DataFrame(audits).fillna(0).to_csv(OUT/"city_audit.csv",index=False)
        print(city,status,dict(qc),flush=True)
    if not rows: raise RuntimeError("No tracks parsed")
    df=pd.DataFrame(rows)
    df["year"]=df.date.dt.year
    df["month"]=df.date.dt.month
    df["weekday"]=df.date.dt.dayofweek
    df["city_month"]=df.city+"_"+df.month.astype(str)
    df["city_year"]=df.city+"_"+df.year.astype(str)
    df["city_day"]=df.city+"_"+df.date.astype(str)
    # Preserve archive-city membership but don't treat it as verified resident city.
    agg=df.groupby(["city","year","sport"]).agg(n=("distance_km","size"),days=("date","nunique"),median_km=("distance_km","median"),median_minutes=("duration_min","median")).reset_index()
    agg[agg.n>=20].to_csv(OUT/"city_year_sport.csv",index=False)
    emit("track_summary.json",{"n":len(df),"cities":int(df.city.nunique()),"year_min":int(df.year.min()),"year_max":int(df.year.max()),"by_year":df.year.value_counts().sort_index().to_dict(),"by_sport":df.sport.value_counts().to_dict(),"complete_archives":sum(a["status"]=="ok" for a in audits)})
    return df

def get_files(record, variable):
    for attempt in range(4):
        try:
            r=session.get(f"https://zenodo.org/api/records/{record}",timeout=90)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt==3: raise
            time.sleep(10*2**attempt)
    j=r.json()
    # RH and sunshine older versions: use latest linked record if metadata is same product.
    if variable in ("rh","ssd"):
        link=j.get("links",{}).get("latest")
        if link:
            try:
                latest=session.get(link,timeout=90)
                if latest.ok:
                    k=latest.json()
                    if ("chm_"+variable) in k.get("metadata",{}).get("title","").lower() and k.get("files"):
                        j=k
            except (ValueError,requests.RequestException): pass
    return j.get("id",record),j["files"]

def parse_years(key):
    ys=[int(y) for y in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)",key)]
    return (min(ys),max(ys)) if ys else None

def file_plan(files,var,years):
    opts=[]
    for f in files:
        key=f["key"].lower()
        if not key.endswith((".nc",".zip")): continue
        if var=="prec" and "_daily_" not in key: continue
        if var!="prec" and var not in key: continue
        span=parse_years(key)
        if span: opts.append((f,span))
    planned={}
    for y in sorted(years):
        eligible=[f for f,(a,b) in opts if a<=y<=b and f["size"]<=6_000_000_000]
        if eligible:
            f=min(eligible,key=lambda x:x["size"])
            if f["key"] not in planned: planned[f["key"]]=[f,[]]
            planned[f["key"]][1].append(y)
    return planned.values()

def convert(values,units,var):
    u=units.lower().strip().replace(" ","").replace("_","")
    if var in ("tmean","tmax","tmin"):
        if u in ("k","kelvin"): values=values-273.15
        elif not (u in ("c","degc","°c","celsius","degreec","degreesc") or "celsius" in u): raise ValueError("unrecognized temperature units "+units)
    elif var=="rh":
        if u in ("1","fraction","0-1"): values=100*values
        elif u not in ("%","percent","percentage","pct"): raise ValueError("unrecognized RH units "+units)
    elif var=="ssd":
        if u in ("s","second","seconds"): values=values/3600
        elif u not in ("h","hr","hrs","hour","hours","h/day","hour/day","hours/day"): raise ValueError("unrecognized sunshine units "+units)
    elif var=="wind":
        if u in ("km/h","kmh-1"): values=values/3.6
        elif u not in ("m/s","ms-1","ms^-1","m.s-1","m/s/day","ms**-1","ms−1"): raise ValueError("unrecognized wind units "+units)
    elif var=="prec" and u not in ("mm","mm/day","mmd-1","mmday-1","mmday^-1","mm/d","mmday−1"): raise ValueError("unrecognized precipitation units "+units)
    return values

def match_nc(path,df,var,years):
    ix=df.index[df.year.isin(years)&df[var].isna()]
    if len(ix)==0: return None
    sub=df.loc[ix]
    with xr.open_dataset(path) as ds:
        coord=lambda names:next((c for c in names if c in ds.coords),None)
        la,lo,ti=coord(["lat","latitude"]),coord(["lon","longitude"]),coord(["time","date"])
        if not all((la,lo,ti)): raise ValueError("unrecognized coordinates")
        candidates=[v for v in ds.data_vars if {la,lo,ti}.issubset(ds[v].dims)]
        named=[v for v in candidates if v.lower() in ALIASES[var]]
        v=named[0] if len(named)==1 else (candidates[0] if len(candidates)==1 else None)
        if v is None: raise ValueError("ambiguous field "+str(candidates))
        da=ds[v].transpose(ti,la,lo)
        units=str(da.attrs.get("units",""))
        dates=pd.DatetimeIndex(da[ti].values).normalize()
        if dates.has_duplicates: raise ValueError("duplicate dates")
        # Select exact date and nearest 0.1-degree grid, no imputation.
        lati=pd.Index(da[la].values).get_indexer(sub.lat,method="nearest",tolerance=.051)
        loni=pd.Index(da[lo].values).get_indexer(sub.lon,method="nearest",tolerance=.051)
        di=dates.get_indexer(sub.date)
        vals=np.full(len(sub),np.nan)
        ok=(lati>=0)&(loni>=0)&(di>=0)
        # Read one daily raster at a time to bound memory.
        for d in np.unique(di[ok]):
            ii=np.flatnonzero(ok&(di==d))
            a=np.asarray(da.isel({ti:int(d)}).values)
            vals[ii]=a[lati[ii],loni[ii]]
        vals=convert(vals,units,var)
        lower,upper=BOUNDS[var]
        vals[(vals<lower)|(vals>upper)|~np.isfinite(vals)]=np.nan
        df.loc[ix,var]=vals
        return {"field":v,"units":units,"n_matched":int(np.isfinite(vals).sum())}

def weather(df,tmp):
    receipts=[]
    for var,rec in SOURCES.items():
        df[var]=np.nan
        try:
            version,files=get_files(rec,var)
            plans=list(file_plan(files,var,df.year.unique()))
            for f,years in plans:
                p=tmp/pathlib.Path(f["key"]).name
                entry={"variable":var,"record":version,"file":f["key"],"years":years,"checksum":f.get("checksum")}
                try:
                    retry_download(f["links"]["self"],p,f.get("checksum"))
                    if p.suffix.lower()==".zip":
                        with zipfile.ZipFile(p) as z:
                            ncs=[n for n in z.namelist() if n.lower().endswith(".nc")]
                            if not ncs: raise ValueError("no NetCDF in ZIP")
                            metrics=[]
                            for i,n in enumerate(ncs):
                                target=tmp/"weather_extract.nc"
                                with z.open(n) as src,open(target,"wb") as dst: shutil.copyfileobj(src,dst)
                                try:
                                    m=match_nc(target,df,var,years)
                                    if m: metrics.append(m)
                                finally: target.unlink(missing_ok=True)
                            entry["parts"]=metrics
                    else: entry["parts"]=[match_nc(p,df,var,years)]
                    entry["status"]="ok"
                except Exception as e: entry["status"]="error:"+str(e)[:300]
                finally: p.unlink(missing_ok=True)
                receipts.append(entry)
                emit("weather_receipts.json",receipts)
        except Exception as e:
            receipts.append({"variable":var,"record":rec,"status":"error:"+str(e)[:300]})
        print(var,"matched",int(df[var].notna().sum()),"of",len(df),flush=True)
        emit("weather_receipts.json",receipts)
        emit("weather_coverage.json",{"n_tracks":len(df),"counts":{v:int(df[v].notna().sum()) for v in SOURCES if v in df}})
    # Min/max consistency is a QA flag, not silent deletion from mean-only models.
    bad=(df.tmin>df.tmean)|(df.tmean>df.tmax)
    df.loc[bad,["tmin","tmax"]]=np.nan
    emit("weather_coverage.json",{"n_tracks":len(df),"counts":{v:int(df[v].notna().sum()) for v in SOURCES},"complete_7":int(df[list(SOURCES)].notna().all(axis=1).sum()),"temperature_order_inconsistent":int(bad.sum())})
    cov=df.groupby(["city","year"]).agg(n=("distance_km","size"),**{v:(v,"count") for v in SOURCES}).reset_index()
    cov[cov.n>=20].to_csv(OUT/"coverage_city_year.csv",index=False)
    return df

def analyze(df):
    if not df.tmean.notna().any(): raise RuntimeError("No matched temperature data")
    g=df[df.tmean.notna()].copy()
    g["band"]=pd.cut(g.tmean,[-70,-10,0,10,20,30,40,70],right=False)
    ag=g.groupby(["sport","band"],observed=True).agg(n=("distance_km","size"),days=("city_day","nunique"),median_km=("distance_km","median"),median_minutes=("duration_min","median")).reset_index()
    ag[ag.n>=20].to_csv(OUT/"temperature_bands.csv",index=False)
    out=[]; curves=[]; errors=[]
    controls=["city_month","city_year","weekday"]
    climate=" + np.log1p(prec) + rh + ssd + wind"
    for sport,s in g.groupby("sport"):
        for outcome in ("distance_km","duration_min"):
            for spec in ("mean_linear","weather_linear","weather_spline","max_linear","min_linear","exclude_2020_2022"):
                temp={"max_linear":"tmax","min_linear":"tmin"}.get(spec,"tmean")
                mult=spec not in ("mean_linear","exclude_2020_2022")
                cols=[temp]+(["prec","rh","ssd","wind"] if mult else [])
                q=s.dropna(subset=cols).copy()
                if spec=="exclude_2020_2022": q=q[~q.year.between(2020,2022)].copy()
                if len(q)<300 or q.city.nunique()<5 or q.city_day.nunique()<100: continue
                q["log_y"]=np.log(q[outcome])
                term=f"bs({temp},df=4,degree=3)" if spec=="weather_spline" else temp
                try:
                    # City-date cluster absorbs within-city-day dependence. City cluster sensitivity separate.
                    X=dmatrix("0 + "+term+(climate if mult else ""),q,return_type="dataframe")
                    fe=q[controls].astype("category")
                    groups=pd.Series(pd.factorize(q.city_day)[0],index=q.index)
                    model=AbsorbingLS(q.log_y,X,absorb=fe,drop_absorbed=True)
                    fit=model.fit(method="hdfe",cov_type="clustered",clusters=groups,debiased=True)
                    row={"sport":sport,"outcome":outcome,"spec":spec,"n":len(q),"cities":int(q.city.nunique()),"city_days":int(q.city_day.nunique()),"r2":float(fit.rsquared)}
                    if spec!="weather_spline":
                        b=float(fit.params[temp]); ci=fit.conf_int().loc[temp]
                        row.update(effect_pct_per_5c=float(100*np.expm1(5*b)),ci_low=float(100*np.expm1(5*ci.iloc[0])),ci_high=float(100*np.expm1(5*ci.iloc[1])),p=float(fit.pvalues[temp]))
                        if q.city.nunique()>=20:
                            cf=model.fit(method="hdfe",cov_type="clustered",clusters=pd.Series(pd.factorize(q.city)[0],index=q.index),debiased=True)
                            ci2=cf.conf_int().loc[temp]
                            row.update(city_cluster_ci_low=float(100*np.expm1(5*ci2.iloc[0])),city_cluster_ci_high=float(100*np.expm1(5*ci2.iloc[1])),city_cluster_p=float(cf.pvalues[temp]))
                    else:
                        base=q.iloc[[0]].copy()
                        ref=float(q[temp].median())
                        vals=np.unique(np.quantile(q[temp],np.linspace(.05,.95,19)))
                        a=base.copy(); a[temp]=ref
                        x0=np.asarray(build_design_matrices([X.design_info],a)[0])[0]
                        for v in vals:
                            b=base.copy();b[temp]=v
                            x=np.asarray(build_design_matrices([X.design_info],b)[0])[0]-x0
                            x=pd.Series(x,index=X.columns).reindex(fit.params.index).to_numpy()
                            delta=float(x@fit.params); se=float(np.sqrt(max(0,x@fit.cov@x)))
                            curves.append({"sport":sport,"outcome":outcome,"temp_c":float(v),"reference_c":ref,"effect_pct":float(100*np.expm1(delta)),"ci_low":float(100*np.expm1(delta-1.96*se)),"ci_high":float(100*np.expm1(delta+1.96*se))})
                    out.append(row)
                except Exception as e: errors.append({"sport":sport,"outcome":outcome,"spec":spec,"error":str(e)[:250]})
                pd.DataFrame(out).to_csv(OUT/"models.csv",index=False)
                pd.DataFrame(curves).to_csv(OUT/"spline_curves.csv",index=False)
    m=pd.DataFrame(out)
    if not m.empty and "p" in m:
        mask=m.p.notna() & m.spec.eq("weather_linear")
        if mask.any(): m.loc[mask,"p_fdr_primary_family"]=multipletests(m.loc[mask,"p"],method="fdr_bh")[1]
        m.to_csv(OUT/"models.csv",index=False)
    emit("model_errors.json",errors)
    emit("analysis_summary.json",{"n_mean_matched":len(g),"n_cities":int(g.city.nunique()),"model_count":len(out),"curve_points":len(curves),"interpretation":"conditional associations among uploaded records; not resident participation or causal effects"})
def main():
    with tempfile.TemporaryDirectory() as p:
        tmp=pathlib.Path(p)
        df=load_tracks(tmp)
        df=weather(df,tmp)
        analyze(df)
if __name__=="__main__": main()
