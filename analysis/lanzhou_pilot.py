"""Lanzhou feasibility pilot; never exports GPS points or individual records."""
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

OUT = pathlib.Path("results")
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
    if not (35.5<=lat<=37.0 and 102.5<=lon<=105.0): return None,"outside_pilot_extent"
    return dict(sport=sport,date=pd.Timestamp(start.date()),lat=lat,lon=lon,
                distance_km=total,duration_min=duration),None

def emit(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str))
    print(json.dumps(obj,ensure_ascii=False,default=str),flush=True)

def main(tmp):
    archive=tmp/"Lanzhou.zip"
    download(URL,archive)
    rows=[]; qc=Counter(); seen=set(); names=Counter()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.lower().endswith(".gpx"): continue
            qc["all_gpx"]+=1
            parts=pathlib.PurePosixPath(name).parts
            sport=next((SPORTS[p] for p in parts if p in SPORTS),None)
            if not sport:
                qc["non_target_or_unknown_type"]+=1
                continue
            names[sport]+=1
            raw=z.read(name)
            digest=hashlib.sha256(raw).digest()
            if digest in seen: qc["duplicate_bytes"]+=1; continue
            seen.add(digest)
            try: row,reason=parse(raw,sport)
            except ET.ParseError: row,reason=None,"invalid_xml"
            if row is None: qc[reason]+=1
            else: rows.append(row)
    qc["valid"]=len(rows)
    df=pd.DataFrame(rows)
    audit={"counts":dict(qc),"target_sport_counts":dict(names),
           "source":URL,"archive_sha256":hashlib.sha256(archive.read_bytes()).hexdigest()}
    if df.empty:
        emit("audit.json",audit); raise RuntimeError("No qualifying GPS records")
    audit.update({"annual_counts":{int(k):int(v) for k,v in df.date.dt.year.value_counts().items()},
                  "observed_days":int(df.date.nunique()),"sport_counts":df.sport.value_counts().to_dict()})
    emit("audit.json",audit)
    year=int(df.date.dt.year.value_counts().index[0])
    df=df[df.date.dt.year==year].copy()
    meta=session.get(f"https://zenodo.org/api/records/{RECORD}",timeout=60)
    meta.raise_for_status()
    files=meta.json()["files"]
    # Prefer annual file if available. Accept an explicitly dated multi-year file.
    import re
    choices=[]
    for f in files:
        key=f["key"]
        if not key.lower().endswith((".nc",".zip")) or "tmean" not in key.lower(): continue
        years=[int(y) for y in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)",key)]
        if years and min(years)<=year<=max(years): choices.append(f)
    if not choices: raise RuntimeError("No CHM file found for selected year")
    f=min(choices,key=lambda x:x["size"])
    if f["size"]>4_000_000_000: raise RuntimeError("Pilot weather file exceeds 4 GB cap")
    weather=tmp/pathlib.Path(f["key"]).name
    print("CHM selected year/file:",year,f["key"],f["size"],flush=True)
    download(f["links"]["self"],weather,f.get("checksum"))
    if weather.suffix==".zip":
        with zipfile.ZipFile(weather) as z:
            nc=[n for n in z.namelist() if n.lower().endswith(".nc")]
            if len(nc)!=1: raise RuntimeError("Unexpected CHM ZIP structure; inspect source")
            target=tmp/"weather.nc"
            with z.open(nc[0]) as src,open(target,"wb") as dst:
                import shutil
                shutil.copyfileobj(src,dst)
        weather=target
    with xr.open_dataset(weather) as ds:
        coord=lambda opts: next((c for c in opts if c in ds.coords),None)
        lat,lon,time=coord(["lat","latitude"]),coord(["lon","longitude"]),coord(["time","date"])
        if not all((lat,lon,time)): raise RuntimeError("Unrecognized CHM coordinates")
        vs=[v for v in ds.data_vars if {lat,lon,time}.issubset(ds[v].dims)]
        preferred=[v for v in vs if v.lower() in ("tmean","tas","temperature","temp","tavg")]
        if len(preferred)==1: v=preferred[0]
        elif len(vs)==1: v=vs[0]
        else: raise RuntimeError("Ambiguous temperature variable: "+str(vs))
        da=ds[v]
        units=str(da.attrs.get("units","")).lower().strip()
        if units in ("k","kelvin"): offset=273.15
        elif units in ("c","degc","degree_celsius","degrees_celsius","degree celsius","degrees celsius","°c","celsius","deg_c","degree_c","degrees_c","degrees_celsius","degrees c","degree c","degrees_celsius (°c)"): offset=0.
        else: raise RuntimeError("Unrecognized temperature units: "+units)
        # Index unique grid/date triples; never nearest-match dates.
        grid=da.sel({lat:slice(35.3,37.2) if ds[lat][0]<ds[lat][-1] else slice(37.2,35.3),
                     lon:slice(102.3,105.2) if ds[lon][0]<ds[lon][-1] else slice(105.2,102.3)})
        grid=grid.sel({time:slice(str(year)+"-01-01",str(year)+"-12-31")}).load()
        grid=grid.assign_coords({time:pd.DatetimeIndex(grid[time].values).normalize()})
        idx=pd.DatetimeIndex(grid[time].values)
        if idx.has_duplicates: raise RuntimeError("Duplicate weather dates")
        df=df[df.date.isin(idx)].copy()
        if df.empty: raise RuntimeError("No matching calendar dates")
        vec=lambda a:xr.DataArray(a,dims="record")
        vals=grid.sel({lat:vec(df.lat.values),lon:vec(df.lon.values)},method="nearest").sel({time:vec(df.date.values)})
        df["tmean_c"]=np.asarray(vals.values).reshape(-1)-offset
    df=df[np.isfinite(df.tmean_c)&df.tmean_c.between(-60,60)].copy()
    if df.empty: raise RuntimeError("No valid temperature matches")
    summary={"year":year,"matched_records":len(df),"matched_days":int(df.date.nunique()),
             "weather_record":RECORD,"weather_file":f["key"],"temperature_variable":v,
             "temperature_units_original":units,"median_temperature_c":float(df.tmean_c.median()),
             "distance_km_median":float(df.distance_km.median()),"duration_min_median":float(df.duration_min.median())}
    emit("match_summary.json",summary)
    df["temperature_band_c"]=pd.cut(df.tmean_c,[-60,-10,0,10,20,30,40,60],right=False)
    agg=df.groupby(["sport","temperature_band_c"],observed=True).agg(n=("distance_km","size"),
        days=("date","nunique"),median_km=("distance_km","median"),median_minutes=("duration_min","median")).reset_index()
    agg[agg.n>=20].to_csv(OUT/"temperature_bands.csv",index=False)
    # Exploratory conditional-on-recording model; not participation rates.
    import statsmodels.formula.api as smf
    df["month"]=df.date.dt.month.astype(str)
    df["weekday"]=df.date.dt.dayofweek.astype(str)
    models=[]
    for sport,g in df.groupby("sport"):
        if len(g)<100 or g.date.nunique()<40 or g.tmean_c.nunique()<10: continue
        for y in ("distance_km","duration_min"):
            g=g.copy();g["log_y"]=np.log(g[y])
            try:
                fit=smf.ols("log_y ~ tmean_c + C(month) + C(weekday)",data=g).fit(cov_type="cluster",cov_kwds={"groups":g.date})
                if fit.df_resid<30 or np.linalg.matrix_rank(fit.model.exog)<fit.model.exog.shape[1]: continue
                b=fit.params["tmean_c"]; ci=fit.conf_int().loc["tmean_c"]
                models.append(dict(sport=sport,outcome=y,n=len(g),days=int(g.date.nunique()),
                  percent_per_5c=100*np.expm1(5*b),ci_low=100*np.expm1(5*ci.iloc[0]),
                  ci_high=100*np.expm1(5*ci.iloc[1]),p=float(fit.pvalues["tmean_c"])))
            except (ValueError,np.linalg.LinAlgError): continue
    emit("exploratory_models.json",models)

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as folder:
        main(pathlib.Path(folder))
