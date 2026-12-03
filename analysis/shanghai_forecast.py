import io, pathlib, requests, pandas as pd, numpy as np, statsmodels.formula.api as smf
from concurrent.futures import ThreadPoolExecutor
out=pathlib.Path("shanghai-results"); out.mkdir(exist_ok=True)
base="https://api.github.com/repos/dingzhihuaSJTU/Human-Physical-Activity-dataset-HPA/contents/ContinuousData"
r=requests.get(base,timeout=60); r.raise_for_status()
files=[x for x in r.json() if x["name"].endswith(".csv")]
def load(x):
    r=requests.get(x["download_url"],timeout=120); r.raise_for_status()
    d=pd.read_csv(io.BytesIO(r.content))
    return pd.DataFrame({"id":x["name"],"date":pd.to_datetime(d.iloc[:,0],errors="coerce"),"steps":pd.to_numeric(d.iloc[:,-1],errors="coerce")})
with ThreadPoolExecutor(max_workers=8) as pool:
    p=pd.concat(pool.map(load,files),ignore_index=True)
p=p.dropna().query("0 <= steps <= 100000")
p=p[~p.duplicated(["id","date"],keep=False)]
p=p[p.date.between("2021-01-01","2023-12-31")]
p.groupby("date").steps.agg(["count","mean","median"]).query("count >= 10").to_csv(out/"daily_steps_aggregate.csv")
print("HPA",len(files),p.id.nunique(),len(p),p.date.nunique(),flush=True)
# Historical archived forecast runs, not reconstructed from observations.
# Open-Meteo previous-runs data coverage must be checked; use GFS model explicitly.
def get(url,params):
    r=requests.get(url,params=params,timeout=120); r.raise_for_status(); return r.json()
common=dict(latitude=31.23,longitude=121.47,start_date="2021-01-01",end_date="2023-12-31",timezone="Asia/Shanghai")
a=get("https://archive-api.open-meteo.com/v1/archive",{**common,"daily":"precipitation_sum,temperature_2m_mean,wind_speed_10m_max","models":"era5"})
w=pd.DataFrame(a["daily"]).rename(columns={"time":"date","precipitation_sum":"actual","temperature_2m_mean":"temp","wind_speed_10m_max":"wind"})
w.to_csv(out/"actual_era5.csv",index=False)
# GFS fixed prior-day 12 UTC initialization (20:00 China time).
# Target local daytime 08:00-20:00: UTC 00-12, leads 12-24h.
# Extract two six-hour APCP messages by byte range, never full global files.
from eccodes import codes_new_from_message,codes_grib_find_nearest,codes_release
def fetch_precip(date,lead):
    init=(pd.Timestamp(date)-pd.Timedelta(days=1)).strftime("%Y%m%d")
    url=f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{init}/12/atmos/gfs.t12z.pgrb2.0p25.f{lead:03d}"
    r=requests.get(url+".idx",timeout=30); r.raise_for_status()
    lines=r.text.strip().splitlines()
    for i,line in enumerate(lines[:-1]):
        if f":APCP:surface:{lead-6}-{lead} hour acc fcst:" in line:
            start=int(line.split(":")[1]); end=int(lines[i+1].split(":")[1])-1
            g=requests.get(url,headers={"Range":f"bytes={start}-{end}"},timeout=60)
            if g.status_code!=206: raise ValueError("Byte range not honored")
            h=codes_new_from_message(g.content)
            try: return float(codes_grib_find_nearest(h,31.23,121.47)[0]["value"])
            finally: codes_release(h)
    raise ValueError("Six-hour APCP message missing")
def day_forecast(date):
    for attempt in range(3):
        try: return (date,fetch_precip(date,18)+fetch_precip(date,24),"ok")
        except Exception as e: error=str(e)
    return (date,np.nan,error)
dates=pd.date_range("2021-01-02","2023-12-31").strftime("%Y-%m-%d")
with ThreadPoolExecutor(max_workers=12) as pool:
    f=pd.DataFrame(list(pool.map(day_forecast,dates)),columns=["date","forecast","status"])
f.to_csv(out/"gfs_download_audit.csv",index=False)
# Compare same local hours, using ERA5 hourly precipitation ending at 09:00 through 20:00.
a=get("https://archive-api.open-meteo.com/v1/archive",{**common,"hourly":"precipitation,temperature_2m,wind_speed_10m","models":"era5"})
h=pd.DataFrame(a["hourly"]); ts=pd.to_datetime(h.time); h["date"]=ts.dt.strftime("%Y-%m-%d")
h=h[ts.dt.hour.between(9,20)]
w=h.groupby("date").agg(actual=("precipitation",lambda x:x.sum(min_count=12)),temp=("temperature_2m","mean"),wind=("wind_speed_10m","mean")).reset_index()
f=f.drop(columns="status")
w=w.merge(f,on="date",validate="one_to_one").dropna()
w.to_csv(out/"weather_matched.csv",index=False)
w.date=pd.to_datetime(w.date)
d=p.merge(w,on="date",validate="many_to_one")
if d.date.nunique()<90: raise RuntimeError("Insufficient genuine forecast coverage")
d["month"]=d.date.dt.to_period("M").astype(str); d["dow"]=d.date.dt.dayofweek
d["log_steps"]=np.log1p(d.steps)
d["daynum"]=(d.date-d.date.min()).dt.days
rows=[]
for threshold in (.1,1,5):
    d["fr"]=(d.forecast>=threshold).astype(int); d["ar"]=(d.actual>=threshold).astype(int)
    d.groupby(["fr","ar"]).agg(person_days=("steps","size"),dates=("date","nunique"),mean_steps=("steps","mean")).to_csv(out/f"groups_{threshold}.csv")
    # Aggregate within-person residuals by date for sensitivity; primary date-clustered SE.
    m=smf.ols("log_steps ~ fr*ar + temp + wind + C(id) + C(month) + C(dow)",data=d).fit(cov_type="cluster",cov_kwds={"groups":d.date})
    for term in ["fr","ar","fr:ar"]:
        lo,hi=m.conf_int().loc[term]
        rows.append(dict(threshold=threshold,term=term,beta=m.params[term],se=m.bse[term],p=m.pvalues[term],lo=lo,hi=hi,n=len(d),dates=d.date.nunique()))
pd.DataFrame(rows).to_csv(out/"regression.csv",index=False)
