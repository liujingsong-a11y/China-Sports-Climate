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
p.groupby("date").steps.agg(["count","mean","median"]).to_csv(out/"daily_steps_aggregate.csv")
print("HPA",len(files),p.id.nunique(),len(p),p.date.nunique(),flush=True)
# Historical archived forecast runs, not reconstructed from observations.
# Open-Meteo previous-runs data coverage must be checked; use GFS model explicitly.
def get(url,params):
    r=requests.get(url,params=params,timeout=120); r.raise_for_status(); return r.json()
common=dict(latitude=31.23,longitude=121.47,start_date="2021-01-01",end_date="2023-12-31",timezone="Asia/Shanghai")
a=get("https://archive-api.open-meteo.com/v1/archive",{**common,"daily":"precipitation_sum,temperature_2m_mean,wind_speed_10m_max","models":"era5"})
w=pd.DataFrame(a["daily"]).rename(columns={"time":"date","precipitation_sum":"actual","temperature_2m_mean":"temp","wind_speed_10m_max":"wind"})
w.to_csv(out/"actual_era5.csv",index=False)
# Previous-runs API uses fixed lead time rather than a fixed issuance time.
# Fetch in yearly chunks; unsupported years must fail explicitly.
frames=[]
for year in (2021,2022,2023):
    f=get("https://previous-runs-api.open-meteo.com/v1/forecast",{**common,"start_date":f"{year}-01-01","end_date":f"{year}-12-31","hourly":"precipitation_previous_day1","models":"gfs_seamless"})
    h=pd.DataFrame(f["hourly"])
    h["date"]=pd.to_datetime(h.time).dt.date.astype(str)
    frames.append(h.groupby("date").precipitation_previous_day1.agg(lambda x:x.sum(min_count=24)).rename("forecast").reset_index())
f=pd.concat(frames)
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
