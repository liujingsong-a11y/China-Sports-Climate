import io, pathlib, requests, pandas as pd, numpy as np
import statsmodels.formula.api as smf
from concurrent.futures import ThreadPoolExecutor
out=pathlib.Path("rigidity-validation-results"); out.mkdir(exist_ok=True)
# Snapshot of the 189 public CSV filenames verified in the source repository.
names=["040O6R49.csv","0BRI7H1A.csv","0KYWZJJD.csv","0WHcHeWF.csv","18OO60ST.csv","1LSF766O.csv","1OWRT5Q6.csv","2DE2ZZWG.csv","2EWKWW61.csv","2SFJBYB7.csv","2c4Vh81K.csv","2e4zaRzB.csv","3BBW1T49.csv","3UDPMRWW.csv","3ZU8N3JM.csv","43502VOR.csv","449RkU7S.csv","4A38V726.csv","4DZK1O1Q.csv","4E8OY683.csv","4EHKFFEM.csv","4H94ZRLB.csv","4KMOGSHM.csv","5NZMP8QC.csv","6irS81NN.csv","7BM83RHM.csv","7DLWMAZQ.csv","7M6RZ3GT.csv","7PLCTSHQ.csv","7TO7SLDX.csv","815Q6UbU.csv","81HTA3QG.csv","82JZLE6I.csv","97GTFSOZ.csv","97U8H2PH.csv","98A2Y0GP.csv","9ABUULJA.csv","9DMAFY36.csv","9PUGXPF0.csv","AMxQnFZc.csv","ATMGRK36.csv","B71SBRSW.csv","BBC8XX8X.csv","BNTMK6N2.csv","BSHLISDC.csv","BSPLS9Y6.csv","BqOULUu1.csv","CE9AAS8Q.csv","CIJt0kaR.csv","CouHWIcj.csv","CulAZqXs.csv","D4Q7CF2L.csv","DCURR4T6.csv","DPY42Q2P.csv","DY6F8VH0.csv","E5qHyuQm.csv","EEHVK1ME.csv","ELIZ3C5C.csv","EPUA2N61.csv","EUNNPNWD.csv","F3K79SHK.csv","F3OILBVH.csv","FA1UEOMO.csv","G4G2YT50.csv","GDCVJQJJ.csv","GGOLK47P.csv","H9ejC4g2.csv","HA6IEVA1.csv","HHCOPZM3.csv","HOEGSM8Z.csv","HQ26V019.csv","HYYZ11KZ.csv","Hn1NiR3U.csv","IAG48OQC.csv","IIPIvR6t.csv","IPAKMJ8D.csv","IRQQSKH8.csv","ITIEVHLY.csv","IV5Q3A89.csv","Imsg4G7X.csv","J0R2RYFN.csv","J4VHZDHO.csv","JDtA0BeS.csv","JFG3ICTY.csv","JJZXXO9M.csv","JPHDGFDS.csv","JmVnnCZq.csv","KAK3GFHR.csv","KEJYOW83.csv","KNNVPG5Y.csv","KX4F9Z4U.csv","KkxyC4GR.csv","LzCGirUk.csv","M0KWBBRC.csv","MA05PAMM.csv","MA5WNAHX.csv","MNS1H4MX.csv","MZOUJ15R.csv","NFY37A0W.csv","NoghwMLU.csv","Nxlz6Vg6.csv","OAY4X6RN.csv","OUkQZ7Ry.csv","P5J1BSM9.csv","P6X2D9RL.csv","PGJ9SFA2.csv","PGXLA143.csv","PKPGC43B.csv","PLMQZF5R.csv","POC14YOF.csv","PQ7RFTPH.csv","PwkvNC3A.csv","Q5IxRFax.csv","QK9VXUOT.csv","QYJPMOVZ.csv","QiHmktA8.csv","QqDRO1ld.csv","RUEIO3MW.csv","S1CCGK7F.csv","S2EL42Y6.csv","SDgVsQk5.csv","SIYEOTOP.csv","SMKGQYDU.csv","SXFVWCSO.csv","T8EMI2WL.csv","TUVFQO1Z.csv","TXOB5QV6.csv","UYQFTCGI.csv","V5HLAGJ1.csv","VQP2FHBX.csv","VUTA2GJG.csv","W34JJ6L6.csv","W96GGRH1.csv","WHMT3F15.csv","WOHRQRFG.csv","WUiY7VnS.csv","WZUKCOHI.csv","We8SwVD8.csv","X5KM59BV.csv","X8VTV5M9.csv","XBKBGTUF.csv","XCERR0M0.csv","XEE7QG21.csv","XRFIAG7R.csv","XT0VRNXU.csv","XU2VT25P.csv","YR9JP26W.csv","ZX9KKPM9.csv","ZXZCKQFW.csv","a394NAPO.csv","ad1WvcIO.csv","aljfJ3zB.csv","bruxV7xX.csv","c58dRENF.csv","c7u4YoXE.csv","c97VXjXF.csv","cYgUFAvo.csv","cszfgJef.csv","dt3XuAge.csv","eHIvZLvC.csv","euJ0KMbP.csv","gp80tQOc.csv","hP0kzAG6.csv","iGQVAcbJ.csv","icI2WhyG.csv","jYyMv7w3.csv","kHOdMCtS.csv","knuXlhQd.csv","lMw0prGf.csv","lX1VgKTg.csv","ldHRYpSU.csv","lsHxRHKx.csv","luXjGznJ.csv","mk69UTLe.csv","nGWxT0Lx.csv","nVMS7Wh5.csv","q1ObMWHP.csv","q99TUGhU.csv","rQlHYof3.csv","rxB5ehLb.csv","s7UWqkSL.csv","szNrLTPu.csv","t4rs3OSV.csv","vAMg7fM0.csv","xGiUywe9.csv","xvFKwgu3.csv","y5nSYcCp.csv","yjQvB85c.csv","zF5pyDci.csv"]
files=[{"name":n,"download_url":"https://raw.githubusercontent.com/dingzhihuaSJTU/Human-Physical-Activity-dataset-HPA/main/ContinuousData/"+n} for n in names]
def load(x):
    for attempt in range(4):
        try:
            r=requests.get(x["download_url"],timeout=120); r.raise_for_status(); break
        except requests.RequestException:
            if attempt==3: raise
            import time; time.sleep(2**attempt)
    d=pd.read_csv(io.BytesIO(r.content))
    a=d.iloc[:,1:].apply(pd.to_numeric,errors="coerce").to_numpy()
    if a.shape[1]!=96: raise ValueError(x["name"])
    inc=np.diff(a,axis=1,prepend=np.zeros((len(a),1)))
    good=np.isfinite(a).all(axis=1)&(inc>=0).all(axis=1)&(a[:,-1]>0)&(a[:,-1]<=100000)
    # Time when cumulative activity reaches half of daily steps, in quarter-hour bins.
    mid=np.argmax(a>=a[:,-1,None]/2,axis=1)
    return pd.DataFrame(dict(id=x["name"],date=pd.to_datetime(d.iloc[:,0],errors="coerce"),steps=a[:,-1],mid=mid,morning=inc[:,20:36].sum(axis=1),midday=inc[:,36:68].sum(axis=1),evening=inc[:,68:88].sum(axis=1),**{f"h{k}":inc[:,4*k:4*k+4].sum(axis=1) for k in range(24)}))[good]
with ThreadPoolExecutor(max_workers=8) as pool: p=pd.concat(pool.map(load,files),ignore_index=True)
p=p.dropna().drop_duplicates(["id","date"],keep=False)
p=p[p.date.between("2021-01-01","2023-12-31")].copy()
# Baseline 2021, outcome 2022-23; no overlapping exposure/outcome windows.
b=p[p.date.dt.year==2021].copy()
b["log_steps"]=np.log1p(b.steps)
b["dow"]=b.date.dt.dayofweek
b["centered"]=b.log_steps-b.groupby(["id","dow"]).log_steps.transform("mean")
b["mid_centered"]=b.mid-b.groupby(["id","dow"]).mid.transform("mean")
g=b.groupby("id").agg(n=("steps","size"),volume=("log_steps","mean"),sd=("centered","std"),timing_sd=("mid_centered","std"),mid_mean=("mid","mean"),base_midday=("midday","mean"))
g=g.query("n>=90").dropna()
for col,src in [("regular","sd"),("timing","timing_sd"),("base_volume","volume")]:
    g[col]=(g[src]-g[src].mean())/g[src].std() * (-1 if col!="base_volume" else 1)
d=p[p.date.dt.year>=2022].merge(g[["regular","timing","base_volume","mid_mean","base_midday"]],left_on="id",right_index=True)


from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
# Hourly ERA5 local-time weather; instantaneous temperature/wind sampled at hour start,
# precipitation and radiation are preceding-hour totals/means, aligned to hour end.
params=dict(latitude=31.23,longitude=121.47,start_date="2021-12-31",end_date="2024-01-01",timezone="Asia/Shanghai",hourly="temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,shortwave_radiation",models="era5")
r=requests.get("https://archive-api.open-meteo.com/v1/archive",params=params,timeout=180);r.raise_for_status()
h=pd.DataFrame(r.json()["hourly"]);h["time"]=pd.to_datetime(h.time);h=h.sort_values("time")
assert not h.time.duplicated().any()
h["rain"]=h.precipitation.shift(-1)
h["solar"]=h.shortwave_radiation.shift(-1)
h=h.rename(columns={"temperature_2m":"temp","relative_humidity_2m":"rh","wind_speed_10m":"wind"})
# Canadian wind chill is applicable only at air temperature <=10 C and wind >4.8 km/h.
# Outside that domain use air temperature solely to define a continuous cold burden.
v=h.wind.clip(lower=0);t=h.temp
h["wct"]=13.12+0.6215*t-11.37*v**.16+0.3965*t*v**.16
h["wc_valid"]=(t<=10)&(v>4.8)
h["effective_cold_temp"]=h.wct.where(h.wc_valid,t)
h["windchill_extra"]=(t-h.wct).clip(lower=0).where(h.wc_valid,0)
h["cold"]=np.maximum(10-t,0)
h["heat"]=np.maximum(t-30,0)
# Apparent temperature (shade; no radiative term), vapor pressure hPa, wind m/s.
e=h.rh/100*6.105*np.exp(17.27*t/(237.7+t))
h["apparent"]=t+0.33*e-0.70*v/3.6-4
h["rainlog"]=np.log1p(h.rain)
h["date"]=h.time.dt.normalize();h["hour"]=h.time.dt.hour
w=h.groupby("date").agg(tmax=("temp","max"),tmin=("temp","min"),tmean=("temp","mean"),wind=("wind","mean"),rh=("rh","mean"),rain=("rain","sum"),solar=("solar","mean"),chill=("windchill_extra","mean"),apparent=("apparent","mean")).reset_index()
w["dtr"]=w.tmax-w.tmin;w["change"]=w.tmean.diff()
w["warming"]=w.change.clip(lower=0);w["cooling"]=(-w.change).clip(lower=0)
w["heat"]=(w.tmax-30).clip(lower=0);w["cold"]=(10-w.tmin).clip(lower=0);w["rainlog"]=np.log1p(w.rain)
w=w[w.date.dt.year.isin([2022,2023])].copy()
h=h[h.date.dt.year.isin([2022,2023])].copy()
assert len(w)==730 and len(h)==17520
assert not h[["temp","rh","wind","rain","solar","apparent","windchill_extra"]].isna().any().any()
w["cold_wind"]=w.cold*(w.wind-w.wind.mean())
w["hot_humid"]=w.heat*(w.rh-w.rh.mean())
w["rain_wind"]=w.rainlog*(w.wind-w.wind.mean())
day_weather=["heat","cold","rainlog","rh","wind","solar","dtr","warming","cooling"]
for c in day_weather+["chill","cold_wind","hot_humid","rain_wind","apparent"]:
    w[c+"_z"]=(w[c]-w[c].mean())/w[c].std()
w.to_csv(out/"weather_daily.csv",index=False)
h.to_csv(out/"weather_hourly.csv",index=False)
# Baseline personal weekday-specific hourly activity distributions; no outcome leakage.
cols=[f"h{k}" for k in range(24)]
b["dow"]=b.date.dt.dayofweek
shares=b[cols].div(b.steps,axis=0);shares["id"]=b.id;shares["dow"]=b.dow
profile=shares.groupby(["id","dow"])[cols].mean()
d["dow"]=d.date.dt.dayofweek
d=d.merge(profile.add_prefix("base_"),left_on=["id","dow"],right_index=True,how="inner",validate="many_to_one")
d=d.merge(w,on="date",validate="many_to_one")
d["strong_v"]=(d.regular>=g.regular.median()).astype(int)
d["strong_t"]=(d.timing>=g.timing.median()).astype(int)
for c in ["mid_mean","base_midday"]:d[c]=(d[c]-g[c].mean())/g[c].std()
# Person-day exposure overlap defined using independent baseline activity proportions.
hw=h.pivot(index="date",columns="hour",values="windchill_extra").reindex(d.date).to_numpy()
hr=h.pivot(index="date",columns="hour",values="effective_cold_temp").reindex(d.date).to_numpy()
risk=(hr<=0)&(hw>0)
base=d[["base_"+c for c in cols]].to_numpy()
actual=d[cols].to_numpy()
assert np.allclose(actual.sum(axis=1),d.steps)
d["overlap"]=(base*hw).sum(axis=1)
d["risk_baseline_share"]=(base*risk).sum(axis=1)
d["risk_actual_share"]=(actual*risk).sum(axis=1)/d.steps
d["shift_away"]=d.risk_baseline_share-d.risk_actual_share
d["risk_steps"]=(actual*risk).sum(axis=1)
d["safe_steps"]=(actual*~risk).sum(axis=1)
d["profile_deviation"]=0.5*np.abs(actual/d.steps.to_numpy()[:,None]-base).sum(axis=1)
d["y"]=np.log1p(d.steps)
d["safe_log"]=np.log1p(d.safe_steps);d["risk_log"]=np.log1p(d.risk_steps)
print("MATCHED",len(d),d.id.nunique(),d.date.nunique(),"cold risk days",d.loc[d.risk_baseline_share>0,"date"].nunique(),"valid wind chill hours",int(h.wc_valid.sum()),flush=True)
# Use exact demeaning and conservative person/week and person/date clustered inference.
def absorb(mat, ids, dates):
    x=mat.copy()
    for _ in range(300):
        old=x.copy()
        for codes in [ids,dates]:
            count=np.bincount(codes)
            sums=np.zeros((len(count),x.shape[1]))
            np.add.at(sums,codes,x)
            x-=sums[codes]/count[codes,None]
        if np.max(np.abs(x-old))<1e-9: return x
    raise RuntimeError("FE demeaning did not converge")


from scipy.linalg import qr
from scipy import stats
from statsmodels.stats.sandwich_covariance import cov_cluster, cov_cluster_2groups
# Primary mechanistic estimand: differential within-day allocation in cold/windy hours,
# net of person-day, person-hour-of-week, and calendar-date-hour fixed effects.
# Falsification: weather shifted by exactly 7 days (same weekday and hour).
# Fixed primary family, do not select by significance.
rows=[]; diagnostics=[]
def residualize(A, codes, tol=1e-8):
    x=A.copy()
    for iteration in range(1000):
        before=x.copy()
        for c in codes:
            count=np.bincount(c)
            for k in range(x.shape[1]):
                x[:,k]-=np.bincount(c,weights=x[:,k])[c]/count[c]
        if np.max(np.abs(x-before))<tol:
            return x,iteration+1
    raise RuntimeError("FE residualization did not converge")
def estimate(A,names,codes,ids,weeks,dates,label,sample,focus):
    a,it=residualize(A,codes)
    X=a[:,1:]; y=a[:,0]
    scale=np.sqrt((X**2).sum(axis=0))
    eligible=np.flatnonzero(scale>1e-7)
    if not len(eligible):return
    _,R,piv=qr(X[:,eligible]/scale[eligible],mode="economic",pivoting=True)
    rank=int(np.sum(abs(np.diag(R))>1e-8))
    keep=sorted(eligible[piv[:rank]].tolist())
    dropped=[n for i,n in enumerate(names) if i not in keep]
    # A focal coefficient is identifiable only if its column is not in the span
    # of the remaining columns (including any dropped collinear nuisance columns).
    identifiable=[]
    for term in focus:
        i=names.index(term)
        if i not in keep:continue
        j=keep.index(i)
        if dropped:
            other=[k for k in eligible if k!=i]
            if other:
                coef=np.linalg.lstsq(X[:,other]/scale[other],X[:,i]/scale[i],rcond=1e-8)[0]
                if np.linalg.norm(X[:,i]/scale[i]-(X[:,other]/scale[other])@coef)<1e-7:continue
        identifiable.append((term,j))
    m=sm.OLS(y,X[:,keep]).fit()
    diagnostics.append(dict(model=label,sample=sample,n=len(y),iterations=it,rank=rank,columns=len(names),dropped=";".join(dropped),identified=";".join(t for t,j in identifiable)))
    for kind,cl in [("person_date",dates),("person_week",weeks),("week_only",weeks)]:
        cov=cov_cluster(m,cl,use_correction=True) if kind=="week_only" else cov_cluster_2groups(m,ids,cl,use_correction=True)[0]
        df=min(len(np.unique(ids)),len(np.unique(cl)))-1 if kind!="week_only" else len(np.unique(cl))-1
        for term,j in identifiable:
            variance=cov[j,j]
            se=np.sqrt(variance) if variance>0 else np.nan
            beta=m.params[j]; pval=2*stats.t.sf(abs(beta/se),df) if np.isfinite(se) else np.nan
            half=stats.t.ppf(.975,df)*se
            rows.append(dict(model=label,sample=sample,inference=kind,term=term,beta=beta,se=se,p=pval,lo=beta-half,hi=beta+half,n=len(y),people=len(np.unique(ids)),dates=len(np.unique(dates)),weeks=len(np.unique(weeks))))
    pd.DataFrame(rows).to_csv(out/"models_partial.csv",index=False)
def factor(x):return pd.factorize(x,sort=False)[0]
# Daily mechanism repair: remove only zero or aliased nuisance columns, verify
# focal term identification. Include all available weather controls.
for sample,z in [("all",d),("no_lockdown",d[~d.date.between("2022-03-01","2022-06-30")]),("2023",d[d.date.dt.year==2023])]:
    q=z[z.risk_baseline_share>0].copy()
    if q.date.nunique()<20:continue
    pred={m+":"+c:q[m].to_numpy()*q[c+"_z"].to_numpy() for c in day_weather+["chill","cold_wind"] for m in ["regular","timing","base_volume","mid_mean","base_midday"]}
    pred["risk_baseline_share"]=q.risk_baseline_share.to_numpy()
    for o in ["shift_away","profile_deviation","safe_log","risk_log"]:
        estimate(np.column_stack([q[o],*pred.values()]),list(pred),[factor(q.id),factor(q.date)],factor(q.id),factor(q.date.dt.to_period("W")),factor(q.date),"daily_"+o,sample,["regular:chill","timing:chill","regular:cold_wind","timing:cold_wind"])
# Hourly within-day analysis. Use 05:00-23:00 to avoid structural sleep zeros,
# with full 24h sensitivity. Outcome share is relative allocation, not activity level.
hourly_weather=["cold","heat","wind","rh","rainlog","solar"]
h["cold_wind_hour"]=h.cold*(h.wind-h.wind.mean())
for c in hourly_weather+["cold_wind_hour","windchill_extra"]:
    h[c+"_z"]=(h[c]-h[c].mean())/h[c].std()
h["placebo_cold_wind"]=h.cold_wind_hour_z.shift(-168)
h["placebo_chill"]=h.windchill_extra_z.shift(-168)
for sample,z in [("all",d),("no_lockdown",d[~d.date.between("2022-03-01","2022-06-30")]),("2023",d[d.date.dt.year==2023]),("cold_season",d[d.date.dt.month.isin([11,12,1,2,3])]),("full24",d)]:
    hours=np.arange(24) if sample=="full24" else np.arange(5,23)
    n=len(z); k=len(hours)
    long=pd.DataFrame({"id":np.repeat(z.id.to_numpy(),k),"date":np.repeat(z.date.to_numpy(),k),"hour":np.tile(hours,n),"dow":np.repeat(z.dow.to_numpy(),k)})
    a=z[[f"h{i}" for i in hours]].to_numpy()
    long["steps"]=a.ravel()
    long["share"]=(a/z.steps.to_numpy()[:,None]).ravel()*100
    long["logsteps"]=np.log1p(long.steps)
    for m in ["regular","timing","base_volume","mid_mean","base_midday"]:
        long[m]=np.repeat(z[m].to_numpy(),k)
    long=long.merge(h[["date","hour"]+[c+"_z" for c in hourly_weather+["cold_wind_hour","windchill_extra"]]+["placebo_cold_wind","placebo_chill"]],on=["date","hour"],validate="many_to_one")
    for exposure in ["cold_wind_hour","windchill_extra"]:
        for placebo in [False,True] if sample=="all" else [False]:
            zz=long.dropna(subset=["placebo_cold_wind","placebo_chill"]).copy() if placebo else long
            pred={m+":"+c:zz[m].to_numpy()*zz[c+"_z"].to_numpy() for c in hourly_weather+[exposure] for m in ["regular","timing","base_volume","mid_mean","base_midday"]}
            foci=["regular:"+exposure,"timing:"+exposure]
            if placebo:
                pl="placebo_cold_wind" if exposure=="cold_wind_hour" else "placebo_chill"
                for m in ["regular","timing","base_volume","mid_mean","base_midday"]:pred[m+":"+pl]=zz[m].to_numpy()*zz[pl].to_numpy()
                foci+=["regular:"+pl,"timing:"+pl]
            ids=factor(zz.id); dates=factor(zz.date); weeks=factor(zz.date.dt.to_period("W"))
            codes=[factor(pd.MultiIndex.from_arrays([zz.id,zz.date])),factor(pd.MultiIndex.from_arrays([zz.id,zz.dow,zz.hour])),factor(pd.MultiIndex.from_arrays([zz.date,zz.hour]))]
            for outcome in ["share","logsteps"] if sample=="all" and not placebo else ["share"]:
                estimate(np.column_stack([zz[outcome],*pred.values()]),list(pred),codes,ids,weeks,dates,"hourly_"+outcome+"_"+exposure+("_placebo" if placebo else ""),sample,foci)
            del pred
    print("DONE hourly",sample,flush=True)
f=pd.DataFrame(rows)
f["q"]=np.nan
# Single family within sample and inference method; no selective correction.
for _,idx in f.groupby(["sample","inference"]).groups.items():
    ix=f.loc[idx].index[f.loc[idx,"p"].notna()]
    if len(ix):f.loc[ix,"q"]=multipletests(f.loc[ix,"p"],method="fdr_bh")[1]
f.to_csv(out/"models.csv",index=False)
pd.DataFrame(diagnostics).to_csv(out/"identification.csv",index=False)
print(pd.DataFrame(diagnostics).to_csv(index=False),flush=True)
print(f.query("sample=='all'").to_csv(index=False),flush=True)
