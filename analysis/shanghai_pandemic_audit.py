import io, pathlib, requests, pandas as pd, numpy as np
import statsmodels.formula.api as smf
from concurrent.futures import ThreadPoolExecutor
out=pathlib.Path("pandemic-audit-results"); out.mkdir(exist_ok=True)
# Snapshot of the 189 public CSV filenames verified in the source repository.
names=["040O6R49.csv","0BRI7H1A.csv","0KYWZJJD.csv","0WHcHeWF.csv","18OO60ST.csv","1LSF766O.csv","1OWRT5Q6.csv","2DE2ZZWG.csv","2EWKWW61.csv","2SFJBYB7.csv","2c4Vh81K.csv","2e4zaRzB.csv","3BBW1T49.csv","3UDPMRWW.csv","3ZU8N3JM.csv","43502VOR.csv","449RkU7S.csv","4A38V726.csv","4DZK1O1Q.csv","4E8OY683.csv","4EHKFFEM.csv","4H94ZRLB.csv","4KMOGSHM.csv","5NZMP8QC.csv","6irS81NN.csv","7BM83RHM.csv","7DLWMAZQ.csv","7M6RZ3GT.csv","7PLCTSHQ.csv","7TO7SLDX.csv","815Q6UbU.csv","81HTA3QG.csv","82JZLE6I.csv","97GTFSOZ.csv","97U8H2PH.csv","98A2Y0GP.csv","9ABUULJA.csv","9DMAFY36.csv","9PUGXPF0.csv","AMxQnFZc.csv","ATMGRK36.csv","B71SBRSW.csv","BBC8XX8X.csv","BNTMK6N2.csv","BSHLISDC.csv","BSPLS9Y6.csv","BqOULUu1.csv","CE9AAS8Q.csv","CIJt0kaR.csv","CouHWIcj.csv","CulAZqXs.csv","D4Q7CF2L.csv","DCURR4T6.csv","DPY42Q2P.csv","DY6F8VH0.csv","E5qHyuQm.csv","EEHVK1ME.csv","ELIZ3C5C.csv","EPUA2N61.csv","EUNNPNWD.csv","F3K79SHK.csv","F3OILBVH.csv","FA1UEOMO.csv","G4G2YT50.csv","GDCVJQJJ.csv","GGOLK47P.csv","H9ejC4g2.csv","HA6IEVA1.csv","HHCOPZM3.csv","HOEGSM8Z.csv","HQ26V019.csv","HYYZ11KZ.csv","Hn1NiR3U.csv","IAG48OQC.csv","IIPIvR6t.csv","IPAKMJ8D.csv","IRQQSKH8.csv","ITIEVHLY.csv","IV5Q3A89.csv","Imsg4G7X.csv","J0R2RYFN.csv","J4VHZDHO.csv","JDtA0BeS.csv","JFG3ICTY.csv","JJZXXO9M.csv","JPHDGFDS.csv","JmVnnCZq.csv","KAK3GFHR.csv","KEJYOW83.csv","KNNVPG5Y.csv","KX4F9Z4U.csv","KkxyC4GR.csv","LzCGirUk.csv","M0KWBBRC.csv","MA05PAMM.csv","MA5WNAHX.csv","MNS1H4MX.csv","MZOUJ15R.csv","NFY37A0W.csv","NoghwMLU.csv","Nxlz6Vg6.csv","OAY4X6RN.csv","OUkQZ7Ry.csv","P5J1BSM9.csv","P6X2D9RL.csv","PGJ9SFA2.csv","PGXLA143.csv","PKPGC43B.csv","PLMQZF5R.csv","POC14YOF.csv","PQ7RFTPH.csv","PwkvNC3A.csv","Q5IxRFax.csv","QK9VXUOT.csv","QYJPMOVZ.csv","QiHmktA8.csv","QqDRO1ld.csv","RUEIO3MW.csv","S1CCGK7F.csv","S2EL42Y6.csv","SDgVsQk5.csv","SIYEOTOP.csv","SMKGQYDU.csv","SXFVWCSO.csv","T8EMI2WL.csv","TUVFQO1Z.csv","TXOB5QV6.csv","UYQFTCGI.csv","V5HLAGJ1.csv","VQP2FHBX.csv","VUTA2GJG.csv","W34JJ6L6.csv","W96GGRH1.csv","WHMT3F15.csv","WOHRQRFG.csv","WUiY7VnS.csv","WZUKCOHI.csv","We8SwVD8.csv","X5KM59BV.csv","X8VTV5M9.csv","XBKBGTUF.csv","XCERR0M0.csv","XEE7QG21.csv","XRFIAG7R.csv","XT0VRNXU.csv","XU2VT25P.csv","YR9JP26W.csv","ZX9KKPM9.csv","ZXZCKQFW.csv","a394NAPO.csv","ad1WvcIO.csv","aljfJ3zB.csv","bruxV7xX.csv","c58dRENF.csv","c7u4YoXE.csv","c97VXjXF.csv","cYgUFAvo.csv","cszfgJef.csv","dt3XuAge.csv","eHIvZLvC.csv","euJ0KMbP.csv","gp80tQOc.csv","hP0kzAG6.csv","iGQVAcbJ.csv","icI2WhyG.csv","jYyMv7w3.csv","kHOdMCtS.csv","knuXlhQd.csv","lMw0prGf.csv","lX1VgKTg.csv","ldHRYpSU.csv","lsHxRHKx.csv","luXjGznJ.csv","mk69UTLe.csv","nGWxT0Lx.csv","nVMS7Wh5.csv","q1ObMWHP.csv","q99TUGhU.csv","rQlHYof3.csv","rxB5ehLb.csv","s7UWqkSL.csv","szNrLTPu.csv","t4rs3OSV.csv","vAMg7fM0.csv","xGiUywe9.csv","xvFKwgu3.csv","y5nSYcCp.csv","yjQvB85c.csv","zF5pyDci.csv"]
files=[{"name":n,"download_url":"https://raw.githubusercontent.com/dingzhihuaSJTU/Human-Physical-Activity-dataset-HPA/57cc6a7f99f0c31f289bd774eda8dd7828557cee/ContinuousData/"+n} for n in names]
import hashlib
from collections import Counter
raw_audit=[]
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
    dates=pd.to_datetime(d.iloc[:,0],errors="coerce")
    for yr in [2021,2022,2023]:
        sel=(dates.dt.year==yr).to_numpy()
        raw_audit.append(dict(year=yr,raw=int(sel.sum()),nonfinite=int((sel&~np.isfinite(a).all(axis=1)).sum()),nonmonotonic=int((sel&~(inc>=0).all(axis=1)).sum()),zero_or_negative=int((sel&(a[:,-1]<=0)).sum()),above_100000=int((sel&(a[:,-1]>100000)).sum()),valid_before_duplicate=int((sel&good).sum())))
    # Time when cumulative activity reaches half of daily steps, in quarter-hour bins.
    mid=np.argmax(a>=a[:,-1,None]/2,axis=1)
    return pd.DataFrame(dict(id=x["name"],date=pd.to_datetime(d.iloc[:,0],errors="coerce"),steps=a[:,-1],mid=mid,morning=inc[:,20:36].sum(axis=1),midday=inc[:,36:68].sum(axis=1),evening=inc[:,68:88].sum(axis=1),**{f"h{k}":inc[:,4*k:4*k+4].sum(axis=1) for k in range(24)}))[good]
with ThreadPoolExecutor(max_workers=8) as pool: p=pd.concat(pool.map(load,files),ignore_index=True)
pd.DataFrame(raw_audit).groupby("year").sum().to_csv(out/"raw_screening.csv")
predup=p.copy()
p=p.dropna().drop_duplicates(["id","date"],keep=False)
p=p[p.date.between("2017-01-01","2023-12-31")].copy()
print("RAW_SCREENING",pd.DataFrame(raw_audit).groupby("year").sum().to_csv(),flush=True)
print("VALID_AFTER_DUPLICATE",p.groupby(p.date.dt.year).agg(people=("id","nunique"),person_days=("id","size")).to_csv(),flush=True)

from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
p["year"]=p.date.dt.year
p["dow"]=p.date.dt.dayofweek
p["month"]=p.date.dt.month
p["log_steps"]=np.log1p(p.steps)
annual=p.groupby("year").agg(people=("id","nunique"),days=("steps","size"),mean_steps=("steps","mean"),median_steps=("steps","median"))
print("ANNUAL",annual.to_csv(),flush=True)
annual.to_csv(out/"annual.csv")
def metrics(z):
    z=z.copy()
    z["v_res"]=z.log_steps-z.groupby(["id","dow"]).log_steps.transform("mean")
    z["t_res"]=z.mid-z.groupby(["id","dow"]).mid.transform("mean")
    return z.groupby("id").agg(n=("steps","size"),steps=("steps","mean"),log_steps=("log_steps","mean"),volume_sd=("v_res","std"),timing_sd=("t_res","std"),mid_minutes=("mid",lambda x:15*(x.mean()+1)))
comparisons=[
("pre_vs_2020","2019-01-01","2019-12-31","2020-01-01","2020-12-31",90),
("pre_vs_2021","2019-01-01","2019-12-31","2021-01-01","2021-12-31",90),
("pre_vs_2022","2019-01-01","2019-12-31","2022-01-01","2022-12-31",90),
("pre_vs_2023","2019-01-01","2019-12-31","2023-01-01","2023-12-31",90),
("2021_vs_2022","2021-01-01","2021-12-31","2022-01-01","2022-12-31",90),
("2022_vs_2023","2022-01-01","2022-12-31","2023-01-01","2023-12-31",90),
("2021_vs_2023","2021-01-01","2021-12-31","2023-01-01","2023-12-31",90),
("lockdown_2021_vs_2022","2021-04-01","2021-05-31","2022-04-01","2022-05-31",30),
("lockdown_2022_vs_2023","2022-04-01","2022-05-31","2023-04-01","2023-05-31",30),
("lockdown_pre_vs_2022","2019-04-01","2019-05-31","2022-04-01","2022-05-31",30),
("post_Jan8_2021_vs_2023","2021-01-08","2021-12-31","2023-01-08","2023-12-31",90),
("post_Jan8_2022_vs_2023","2022-01-08","2022-12-31","2023-01-08","2023-12-31",90)]
rows=[];coverage=[]
for name,sa,ea,sb,eb,min_n in comparisons:
    a=p[p.date.between(sa,ea)];b=p[p.date.between(sb,eb)]
    for mode in ["all_valid","matched_month"]:
        aa=a;bb=b
        if mode=="matched_month":
            # Same observed calendar months, each with >=10 days in both periods.
            ma=a.groupby(["id","month"]).size();mb=b.groupby(["id","month"]).size()
            common=ma[ma>=10].index.intersection(mb[mb>=10].index)
            aa=a[pd.MultiIndex.from_frame(a[["id","month"]]).isin(common)]
            bb=b[pd.MultiIndex.from_frame(b[["id","month"]]).isin(common)]
        x=metrics(aa);y=metrics(bb)
        ids=x[x.n>=min_n].index.intersection(y[y.n>=min_n].index)
        coverage.append(dict(comparison=name,mode=mode,people=len(ids),days_a=int(x.loc[ids,"n"].sum()),days_b=int(y.loc[ids,"n"].sum())))
        if len(ids)<5:continue
        for col in ["steps","log_steps","volume_sd","timing_sd","mid_minutes"]:
            av=x.loc[ids,col].to_numpy();bv=y.loc[ids,col].to_numpy()
            ok=np.isfinite(av)&np.isfinite(bv);av=av[ok];bv=bv[ok];delta=bv-av;n=len(delta)
            se=delta.std(ddof=1)/np.sqrt(n);m=delta.mean();t=stats.t.ppf(.975,n-1)
            pv=stats.ttest_rel(bv,av).pvalue
            pw=stats.wilcoxon(delta).pvalue if np.any(delta!=0) else 1.
            rows.append(dict(comparison=name,mode=mode,metric=col,n=n,before=av.mean(),after=bv.mean(),difference=m,pct=m/av.mean()*100 if av.mean()!=0 else np.nan,lo=m-t*se,hi=m+t*se,p=pv,wilcoxon_p=pw,dz=m/delta.std(ddof=1) if delta.std(ddof=1)>0 else np.nan))
R=pd.DataFrame(rows);C=pd.DataFrame(coverage)
R["q"]=multipletests(R.p,method="fdr_bh")[1]
R["wilcoxon_q"]=multipletests(R.wilcoxon_p,method="fdr_bh")[1]
R.to_csv(out/"paired_periods.csv",index=False);C.to_csv(out/"cohort_coverage.csv",index=False)
print("COVERAGE",C.to_csv(index=False),flush=True)
print("PAIRED",R.query("metric in ['steps','volume_sd','timing_sd']").to_csv(index=False),flush=True)
# Explicit test of pandemic period moderation of the original weather-response estimates.
# Use 2021 baseline and followup; 2022 Apr-May lockdown, Dec 7-Jan 7 transition,
# 2023 Jan8 onward policy-adjustment, remaining followup reference.
# Baseline 2021, outcome 2022-23; no overlapping exposure/outcome windows.
p=p[p.date.dt.year.between(2021,2023)].copy()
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



from scipy import stats
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups,cov_cluster
from scipy.linalg import qr
from statsmodels.stats.multitest import multipletests
# Sensitivity metrics estimated on 2021 only. Split-half reliability from two non-overlapping calendar halves.
def habits(q,min_n):
    q=q.copy()
    q["log_steps"]=np.log1p(q.steps)
    q["res"]=q.log_steps-q.groupby(["id","dow"]).log_steps.transform("mean")
    q["midres"]=q.mid-q.groupby(["id","dow"]).mid.transform("mean")
    t=q.groupby("id").agg(n=("steps","size"),volume=("log_steps","mean"),sd=("res","std"),tsd=("midres","std"),mad=("res",lambda x:np.median(np.abs(x-np.median(x)))),tmad=("midres",lambda x:np.median(np.abs(x-np.median(x)))))
    t=t[t.n>=min_n].dropna()
    for name in ["sd","tsd","mad","tmad"]:t[name]=-(t[name]-t[name].mean())/t[name].std()
    return t
ha=habits(b,90);h1=habits(b[b.date.dt.month<=6],45);h2=habits(b[b.date.dt.month>=7],45)
paired=h1[["sd","tsd","mad","tmad"]].join(h2[["sd","tsd","mad","tmad"]],lsuffix="_h1",rsuffix="_h2",how="inner")
rel=[]
for c in ["sd","tsd","mad","tmad"]:
    rel.append(dict(metric=c,n=len(paired),pearson=paired[c+"_h1"].corr(paired[c+"_h2"]),spearman=paired[c+"_h1"].corr(paired[c+"_h2"],method="spearman")))
pd.DataFrame(rel).to_csv(out/"reliability.csv",index=False);print("RELIABILITY",pd.DataFrame(rel).to_csv(index=False),flush=True)
# Prior findings are exploratory; test all daily weather dimensions as a family.
# Wild week-block score test under the restricted null, 9999 sign draws.
# Week-only scores address common temporal shocks, not arbitrary across-week person dependence.
rng=np.random.default_rng(19271)
rows=[];diagnostics=[]
def factor(x):return pd.factorize(x,sort=False)[0]
def residualize(A,codes):
    x=A.copy()
    for iteration in range(1000):
        before=x.copy()
        for c in codes:
            count=np.bincount(c)
            for k in range(x.shape[1]):x[:,k]-=np.bincount(c,weights=x[:,k])[c]/count[c]
        if np.max(np.abs(x-before))<1e-8:return x
    raise RuntimeError("demeaning failed")
def fit(z,y,pred,codes,focus,label,sample,definition):
    X=pd.DataFrame(pred);names=X.columns.tolist()
    a=residualize(np.column_stack([z[y],X]),codes);Y=a[:,0];A=a[:,1:]
    scale=np.linalg.norm(A,axis=0);eligible=np.flatnonzero(scale>1e-7)
    _,R,piv=qr(A[:,eligible]/scale[eligible],mode="economic",pivoting=True)
    rank=int(np.sum(abs(np.diag(R))>1e-8));keep=sorted(eligible[piv[:rank]].tolist())
    if rank<len(eligible):
        # Do not report ambiguous focal coefficients.
        diagnostics.append(dict(model=label,sample=sample,definition=definition,rank=rank,columns=len(names),status="aliased_nonzero_columns"));return
    A=A[:,keep];nn=[names[i] for i in keep]
    m=sm.OLS(Y,A).fit();ids=factor(z.id);weeks=factor(z.date.dt.to_period("W"));dates=factor(z.date)
    covs={"person_week":cov_cluster_2groups(m,ids,weeks)[0],"person_date":cov_cluster_2groups(m,ids,dates)[0],"week_only":cov_cluster(m,weeks)}
    # Contrasts based on full covariance, not significance of separate slopes.
    bread=np.linalg.pinv(A.T@A);G=len(np.unique(weeks))
    signs=rng.choice([-1.,1.],size=(9999,G))
    blocks={k:factor((z.date-pd.Timestamp("2022-01-03")).dt.days//(7*k)) for k in [2,4]}
    blocksigns={k:rng.choice([-1.,1.],size=(9999,len(np.unique(c)))) for k,c in blocks.items()}
    for term in focus:
        v=np.zeros(len(nn))
        if term.startswith("difference:"):
            c=term.split(":",1)[1]
            if "regular:"+c not in nn or "timing:"+c not in nn:continue
            v[nn.index("regular:"+c)]=1;v[nn.index("timing:"+c)]=-1
        elif term in nn:v[nn.index(term)]=1
        else:continue
        beta=float(v@m.params);den=float(v@bread@v)
        if den<=0:continue
        restricted=m.params-bread@v*(beta/den)
        score_obs=(A@bread@v)*(Y-A@restricted)
        score=np.bincount(weeks,weights=score_obs,minlength=G)
        pwild=(1+np.sum(np.abs(signs@score)>=abs(score.sum())))/(len(signs)+1)
        blockp={}
        for k,c in blocks.items():
            sc=np.bincount(c,weights=score_obs)
            blockp[k]=(1+np.sum(np.abs(blocksigns[k]@sc)>=abs(sc.sum())))/10000
        for kind,cov in covs.items():
            var=float(v@cov@v);se=np.sqrt(var) if var>0 else np.nan
            df=(G-1 if kind=="week_only" else min(len(np.unique(ids)),G if kind=="person_week" else len(np.unique(dates)))-1)
            pval=2*stats.t.sf(abs(beta/se),df) if np.isfinite(se) else np.nan
            rows.append(dict(model=label,sample=sample,definition=definition,term=term,inference=kind,beta=beta,se=se,lo=beta-stats.t.ppf(.975,df)*se,hi=beta+stats.t.ppf(.975,df)*se,p=pval,wild_week_p=pwild,wild_2week_p=blockp[2],wild_4week_p=blockp[4],n=len(z),people=z.id.nunique(),weeks=G))
    pd.DataFrame(rows).to_csv(out/"partial.csv",index=False)
ws=day_weather+["cold_wind","hot_humid","rain_wind"]
mods=["regular","timing","base_volume","mid_mean","base_midday"]
def design(z,ws):return {m+":"+c:z[m].to_numpy()*z[c+"_z"].to_numpy() for c in ws for m in mods}

# Duration across all weather domains; use physical thresholds where interpretable.
# Relative high wind / low radiation thresholds use the full weather series only.
h=h.sort_values("time").copy()
h["change_hour"]=h.temp.diff()
daytime=h.hour.between(5,22)
solar_q=h.loc[h.hour.between(9,15),"solar"].quantile(.10)
wind_q=h.wind.quantile(.90)
events={
 "rain":h.rain>=1,
 "heat":h.temp>=30,
 "cold":h.temp<=10,
 "wind":h.wind>=wind_q,
 "humidity":h.rh>=90,
 "low_radiation":h.hour.between(9,15)&(h.solar<=solar_q),
 "warming":h.change_hour>=2,
 "cooling":h.change_hour<=-2,
 "coldwind":(h.effective_cold_temp<=0)&(h.windchill_extra>0),
 "hothumid":(h.temp>=30)&(h.rh>=75),
 "rainwind":(h.rain>=1)&(h.wind>=wind_q)
}
# Total exposure burden controls remain as in previous joint model.
# Duration is hours above threshold; do not interpret as uninterrupted spell length.
dur=pd.DataFrame({"date":h.date})
for name,mask in events.items():
    dur[name+"_hours"]=mask.astype(int)
dur=dur.groupby("date").sum().reset_index()
counts=pd.DataFrame([dict(event=k,dates=int((dur[k+"_hours"]>0).sum()),hours=int(dur[k+"_hours"].sum()),mean_hours=float(dur[k+"_hours"].mean())) for k in events])
counts.to_csv(out/"counts.csv",index=False)
d=d.merge(dur,on="date",validate="many_to_one")
expected=b.groupby(["id","dow"]).steps.mean().rename("expected")
d=d.merge(expected,left_on=["id","dow"],right_index=True,validate="many_to_one")
d["delta"]=d.steps-d.expected


d["stage"]=np.select([d.date.between("2022-04-01","2022-05-31"),d.date.between("2022-12-07","2023-01-07"),d.date>="2023-01-08"],["lockdown","transition","post"],default="reference")
# All 23 predictors; use common weather scale. Formal differences with 2022 reference.
features=[c+"_z" for c in ws]+[c+"_hours" for c in events]
# Stage-specific interactions estimated jointly; common date effects eliminate population average.
# To reduce dimensionality, test one stage at a time with all main weather interactions;
# include stage-by-person FE and weather-by-stage interactions for the two regularity traits.
for label,z0 in [("lockdown",d[d.stage.isin(["reference","lockdown"])]),("post",d[d.stage.isin(["reference","post"])])]:
    z=z0.copy()
    counts=z.groupby(["id","stage"]).size().unstack(fill_value=0)
    min_n=20 if label=="lockdown" else 90
    ids=counts.index[(counts[label]>=min_n)&(counts["reference"]>=90)]
    z=z[z.id.isin(ids)].copy()
    if len(ids)<20:continue
    flag=(z.stage==label).to_numpy(float)
    pred={m+":"+c:z[m].to_numpy()*z[c].to_numpy() for c in features for m in mods}
    for c in features:
        for m in mods:
            pred[m+":"+c+":stage"]=z[m].to_numpy()*z[c].to_numpy()*flag
    focus=[m+":"+c+":stage" for c in features for m in ["regular","timing","difference"]]
    fit(z,"y",pred,[factor(pd.MultiIndex.from_arrays([z.id,z.date.dt.to_period("M")])),factor(z.date)],focus,"weather_stage_interaction",label,"SD")
    print("STAGE",label,len(z),len(ids),flush=True)
F=pd.DataFrame(rows)
if len(F):
    for pcol,qcol in [("p","q"),("wild_week_p","wild_q"),("wild_2week_p","wild_2week_q"),("wild_4week_p","wild_4week_q")]:
        F[qcol]=np.nan
        for _,ix in F.groupby(["sample","inference"]).groups.items():
            ii=F.loc[ix].index[F.loc[ix,pcol].notna()]
            if len(ii):F.loc[ii,qcol]=multipletests(F.loc[ii,pcol],method="fdr_bh")[1]
    F.to_csv(out/"stage_weather.csv",index=False)
    print("STAGE_WEATHER",F.query("inference=='person_week'").to_csv(index=False),flush=True)
pd.DataFrame(diagnostics).to_csv(out/"stage_diagnostics.csv",index=False)
print("STAGE_DIAGNOSTICS",pd.DataFrame(diagnostics).to_csv(index=False),flush=True)
