import io, pathlib, requests, pandas as pd, numpy as np
import statsmodels.formula.api as smf
from concurrent.futures import ThreadPoolExecutor
out=pathlib.Path("sensitivity-reliability-results"); out.mkdir(exist_ok=True)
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
            rows.append(dict(model=label,sample=sample,definition=definition,term=term,inference=kind,beta=beta,se=se,p=pval,wild_week_p=pwild,wild_2week_p=blockp[2],wild_4week_p=blockp[4],n=len(z),people=z.id.nunique(),weeks=G))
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

# Within-cohort cross-year replication of relative individual weather response.
# Individual slopes are relative to the common cohort, not absolute weather effects:
# calendar-date fixed effects absorb the common exposure response.
from scipy import sparse
from scipy.sparse.linalg import lsqr
from scipy.stats import spearmanr,pearsonr
rng=np.random.default_rng(61104)
rep=[];predrows=[];assoc=[];diag=[]
def dummy(c):
    c=factor(c);return sparse.csr_matrix((np.ones(len(c)),(np.arange(len(c)),c)),shape=(len(c),int(c.max())+1))
def prepare(z,people,features):
    z=z.sort_values(["id","date"]).copy()
    pi=pd.Categorical(z.id,categories=people).codes.astype(np.int64)
    assert (pi>=0).all()
    X=z[features].to_numpy(float)
    n,k=X.shape
    # Full set of individual slopes with common date effects, centered by ridge.
    A=sparse.csr_matrix((X.ravel(),(np.repeat(np.arange(n),k),(pi[:,None]*k+np.arange(k)).ravel())),shape=(n,len(people)*k))
    F=sparse.hstack([dummy(z.date),dummy(pd.MultiIndex.from_arrays([z.id,z.date.dt.to_period("M")])),dummy(pd.MultiIndex.from_arrays([z.id,z.dow]))],format="csr")
    codes=[factor(z.date),factor(pd.MultiIndex.from_arrays([z.id,z.date.dt.to_period("M")])),factor(pd.MultiIndex.from_arrays([z.id,z.dow]))]
    return z,A,F,codes
def train(z,A,F,people,k,penalty):
    n=A.shape[0];nsl=A.shape[1]
    D=sparse.hstack([F,A],format="csr")
    reg=sparse.hstack([sparse.csr_matrix((nsl,F.shape[1])),sparse.eye(nsl,format="csr")*np.sqrt(penalty)],format="csr")
    aug=sparse.vstack([D,reg],format="csr")
    yy=np.r_[z.y.to_numpy(),np.zeros(nsl)]
    fit=lsqr(aug,yy,atol=1e-9,btol=1e-9,iter_lim=4000)
    if fit[1] not in [1,2]:raise RuntimeError(f"LSQR did not converge: {fit[1]}")
    slopes=fit[0][-nsl:].reshape(len(people),k)
    slopes-=slopes.mean(axis=0)
    return slopes,fit[2]
def correlation(x,y):
    if np.std(x)<1e-12 or np.std(y)<1e-12:return np.nan,np.nan,np.nan
    r=pearsonr(x,y).statistic
    rho=spearmanr(x,y).statistic
    x=(x-x.mean())/np.linalg.norm(x-x.mean());y=(y-y.mean())/np.linalg.norm(y-y.mean())
    # Person-label permutation is a descriptive matching test, not a guarantee
    # of exchangeability under shared exposure and unequal observation histories.
    null=np.array([x@rng.permutation(y) for _ in range(4999)])
    p=(1+(np.abs(null)>=abs(r)).sum())/5000
    return r,rho,p
for c in events:
    name=c+"_hours"
    d[name+"_z"]=(d[name]-dur[name].mean())/dur[name].std()

# Robustness audit of the previously observed rain-duration reproducibility.
# Keep all 11 duration or all 23 joint weather predictors.
# Do not infer a stable phenotype merely from a nominal correlation.
from scipy.stats import rankdata, kendalltau
from scipy.stats.mstats import winsorize
rng=np.random.default_rng(80421)
relrows=[];brows=[];prows=[];diagrows=[]
def corr(x,y):return float(pearsonr(x,y).statistic)
def wins(x):return np.asarray(winsorize(x,limits=(.05,.05)),dtype=float)
def summarize(x,y,meta):
    n=len(x)
    loo=np.array([corr(np.delete(x,j),np.delete(y,j)) for j in range(n)])
    # Remove two largest joint standardized deviations, symmetrically defined.
    leverage=((x-x.mean())/x.std())**2+((y-y.mean())/y.std())**2
    keep=np.argsort(leverage)[:n-2]
    rr=corr(x,y);rs=float(spearmanr(x,y).statistic)
    ids=rng.integers(0,n,size=(3999,n))
    xx=x[ids];yy=y[ids]
    xx-=xx.mean(axis=1,keepdims=True);yy-=yy.mean(axis=1,keepdims=True)
    den=np.sqrt((xx**2).sum(axis=1)*(yy**2).sum(axis=1))
    boots=(xx*yy).sum(axis=1)/np.where(den>0,den,np.nan)
    px=(x-x.mean())/np.linalg.norm(x-x.mean());py=(y-y.mean())/np.linalg.norm(y-y.mean())
    rx=rankdata(x);ry=rankdata(y);rx=(rx-rx.mean())/np.linalg.norm(rx-rx.mean());ry=(ry-ry.mean())/np.linalg.norm(ry-ry.mean())
    null=np.empty((4999,2))
    for j in range(len(null)):
        ix=rng.permutation(n);null[j]=[px@py[ix],rx@ry[ix]]
    p=(1+(np.abs(null[:,0])>=abs(rr)).sum())/5000
    ps=(1+(np.abs(null[:,1])>=abs(rs)).sum())/5000
    relrows.append(dict(**meta,n=n,r=rr,rho=rs,kendall=float(kendalltau(x,y).statistic),winsor_r=corr(wins(x),wins(y)),trim2_r=corr(x[keep],y[keep]),loo_min=loo.min(),loo_max=loo.max(),p=p,rank_p=ps,person_boot_lo=np.nanquantile(boots,.025),person_boot_hi=np.nanquantile(boots,.975)))
def weighted_train(zy,A,F,people,k,penalty,weights):
    nsl=A.shape[1]
    D=sparse.hstack([F,A],format="csr").multiply(np.sqrt(weights)[:,None]).tocsr()
    reg=sparse.hstack([sparse.csr_matrix((nsl,F.shape[1])),sparse.eye(nsl,format="csr")*np.sqrt(penalty)],format="csr")
    fit=lsqr(sparse.vstack([D,reg],format="csr"),np.r_[zy.y.to_numpy()*np.sqrt(weights),np.zeros(nsl)],atol=1e-8,btol=1e-8,iter_lim=4000)
    if fit[1] not in [1,2]:raise RuntimeError("weighted LSQR did not converge")
    a=fit[0][-nsl:].reshape(len(people),k);return a-a.mean(axis=0)
for threshold in [.1,1.,2.]:
    rv=h.assign(flag=h.rain>=threshold).groupby("date").flag.sum()
    new=d.date.map(rv);d["rain_"+str(threshold)+"_z"]=(new-rv.mean())/rv.std()
for sample,z0 in [("all",d),("no_lockdown",d[~d.date.between("2022-03-01","2022-06-30")])]:
    coverage=z0.groupby(["id",z0.date.dt.year]).size().unstack(fill_value=0)
    for min_days in [90,120,180]:
        people=sorted(coverage.index[(coverage[2022]>=min_days)&(coverage[2023]>=min_days)].tolist())
        if len(people)<20:continue
        z=z0[z0.id.isin(people)].copy()
        for balance in ["unbalanced","common_dates"]:
            if balance=="common_dates":
                if min_days!=120:continue
                # Require dates observed in at least 80% of the same cohort.
                q=z[z.date.map(z.groupby("date").id.nunique())>=.8*len(people)].copy()
                if q.groupby(q.date.dt.year).date.nunique().min()<60:continue
                if q.groupby(["id",q.date.dt.year]).size().unstack(fill_value=0).min().min()<30:continue
            else:q=z
            for threshold in [.1,1.,2.]:
                rain="rain_"+str(threshold)+"_z"
                duration=[rain if c=="rain" else c+"_hours_z" for c in events]
                for family,features in [("duration",duration),("combined",[c+"_z" for c in ws]+duration)]:
                    sets={yr:prepare(q[q.date.dt.year==yr],people,features) for yr in [2022,2023]}
                    k=len(features);j=features.index(rain)
                    for penalty in [10,30,100]:
                        if balance=="common_dates" and penalty!=30:continue
                        slopes={yr:train(zy,A,F,people,k,penalty)[0] for yr,(zy,A,F,codes) in sets.items()}
                        meta=dict(sample=sample,min_days=min_days,balance=balance,threshold=threshold,family=family,penalty=penalty)
                        for col,c in enumerate(features):
                            # Report every weather coefficient in the primary analysis;
                            # alternate thresholds are explicitly targeted rain sensitivity checks.
                            if threshold==1. or col==j:
                                summarize(slopes[2022][:,col],slopes[2023][:,col],dict(**meta,weather=c))
                        for yr,other in [(2022,2023),(2023,2022)]:
                            zy,A,F,codes=sets[other]
                            rainonly=np.zeros_like(slopes[yr]);rainonly[:,j]=slopes[yr][:,j]
                            V=residualize(np.column_stack([zy.y.to_numpy(),A@rainonly.ravel()]),codes)
                            s0=np.sum(V[:,0]**2)
                            for scale in [.25,.5,1.]:
                                gain=1-np.sum((V[:,0]-scale*V[:,1])**2)/s0
                                prows.append(dict(**meta,train_year=yr,test_year=other,scale=scale,n=len(zy),people=len(people),gain=gain))
                        # Primary date-block multiplier refits: separate years, common weights within each date,
                        # temporal blocks retain observed rows and shrinkage. Conditional uncertainty only.
                        if min_days==120 and threshold==1. and penalty==30 and balance=="unbalanced":
                            for days in [14,28]:
                                B=[]
                                for it in range(399):
                                    vals={}
                                    for yr,(zy,A,F,codes) in sets.items():
                                        blocks=factor((zy.date-pd.Timestamp(f"{yr}-01-01")).dt.days//days)
                                        weights=rng.exponential(1,size=int(blocks.max())+1)[blocks]
                                        vals[yr]=weighted_train(zy,A,F,people,k,penalty,weights)
                                    x=vals[2022][:,j];y=vals[2023][:,j]
                                    # Also resample matched people for combined sensitivity; not exact multiway CI.
                                    ix=rng.integers(0,len(people),len(people))
                                    a=[corr(x,y),float(spearmanr(x,y).statistic),corr(x[ix],y[ix])]
                                    if family=="combined":
                                        rainamount=features.index("rainlog_z")
                                        a.append(corr(x,y)-corr(vals[2022][:,rainamount],vals[2023][:,rainamount]))
                                    B.append(a)
                                B=np.asarray(B)
                                labels=["date_block_pearson","date_block_spearman","date_block_plus_person"]+(["rain_duration_minus_amount_r"] if family=="combined" else [])
                                for i,label in enumerate(labels):
                                    brows.append(dict(**meta,block_days=days,metric=label,lo=np.nanquantile(B[:,i],.025),median=np.nanmedian(B[:,i]),hi=np.nanquantile(B[:,i],.975),draws=len(B)))
                        print("DONE",sample,min_days,balance,threshold,family,penalty,flush=True)
R=pd.DataFrame(relrows);P=pd.DataFrame(prows);B=pd.DataFrame(brows)
# All reported correlation tests across all sensitivity settings, both metrics.
R["q_global"]=multipletests(R.p,method="fdr_bh")[1]
R["rank_q_global"]=multipletests(R.rank_p,method="fdr_bh")[1]
# Primary family of all weather predictors, not selected on significance.
R["q_family"]=np.nan;R["rank_q_family"]=np.nan
for _,idx in R.groupby(["sample","min_days","balance","threshold","family","penalty"]).groups.items():
    R.loc[idx,"q_family"]=multipletests(R.loc[idx,"p"],method="fdr_bh")[1]
    R.loc[idx,"rank_q_family"]=multipletests(R.loc[idx,"rank_p"],method="fdr_bh")[1]
R.to_csv(out/"reliability_robustness.csv",index=False)
P.to_csv(out/"rain_only_heldout.csv",index=False)
B.to_csv(out/"date_block_refits.csv",index=False)
print("PRIMARY ROBUSTNESS",R.query("min_days==120 and penalty==30 and threshold==1.0 and weather=='rain_1.0_z'").to_csv(index=False),flush=True)
print("THRESHOLD ROBUSTNESS",R.query("min_days==120 and penalty==30 and balance=='unbalanced' and weather.str.startswith('rain_')",engine="python").to_csv(index=False),flush=True)
print("BLOCK REFITS",B.to_csv(index=False),flush=True)
print("PREDICTION",P.query("min_days==120 and penalty==30 and threshold==1.0 and balance=='unbalanced'").to_csv(index=False),flush=True)
