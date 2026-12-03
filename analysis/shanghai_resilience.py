import io, pathlib, requests, pandas as pd, numpy as np
import statsmodels.formula.api as smf
from concurrent.futures import ThreadPoolExecutor
out=pathlib.Path("resilience-results"); out.mkdir(exist_ok=True)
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
    return pd.DataFrame(dict(id=x["name"],date=pd.to_datetime(d.iloc[:,0],errors="coerce"),steps=a[:,-1],mid=mid,morning=inc[:,20:36].sum(axis=1),midday=inc[:,36:68].sum(axis=1),evening=inc[:,68:88].sum(axis=1)))[good]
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
r=requests.get("https://archive-api.open-meteo.com/v1/archive",params=dict(latitude=31.23,longitude=121.47,start_date="2022-01-01",end_date="2023-12-31",timezone="Asia/Shanghai",daily="precipitation_sum,temperature_2m_max,temperature_2m_mean,wind_speed_10m_max",models="era5"),timeout=120);r.raise_for_status()
w=pd.DataFrame(r.json()["daily"]).rename(columns=dict(time="date",precipitation_sum="rain",temperature_2m_max="tmax",temperature_2m_mean="temp",wind_speed_10m_max="wind"))
w.date=pd.to_datetime(w.date)
d=d.merge(w,on="date",validate="many_to_one").dropna()
d["month"]=d.date.dt.to_period("M").astype(str)
d["dow"]=d.date.dt.dayofweek
d["y"]=np.log1p(d.steps)
d["rain5"]=(d.rain>=5).astype(int)
d["rain10"]=(d.rain>=10).astype(int)
d["rainlog"]=np.log1p(d.rain)
d["heat"]=(d.tmax>=35).astype(int)

# Predefine heat as primary, rain as comparison; joint adjustment for habitual timing and volume.
d["mid_mean"]=(d.mid_mean-g.mid_mean.mean())/g.mid_mean.std()
d["base_midday"]=(d.base_midday-g.base_midday.mean())/g.base_midday.std()
d["strong_t"]=(d.timing>=g.timing.median()).astype(int)
d["strong_v"]=(d.regular>=g.regular.median()).astype(int)
d["type"]=2*d.strong_t+d.strong_v
d["heat_degree"]=np.maximum(d.tmax-30,0)
d["midday_share"]=d.midday/d.steps
d["evening_share"]=d.evening/d.steps
d["morning_share"]=d.morning/d.steps
for c in ["morning","midday","evening"]: d["log_"+c]=np.log1p(d[c])
rows=[]
def fit(data,outcome,terms,label,sample):
    formula=outcome+" ~ C(id)+C(date)+"+terms
    groups=np.column_stack([pd.factorize(data.id)[0],pd.factorize(data.date)[0]])
    m=smf.ols(formula,data=data).fit(cov_type="cluster",cov_kwds={"groups":groups})
    for term in m.params.index:
        if ":" not in term: continue
        lo,hi=m.conf_int().loc[term]
        rows.append(dict(model=label,sample=sample,outcome=outcome,term=term,beta=m.params[term],se=m.bse[term],p=m.pvalues[term],lo=lo,hi=hi,n=int(m.nobs),people=data.id.nunique(),dates=data.date.nunique()))
    if "timing:heat" in m.params and "regular:heat" in m.params:
        t=m.t_test("timing:heat = regular:heat")
        ci=t.conf_int()[0]
        rows.append(dict(model=label,sample=sample,outcome=outcome,term="timing:heat - regular:heat",beta=float(np.asarray(t.effect).item()),se=float(np.asarray(t.sd).item()),p=float(np.asarray(t.pvalue).item()),lo=ci[0],hi=ci[1],n=int(m.nobs),people=data.id.nunique(),dates=data.date.nunique()))
controls="+base_volume:heat+mid_mean:heat+base_midday:heat+timing:rainlog+regular:rainlog+timing:wind+regular:wind"
for sample,z in [("all",d),("no_lockdown",d[~d.date.between("2022-03-01","2022-06-30")]),("2023",d[d.date.dt.year==2023]),("summer",d[d.date.dt.month.isin([6,7,8,9])])]:
    fit(z,"y","timing:heat+regular:heat"+controls,"joint",sample)
    fit(z,"y","strong_t:heat+strong_v:heat+strong_t:strong_v:heat"+controls,"factorial",sample)
    for outcome in ["log_morning","log_midday","log_evening","midday_share","evening_share","morning_share","mid"]:
        fit(z,outcome,"timing:heat+regular:heat"+controls,"mechanism",sample)
    fit(z,"y","timing:heat_degree+regular:heat_degree+base_volume:heat_degree+mid_mean:heat_degree+base_midday:heat_degree+timing:rainlog+regular:rainlog","dose",sample)
    pd.DataFrame(rows).to_csv(out/"models.csv",index=False)
    print("completed",sample,flush=True)
pd.DataFrame(rows).to_csv(out/"models.csv",index=False)
desc=d.groupby(["type","heat"]).agg(people=("id","nunique"),dates=("date","nunique"),n=("steps","size"),steps=("steps","mean"),morning=("morning","mean"),midday=("midday","mean"),evening=("evening","mean")).reset_index()
desc.to_csv(out/"four_groups.csv",index=False)
print(desc.to_string(index=False),flush=True)
print(pd.DataFrame(rows).query("model == 'joint' and outcome == 'y'").to_csv(index=False),flush=True)
