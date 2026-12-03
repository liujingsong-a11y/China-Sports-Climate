import io, pathlib, requests, pandas as pd, numpy as np
import statsmodels.formula.api as smf
from concurrent.futures import ThreadPoolExecutor
out=pathlib.Path("activity-dynamics-results"); out.mkdir(exist_ok=True)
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
    for yr in range(2017,2024):
        sel=(dates.dt.year==yr).to_numpy()
        raw_audit.append(dict(year=yr,raw=int(sel.sum()),nonfinite=int((sel&~np.isfinite(a).all(axis=1)).sum()),nonmonotonic=int((sel&~(inc>=0).all(axis=1)).sum()),zero_or_negative=int((sel&(a[:,-1]<=0)).sum()),above_100000=int((sel&(a[:,-1]>100000)).sum()),valid_before_duplicate=int((sel&good).sum())))
    # Time when cumulative activity reaches half of daily steps, in quarter-hour bins.
    mid=np.argmax(a>=a[:,-1,None]/2,axis=1)
    share=np.divide(inc,np.maximum(a[:,-1,None],1))
    hh=inc.reshape(-1,24,4).sum(axis=2)/np.maximum(a[:,-1,None],1)
    return pd.DataFrame(dict(hhi=(share**2).sum(axis=1),hour_hhi=(hh**2).sum(axis=1),peak=share.max(axis=1),active=(inc>=100).sum(axis=1),id=x["name"],date=pd.to_datetime(d.iloc[:,0],errors="coerce"),steps=a[:,-1],mid=mid,morning=inc[:,20:36].sum(axis=1),midday=inc[:,36:68].sum(axis=1),evening=inc[:,68:88].sum(axis=1),**{f"h{k}":inc[:,4*k:4*k+4].sum(axis=1) for k in range(24)}))[good]
with ThreadPoolExecutor(max_workers=8) as pool: p=pd.concat(pool.map(load,files),ignore_index=True)
pd.DataFrame(raw_audit).groupby("year").sum().to_csv(out/"raw_screening.csv")
predup=p.copy()
p=p.dropna().drop_duplicates(["id","date"],keep=False)
p=p[p.date.between("2017-01-01","2023-12-31")].copy()
print("RAW_SCREENING",pd.DataFrame(raw_audit).groupby("year").sum().to_csv(),flush=True)
print("VALID_AFTER_DUPLICATE",p.groupby(p.date.dt.year).agg(people=("id","nunique"),person_days=("id","size")).to_csv(),flush=True)


# Frozen first exploratory analysis. Distinct prediction and association estimands.
# No location assumptions; no causal or physiological interpretation.
from scipy import stats
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng=np.random.default_rng(34719)
p["year"]=p.date.dt.year
assert np.allclose(p[[f"h{k}" for k in range(24)]].sum(axis=1),p.steps)
p["x"]=p.steps/1000
p["conc"]=np.log(p.hhi)
p["hourconc"]=np.log(p.hour_hhi)
p["peakconc"]=np.log(p.peak)
def panels(minsteps=1,maxsteps=100000):
    items=[]
    for (pid,yr),g in p.groupby(["id","year"]):
        g=g.set_index("date").sort_index()
        g=g.reindex(pd.date_range(f"{yr}-01-01",f"{yr}-12-31",freq="D"))
        g.index.name="date";g["id"]=pid;g["year"]=yr
        valid=g.steps.between(minsteps,maxsteps)
        g.loc[~valid,["x","conc","hourconc","peakconc","active","mid"]]=np.nan
        g["base"]=g.x.shift(8).rolling(28,min_periods=28).mean()
        g["base_sd"]=g.x.shift(8).rolling(28,min_periods=28).std()
        for c in ["conc","hourconc","peakconc","active","mid"]:
            g[c+"_dev"]=g[c]-g[c].shift(8).rolling(28,min_periods=28).mean()
            g[c+"_base"]=g[c].shift(8).rolling(28,min_periods=28).mean()
        for lag in range(1,8):g[f"lag{lag}"]=g.x.shift(lag)
        for h in [1,3,7,14]:g[f"future{h}"]=sum(g.x.shift(-k) for k in range(1,h+1))
        g["dev"]=g.x-g.base
        g["up"]=g.dev.clip(lower=0);g["down"]=(-g.dev).clip(lower=0)
        g["month"]=g.index.month;g["dow"]=g.index.dayofweek
        cols=["id","year","month","dow","x","base","base_sd","up","down","future1","future3","future7","future14"]+[f"lag{k}" for k in range(1,8)]+[c+"_"+suffix for c in ["conc","hourconc","peakconc","active","mid"] for suffix in ["dev","base"]]
        items.append(g[cols].dropna().reset_index())
    return pd.concat(items,ignore_index=True)
def factor(x):return pd.factorize(x,sort=False)[0]
def absorb(A,codes):
    # Sparse dummy least squares, avoids slow alternating projections in sparse panels.
    from scipy.sparse import csr_matrix, hstack
    from scipy.sparse.linalg import lsmr
    n=len(A)
    mats=[]
    for c in codes:
        count=np.bincount(c)
        mats.append(csr_matrix((1/np.sqrt(count[c]),(np.arange(n),c)),shape=(n,len(count))))
    D=hstack(mats,format="csr")
    B=np.empty_like(A,dtype=float)
    for j in range(A.shape[1]):
        v=A[:,j].astype(float)
        scale=max(np.linalg.norm(v),1.)
        sol=lsmr(D,v/scale,atol=1e-12,btol=1e-12,maxiter=10000)
        B[:,j]=v-D@sol[0]*scale
        if np.linalg.norm(D.T@B[:,j])>1e-7*scale:
            raise ValueError("FE residual orthogonality failure")
    return B
rows=[];samples=[]
def fit(z,h,label,conc="conc_dev",fe="year",offset=None):
    z=z.copy()
    if offset is not None:z=z[(z.date-pd.Timestamp("2017-01-01")).dt.days%15==offset].copy()
    z=z[z.groupby("id").id.transform("size")>=(20 if offset is None else 5)].copy()
    if z.id.nunique()<20:return
    z["base2"]=z.base**2
    z["up_c"]=z.up*z[conc];z["down_c"]=z.down*z[conc]
    controls=["base","base2","base_sd"]+[f"lag{k}" for k in range(1,8)]
    cols=["up","down",conc,"up_c","down_c"]+controls
    codes=[factor(pd.MultiIndex.from_arrays([z.id,z.year if fe=="year" else z.date.dt.to_period("M")])),factor(z.date)]
    mat=absorb(z[[f"future{h}"]+cols].to_numpy(float),codes)
    Y=mat[:,0];X=mat[:,1:]
    scale=np.linalg.norm(X,axis=0)
    if np.any(scale<1e-8) or np.linalg.matrix_rank(X/scale)<len(cols):
        print("RANK_FAILURE",label,h,conc,fe,offset,flush=True);return
    model=sm.OLS(Y,X).fit()
    ids=factor(z.id);blocks=factor((z.date-pd.Timestamp("2017-01-01")).dt.days//28)
    cv=cov_cluster_2groups(model,ids,blocks)[0]
    bread=np.linalg.inv(X.T@X)
    signs={name:rng.choice([-1.,1.],size=(9999,int(c.max()+1))) for name,c in [("person",ids),("time",blocks)]}
    samples.append(dict(sample=label,horizon=h,conc=conc,fe=fe,offset=offset,n=len(z),people=z.id.nunique(),dates=z.date.nunique(),blocks=len(np.unique(blocks))))
    for term,co in [("positive_shock",{"up":1}),("negative_shock",{"down":1}),("asymmetry",{"up":1,"down":1}),("concentration",{conc:1}),("positive_x_conc",{"up_c":1}),("negative_x_conc",{"down_c":1}),("conc_asymmetry",{"up_c":1,"down_c":1})]:
        v=np.zeros(len(cols))
        for k,val in co.items():v[cols.index(k)]=val
        b=float(v@model.params);var=float(v@cv@v)
        se=np.sqrt(var) if var>0 else np.nan
        df=min(len(np.unique(ids)),len(np.unique(blocks)))-1
        critical=stats.t.ppf(.975,df)
        prob=2*stats.t.sf(abs(b/se),df) if se>0 else np.nan
        restriction=model.params-bread@v*b/(v@bread@v)
        score=(X@bread@v)*(Y-X@restriction)
        wild={}
        for name,c in [("person",ids),("time",blocks)]:
            ss=np.bincount(c,weights=score,minlength=signs[name].shape[1])
            wild[name]=(1+(abs(signs[name]@ss)>=abs(ss.sum())-1e-12).sum())/10000
        rows.append(dict(sample=label,horizon=h,conc=conc,fe=fe,offset=offset,term=term,beta=b,se=se,lo=b-critical*se,hi=b+critical*se,p=prob,wild_person=wild["person"],wild_time=wild["time"],n=len(z),people=z.id.nunique(),blocks=len(np.unique(blocks))))
q=panels()
coverage=q.groupby("year").agg(people=("id","nunique"),index_days=("date","size"),mean_steps=("x","mean"))
print("ELIGIBLE",coverage.to_csv(),flush=True);coverage.to_csv(out/"eligible.csv")
periods={"pre":q[q.year.between(2018,2019)],"post":q[(q.year==2023)&(q.date>="2023-04-01")],"pandemic":q[q.year.between(2020,2022)]}
for label,z in periods.items():
    for h in [1,3,7,14]:fit(z,h,label)
    for c in ["hourconc_dev","peakconc_dev"]:fit(z,7,label,c)
    fit(z,7,label,fe="month")
    for off in [0,5,10]:fit(z,7,label,offset=off)
    print("DONE",label,flush=True)
ids=set(periods["pre"].id)&set(periods["post"].id)
for label in ["pre","post"]:fit(periods[label][periods[label].id.isin(ids)],7,label+"_matched")
q2=panels(1000,30000)
for label,z in [("pre_plausible",q2[q2.year.between(2018,2019)]),("post_plausible",q2[(q2.year==2023)&(q2.date>="2023-04-01")])]:fit(z,7,label)
R=pd.DataFrame(rows);S=pd.DataFrame(samples)
for pc,qc in [("p","q"),("wild_person","q_person"),("wild_time","q_time")]:
    R[qc]=np.nan
    # All reported exploratory tests per period, including sensitivities.
    for _,ix in R.groupby("sample").groups.items():
        ii=R.loc[ix].index[R.loc[ix,pc].notna()]
        if len(ii):R.loc[ii,qc]=multipletests(R.loc[ii,pc],method="fdr_bh")[1]
R.to_csv(out/"association.csv",index=False);S.to_csv(out/"samples.csv",index=False)
print("MAIN_ASSOCIATION",R[(R.conc=="conc_dev")&(R.fe=="year")&R.offset.isna()].to_csv(index=False),flush=True)
# ML: fixed hyperparameters, no target-guided tuning or test-year normalization.
# Train on pre-pandemic years only. Compare paired predictions on identical rows.
# Disjoint people via deterministic hash; calendar splits have no boundary leakage.
base=["x","base","base_sd","month","dow"]+[f"lag{k}" for k in range(1,8)]
struct=[c+"_"+suffix for c in ["conc","hourconc","peakconc","active","mid"] for suffix in ["dev","base"]]
q["heldout"]=q.id.map(lambda v:int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%4==0)
splits=[
("2018_to_2019",q[q.year==2018],q[q.year==2019]),
("pre_to_post",q[q.year.between(2018,2019)],q[(q.year==2023)&(q.date>="2023-04-01")]),
("unseen_person_2019",q[(q.year==2018)&~q.heldout],q[(q.year==2019)&q.heldout]),
("unseen_person_post",q[q.year.between(2018,2019)&~q.heldout],q[(q.year==2023)&(q.date>="2023-04-01")&q.heldout])]
M=[];D=[]
def eval_split(name,tr,te):
    if len(tr)<200 or te.id.nunique()<5:return
    for horizon in [7,14]:
        y=te[f"future{horizon}"].to_numpy()/horizon;yt=tr[f"future{horizon}"].to_numpy()/horizon
        for algo in ["persistence","ridge","histgb"]:
            models=["volume"] if algo=="persistence" else ["volume","structure"]
            preds={}
            for kind in models:
                cols=base+(struct if kind=="structure" else [])
                if algo=="persistence":pred=te[[f"lag{k}" for k in range(1,8)]].mean(axis=1).to_numpy()
                else:
                    model=make_pipeline(StandardScaler(),Ridge(alpha=10)) if algo=="ridge" else HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=10,learning_rate=.05,random_state=19)
                    model.fit(tr[cols],yt);pred=model.predict(te[cols])
                preds[kind]=pred
                e=y-pred
                M.append(dict(split=name,horizon=horizon,algo=algo,features=kind,n=len(te),people=te.id.nunique(),train_people=tr.id.nunique(),overlap_people=len(set(tr.id)&set(te.id)),rmse=np.sqrt(np.mean(e**2)),mae=np.mean(abs(e)),r2=1-np.sum(e**2)/np.sum((y-y.mean())**2)))
            if len(preds)==2:
                gain=(y-preds["volume"])**2-(y-preds["structure"])**2
                # Participant and time block reweighting separately and jointly; uncertainty
                # conditional on fitted models, not training-sample uncertainty.
                person=factor(te.id);time=factor((te.date-pd.Timestamp("2017-01-01")).dt.days//28)
                vals=[];pr=[];tm=[]
                for _ in range(2000):
                    u=rng.exponential(size=person.max()+1)[person]
                    v=rng.exponential(size=time.max()+1)[time]
                    vals.append(np.average(gain,weights=u*v))
                    pr.append(np.average(gain,weights=u));tm.append(np.average(gain,weights=v))
                D.append(dict(split=name,horizon=horizon,algo=algo,n=len(te),people=te.id.nunique(),mse_gain=np.mean(gain),rmse_gain_pct=100*(1-np.sqrt(np.mean((y-preds["structure"])**2)/np.mean((y-preds["volume"])**2))),lo=np.quantile(vals,.025),hi=np.quantile(vals,.975),person_lo=np.quantile(pr,.025),person_hi=np.quantile(pr,.975),time_lo=np.quantile(tm,.025),time_hi=np.quantile(tm,.975)))
for name,tr,te in splits:eval_split(name,tr,te)
pd.DataFrame(M).to_csv(out/"ml_metrics.csv",index=False)
pd.DataFrame(D).to_csv(out/"ml_incremental.csv",index=False)
print("ML_METRICS",pd.DataFrame(M).to_csv(index=False),flush=True)
print("ML_INCREMENTAL",pd.DataFrame(D).to_csv(index=False),flush=True)
