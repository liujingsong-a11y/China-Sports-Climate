"""Running-specific weather audit. Exploratory analysis; no exact dates/locations exported."""
import sys,json,os
from pathlib import Path
import numpy as np
import pandas as pd
import pyhdfe
from scipy import stats
from scipy.special import expit
from statsmodels.stats.multitest import multipletests
import heterogeneity_robustness_audit as a
import temperature_all_sports_audit as t
import staged_analysis as st

OUT=Path("running_weather_audit");OUT.mkdir(exist_ok=True);t.OUT=OUT
V=a.V;SCALE=np.asarray(a.SCALE)
FE=[("city","month"),("city","year"),("weekday",)]
STRICT=[("city","year","month"),("weekday",)]
GFE=[("geo1","month"),("geo1","year"),("weekday",)]
GLM=[];SUP=[];ERR=[]
def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=str))
def save():
    t.save()
    z=pd.DataFrame(GLM)
    if len(z):
        z["q"]=np.nan
        for _,idx in z.groupby(["spec","family"]).groups.items():
            ii=z.loc[idx,"p"].dropna().index
            if len(ii):z.loc[ii,"q"]=multipletests(z.loc[ii,"p"],method="fdr_bh")[1]
        z.to_csv(OUT/"frequency_estimates.csv",index=False)
    pd.DataFrame(SUP).to_csv(OUT/"frequency_support.csv",index=False)
    dump("frequency_errors.json",ERR)

def panel():
    # fixed representative location determined only from 2016-2019 pooled track locations.
    q=pd.read_pickle(st.PRIVATE/"base.pkl")
    q["is_panel"]=False
    r=q[q.year.between(2016,2019)].groupby("city")[["lat","lon"]].median()
    fallback=q[q.year.between(2016,2024)].groupby("city")[["lat","lon"]].median()
    r=r.reindex(fallback.index).combine_first(fallback)
    dates=pd.date_range("2016-01-01","2024-12-31")
    z=pd.MultiIndex.from_product([r.index,dates],names=["city","date"]).to_frame(index=False).merge(r.reset_index(),on="city",validate="many_to_one")
    z["year"]=z.date.dt.year;z["month"]=z.date.dt.month;z["weekday"]=z.date.dt.dayofweek
    z["is_panel"]=True
    for v in st.n.SOURCES:z[v]=np.nan
    out=pd.concat([q,z],ignore_index=True)
    st.save_private(out,st.PRIVATE/"base.pkl")
    dump("panel_design.json",dict(track_rows=len(q),panel_rows=len(z),cities=len(r),baseline_reference="2016-2019 all-sport median coordinates",fallback_cities=int(len(fallback)-q[q.year.between(2016,2019)].city.nunique())))
    print("Daily reference panel prepared",len(z),flush=True)

def distance_to_ref(q,p):
    r=p.groupby("city")[["lat","lon"]].first().rename(columns={"lat":"ref_lat","lon":"ref_lon"})
    q=q.join(r,on="city")
    la=np.deg2rad(q.lat);lb=np.deg2rad(q.ref_lat)
    dl=np.deg2rad(q.lon-q.ref_lon)
    h=np.sin((la-lb)/2)**2+np.cos(la)*np.cos(lb)*np.sin(dl/2)**2
    return 6371*2*np.arcsin(np.sqrt(np.clip(h,0,1)))

def design(q,mode):
    z=q[V].to_numpy()/SCALE
    names=list(V)
    if mode=="hinges":
        # Fixed thresholds chosen before fitting, not optimal cutoffs.
        m=np.column_stack([z,np.maximum(-q.tmean,0)/5,np.maximum(q.tmean-25,0)/5,np.maximum(q.prec-10,0)/10,
             np.maximum(q.rh-80,0)/10,np.maximum(q.wind-5,0),np.maximum(q.ssd-8,0)/2])
        names+=["cold_below_0C","heat_above_25C","rain_above_10mm","rh_above_80pct","wind_above_5ms","sun_above_8h"]
    elif mode=="compound":
        zz=z-CENTER
        m=np.column_stack([zz]+[zz[:,0]*zz[:,i] for i in range(1,5)])
        names+=["temperature_x_"+v for v in V[1:]]
    else:m=z
    return m,names

def lin(q,name,cl,fe=FE,mode="linear",B=9999,w=None):
    X,names=design(q,mode)
    # Drop a prespecified hinge only if it has insufficient observed support;
    # disclose missing tests and avoid extrapolation.
    keep=np.ones(len(names),bool)
    if mode=="hinges":
        for i in range(5,len(names)):
            n=int((X[:,i]>0).sum());g=q.loc[X[:,i]>0,"city"].nunique()
            if n<100 or g<15:keep[i]=False
            SUP.append(dict(spec=name,variable=names[i],positive_rows=n,positive_clusters=int(g),tested=bool(keep[i])))
    X=X[:,keep];names=list(np.asarray(names)[keep]);I=np.eye(len(names))
    C=[("main" if i<5 else mode,n,I[i:i+1]) for i,n in enumerate(names)]
    for y in ("distance_km","duration_min","speed_kmh"):
        t.tests(name,q,y,np.log(q[y]),X,fe,cl,C,w,B)
    # Threshold outcomes are unconditional on realized distance/duration.
    if mode=="linear" and name in ("track_reference","track_geo_FE","track_strict_FE","track_local25"):
        for y,yy in [("distance_ge_10km",q.distance_km.ge(10)),("duration_ge_60min",q.duration_min.ge(60))]:
            # Linear probability coefficients are percentage points, not exp(beta).
            t.tests(name+"_binary",q,y,yy.astype(float),X,fe,cl,C,w,B)
    save()

def remove_separated(q,parts,y,n,kind):
    # Drop groups whose fixed effect alone perfectly predicts zero (or all successes).
    q=q.copy();q["_y"]=y;q["_n"]=n
    while True:
        good=np.ones(len(q),bool)
        for part in parts:
            g=q.groupby(list(part),observed=True)
            sy=g["_y"].transform("sum").to_numpy()
            good &= sy>0
            if kind=="share":good &= sy<g["_n"].transform("sum").to_numpy()
        if good.all():break
        q=q.loc[good].copy()
        if not len(q):break
    return q

def glm_fit(q,X,parts,kind):
    y=q["_y"].to_numpy(float);n=q["_n"].to_numpy(float)
    cg=pd.factorize(q.city,sort=False)[0];G=cg.max()+1
    if len(q)<300 or G<15:raise ValueError("Insufficient rows or clusters")
    ids=a.fe_ids(q,parts)
    algo=pyhdfe.create(ids,drop_singletons=False,compute_degrees=True,residualize_method="map",options={"tol":1e-9,"iteration_limit":20000})
    eta=np.full(len(q),np.log((y.sum()+.5)/(len(y)+.5)) if kind=="count" else np.log((y.sum()+.5)/(n.sum()-y.sum()+.5)))
    def values(et):
        if kind=="count":
            mu=np.exp(np.clip(et,-30,25));w=mu
            ll=np.sum(y*np.log(mu)-mu)
        else:
            p=np.clip(expit(et),1e-10,1-1e-10);mu=n*p;w=n*p*(1-p)
            ll=np.sum(y*np.log(p)+(n-y)*np.log1p(-p))
        return mu,w,ll
    for it in range(150):
        mu,w,ll=values(eta);working=eta+(y-mu)/w
        rr=algo.residualize(np.column_stack([working,X]),weights=w[:,None])
        xr=rr[:,1:];yr=rr[:,0];sw=np.sqrt(w)
        xx=xr*sw[:,None]
        if np.linalg.matrix_rank(xx)<X.shape[1]:raise ValueError("rank deficient")
        b=np.linalg.lstsq(xx,yr*sw,rcond=None)[0]
        target=working-(yr-xr@b)
        step=1.
        while step>1e-7 and values(eta+step*(target-eta))[2]<ll-1e-7:step/=2
        if step<=1e-7:raise ValueError("IRLS failed line search")
        nxt=eta+step*(target-eta);diff=np.max(np.abs(nxt-eta));eta=nxt
        if diff<1e-7:break
    else:raise ValueError("IRLS did not converge")
    mu,w,ll=values(eta)
    rr=algo.residualize(np.column_stack([eta,X]),weights=w[:,None]);xr=rr[:,1:];xx=xr*np.sqrt(w[:,None])
    b=np.linalg.lstsq(xx,rr[:,0]*np.sqrt(w),rcond=None)[0]
    H=np.linalg.inv(xx.T@xx);scores=np.zeros((G,X.shape[1]));np.add.at(scores,cg,xr*(y-mu)[:,None])
    df=len(q)-X.shape[1]-int(algo.degrees or 0)
    if df<=0:raise ValueError("No residual df")
    cov=(G/(G-1))*((len(q)-1)/df)*H@(scores.T@scores)@H
    return b,cov,G,it+1

def frequency(q,name,kind,parts=FE,mode="linear"):
    n0=len(q);q=remove_separated(q,parts,q.running,q.total,kind)
    info=dict(spec=name,kind=kind,rows_before=n0,rows=len(q),clusters=int(q.city.nunique()),running_tracks=int(q.running.sum()),all_tracks=int(q.total.sum()),zero_running_days=int(q.running.eq(0).sum()),zero_all_sport_days=int(q.total.eq(0).sum()))
    try:
        X,names=design(q,mode)
        keep=np.ones(len(names),bool)
        if mode=="hinges":
            for i in range(5,len(names)):
                keep[i]=int((X[:,i]>0).sum())>=100 and q.loc[X[:,i]>0,"city"].nunique()>=15
        X=X[:,keep];names=list(np.asarray(names)[keep])
        b,cov,G,it=glm_fit(q,X,parts,kind)
        info.update(status="ok",iterations=it);SUP.append(info)
        se=np.sqrt(np.diag(cov));crit=stats.t.ppf(.975,G-1)
        for i,v in enumerate(names):
            GLM.append(dict(**info,family="main" if i<5 else mode,variable=v,beta=b[i],se=se[i],effect_pct=100*np.expm1(b[i]),ci_low=100*np.expm1(b[i]-crit*se[i]),ci_high=100*np.expm1(b[i]+crit*se[i]),p=2*stats.t.sf(abs(b[i]/se[i]),G-1)))
    except Exception as e:
        SUP.append(dict(**info,status="unsupported_or_failed",reason=str(e)));ERR.append(dict(**info,error=repr(e)))
    save();print(name,kind,info["rows"],SUP[-1]["status"],flush=True)

def run():
    global CENTER
    z=pd.read_pickle(st.PRIVATE/"base.pkl")
    for v in V:z[v]=pd.read_pickle(st.PRIVATE/(v+".pkl"))[v]
    p=z[z.is_panel].copy();q=z[~z.is_panel&z.year.between(2016,2024)].copy()
    q.sport=q.sport.replace({"mountain_biking":"cycling","road_cycling":"cycling"})
    complete=q.dropna(subset=V).copy()
    if len(q)!=65725 or complete.sport.value_counts().to_dict()!=a.EXPECTED:raise RuntimeError("Reference sample mismatch")
    q["ref_km"]=distance_to_ref(q,p);complete["ref_km"]=q.ref_km
    r=complete[complete.sport.eq("running")].copy();r["speed_kmh"]=r.distance_km/r.duration_min*60
    r["geo1"]=a.geographic(r,1);r["geo2"]=a.geographic(r,2);CENTER=(r[V].to_numpy()/SCALE).mean(axis=0)
    dump("coverage.json",dict(eligible=len(q),complete=len(complete),running=len(r),archive_cities=int(r.city.nunique()),running_city_days=int(r[["city","date"]].drop_duplicates().shape[0]),running_weather_quantiles={v:np.quantile(r[v],[0,.01,.1,.5,.9,.99,1]).tolist() for v in V},panel_rows=len(p),panel_weather_complete=int(p[V].notna().all(axis=1).sum())))
    lin(r,"track_reference",r.city)
    lin(r,"track_geo_FE",r.geo2,fe=GFE,B=1999)
    lin(r,"track_strict_FE",r.city,fe=STRICT,B=1999)
    lin(r,"track_equal_archive_weight",r.city,w=1/r.groupby("city").city.transform("size").to_numpy(),B=1999)
    for lo,hi in [(2016,2019),(2020,2022),(2023,2024)]:
        s=r[r.year.between(lo,hi)];lin(s,f"track_period_{lo}_{hi}",s.city,B=1999)
    s=r[r.ref_km.le(25)];lin(s,"track_local25",s.city,B=1999)
    lin(r,"track_hinges",r.city,mode="hinges")
    lin(r,"track_hinges_strict",r.city,fe=STRICT,mode="hinges",B=1999)
    lin(r,"track_compound",r.city,mode="compound")
    lin(r,"track_compound_strict",r.city,fe=STRICT,mode="compound",B=1999)
    for rad in (25,50):
        s=q[q.ref_km.le(rad)].copy()
        g=s.groupby(["city","date","sport"]).size().unstack(fill_value=0).reindex(columns=a.SPORTS,fill_value=0)
        d=p.merge(g.reset_index(),on=["city","date"],how="left",validate="one_to_one")
        d[a.SPORTS]=d[a.SPORTS].fillna(0);d["total"]=d[a.SPORTS].sum(axis=1)
        d["active"]=d.total.gt(0)
        d["year_month"]=d.date.dt.to_period("M").astype(str)
        d["active_fraction"]=d.groupby(["city","year_month"]).active.transform("mean")
        d=d.dropna(subset=V).copy()
        cov=d.groupby("city").agg(days=("date","size"),active_days=("active","sum"),running=("running","sum"),all_sports=("total","sum")).reset_index()
        cov.to_csv(OUT/f"coverage_radius{rad}km.csv",index=False)
        active=d[d.active].copy()
        # Primary relative frequency: odds of running versus all other recorded sports,
        # conditional on an archive-day with at least one valid local track.
        frequency(active,f"share_radius{rad}","share")
        frequency(active,f"share_radius{rad}_strict","share",STRICT)
        if rad==25:
            frequency(active,"share_radius25_hinges","share",mode="hinges")
            frequency(active,"share_radius25_compound","share",mode="compound")
            # Recorded counts on active dates only; conditional rather than overall incidence.
            frequency(active,"count_active_radius25","count")
            for lo,hi in [(2016,2019),(2020,2022),(2023,2024)]:
                frequency(active[active.year.between(lo,hi)],f"share_period_{lo}_{hi}","share")
        # Calendar counts rely on explicit unverified zero-record interpretation.
        # Restrict months by observed all-sport active-day fraction, not a true coverage indicator.
        for threshold in (.5,.8,.9):
            h=d[d.active_fraction.ge(threshold)]
            frequency(h,f"calendar_count_radius{rad}_coverage{threshold}","count")
            if threshold==.8:frequency(h,f"calendar_count_radius{rad}_coverage{threshold}_strict","count",STRICT)
    dump("interpretation.json",dict(primary_intensity="log distance, elapsed duration, distance / elapsed time; identity means outcomes not independent",binary="Use beta*100 for percentage points; ratio_pct fields in shared OLS output are NOT applicable to binary outcomes",frequency="Grouped binomial odds ratios among observed all-sport tracks on active dates; not individual participation probability",calendar="Zeros denote no valid records in archive-day within radius, NOT verified no exercise; active-day proxy not true coverage; count inference exploratory",weather="Fixed archive reference daily weather, not personal or hourly exposure",multiplicity="Track FDR within specification/family across outcomes; count/share FDR within specification/family. All post-discovery; no external replication. GLM cluster t inference, not wild bootstrap."))
    save()

def test():
    a.selftest()
    rng=np.random.default_rng(203);n=6000
    q=pd.DataFrame(dict(city=np.repeat(np.arange(30),200),month=rng.integers(1,13,n),year=rng.integers(2016,2020,n),weekday=rng.integers(0,7,n)))
    X=rng.normal(size=(n,2));eta=.4+X@np.array([.3,-.2])+q.city*.01
    q["_n"]=rng.integers(3,10,n);q["_y"]=rng.binomial(q._n,expit(eta))
    b,_,_,_=glm_fit(q,X,FE,"share");assert np.max(np.abs(b-[.3,-.2]))<.06,b
    q["_y"]=rng.poisson(np.exp(eta));b,_,_,_=glm_fit(q,X,FE,"count");assert np.max(np.abs(b-[.3,-.2]))<.06,b
    print("Running-specific absorbed GLM tests passed",flush=True)

if __name__=="__main__":{"panel":panel,"run":run,"test":test}[sys.argv[1]]()
