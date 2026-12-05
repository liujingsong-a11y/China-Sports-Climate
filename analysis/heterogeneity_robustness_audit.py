"""Post-discovery robustness audit of rain-duration sport heterogeneity.
All individual coordinates, dates, routes, altitude and matched rows stay private.
No new confirmatory claim: diagnostics on the same observational source.
"""
import os,sys,json,datetime as dt
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import pyhdfe
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from statsmodels.stats.multitest import multipletests
import national_analysis as na
import staged_analysis as st

OUT=Path("heterogeneity_audit"); OUT.mkdir(exist_ok=True)
SPORTS=["running","cycling","hiking","mountaineering"]
V=["tmean","prec","rh","ssd","wind"]
SCALE=np.array([5,10,10,2,1])
EXPECTED=dict(running=22315,cycling=20521,hiking=10936,mountaineering=11950)
RESULTS=[]; AUDIT=[]; ERRORS=[]
ORIGINAL=na.parse

def parse(raw,sport):
    row,reason=ORIGINAL(raw,sport)
    if row is None:return row,reason
    h=[]
    for p in ET.fromstring(raw).findall(".//{*}trkseg/{*}trkpt"):
        try:
            t=dt.datetime.fromisoformat(p.findtext("{*}time").replace("Z","+00:00"))
            lat,lon=float(p.attrib["lat"]),float(p.attrib["lon"])
            if t.tzinfo is None or not(18<=lat<=54 and 72<=lon<=136):continue
        except (AttributeError,ValueError,KeyError):continue
        try:
            e=float(p.findtext("{*}ele"))
            if not -500<=e<=9000:e=np.nan
        except (TypeError,ValueError):e=np.nan
        h.append(e)
    a=np.asarray(h,float)
    frac=float(np.isfinite(a).mean()) if len(a) else 0.
    row.update(elev_fraction=frac,start_elev=float(a[0]) if len(a) and np.isfinite(a[0]) else np.nan,
      median_elev=float(np.nanmedian(a)) if frac>=.8 else np.nan)
    return row,reason

def tracks():
    import multiprocessing as mp
    mp.set_start_method("fork",force=True)
    os.environ.pop("SPORTS_TRAJECTORY_FEATURES",None)
    na.parse=parse
    st.tracks()

def save():
    pd.DataFrame(RESULTS).to_csv(OUT/"estimates.csv",index=False)
    pd.DataFrame(AUDIT).to_csv(OUT/"model_support.csv",index=False)
    (OUT/"errors.json").write_text(json.dumps(ERRORS,indent=2))

def fe_ids(q,parts):
    return np.column_stack([pd.factorize(pd.MultiIndex.from_frame(q[list(p)]),sort=False)[0] for p in parts])

def geographic(q,size):
    # True representative-coordinate geographic bins, not archive city.
    return (np.floor(q.lat/size+1e-9).astype(int).astype(str)+"_"+np.floor(q.lon/size+1e-9).astype(int).astype(str))

def fit(q,y,X,parts,cluster,w=None):
    y=np.asarray(y,float);X=np.asarray(X,float)
    w=np.ones(len(q)) if w is None else np.asarray(w,float)
    if not np.isfinite(np.column_stack([y,X,w])).all() or np.min(w)<=0:raise ValueError("Invalid input")
    cg=pd.factorize(cluster,sort=False)[0]; G=int(cg.max()+1)
    if len(q)<300 or G<15:raise ValueError("Insufficient rows or clusters")
    algo=pyhdfe.create(fe_ids(q,parts),drop_singletons=False,compute_degrees=True,
                     residualize_method="map",options={"tol":1e-9,"iteration_limit":20000})
    def absorb(a):
        return algo.residualize(np.asarray(a,float),weights=w[:,None])
    sw=np.sqrt(w); ar=absorb(np.column_stack([y,X]))*sw[:,None]
    yy=ar[:,0]; xx=ar[:,1:]; k=xx.shape[1]; n=len(q)
    if np.linalg.matrix_rank(xx)<k:raise ValueError("Rank deficient after fixed effects")
    H=np.linalg.inv(xx.T@xx); beta=H@(xx.T@yy); u=yy-xx@beta
    # Conservative absorbed-DF correction (including nested effects).
    df=n-k-int(algo.degrees or 0)
    if df<=0:raise ValueError("No residual degrees of freedom")
    corr=G/(G-1)*(n-1)/df
    scores=np.zeros((G,k));np.add.at(scores,cg,xx*u[:,None])
    cov=corr*H@(scores.T@scores)@H
    return dict(xx=xx,yy=yy,H=H,beta=beta,u=u,cov=cov,cg=cg,G=G,n=n,k=k,df=df,corr=corr,sw=sw,absorb=absorb)

def test_R(f,R,B=0,seed=20261206):
    R=np.atleast_2d(R); r=R.shape[0]
    b=f["beta"];C=R@f["cov"]@R.T; d=R@b
    if np.linalg.matrix_rank(C)<r:raise ValueError("Singular contrast covariance")
    F=float(d@np.linalg.solve(C,d)/r)
    out=dict(F=F,df1=r,df2=f["G"]-1,p=float(stats.f.sf(F,r,f["G"]-1)),B=B)
    if r==1:
        se=float(np.sqrt(C[0,0]));crit=stats.t.ppf(.975,f["G"]-1)
        out.update(beta=float(d[0]),se=se,lo=float(d[0]-crit*se),hi=float(d[0]+crit*se),
          ratio_pct=float(100*np.expm1(d[0])),ratio_lo=float(100*np.expm1(d[0]-crit*se)),
          ratio_hi=float(100*np.expm1(d[0]+crit*se)))
    if B:
        # Null-imposed wild cluster bootstrap, Rademacher multipliers.
        # Re-absorb every cluster component before recombining: valid even
        # where fixed effects cross clusters. Recompute CR1 covariance per draw.
        xx=f["xx"]; yy=f["yy"]; H=f["H"]; cg=f["cg"];G=f["G"];sw=f["sw"]
        b0=b-H@R.T@np.linalg.solve(R@H@R.T,d)
        u0=yy-xx@b0
        A=np.zeros((f["n"],G)); A[np.arange(f["n"]),cg]=u0/sw
        A=f["absorb"](A)*sw[:,None]
        L=H@(xx.T@A); E=A-xx@L
        # Cluster score of each bootstrap residual, projected to restriction.
        Z=np.zeros((G,r,G)); RH=R@H
        for g in range(G):
            idx=cg==g
            Z[g]=RH@(xx[idx].T@E[idx])
        rng=np.random.default_rng(seed); nvalid=0; exceed=0
        for start in range(0,B,200):
            m=min(200,B-start); w=rng.choice([-1.,1.],size=(m,G))
            dd=w@(R@L).T
            zz=np.einsum("grh,bh->bgr",Z,w,optimize=True)
            cc=f["corr"]*np.einsum("bgi,bgj->bij",zz,zz,optimize=True)
            ev=np.linalg.eigvalsh(cc);good=(ev[:,0]>np.maximum(ev[:,-1]*1e-12,1e-20))
            if good.any():
                ff=np.einsum("bi,bi->b",dd[good],np.linalg.solve(cc[good],dd[good,:,None])[:,:,0])/r
                nvalid+=len(ff);exceed+=int((ff>=F-1e-12).sum())
        out.update(bootstrap_valid=nvalid,p_wild=float((exceed+1)/(nvalid+1)) if nvalid>=.95*B else np.nan)
    return out

def spec(name,q,y,X,parts,cl,Rdict,w=None,B=9999):
    meta=dict(spec=name,n=len(q),clusters=int(pd.Series(cl).nunique()),
        dates=int(q.date.nunique()),sport_counts=json.dumps(q.sport.value_counts().to_dict()) if "sport" in q else "")
    try:
        f=fit(q,y,X,parts,cl,w)
        AUDIT.append(dict(**meta,status="ok",rank=f["k"],residual_df=f["df"],effective_n=float((np.sum(w)**2/np.sum(np.asarray(w)**2)) if w is not None else len(q))))
        for label,R in Rdict.items():
            rr=test_R(f,R,B=B,seed=20261206)
            RESULTS.append(dict(**meta,contrast=label,**rr))
    except Exception as e:
        AUDIT.append(dict(**meta,status="failed_or_unsupported",reason=str(e)[:200]))
        ERRORS.append(dict(spec=name,error=repr(e)))
    save()
    print(name,AUDIT[-1]["status"],len(q),meta["clusters"],flush=True)

def joint(q,name,cluster,parts=None,w=None,B=9999):
    X=np.column_stack([(q.sport.eq(s).to_numpy()[:,None])*q[V].to_numpy()/SCALE for s in SPORTS])
    R=np.zeros((3,20));R[:,1]=-1;R[np.arange(3),[6,11,16]]=1
    pair=R[2:3]
    if parts is None:parts=[("sport","city","month"),("sport","city","year"),("sport","weekday")]
    spec(name,q,np.log(q.duration_min),X,parts,cluster,{"four_sport_rain_omnibus":R,"mount_minus_run":pair},w,B)

def pair(q,name,cluster,parts=None,w=None,extra=None,B=9999):
    z=q.sport.eq("mountaineering").to_numpy()[:,None]; v=q[V].to_numpy()/SCALE
    X=np.column_stack([(1-z)*v,z*v])
    if extra is not None:X=np.column_stack([X,extra])
    R=np.zeros((1,X.shape[1]));R[0,1]=-1;R[0,6]=1
    if parts is None:parts=[("sport","city","month"),("sport","city","year"),("sport","weekday")]
    spec(name,q,np.log(q.duration_min),X,parts,cluster,{"mount_minus_run":R},w,B)

def support(q):
    # Overlap between the two observed sport samples, not a causal propensity score.
    a=q.copy()
    a["geo1"]=geographic(a,1)
    a["temp2"]=(a.tmean/10)**2;a["lograin"]=np.log1p(a.prec)
    continuous=V+["temp2","lograin"]
    cats=["geo1","year","month","weekday"]
    X=a[continuous+cats];y=a.sport.eq("mountaineering").astype(int)
    prep=ColumnTransformer([("num",StandardScaler(),continuous),("cat",OneHotEncoder(handle_unknown="ignore"),cats)])
    m=make_pipeline(prep,LogisticRegression(C=1,max_iter=2000,solver="lbfgs"))
    m.fit(X,y);p=m.predict_proba(X)[:,1];a["p"]=p
    w=np.where(y==1,1-p,p)
    keep=(p>=.1)&(p<=.9);t=a.loc[keep].copy()
    def balance(d,weights,label):
        rows=[]
        for k in continuous:
            vals=d[k].to_numpy();gg=d.sport.eq("mountaineering").to_numpy()
            means=[np.average(vals[gg==j],weights=weights[gg==j]) for j in (0,1)]
            vari=[np.average((vals[gg==j]-means[j])**2,weights=weights[gg==j]) for j in (0,1)]
            sd=np.sqrt(np.mean(vari));rows.append(dict(spec=label,variable=k,run_mean=means[0],mount_mean=means[1],smd=(means[1]-means[0])/sd if sd>0 else np.nan))
        return rows
    pd.DataFrame(balance(a,np.ones(len(a)),"untrimmed")+balance(t,np.ones(len(t)),"trimmed")+balance(t,w[keep],"trimmed_overlap_weighted")).to_csv(OUT/"weather_balance.csv",index=False)
    info={"n_before":len(a),"n_after":len(t),"by_sport_before":a.sport.value_counts().to_dict(),"by_sport_after":t.sport.value_counts().to_dict(),"p_quantiles":{s:np.quantile(a.loc[a.sport.eq(s),"p"],[0,.01,.1,.5,.9,.99,1]).tolist() for s in ("running","mountaineering")}}
    (OUT/"overlap.json").write_text(json.dumps(info,indent=2))
    pair(t,"pair_common_support",t.city)
    pair(t,"pair_overlap_weighted",t.city,w=w[keep])
    pair(t,"pair_overlap_weighted_geo2_cluster",geographic(t,2),w=w[keep])

def same_place_day(q,size,altitude=False):
    # Shared actual-location bin, local date, and identical five-weather
    # vector. Average log-duration separately by sport, then difference.
    # Equal weight to each shared stratum, not to prolific track uploaders.
    a=q.copy();a["cell"]=geographic(a,size);a["geo2"]=geographic(a,2)
    # geo2 is redundant with cells of .1/.2/.5 except floating boundaries;
    # include in keys to ensure a unique clustering assignment.
    a["logy"]=np.log(a.duration_min)
    keys=["cell","geo2","date"]+V
    if altitude:
        a=a[a.start_elev.notna()&a.elev_fraction.ge(.8)].copy()
        a["elev_band"]=np.floor(a.start_elev/250).astype(int);keys+=["elev_band"]
    g=a.groupby(keys+["sport"],observed=True).agg(logy=("logy","mean"),n=("logy","size")).reset_index()
    yy=g.pivot(index=keys,columns="sport",values="logy").reindex(columns=["running","mountaineering"])
    nn=g.pivot(index=keys,columns="sport",values="n").reindex(columns=["running","mountaineering"])
    good=yy.notna().all(axis=1); z=yy.loc[good].reset_index()
    z["gap"]=z.mountaineering-z.running
    z["nr"]=nn.loc[good,"running"].to_numpy();z["nm"]=nn.loc[good,"mountaineering"].to_numpy()
    z["year"]=z.date.dt.year;z["month"]=z.date.dt.month;z["weekday"]=z.date.dt.dayofweek
    name=f"shared_geo_day_{size:g}deg"+("_elevation250m" if altitude else "")
    AUDIT.append(dict(spec=name+"_matched_tracks",status="support_only",n=len(z),clusters=int(z.geo2.nunique()),dates=int(z.date.nunique()),running_tracks=int(z.nr.sum()),mountaineering_tracks=int(z.nm.sum()),cells=int(z.cell.nunique())))
    save()
    if len(z)<300 or z.geo2.nunique()<15:return
    R=np.eye(5)[1:2]
    parts=[("geo2","month"),("geo2","year"),("weekday",)]
    # Fixed differences in geographic cells and broader area-specific seasons/years.
    for tag,fe in [("",[("cell",)]+parts),("_regional_fe",parts)]:
        spec(name+tag,z,z.gap,z[V].to_numpy()/SCALE,fe,z.geo2,{"mount_minus_run":R},B=9999)

def run():
    q=pd.read_pickle(st.PRIVATE/"base.pkl")
    q=q[q.year.between(2016,2024)].copy()
    audit={"eligible":len(q)}
    for v in V:
        q[v]=pd.read_pickle(st.PRIVATE/(v+".pkl"))[v];audit[v+"_matched"]=int(q[v].notna().sum())
    q=q.dropna(subset=V).copy()
    q.sport=q.sport.replace({"mountain_biking":"cycling","road_cycling":"cycling"})
    audit.update(complete=len(q),sports=q.sport.value_counts().to_dict(),cities=int(q.city.nunique()))
    (OUT/"coverage.json").write_text(json.dumps(audit,indent=2));print(audit,flush=True)
    if audit["eligible"]!=65725 or audit["sports"]!=EXPECTED or audit["cities"]!=30:raise RuntimeError("Reference sample mismatch")
    q["geo1"]=geographic(q,1);q["geo2"]=geographic(q,2)
    joint(q,"joint_reference",q.city)
    joint(q,"joint_geographic_clusters",q.geo2)
    joint(q,"joint_geographic_FE",q.geo2,parts=[("sport","geo1","month"),("sport","geo1","year"),("sport","weekday")])
    p=q[q.sport.isin(["running","mountaineering"])].copy()
    pair(p,"pair_reference",p.city)
    support(p)
    for size in (.1,.2,.5):same_place_day(p,size)
    same_place_day(p,.2,altitude=True)
    # Elevation proxies on selected routes, not pre-treatment DEM terrain.
    e=p[p.elev_fraction.ge(.8)&p.start_elev.notna()&p.median_elev.notna()].copy()
    elev=p.groupby("sport").agg(n=("duration_min","size"),start_valid=("start_elev","count"),median_valid=("median_elev","count"),median_start_m=("start_elev","median"),median_route_m=("median_elev","median")).reset_index()
    elev.to_csv(OUT/"elevation_coverage.csv",index=False)
    if len(e)>=300:
        pair(e,"elevation_complete_case",e.city)
        z=e.sport.eq("mountaineering").to_numpy()[:,None]
        u=e.start_elev.to_numpy()/1000;v=e.median_elev.to_numpy()/1000
        extra=np.column_stack([u,u*u,v,v*v]);extra=np.column_stack([(1-z)*extra,z*extra])
        pair(e,"elevation_proxy_adjusted",e.city,extra=extra)
        # Shared start-elevation bands (and broad region) as a separate restriction.
        e["elevband"]=np.floor(e.start_elev/250).astype(int)
        counts=e.groupby(["geo2","elevband","sport"]).size().unstack(fill_value=0).reindex(columns=["running","mountaineering"],fill_value=0)
        idx=counts[(counts>=20).all(axis=1)].index
        t=e[pd.MultiIndex.from_frame(e[["geo2","elevband"]]).isin(idx)].copy()
        if len(t)>=300:
            pair(t,"elevation_region_overlap",t.geo2,parts=[("sport","geo1","month"),("sport","geo1","year"),("sport","weekday"),("sport","elevband")])
    for lo,hi in ((2016,2019),(2020,2022),(2023,2024)):
        t=p[p.year.between(lo,hi)]
        pair(t,f"period_{lo}_{hi}",t.city)
    # Leave one archive out: direct contrast, not just individual sport coefficient.
    for city in sorted(p.city.unique()):
        t=p[p.city.ne(city)]
        pair(t,"leave_archive_"+city,t.city,B=0)
    # Distinct diagnostic families; don't pool LOCO perturbations into discovery tests.
    r=pd.DataFrame(RESULTS)
    if len(r):
        r["family"]=np.where(r.spec.str.startswith("leave_archive_"),"leave_one_out",np.where(r.contrast.eq("four_sport_rain_omnibus"),"joint_omnibus",np.where(r.spec.str.startswith("period_"),"period_replication","pair_sensitivity")))
        r["q_wild_family"]=np.nan
        if "p_wild" in r:
            for fam,idx in r[r.p_wild.notna()].groupby("family").groups.items():
                r.loc[idx,"q_wild_family"]=multipletests(r.loc[idx,"p_wild"],method="fdr_bh")[1]
        r.to_csv(OUT/"estimates.csv",index=False)
    (OUT/"README.txt").write_text("Post-discovery sensitivity audit of log duration. Five weather variables scaled 5C,10mm,10pp,2h,1m/s. All estimands conditional on recorded activities. Joint restricted wild-cluster bootstrap uses Rademacher multipliers, CR1 with conservative absorbed DF, refits residualized FE, 9999 draws. Pair differences log coefficients converted to relative response ratios, not duration levels. Actual-coordinate grid/date strata also require identical weather vector, equal stratum weights. GPS elevation on chosen route is an imperfect proxy and possibly post-exposure; no causal adjustment claim. Different samples/weights change estimands. Period splits are internal replication only; not independent external validation. FDR over completed sensitivity families is descriptive, not preregistered. No individual records or exact locations exported.")

def selftest():
    rng=np.random.default_rng(812);n=6000
    q=pd.DataFrame({"city":np.repeat(np.arange(30),200),"month":rng.integers(1,5,n),"year":rng.integers(2016,2020,n),"weekday":rng.integers(0,7,n),"date":pd.Timestamp("2020-01-01")+pd.to_timedelta(rng.integers(0,100,n),unit="D")})
    x=rng.normal(size=(n,3));y=x@np.array([.2,-.3,0.])+rng.normal(scale=.5,size=n)+q.city*.03
    f=fit(q,y,x,[("city","month"),("weekday",)],q.city)
    assert np.max(np.abs(f["beta"]-[.2,-.3,0]))<.04
    r=test_R(f,[[0,1,0]],B=199)
    assert r["bootstrap_valid"]>=190 and r["p_wild"]<.05,r
    r=test_R(f,[[1,0,0],[0,1,0]],B=199)
    assert r["bootstrap_valid"]>=190 and r["p_wild"]<.05,r
    # Weighted residualization must equal explicit dummy regression.
    w=rng.uniform(.2,1,n);f=fit(q,y,x,[("city","month"),("weekday",)],q.city,w)
    D=pd.get_dummies(pd.Series(list(zip(q.city,q.month))),dtype=float).to_numpy()
    E=pd.get_dummies(q.weekday,dtype=float).to_numpy()[:,1:]
    Z=np.column_stack([x,D,E]); b=np.linalg.lstsq(Z*np.sqrt(w[:,None]),y*np.sqrt(w),rcond=None)[0][:3]
    assert np.allclose(f["beta"],b,atol=1e-8)
    print("Synthetic coefficient, weighted FE and restricted bootstrap tests passed",flush=True)

if __name__=="__main__":
    {"tracks":tracks,"run":run,"test":selftest}[sys.argv[1]]()
