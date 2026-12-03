"""Submission-readiness follow-up, frozen after exploratory run 47129575575.
Conditional uploaded-route outcomes; no causal or population participation estimand.
All outputs aggregate. No raw GPS or participant identifiers published.
"""
import os, sys, json, hashlib, platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t, f
from scipy.linalg import null_space
from statsmodels.stats.multitest import multipletests
import pyhdfe
from linearmodels.iv import AbsorbingLS
import staged_analysis as st
import national_analysis as na

OUT=Path("submission_results"); OUT.mkdir(exist_ok=True)
SPORTS=["running","cycling","hiking","mountaineering"]
VARS=["tmean","prec","rh","ssd","wind"]
ALL=["tmean","tmax","tmin","prec","rh","ssd","wind"]
UNIT=dict(tmean=5,tmax=5,tmin=5,prec=10,rh=10,ssd=2,wind=1)
YS=["distance_km","duration_min"]
ROWS=[]; CURVES=[]; TESTS=[]; BOOT=[]; ERR=[]; META=[]
def save():
    for name,rows in dict(effects=ROWS,curves=CURVES,omnibus=TESTS,wild_score=BOOT,model_audit=META).items():
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    (OUT/"errors.json").write_text(json.dumps(ERR,indent=2,default=str))
def design(q,variables=VARS):
    return pd.DataFrame({v:q[v]/UNIT[v] for v in variables},index=q.index)
def fe(q,mode="main",pooled=False):
    keys=["city_month","city_year","weekday"] if mode!="strict" else ["city_yearmonth","weekday"]
    return pd.DataFrame({k:(q.sport+"_"+q[k].astype(str) if pooled else q[k].astype(str)) for k in keys},index=q.index)
def fit(q,y,X,mode="main",pooled=False,weight=False):
    if len(q)<300 or q.city.nunique()<15: raise ValueError("insufficient sample/clusters")
    F=fe(q,mode,pooled)
    if weight:
        w=1/q.groupby("city").city.transform("size")
        return AbsorbingLS(np.log(q[y]),X,absorb=F.astype("category"),weights=w,drop_absorbed=False).fit(method="lsmr",cov_type="clustered",clusters=pd.factorize(q.city)[0],debiased=True)
    return AbsorbingLS(np.log(q[y]),X,absorb=F.astype("category"),drop_absorbed=False).fit(method="hdfe",cov_type="clustered",clusters=pd.factorize(q.city)[0],debiased=True)
def est(m,c,g):
    c=pd.Series(c).reindex(m.params.index,fill_value=0).to_numpy()
    b=float(c@m.params); se=float(np.sqrt(c@m.cov@c))
    if not np.isfinite(se) or se<=0: raise ValueError("invalid SE")
    crit=t.ppf(.975,g-1)
    return dict(beta=b,se=se,effect_pct=100*np.expm1(b),ci_low=100*np.expm1(b-crit*se),ci_high=100*np.expm1(b+crit*se),p=2*t.sf(abs(b/se),g-1))
def meta(q,tag,s,y):
    return dict(spec=tag,sport=s,outcome=y,n=len(q),cities=q.city.nunique(),city_days=q.city_day.nunique(),year_min=int(q.year.min()),year_max=int(q.year.max()))
def run(q,y,tag,s,mode="main",weight=False,variables=VARS):
    try:
        m=fit(q,y,design(q,variables),mode,weight=weight); a=meta(q,tag,s,y)
        for v in variables: ROWS.append(dict(**a,variable=v,**est(m,{v:1},a["cities"])))
        META.append(dict(**a,status="ok"))
    except Exception as e: ERR.append(dict(spec=tag,sport=s,outcome=y,error=str(e)))
def wald(m,cols,g):
    C=m.cov.loc[cols,cols].to_numpy(); b=m.params[cols].to_numpy()
    if np.linalg.matrix_rank(C)<len(cols): raise ValueError("rank deficient covariance")
    stat=float(b@np.linalg.solve(C,b)/len(cols))
    return dict(F=stat,df_num=len(cols),df_den=g-1,p=float(f.sf(stat,len(cols),g-1)))
def wild_score(q,y,X,c,pooled=False,B=9999):
    # Restricted Rademacher cluster score test AND null-imposed wild cluster bootstrap-t.
    # The t test uses the full FE projection of each cluster residual contribution.
    # No bootstrap confidence interval is claimed.
    # Residualize both response and regressors on exactly the same fixed effects.
    ids=np.column_stack([pd.factorize(v)[0] for _,v in fe(q,pooled=pooled).items()])
    A=pyhdfe.create(ids,drop_singletons=False)
    Z=A.residualize(np.column_stack([np.log(q[y]),X.to_numpy()]))
    Y,D=Z[:,0],Z[:,1:]
    c=np.array([c.get(k,0) for k in X.columns],float)
    H=null_space(c.reshape(1,-1)); N=D@H
    e=Y-N@np.linalg.lstsq(N,Y,rcond=None)[0]
    d=D@c/(c@c); d=d-N@np.linalg.lstsq(N,d,rcond=None)[0]
    g=pd.factorize(q.city)[0]; G=g.max()+1
    score=np.bincount(g,weights=d*e,minlength=G)
    den=np.sqrt(score@score)
    if den<=0: raise ValueError("zero cluster score")
    rng=np.random.default_rng(20261204)
    w=rng.choice([-1,1],size=(B,G))
    obs=abs(score.sum())/den
    p=(1+np.count_nonzero(np.abs(w@score)/den>=obs-1e-12))/(B+1)
    # Reproject cluster residual vectors through FE once, then vectorize all draws.
    E=np.zeros((len(g),G)); E[np.arange(len(g)),g]=e
    E=A.residualize(E)
    if np.linalg.matrix_rank(D)<D.shape[1]: raise ValueError("rank deficient residualized design")
    inv=np.linalg.inv(D.T@D)
    M=inv@D.T@E
    L=E-D@M
    influence=D@inv@c
    cluster_matrix=np.zeros((G,G))
    np.add.at(cluster_matrix,g,influence[:,None]*L)
    bhat=inv@D.T@Y
    resid=Y-D@bhat
    obs_score=np.bincount(g,weights=influence*resid,minlength=G)
    denom=np.sqrt(obs_score@obs_score)
    if denom<=0: raise ValueError("zero unrestricted variance")
    obs_t=abs(c@bhat)/denom
    bstar=w@(c@M)
    se_star=np.linalg.norm(w@cluster_matrix.T,axis=1)
    valid=se_star>1e-14
    if valid.sum()<.99*B: raise ValueError("degenerate bootstrap draws")
    p_t=(1+np.count_nonzero(np.abs(bstar[valid])/se_star[valid]>=obs_t-1e-12))/(1+valid.sum())
    return dict(p_wild_score=float(p),p_wild_t=float(p_t),draws=B,valid_draws=int(valid.sum()),score_stat=float(obs),t_cr0=float(obs_t),clusters=int(G))
def spline_basis(x,knots):
    # Continuous piecewise linear spline, exact hinge tests, no extrapolation.
    # For zero-heavy rainfall use positive-only quantile knots, plus linear rainfall.
    return np.column_stack([x]+[np.maximum(x-k,0) for k in knots])
def nonlinear(q,y,s):
    tag="piecewise_linear_common7"
    try:
        X0=design(q); X=pd.DataFrame(index=q.index); K={}; cols={}
        for v in VARS:
            x=X0[v].to_numpy(); support=x[x>0] if v=="prec" else x
            k=np.unique(np.quantile(support,[.25,.5,.75]))
            k=k[(k>x.min())&(k<x.max())]
            # exclude knots supported by too few observations on either side
            k=np.array([a for a in k if min((x<a).sum(),(x>a).sum())>=100])
            K[v]=k; cols[v]=[v]+[v+"_hinge"+str(i) for i in range(len(k))]
            X[cols[v]]=spline_basis(x,k)
        m=fit(q,y,X); a=meta(q,tag,s,y); g=a["cities"]
        for v in VARS:
            if len(K[v]): TESTS.append(dict(**a,variable=v,test="nonlinear_hinges",**wald(m,cols[v][1:],g)))
            x=X0[v].to_numpy(); ref=float(np.median(x))
            grid=np.unique(np.r_[np.quantile(x,np.linspace(.05,.95,19)),ref])
            if v=="prec": grid=np.unique(np.r_[0,grid,np.quantile(x[x>0],[.25,.5,.75,.9])])
            for z in grid:
                if z==ref: continue
                c=spline_basis(np.array([z]),K[v])[0]-spline_basis(np.array([ref]),K[v])[0]
                CURVES.append(dict(**a,variable=v,value=z*UNIT[v],reference=ref*UNIT[v],knots=";".join(map(str,K[v]*UNIT[v])),**est(m,dict(zip(cols[v],c)),g)))
        META.append(dict(**a,status="ok"))
    except Exception as e: ERR.append(dict(spec=tag,sport=s,outcome=y,error=str(e)))
def pooled(q,y,tag,boot=False):
    try:
        base=design(q); X=pd.DataFrame({s+":"+v:base[v]*(q.sport==s) for s in SPORTS for v in VARS},index=q.index)
        m=fit(q,y,X,pooled=True); a=meta(q,tag,"all",y); g=a["cities"]
        for v in VARS:
            # omnibus equality of four slopes, not a comparison of significance.
            C=np.zeros((3,len(X.columns)))
            for i,s in enumerate(SPORTS[:3]):
                C[i,X.columns.get_loc("mountaineering:"+v)]=1; C[i,X.columns.get_loc(s+":"+v)]=-1
            b=C@m.params.to_numpy(); V=C@m.cov.to_numpy()@C.T
            stat=float(b@np.linalg.solve(V,b)/3)
            TESTS.append(dict(**a,variable=v,test="sport_slope_equality",F=stat,df_num=3,df_den=g-1,p=f.sf(stat,3,g-1)))
            for s in SPORTS[:3]:
                c={"mountaineering:"+v:1,s+":"+v:-1}
                ROWS.append(dict(**a,variable=v,comparison=s,**est(m,c,g)))
                if boot and v in ["prec","tmean"]: BOOT.append(dict(**a,variable=v,comparison=s,**wild_score(q,y,X,c,pooled=True)))
        META.append(dict(**a,status="ok"))
    except Exception as e: ERR.append(dict(spec=tag,outcome=y,error=str(e)))
def compounds(q,y,s):
    tag="compound_exploratory"
    try:
        X=design(q); X["temp_rh"]=(X.tmean-X.tmean.mean())*(X.rh-X.rh.mean()); X["temp_prec"]=(X.tmean-X.tmean.mean())*(X.prec-X.prec.mean())
        m=fit(q,y,X); a=meta(q,tag,s,y)
        for v in ["temp_rh","temp_prec"]: ROWS.append(dict(**a,variable=v,**est(m,{v:1},a["cities"])))
        META.append(dict(**a,status="ok"))
    except Exception as e: ERR.append(dict(spec=tag,sport=s,outcome=y,error=str(e)))
def adjust():
    for name,rows in [("effects",ROWS),("omnibus",TESTS),("wild_score",BOOT)]:
        d=pd.DataFrame(rows)
        if d.empty: continue
        p="p_wild_score" if name=="wild_score" else "p"
        grouping=["spec","test"] if name=="omnibus" else ["spec"]
        for _,idx in d.groupby(grouping).groups.items():
            d.loc[idx,"q_bh"]=multipletests(d.loc[idx,p],method="fdr_bh")[1]
            if name=="wild_score": d.loc[idx,"q_wild_t_bh"]=multipletests(d.loc[idx,"p_wild_t"],method="fdr_bh")[1]
        d.to_csv(OUT/(name+".csv"),index=False)
def prepare():
    q=pd.read_pickle(st.PRIVATE/"base.pkl")
    for v in ALL:
        p=st.PRIVATE/(v+".pkl")
        if not p.exists(): raise FileNotFoundError(str(p))
        d=pd.read_pickle(p)
        if not d.index.equals(q.index): raise ValueError("weather row index mismatch "+v)
        q[v]=d[v]
    q["sport"]=q.sport.replace({"mountain_biking":"cycling","road_cycling":"cycling"})
    q=q[q.sport.isin(SPORTS)&q.year.between(2016,2024)].copy()
    q["city_yearmonth"]=q.city+"_"+q.year.astype(str)+"_"+q.month.astype(str)
    bad=(q.tmin>q.tmean)|(q.tmean>q.tmax)|(q.tmin>q.tmax)
    q.attrs["bad_temperature"]=int(bad.sum())
    q.loc[bad,["tmin","tmax"]]=np.nan
    q["complete7"]=q[ALL].notna().all(axis=1)
    a=q.groupby(["city","year","sport"]).agg(n=("complete7","size"),complete7=("complete7","sum")).reset_index()
    # Suppress small cells from public artifacts.
    a[a.n>=20].to_csv(OUT/"coverage_city_year_sport.csv",index=False)
    q.groupby(["sport","complete7"]).agg(n=("distance_km","size"),median_km=("distance_km","median"),median_min=("duration_min","median")).reset_index().to_csv(OUT/"selection_summary.csv",index=False)
    q.groupby("sport")[ALL].count().to_csv(OUT/"weather_coverage.csv")
    return q
def main():
    q=prepare(); d=q[q.complete7].copy()
    if len(d)<10000: raise ValueError("insufficient complete seven-variable data")
    audit=pd.read_csv(st.PUBLIC/"tracks"/"city_audit.csv")
    audit["retention"]=audit.valid/audit.all_gpx
    low=audit.loc[audit.retention<.20,"city"].tolist()
    (OUT/"design.json").write_text(json.dumps(dict(years=[2016,2024],eligible=len(q),complete=len(d),bad_temperature=q.attrs.get("bad_temperature"),low_retention_cities=low,threshold=.2,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,note="Post-exploratory analysis specification; uploaded routes only. Main mean-temperature model; alternate max/min models; spline curves pointwise, not thresholds."),indent=2))
    for s,z in d.groupby("sport"):
        for y in YS:
            run(z,y,"primary_common7",s)
            run(z,y,"strict_city_yearmonth",s,mode="strict")
            run(z,y,"equal_city_weight",s,weight=True)
            run(z[~z.city.isin(low)],y,"exclude_low_retention",s)
            run(z[~z.year.between(2020,2022)],y,"exclude_pandemic",s)
            for temp in ["tmax","tmin"]: run(z,y,"alternative_"+temp,s,variables=[temp]+VARS[1:])
            nonlinear(z,y,s); compounds(z,y,s)
            # Every city leave-out for the focal sport. No selective removal.
            if s=="mountaineering":
                for city in sorted(z.city.unique()): run(z[z.city!=city],y,"leave_city_"+city,s)
                try:
                    X=design(z); a=meta(z,"primary_common7",s,y)
                    for v in VARS: BOOT.append(dict(**a,variable=v,comparison="none",**wild_score(z,y,X,{v:1})))
                except Exception as e: ERR.append(dict(spec="wild_score",sport=s,outcome=y,error=str(e)))
            save()
    for y in YS:
        pooled(d,y,"primary_sport_contrasts",True)
        pooled(d[~d.year.between(2020,2022)],y,"contrast_exclude_pandemic")
        pooled(d[~d.city.isin(low)],y,"contrast_exclude_low_retention")
        save()
    adjust()
    (OUT/"summary.json").write_text(json.dumps(dict(eligible=len(q),complete7=len(d),effects=len(ROWS),curves=len(CURVES),omnibus=len(TESTS),wild_score=len(BOOT),errors=len(ERR)),indent=2))
    if ERR: raise RuntimeError("One or more models failed; inspect aggregate audit")
def selftest():
    rng=np.random.default_rng(12); n=2400
    q=pd.DataFrame({"city":np.repeat(["c"+str(i) for i in range(20)],120),"year":2019,"month":np.tile(np.arange(12),200),"weekday":np.arange(n)%7})
    q["city_year"]=q.city+"_2019"; q["city_month"]=q.city+"_"+q.month.astype(str); q["city_yearmonth"]=q.city_month; q["city_day"]=q.city+"_"+(np.arange(n)%100).astype(str); q["sport"]="mountaineering"
    for v in VARS: q[v]=rng.uniform(1,30,n)
    q["prec"]=np.where(rng.random(n)<.7,0,q.prec)
    q["distance_km"]=np.exp(2-.05*q.prec+rng.normal(0,.3,n))
    run(q,"distance_km","test","mountaineering")
    nonlinear(q,"distance_km","mountaineering")
    b=wild_score(q,"distance_km",design(q),{"prec":1},B=199)
    assert len(ROWS)==5 and len(CURVES)>0 and not ERR and 0<b["p_wild_score"]<=1 and 0<b["p_wild_t"]<=1,ERR
    print("Synthetic zero-heavy precipitation, FE, spline and wild score selftest passed.")
if __name__=="__main__":
    if "--self-test" in sys.argv: selftest()
    else: main()
