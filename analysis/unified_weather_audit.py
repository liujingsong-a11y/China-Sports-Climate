"""Unified four-sport daily weather audit: count, volume and relative composition.
Post-discovery observational analyses; all exact dates/coordinates remain private."""
import sys,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
import pyhdfe
from scipy import stats
from statsmodels.stats.multitest import multipletests
import heterogeneity_robustness_audit as a
import staged_analysis as st
import running_weather_audit as r

OUT=Path("unified_weather_audit");OUT.mkdir(exist_ok=True)
V=a.V;SCALE=a.SCALE;S=a.SPORTS
Y=["count","minutes","kilometers"]
EST=[];SUP=[];ERR=[]
def dump(name,x):
    (OUT/name).write_text(json.dumps(x,indent=2,default=str))
def save():
    z=pd.DataFrame(EST)
    if len(z):
        z["q"]=np.nan
        for _,ii in z.groupby(["spec","family"]).groups.items():
            ii=z.loc[ii,"p"].dropna().index
            if len(ii):z.loc[ii,"q"]=multipletests(z.loc[ii,"p"],method="fdr_bh")[1]
        z.to_csv(OUT/"estimates.csv",index=False)
    pd.DataFrame(SUP).to_csv(OUT/"support.csv",index=False)
    dump("errors.json",ERR)
def fit(q,y,X,parts,offset=None):
    y=np.asarray(y,float);X=np.asarray(X,float)
    off=np.zeros(len(q)) if offset is None else np.asarray(offset,float)
    city=pd.Categorical(q.city,categories=sorted(q.city.unique()))
    cg=city.codes;G=len(city.categories)
    if len(q)<300 or G<15 or not np.isfinite(np.column_stack([y,X,off])).all() or y.min()<0 or y.sum()<=0:
        raise ValueError("Insufficient or invalid support")
    # Scale continuous nonnegative outcomes to mean one for numerical stability.
    y=y/y.mean()
    algo=pyhdfe.create(a.fe_ids(q,parts),drop_singletons=False,compute_degrees=True,residualize_method="map",options={"tol":1e-9,"iteration_limit":20000})
    eta=off+np.log(y.sum()/np.exp(off).sum())
    def val(e):
        mu=np.exp(np.clip(e,-35,25));return mu,float(np.dot(y,np.log(mu))-mu.sum())
    converged=False
    for it in range(250):
        mu,ll=val(eta)
        work=eta-off+(y-mu)/mu
        rr=algo.residualize(np.column_stack([work,X]),weights=mu[:,None])
        xr=rr[:,1:];yr=rr[:,0];sw=np.sqrt(mu)
        xx=xr*sw[:,None]
        if np.linalg.matrix_rank(xx)<X.shape[1]:raise ValueError("Rank deficient")
        b=np.linalg.lstsq(xx,yr*sw,rcond=None)[0]
        target=off+work-yr+xr@b
        step=1.
        while step>1e-8 and val(eta+step*(target-eta))[1]<ll-1e-8:step/=2
        if step<=1e-8:raise ValueError("IRLS line search failed")
        new=eta+step*(target-eta)
        nm,nl=val(new)
        # Weighted convergence, plus score verification after iteration.
        rms=float(np.sqrt(np.average((new-eta)**2,weights=nm)))
        rel=abs(nl-ll)/(1+abs(ll));eta=new
        if rms<1e-7 and rel<1e-10:
            converged=True;break
    if not converged:raise ValueError("IRLS iteration limit")
    mu,ll=val(eta)
    rr=algo.residualize(np.column_stack([eta-off,X]),weights=mu[:,None])
    xr=rr[:,1:];xx=xr*np.sqrt(mu[:,None])
    b=np.linalg.lstsq(xx,rr[:,0]*np.sqrt(mu),rcond=None)[0]
    H=np.linalg.inv(xx.T@xx)
    score=xr*(y-mu)[:,None];sc=np.zeros((G,len(b)));np.add.at(sc,cg,score)
    # Check both slope score and all absorbed fixed-effect scores.
    slope=float(np.max(np.abs(X.T@(y-mu)))/(1+y.sum()))
    fes=0.
    for part in parts:
        sums=pd.Series(y-mu).groupby(pd.MultiIndex.from_frame(q[list(part)]).to_flat_index()).sum()
        fes=max(fes,float(sums.abs().max()/(1+y.sum())))
    if max(slope,fes)>1e-6:raise ValueError(f"Nonzero score {slope} {fes}")
    df=len(q)-len(b)-int(algo.degrees or 0)
    if df<=0:raise ValueError("No residual df")
    # City-aligned cluster influence contributions; preserve covariance across outcomes/sports.
    L=sc@H*np.sqrt(G/(G-1)*(len(q)-1)/df)
    return b,L,dict(iterations=it+1,clusters=G,score_max=max(slope,fes),residual_df=df,min_mu=float(mu.min()))
def contrast(name,family,metric,weather,label,b,L,R,G):
    R=np.atleast_2d(R);d=R@b;U=L@R.T;C=U.T@U
    k=len(d)
    if np.linalg.matrix_rank(C)<k:return
    F=float(d@np.linalg.solve(C,d)/k)
    row=dict(spec=name,family=family,metric=metric,weather=weather,contrast=label,clusters=G,F=F,df1=k,df2=G-1,p=float(stats.f.sf(F,k,G-1)))
    if k==1:
        se=float(np.sqrt(C[0,0]));beta=float(d[0]);crit=stats.t.ppf(.975,G-1)
        row.update(beta=beta,se=se,effect_pct=100*np.expm1(beta),ci_low=100*np.expm1(beta-crit*se),ci_high=100*np.expm1(beta+crit*se))
    EST.append(row)
def support(q,parts):
    # Common day sample, remove FE groups with zero observations for ANY sport.
    q=q.copy()
    while len(q):
        keep=np.ones(len(q),bool)
        for part in parts:
            g=q.groupby(list(part),observed=True)
            for s in S:keep &= g[s+"_count"].transform("sum").to_numpy()>0
        if keep.all():return q
        q=q.loc[keep].copy()
    return q
def summarize(name,q0,q,parts,kind):
    SUP.append(dict(spec=name,kind=kind,rows_before=len(q0),rows=len(q),cities=q.city.nunique(),active_days=int(q.total.gt(0).sum()),zero_days=int(q.total.eq(0).sum()),**{s+"_count":int(q[s+"_count"].sum()) for s in S},status="sample"))
def stacked(name,q,parts):
    q0=q;q=support(q,parts);summarize(name,q0,q,parts,"daily")
    try:
        X=q[V].to_numpy()/SCALE
        B=[];Ls=[]
        for y in Y:
            for s in S:
                b,L,info=fit(q,q[s+"_"+y],X,parts)
                SUP.append(dict(spec=name,kind="fit",metric=y,sport=s,rows=len(q),status="ok",**info))
                B.extend(b);Ls.append(L)
        b=np.asarray(B);L=np.concatenate(Ls,axis=1);G=L.shape[0]
        I=np.eye(len(b))
        # Derived ratio of fitted marginal mean volume to fitted marginal mean count.
        # Not the direct conditional mean of individual sessions.
        Rmap={y:np.stack([I[(i*4+j)*5:(i*4+j+1)*5] for j in range(4)]) for i,y in enumerate(Y)}
        Rmap["minutes_per_record_ratio"]=Rmap["minutes"]-Rmap["count"]
        Rmap["kilometers_per_record_ratio"]=Rmap["kilometers"]-Rmap["count"]
        for y,mat in Rmap.items():
            family="daily" if y in Y else "derived_ratio"
            for v,weather in enumerate(V):
                R=mat[:,v,:]
                for j,s in enumerate(S):contrast(name,family+"_slope",y,weather,s,b,L,R[j],G)
                contrast(name,family+"_omnibus",y,weather,"all_sports_equal",b,L,R[1:]-R[0],G)
                for i,j in itertools.combinations(range(4),2):
                    contrast(name,family+"_pairwise",y,weather,S[i]+"_vs_"+S[j],b,L,R[i]-R[j],G)
        # Cross-dimension equality is a direct contrast, not a comparison of p-values.
        for v,weather in enumerate(V):
            for j,s in enumerate(S):
                for metric in ("minutes","kilometers"):
                    R=Rmap[metric][j,v]-Rmap["count"][j,v]
                    # Already reported above as ratio; avoid duplicate testing.
        SUP.append(dict(spec=name,kind="daily",status="ok",rows=len(q),cities=G))
    except Exception as e:
        ERR.append(dict(spec=name,error=repr(e)));SUP.append(dict(spec=name,kind="daily",status="failed",reason=str(e)))
    save();print(name,SUP[-1]["status"],len(q),flush=True)
def composition(name,q,parts):
    # Conditional on at least one recorded activity, absorb shared archive-day shocks.
    # Relative sport odds, not true participation, switching, or absolute demand.
    q0=q;q=support(q[q.total.gt(0)],parts)
    summarize(name,q0,q,parts,"composition")
    try:
        frames=[]
        for s in S:
            u=q.copy();u["sport"]=s;u["_y"]=u[s+"_count"];frames.append(u)
        z=pd.concat(frames,ignore_index=True)
        wx=z[V].to_numpy()/SCALE
        X=np.column_stack([wx*z.sport.eq(s).to_numpy()[:,None] for s in S[1:]])
        fe=[("city","date")]+[("sport",)+p for p in parts]
        b,L,info=fit(z,z._y,X,fe)
        I=np.vstack([np.zeros((5,15)),np.eye(15)]).reshape(4,5,15)
        G=L.shape[0]
        for v,weather in enumerate(V):
            R=I[:,v]
            contrast(name,"composition_omnibus","relative_count",weather,"all_sports_equal",b,L,R[1:],G)
            for i,j in itertools.combinations(range(4),2):contrast(name,"composition_pairwise","relative_count",weather,S[i]+"_vs_"+S[j],b,L,R[i]-R[j],G)
        SUP.append(dict(spec=name,kind="composition",status="ok",rows=len(q),**info))
    except Exception as e:
        ERR.append(dict(spec=name,error=repr(e)));SUP.append(dict(spec=name,kind="composition",status="failed",reason=str(e)))
    save();print(name,SUP[-1]["status"],len(q),flush=True)
def panel(q,p,rad):
    g=q[q.ref_km.le(rad)].groupby(["city","date","sport"]).agg(count=("sport","size"),minutes=("duration_min","sum"),kilometers=("distance_km","sum")).unstack(fill_value=0)
    g.columns=[s+"_"+y for y,s in g.columns]
    cols=[s+"_"+y for s in S for y in Y]
    g=g.reindex(columns=cols,fill_value=0)
    d=p.merge(g.reset_index(),on=["city","date"],how="left",validate="one_to_one")
    d[cols]=d[cols].fillna(0)
    d["total"]=d[[s+"_count" for s in S]].sum(axis=1)
    d["active"]=d.total.gt(0)
    d["ym"]=d.date.dt.to_period("M")
    ag=d.groupby(["city","ym"],as_index=False).active.mean().rename(columns={"active":"coverage"})
    lag=ag.rename(columns={"coverage":"lag_coverage"}).copy();lag["ym"]+=1
    d=d.merge(ag,on=["city","ym"],validate="many_to_one").merge(lag,on=["city","ym"],how="left",validate="many_to_one")
    base=d[d.year.between(2016,2019)].groupby(["city","month"]).active.mean().rename("baseline_coverage")
    d=d.join(base,on=["city","month"])
    return d.dropna(subset=V)
def run():
    z=pd.read_pickle(st.PRIVATE/"base.pkl")
    for v in V:z[v]=pd.read_pickle(st.PRIVATE/(v+".pkl"))[v]
    p=z[z.is_panel].copy();q=z[~z.is_panel&z.year.between(2016,2024)].copy()
    q["sport"]=q.sport.replace({"mountain_biking":"cycling","road_cycling":"cycling"})
    actual=q.dropna(subset=V).sport.value_counts().to_dict()
    dump("sample_audit.json",dict(eligible=len(q),complete=sum(actual.values()),actual=actual,expected=a.EXPECTED,panel_rows=len(p),panel_complete=int(p[V].notna().all(axis=1).sum())))
    if len(q)!=65725 or actual!=a.EXPECTED:raise RuntimeError(f"Reference sample mismatch: {len(q)}, {actual}")
    q["ref_km"]=r.distance_to_ref(q,p)
    strict=[("city","year","month"),("weekday",)]
    loose=[("city","month"),("city","year"),("weekday",)]
    dump("design.json",dict(primary="50km, >=80% same-month active days, strict fixed effects",coverage="Proxy based on any of four valid sport records; not true observation coverage; zero days not verified no exercise",common_sample="Each absorbed FE group must have at least one record of every sport; same rows for all outcomes within spec",composition="PPML with archive-day fixed effects, sport-specific time effects; relative counts conditional on any recorded sport",derived="Ratio of fitted marginal daily mean volume to fitted marginal daily mean count; log slope difference using joint city-cluster influence covariance",inference="City-cluster t/F inference, BH within spec and family across weather, metrics, sports/contrasts; exploratory, no external validation",volume="Sum of elapsed minutes or GPS distance of recorded tracks, not total population exercise"))
    for rad in (50,25):
        d=panel(q,p,rad)
        d.groupby("city").agg(days=("date","size"),active_days=("active","sum"),**{s:(s+"_count","sum") for s in S}).reset_index().to_csv(OUT/f"coverage_{rad}km.csv",index=False)
        for threshold in (.8,.5,.9):
            stacked(f"daily_{rad}km_current{threshold}_strict",d[d.coverage.ge(threshold)],strict)
        stacked(f"daily_{rad}km_current0.8_loose",d[d.coverage.ge(.8)],loose)
        stacked(f"daily_{rad}km_previous0.8_strict",d[d.lag_coverage.ge(.8)],strict)
        stacked(f"daily_{rad}km_previous0.5_strict",d[d.lag_coverage.ge(.5)],strict)
        stacked(f"daily_{rad}km_baseline0.5_2020_2024",d[d.baseline_coverage.ge(.5)&d.year.ge(2020)],strict)
        stacked(f"daily_{rad}km_active_only",d[d.active],strict)
        composition(f"composition_{rad}km_active_strict",d,strict)
        composition(f"composition_{rad}km_active_loose",d,loose)
        composition(f"composition_{rad}km_current0.8_strict",d[d.coverage.ge(.8)],strict)
    save()
    if not any(x.get("status")=="ok" and x.get("kind")=="daily" for x in SUP):raise RuntimeError("No successful daily model")
def test():
    rng=np.random.default_rng(12345)
    n=9000
    q=pd.DataFrame(dict(city=np.repeat(np.arange(30),300),month=rng.integers(1,13,n),weekday=rng.integers(0,7,n)))
    X=rng.normal(size=(n,2));eta=.5+X@np.array([.3,-.2])+q.city*.01
    y=rng.poisson(np.exp(eta))
    b,L,info=fit(q,y,X,[("city","month"),("weekday",)])
    assert np.max(np.abs(b-[.3,-.2]))<.04,(b,info)
    b2,L2,_=fit(q,y*3.7,X,[("city","month"),("weekday",)])
    assert np.max(np.abs(b-b2))<1e-8 and np.max(np.abs(L-L2))<1e-8
    assert L.shape==(30,2)
    # Conditional composition with a common daily shock and varying baseline sport odds.
    days=1200
    d=pd.DataFrame(dict(city=np.repeat(np.arange(30),40),date=np.tile(np.arange(40),30),weekday=np.tile(np.arange(40)%7,30)))
    x=rng.normal(size=days);shock=rng.normal(size=days)
    zz=pd.concat([d.assign(sport=s,x=x,y=rng.poisson(np.exp(2+shock+j*.2+x*j*.15))) for j,s in enumerate(S)],ignore_index=True)
    zz=zz[zz.groupby(["city","date"]).y.transform("sum").gt(0)]
    xx=np.column_stack([zz.x*zz.sport.eq(s) for s in S[1:]])
    bb,_,_=fit(zz,zz.y,xx,[("city","date"),("city","sport"),("sport","weekday")])
    assert np.max(np.abs(bb-np.arange(1,4)*.15))<.07,bb
    print("Unified PPML synthetic count, scaling, joint cluster and composition checks passed",flush=True)
def preflight():
    z=pd.read_pickle(st.PRIVATE/"base.pkl")
    q=z[~z.is_panel&z.year.between(2016,2024)].copy()
    before=q.sport.value_counts().to_dict()
    q["sport"]=q.sport.replace({"mountain_biking":"cycling","road_cycling":"cycling"})
    after=q.sport.value_counts().to_dict()
    dump("preflight.json",dict(eligible=len(q),before=before,after=after,expected_complete=a.EXPECTED,panel_rows=int(z.is_panel.sum())))
    if len(q)!=65725 or set(after)!=set(a.EXPECTED) or any(after[s]<a.EXPECTED[s] for s in S) or int(z.is_panel.sum())!=98640:
        raise RuntimeError(f"Raw sample mismatch: {len(q)}, {after}")
    print("Pre-weather sport normalization and sample audit passed",after,flush=True)
if __name__=="__main__":{"test":test,"run":run,"preflight":preflight}[sys.argv[1]]()
