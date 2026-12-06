"""Temperature-specific all-sport robustness audit (post-discovery).
Private trajectory data and exact locations are not exported.
"""
import itertools,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.multitest import multipletests
import heterogeneity_robustness_audit as a
import staged_analysis as st

OUT=Path("temperature_audit");OUT.mkdir(exist_ok=True)
S=a.SPORTS;V=a.V;SCALE=a.SCALE
Y=["distance_km","duration_min"]
R=[];A=[];E=[]
FE=[("sport","city","month"),("sport","city","year"),("sport","weekday")]
GFE=[("sport","geo1","month"),("sport","geo1","year"),("sport","weekday")]

def save():
    z=pd.DataFrame(R)
    if len(z):
        z["q_wild"]=np.nan;z["q_cluster"]=np.nan
        # Within each prespecified specification, outcome combined; families
        # distinguish single slopes, omnibus, pairwise and nonlinear tests.
        z["adjustment_scope"]=z.spec.str.extract(r"^(matched_[^_]+(?:_elevation)?)_")[0].fillna(z.spec)
        for _,idx in z.groupby(["adjustment_scope","family"]).groups.items():
            for p,q in [("p","q_cluster"),("p_wild","q_wild")]:
                if p in z:
                    ii=z.loc[idx,p].dropna().index
                    if len(ii):z.loc[ii,q]=multipletests(z.loc[ii,p],method="fdr_bh")[1]
        z.to_csv(OUT/"estimates.csv",index=False)
    pd.DataFrame(A).to_csv(OUT/"model_support.csv",index=False)
    (OUT/"errors.json").write_text(json.dumps(E,indent=2))

def tests(name,q,outcome,y,X,fe,cl,contrasts,w=None,B=9999):
    meta=dict(spec=name,outcome=outcome,n=len(q),clusters=int(pd.Series(cl).nunique()),
              dates=int(q.date.nunique()),sport_counts=json.dumps(q.sport.value_counts().to_dict()) if "sport" in q else "")
    try:
        f=a.fit(q,y,X,fe,cl,w)
    except Exception as e:
        A.append(dict(**meta,status="unsupported_or_failed",reason=str(e)[:250]));E.append(dict(**meta,error=repr(e)))
        save();print(name,outcome,"fit failed",str(e)[:200],flush=True);return
    A.append(dict(**meta,status="fit_ok",rank=f["k"],residual_df=f["df"],
        effective_n=float(np.sum(w)**2/np.sum(np.asarray(w)**2)) if w is not None else len(q)))
    for family,label,C in contrasts:
        try:
            rr=a.test_R(f,C,B=B,seed=20261206)
            R.append(dict(**meta,family=family,contrast=label,**rr))
        except Exception as e:E.append(dict(**meta,contrast=label,error=repr(e)))
    save();print(name,outcome,len(q),meta["clusters"],"completed",flush=True)

def block(z,m):
    return np.column_stack([z.sport.eq(s).to_numpy()[:,None]*m for s in S])

def linear_R(k,allpairs):
    I=np.eye(k*4)
    C=[("individual",s,I[i*k:i*k+1]) for i,s in enumerate(S)]
    C.append(("omnibus","four_sport_temperature",I[[k,2*k,3*k]]-I[0]))
    if allpairs:
        for i,j in itertools.combinations(range(4),2):
            C.append(("pairwise",S[j]+"_minus_"+S[i],(I[j*k]-I[i*k])[None,:]))
    return C

def linear(q,name,cl,fe=FE,w=None,temp="tmean",extra=None,B=9999,allpairs=False):
    cols=[temp]+V[1:]
    m=q[cols].to_numpy()/SCALE
    if extra is not None:m=np.column_stack([m,extra])
    X=block(q,m);C=linear_R(m.shape[1],allpairs)
    for y in Y:tests(name,q,y,np.log(q[y]),X,fe,cl,C,w,B)

def overlap(q):
    z=q.copy()
    z["temp2"]=(z.tmean/10)**2;z["lograin"]=np.log1p(z.prec)
    continuous=V+["temp2","lograin"];cats=["geo1","year","month","weekday"]
    prep=ColumnTransformer([("numeric",StandardScaler(),continuous),("categorical",OneHotEncoder(handle_unknown="ignore"),cats)])
    m=make_pipeline(prep,LogisticRegression(C=1,max_iter=2000,solver="lbfgs"))
    m.fit(z[continuous+cats],z.sport);p=m.predict_proba(z[continuous+cats]);classes=m[-1].classes_
    obs=np.array([np.flatnonzero(classes==s)[0] for s in z.sport]);prob=p[np.arange(len(z)),obs]
    # Generalized overlap weights: harmonic tilting function / observed-group probability.
    keep=(p.min(axis=1)>=.05)
    w=(1/np.sum(1/np.clip(p,1e-12,1),axis=1))/np.clip(prob,1e-12,1)
    t=z.loc[keep].copy();tw=w[keep]
    bal=[]
    for label,d,ww in [("full",z,np.ones(len(z))),("trimmed",t,np.ones(len(t))),("weighted",t,tw)]:
        for i,j in itertools.combinations(S,2):
            for v in continuous:
                x=d[v].to_numpy();g=d.sport.to_numpy()
                if not ((g==i).any() and (g==j).any()):continue
                mean=[np.average(x[g==s],weights=ww[g==s]) for s in (i,j)]
                var=[np.average((x[g==s]-mu)**2,weights=ww[g==s]) for s,mu in zip((i,j),mean)]
                sd=np.sqrt(np.mean(var))
                bal.append(dict(spec=label,sport_a=i,sport_b=j,variable=v,smd=(mean[1]-mean[0])/sd if sd else np.nan))
    pd.DataFrame(bal).to_csv(OUT/"overlap_balance.csv",index=False)
    info={"n_before":len(z),"n_after":len(t),"counts_before":z.sport.value_counts().to_dict(),
          "counts_after":t.sport.value_counts().to_dict(),"group_ess":{s:float(tw[t.sport.eq(s)] .sum()**2/(tw[t.sport.eq(s)]**2).sum()) for s in S if t.sport.eq(s).any()}}
    (OUT/"overlap.json").write_text(json.dumps(info,indent=2))
    linear(t,"common_support",t.city,allpairs=True)
    linear(t,"generalized_overlap_weighted",t.city,w=tw,allpairs=True)
    linear(t,"overlap_geographic_FE",t.geo2,fe=GFE,w=tw)

def matched(q,size,alt=False):
    z=q.copy();z["cell"]=a.geographic(z,size)
    keys=["cell","geo2","date"]+V
    if alt:
        z=z[z.elev_fraction.ge(.8)&z.start_elev.notna()].copy()
        z["elev_band"]=np.floor(z.start_elev/250).astype(int);keys+=["elev_band"]
    counts=z.groupby(keys+["sport"],observed=True).size().unstack().reindex(columns=S)
    for i,j in itertools.combinations(S,2):
        common=counts[[i,j]].notna().all(axis=1)
        idx=counts.index[common]
        name=f"matched_{size:g}deg"+("_elevation" if alt else "")+"_"+j+"_minus_"+i
        A.append(dict(spec=name,status="matched_support",n=len(idx),tracks=int(counts.loc[idx,[i,j]].sum().sum()),
                      clusters=idx.get_level_values("geo2").nunique(),dates=idx.get_level_values("date").nunique()))
        if len(idx)<300 or idx.get_level_values("geo2").nunique()<15:continue
        for y in Y:
            z["logy"]=np.log(z[y])
            g=z.groupby(keys+["sport"],observed=True).logy.mean().unstack().reindex(columns=S)
            t=g.loc[idx,[i,j]].reset_index();t["gap"]=t[j]-t[i]
            t["year"]=t.date.dt.year;t["month"]=t.date.dt.month;t["weekday"]=t.date.dt.dayofweek
            fe=[("cell",),("geo2","month"),("geo2","year"),("weekday",)]
            tests(name,t,y,t.gap,t[V].to_numpy()/SCALE,fe,t.geo2,[("pairwise",j+"_minus_"+i,np.eye(5)[0:1])])
    save()

def nonlinear(q):
    # Restrict to common central temperature support before curve fitting.
    lo=max(q.loc[q.sport.eq(s),"tmean"].quantile(.01) for s in S)
    hi=min(q.loc[q.sport.eq(s),"tmean"].quantile(.99) for s in S)
    z=q[q.tmean.between(lo,hi)].copy()
    knots=np.quantile(z.tmean,[1/3,2/3]);anchors=np.quantile(z.loc[z.tmean<=hi-5,"tmean"],[.1,.5,.9])
    def basis(t):
        t=np.asarray(t);return np.column_stack([t/5,np.maximum(t-knots[0],0)/5,np.maximum(t-knots[1],0)/5])
    b=basis(z.tmean);m=np.column_stack([b,z[V[1:]].to_numpy()/SCALE[1:]])
    k=m.shape[1];I=np.eye(k*4);C=[]
    for i,s in enumerate(S):
        C.append(("nonlinear",s+"_curvature",I[[i*k+1,i*k+2]]))
        for t in anchors:
            r=np.zeros(k*4);r[i*k:i*k+3]=(basis([t+5])-basis([t]))[0]
            C.append(("local_slope",s+f"_{t:.2f}_to_{t+5:.2f}",r[None,:]))
    C.append(("omnibus","four_sport_temperature_curve",np.vstack([I[i*k:i*k+3]-I[:3] for i in range(1,4)])))
    (OUT/"nonlinear_support.json").write_text(json.dumps(dict(lower=lo,upper=hi,knots=knots.tolist(),anchors=anchors.tolist(),counts=z.sport.value_counts().to_dict()),indent=2))
    for y in Y:tests("piecewise_linear_common_temperature",z,y,np.log(z[y]),block(z,m),FE,z.city,C)

def run():
    q=pd.read_pickle(st.PRIVATE/"base.pkl")
    q=q[q.year.between(2016,2024)].copy()
    cov={"eligible":len(q)}
    for v in V+["tmax","tmin"]:
        q[v]=pd.read_pickle(st.PRIVATE/(v+".pkl"))[v];cov[v+"_matched"]=int(q[v].notna().sum())
    q=q.dropna(subset=V).copy();q.sport=q.sport.replace({"mountain_biking":"cycling","road_cycling":"cycling"})
    cov.update(complete_five=len(q),sports=q.sport.value_counts().to_dict(),cities=int(q.city.nunique()))
    (OUT/"coverage.json").write_text(json.dumps(cov,indent=2));print(cov,flush=True)
    if cov["eligible"]!=65725 or cov["sports"]!=a.EXPECTED or cov["cities"]!=30:raise RuntimeError("Reference sample mismatch")
    q["geo1"]=a.geographic(q,1);q["geo2"]=a.geographic(q,2)
    linear(q,"reference",q.city,allpairs=True)
    linear(q,"geographic_FE",q.geo2,fe=GFE)
    linear(q,"geographic_cluster",q.geo2)
    for temp in ("tmax","tmin"):
        t=q[q[temp].notna()&q.tmax.notna()&q.tmin.notna()&q.tmin.le(q.tmean)&q.tmax.ge(q.tmean)].copy()
        linear(t,temp+"_substitution",t.city,temp=temp,allpairs=True)
    nonlinear(q)
    overlap(q)
    e=q[q.elev_fraction.ge(.8)&q.start_elev.notna()&q.median_elev.notna()].copy()
    q.groupby("sport").agg(n=("duration_min","size"),start_valid=("start_elev","count"),median_valid=("median_elev","count")).to_csv(OUT/"elevation_coverage.csv")
    linear(e,"elevation_complete_case",e.city)
    u=e.start_elev.to_numpy()/1000;v=e.median_elev.to_numpy()/1000
    linear(e,"elevation_adjusted",e.city,extra=np.column_stack([u,u*u,v,v*v]))
    for lo,hi in [(2016,2019),(2020,2022),(2023,2024)]:
        t=q[q.year.between(lo,hi)]
        linear(t,f"period_{lo}_{hi}",t.city)
    for size in (.1,.2,.5):matched(q,size)
    matched(q,.2,True)
    # Leave-one-city-out is a perturbation diagnostic, conventional clustered CI only.
    for c in sorted(q.city.unique()):
        t=q[q.city.ne(c)]
        linear(t,"leave_archive_"+c,t.city,B=0)
    (OUT/"README.txt").write_text("Four sports, two outcomes, temperature effects per +5C; five jointly adjusted weather covariates. All models estimate associations conditional on observed uploaded tracks. Restricted wild-cluster bootstrap 9999 draws except LOCO. BH adjustment within spec (matched analyses pooled over all six pairwise contrasts at each matching scale) and test family across both outcomes, no selective pooling across models. Pairwise coefficient ratios are not differences in duration levels. Common support p>=.05 for all four sport probabilities; generalized overlap weights are descriptive, not causal. Piecewise-linear knots chosen at pooled terciles within common central 1st–99th percentile overlap, local +5C contrasts restricted to observed support; no optimized temperature claim. Matched comparisons average log outcomes by sport and exact weather/location/date stratum; pairwise samples may differ. GPS altitude is a selected-route proxy. All estimates are internal exploratory robustness checks; no external validation. No private track coordinates or dates exported.")
    save()

def selftest():
    a.selftest()
    C=linear_R(5,True)
    assert len(C)==11
    assert np.allclose(C[4][2]@np.tile([1,0,0,0,0],4),0)
    assert np.linalg.matrix_rank(C[4][2])==3
    print("All-sport temperature contrast tests passed",flush=True)

if __name__=="__main__":{"test":selftest,"run":run}[sys.argv[1]]()
