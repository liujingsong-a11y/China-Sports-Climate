"""Expanded weather models, using only ephemeral matched records.
Export aggregate inference, no individual locations, dates, or identifiers."""
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
from linearmodels.iv import AbsorbingLS
from statsmodels.stats.multitest import multipletests
from scipy.stats import t as tdist, f as fdist
import staged_analysis as st
import national_analysis as na

OUT=Path("expanded_results")
OUT.mkdir(exist_ok=True)
SPORTS=["running","cycling","hiking","mountaineering"]
UNITS={"tmean":5,"tmax":5,"tmin":5,"prec":10,"rh":10,"ssd":2,"wind":1}
OTHER=["prec","rh","ssd","wind"]
rows=[]; contrasts=[]; errors=[]; coverage=[]; samples=[]; nonlinear_tests=[]; skips=[]
def save():
    for name,items in [("effects",rows),("sport_contrasts",contrasts),("coverage",coverage),("model_samples",samples),("nonlinear_tests",nonlinear_tests),("skipped_models",skips)]:
        pd.DataFrame(items).to_csv(OUT/(name+".csv"),index=False)
    (OUT/"errors.json").write_text(json.dumps(errors,ensure_ascii=False,indent=2))
def fit(q,y,X,fe):
    X=X.astype(float)
    groups=pd.Series(pd.factorize(q.city)[0],index=q.index)
    return AbsorbingLS(np.log(q[y]),X,absorb=fe.astype("category"),drop_absorbed=True).fit(method="hdfe",cov_type="clustered",clusters=groups,debiased=True)
def effect(f,c,nc):
    b=float(c@f.params); se=float(np.sqrt(max(0,c@f.cov@c)))
    if se<=0: raise ValueError("nonpositive SE")
    crit=tdist.ppf(.975,nc-1)
    return dict(beta=b,se=se,effect_pct=float(100*np.expm1(b)),ci_low=float(100*np.expm1(b-crit*se)),ci_high=float(100*np.expm1(b+crit*se)),p=float(2*tdist.sf(abs(b/se),nc-1)))
def contrast(f,weights,nc):
    return effect(f,pd.Series(weights).reindex(f.params.index,fill_value=0),nc)
def prep(q,vs):
    X=pd.DataFrame(index=q.index)
    for v in vs: X[v]=q[v]/UNITS[v]
    return X
def run_one(q,vs,tag,sport,y):
    samples.append(dict(spec=tag,sport=sport,outcome=y,variables=";".join(vs),n=len(q),cities=q.city.nunique(),city_days=q.city_day.nunique(),year_min=q.year.min(),year_max=q.year.max()))
    if len(q)<300 or q.city.nunique()<15:
        skips.append(dict(spec=tag,sport=sport,outcome=y,reason="insufficient tracks or clusters",n=len(q))); return
    nc=q.city.nunique()
    try:
        f=fit(q,y,prep(q,vs),q[["city_month","city_year","weekday"]])
        for v in vs:
            if v not in f.params: continue
            rows.append(dict(spec=tag,sport=sport,outcome=y,variable=v,increment=UNITS[v],n=len(q),cities=nc,city_days=q.city_day.nunique(),**contrast(f,{v:1},nc)))
    except Exception as e: errors.append(dict(spec=tag,sport=sport,outcome=y,error=str(e)[:350]))
def run_interaction(q,vs,tag,y):
    samples.append(dict(spec=tag+"_contrast",sport="all",outcome=y,variables=";".join(vs),n=len(q),cities=q.city.nunique(),city_days=q.city_day.nunique(),year_min=q.year.min(),year_max=q.year.max()))
    if len(q)<1000 or q.city.nunique()<15 or q.groupby("sport").size().reindex(SPORTS,fill_value=0).min()<300:
        skips.append(dict(spec=tag+"_contrast",outcome=y,reason="insufficient tracks or clusters",n=len(q))); return
    nc=q.city.nunique()
    try:
        x=prep(q,vs)
        X=pd.DataFrame({s+":"+v:x[v]*(q.sport==s) for s in SPORTS for v in vs},index=q.index)
        fe=pd.DataFrame({k:q.sport+"_"+q[k].astype(str) for k in ["city_month","city_year","weekday"]})
        f=fit(q,y,X,fe)
        for v in vs:
            for s in SPORTS:
                if s=="mountaineering": continue
                a,b="mountaineering:"+v,s+":"+v
                if a not in f.params or b not in f.params: continue
                contrasts.append(dict(spec=tag,outcome=y,variable=v,increment=UNITS[v],sport_a="mountaineering",sport_b=s,n=len(q),cities=nc,**contrast(f,{a:1,b:-1},nc)))
    except Exception as e: errors.append(dict(spec=tag,outcome=y,error=str(e)[:350]))
def run_nonlinear(q,vs,tag,sport,y):
    from patsy import dmatrix,build_design_matrices
    if len(q)<500 or q.city.nunique()<15:
        skips.append(dict(spec=tag,sport=sport,outcome=y,reason="insufficient tracks or clusters",n=len(q))); return
    nc=q.city.nunique()
    try:
        x=prep(q,vs)
        # Flexible exposure curves; no extrapolation beyond central 90%.
        term="0 + "+" + ".join("bs("+v+",df=4,degree=3)" if x[v].nunique()>=10 else v for v in vs)
        design=dmatrix(term,x,return_type="dataframe")
        f=fit(q,y,design,q[["city_month","city_year","weekday"]])
        # Compare spline slopes against a linear function via second derivatives
        # of the design basis at interior grid points. Wald rank determines df.
        for v in vs:
            if x[v].nunique()<10: continue
            ref=x.median().to_frame().T
            grid=np.linspace(x[v].quantile(.10),x[v].quantile(.90),9)
            if grid[-1]<=grid[0]: continue
            h=(grid[-1]-grid[0])*1e-3
            R=[]
            for g in grid:
                pred=[]
                for a in (g-h,g,g+h):
                    u=ref.copy();u[v]=a
                    pred.append(np.asarray(build_design_matrices([design.design_info],u)[0])[0])
                R.append(pd.Series((pred[0]-2*pred[1]+pred[2])/(h*h),index=design.columns).reindex(f.params.index).to_numpy())
            U,S,V=np.linalg.svd(np.asarray(R),full_matrices=False)
            rank=int((S>S[0]*1e-6).sum()) if S[0]>0 else 0
            if rank:
                R=V[:rank]; b=R@f.params.to_numpy(); cov=R@f.cov.to_numpy()@R.T
                if np.linalg.matrix_rank(cov)==rank:
                    stat=float(b@np.linalg.solve(cov,b)/rank)
                    nonlinear_tests.append(dict(spec=tag,sport=sport,outcome=y,variable=v,n=len(q),df_num=rank,df_den=nc-1,F=stat,p=float(fdist.sf(stat,rank,nc-1))))
        for v in vs:
            ref=x.median().to_frame().T
            a=build_design_matrices([design.design_info],ref)[0]
            for value in np.unique(np.quantile(x[v],[.05,.10,.25,.75,.90,.95])):
                b=ref.copy();b[v]=value
                delta=np.asarray(build_design_matrices([design.design_info],b)[0]-a)[0]
                c=pd.Series(delta,index=design.columns).reindex(f.params.index)
                curves.append(dict(spec=tag,sport=sport,outcome=y,variable=v,value=float(value*UNITS[v]),reference=float(ref[v].iloc[0]*UNITS[v]),n=len(q),cities=nc,**effect(f,c,nc)))
    except Exception as e: errors.append(dict(spec=tag,sport=sport,outcome=y,error=str(e)[:350]))
curves=[]
def main():
    df=pd.read_pickle(st.PRIVATE/"base.pkl")
    for v in na.SOURCES:
        p=st.PRIVATE/(v+".pkl")
        if p.exists(): df[v]=pd.read_pickle(p)[v]
    bad=(df.tmin>df.tmean)|(df.tmean>df.tmax)|(df.tmin>df.tmax)
    df.loc[bad,["tmin","tmax"]]=np.nan
    df["sport"]=df.sport.replace({"mountain_biking":"cycling","road_cycling":"cycling"})
    df=df[df.sport.isin(SPORTS)&df.year.between(2015,2025)].copy()
    for s,q in df.groupby("sport"):
        coverage.append(dict(sport=s,n=len(q),complete7=int(q[list(UNITS)].notna().all(axis=1).sum()),**{v:int(q[v].notna().sum()) for v in UNITS}))
    save()
    # Compare all seven variables on one identical complete-case sample.
    common=df.dropna(subset=list(UNITS))
    for sport,q in common.groupby("sport"):
        for y in ["distance_km","duration_min"]:
            for v in UNITS:
                run_one(q,[v],"single_complete7",sport,y)
    # Use separate temperature specifications to avoid multicollinearity.
    for temp in ["tmean","tmax","tmin"]:
        vs=[temp]+OTHER
        for s,q in df.groupby("sport"):
            for y in ["distance_km","duration_min"]:
                for v in ([temp]+OTHER if temp=="tmean" else [temp]):
                    run_one(q.dropna(subset=[v]),[v],"single_available",s,y)
                joint=q.dropna(subset=vs)
                complete=q.dropna(subset=list(UNITS))
                run_one(complete,vs,"joint_complete7_"+temp,s,y)
                run_one(joint,[temp],"temperature_same_sample_"+temp,s,y)
                run_one(joint,vs,"joint_"+temp,s,y)
                if temp=="tmean":
                    run_one(joint[~joint.year.between(2020,2022)],vs,"joint_exclude_2020_2022",s,y)
                    run_nonlinear(joint,vs,"joint_spline",s,y)
                    run_one(joint[~joint.year.isin([2020,2021,2022,2025])],vs,"joint_exclude_pandemic_and_2025",s,y)
                    for yr in sorted(joint.year.unique()):
                        run_one(joint[joint.year!=yr],vs,"joint_leave_year_"+str(yr),s,y)
                    for v in UNITS:
                        single=q.dropna(subset=[v]);run_one(single[~single.year.between(2020,2022)],[v],"single_exclude_pandemic",s,y)
                    six=[temp,"prec","ssd","wind"]
                    run_one(q.dropna(subset=six),six,"joint_without_rh_sensitivity",s,y)
                    # Formal sport contrasts on available cases even if RH is unavailable.
        for y in ["distance_km","duration_min"]:
            run_interaction(df.dropna(subset=vs),vs,"joint_"+temp,y)
            for v in ([temp]+OTHER if temp=="tmean" else [temp]):
                run_interaction(df.dropna(subset=[v]),[v],"single_available",y)
            run_interaction(common,vs,"joint_complete7_"+temp,y)
        save()
        pd.DataFrame(curves).to_csv(OUT/"nonlinear_curves.csv",index=False)
    for name,items in [("effects",rows),("sport_contrasts",contrasts)]:
        m=pd.DataFrame(items)
        if not m.empty:
            for spec,ix in m.groupby("spec").groups.items():
                m.loc[ix,"p_fdr_within_spec"]=multipletests(m.loc[ix,"p"],method="fdr_bh")[1]
            m.to_csv(OUT/(name+".csv"),index=False)
    if nonlinear_tests:
        tests=pd.DataFrame(nonlinear_tests)
        tests["p_fdr"]=multipletests(tests.p,method="fdr_bh")[1]
        tests.to_csv(OUT/"nonlinear_tests.csv",index=False)
    (OUT/"summary.json").write_text(json.dumps(dict(n_2015_2025=len(df),weather_counts={v:int(df[v].notna().sum()) for v in UNITS},complete7=int(df[list(UNITS)].notna().all(axis=1).sum()),effects=len(rows),contrasts=len(contrasts),curve_points=len(curves),errors=len(errors),skips=len(skips),interpretation="Conditional associations of uploaded routes, not causal effects or population participation; no individual identifiers."),indent=2))
if __name__=="__main__": main()
