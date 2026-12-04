"""Post-exploratory weather/trajectory extension. No participant-level inference.
All primary geometry and temporal outcomes and model families fixed before this run.
"""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t,f
from linearmodels.iv import AbsorbingLS
from statsmodels.stats.multitest import multipletests
import staged_analysis as st
import submission_validation as sv

OUT=Path("trajectory_results"); OUT.mkdir(exist_ok=True)
WEATHER=["tmean","prec","rh","ssd","wind"]; SPORTS=sv.SPORTS
# log outcomes report percent differences; level ratios report absolute unit change.
GEO={"distance_km":"log","duration_min":"log","elapsed_speed_kmh":"log","extent_km":"log","gyration_km":"log","extent_ratio":"level","gyration_ratio":"level","hull_ratio":"level","endpoint_ratio":"level","near_return":"level"}
PACE={"speed_cv":"level","low_speed_fraction":"level"}
PRIMARY=["extent_ratio","gyration_ratio","hull_ratio","endpoint_ratio","near_return","speed_cv","low_speed_fraction"]
ROWS=[]; TEST=[]; BOOT=[]; AUDIT=[]; ERR=[]; DECOMP=[]
def flush():
    for name,items in [("effects",ROWS),("contrasts",TEST),("bootstrap",BOOT),("model_audit",AUDIT),("decomposition",DECOMP)]:
        d=pd.DataFrame(items)
        if not d.empty and "p" in d:
            for _,ix in d.groupby("spec").groups.items():
                d.loc[ix,"q_bh"]=multipletests(d.loc[ix,"p"],method="fdr_bh")[1]
        if name=="bootstrap" and not d.empty:
            for _,ix in d.groupby("spec").groups.items():
                for v in ["p_wild_t","p_wild_score"]: d.loc[ix,v+"_q"]=multipletests(d.loc[ix,v],method="fdr_bh")[1]
        d.to_csv(OUT/(name+".csv"),index=False)
    (OUT/"errors.json").write_text(json.dumps(ERR,indent=2,default=str))
def fit(q,y,X,kind,mode,pooled=False):
    F=sv.fe(q,mode if mode=="strict" else "main",pooled)
    if mode=="route": F=F.assign(route=q.route_group)
    Y=np.log(q[y]) if kind=="log" else q[y]
    m=AbsorbingLS(Y,X,absorb=F.astype("category"),drop_absorbed=False).fit(method="hdfe",cov_type="clustered",clusters=pd.factorize(q.city)[0],debiased=True)
    return m
def estimate(m,c,g,kind):
    v=pd.Series(c).reindex(m.params.index,fill_value=0).to_numpy()
    b=float(v@m.params); se=float(np.sqrt(v@m.cov@v))
    if not np.isfinite(se) or se<=0: raise ValueError("invalid standard error")
    k=t.ppf(.975,g-1)
    conv=(lambda z:float(100*np.expm1(z))) if kind=="log" else float
    return dict(beta=b,se=se,effect=conv(b),ci_low=conv(b-k*se),ci_high=conv(b+k*se),p=float(2*t.sf(abs(b/se),g-1)),effect_unit="percent" if kind=="log" else "absolute_ratio")
def subset(q,y,kind):
    ok=np.isfinite(q[y])
    if kind=="log": ok &= q[y]>0
    return q.loc[ok].copy()
def run(q,y,kind,s,tag,mode="main",boot=False,variables=WEATHER):
    q=subset(q,y,kind); a=sv.meta(q,tag,s,y) if len(q) else dict(spec=tag,sport=s,outcome=y,n=0,cities=0)
    if len(q)<300 or q.city.nunique()<15:
        AUDIT.append(dict(**a,status="insufficient"));return
    try:
        X=sv.design(q,variables);m=fit(q,y,X,kind,mode)
        for v in variables: ROWS.append(dict(**a,variable=v,**estimate(m,{v:1},a["cities"],kind)))
        AUDIT.append(dict(**a,status="ok"))
        if boot:
            # Same transformed outcome and FE as primary model.
            z=q.copy();z["_boot_y"]=q[y] if kind=="log" else np.exp(q[y])
            for v in ["prec","tmean"]: BOOT.append(dict(**a,variable=v,**sv.wild_score(z,"_boot_y",X,{v:1})))
        return m
    except Exception as e: ERR.append(dict(**a,error=str(e)[:500]))
def pooled(q,y,kind,tag):
    q=subset(q,y,kind)
    if q.city.nunique()<15 or q.groupby("sport").size().reindex(SPORTS,fill_value=0).min()<300:
        AUDIT.append(dict(spec=tag,sport="all",outcome=y,n=len(q),status="insufficient"));return
    a=sv.meta(q,tag,"all",y)
    try:
        x=sv.design(q,WEATHER);X=pd.DataFrame({s+":"+v:x[v]*(q.sport==s) for s in SPORTS for v in WEATHER},index=q.index)
        m=fit(q,y,X,kind,"main",True);g=a["cities"]
        for v in WEATHER:
            C=np.zeros((3,len(X.columns)))
            for i,s in enumerate(SPORTS[:3]):
                C[i,X.columns.get_loc("mountaineering:"+v)]=1;C[i,X.columns.get_loc(s+":"+v)]=-1
            b=C@m.params.to_numpy();V=C@m.cov.to_numpy()@C.T
            stat=float(b@np.linalg.solve(V,b)/3)
            TEST.append(dict(**a,variable=v,F=stat,df1=3,df2=g-1,p=float(f.sf(stat,3,g-1))))
            for s in SPORTS[:3]: ROWS.append(dict(**{**a,"spec":tag+"_pairwise"},variable=v,comparison=s,**estimate(m,{"mountaineering:"+v:1,s+":"+v:-1},g,kind)))
        AUDIT.append(dict(**a,status="ok"))
    except Exception as e: ERR.append(dict(**a,error=str(e)[:500]))
def prepare():
    sv.OUT=OUT
    q=sv.prepare()
    assert "feature_error" in q
    audit=[]
    metrics=list(GEO)+list(PACE)+["gps_points","raw_points","segments","median_gap_s","max_gap_s","window_coverage","observed_fraction","projection_error","elevation_fraction","raw_ascent_m"]
    for (s,c),z in q.groupby(["sport","complete7"]):
        for v in metrics:
            x=z[v].dropna(); vals=x.quantile([0,.01,.25,.5,.75,.99,1]).tolist() if len(x) else [None]*7
            audit.append(dict(sport=s,weather_complete=bool(c),metric=v,n=len(z),valid=len(x),minimum=vals[0],p01=vals[1],p25=vals[2],median=vals[3],p75=vals[4],p99=vals[5],maximum=vals[6]))
    pd.DataFrame(audit).to_csv(OUT/"feature_quality.csv",index=False)
    d=q[q.complete7].copy()
    z=d[(d.feature_error==False)&(d.projection_error<=.01)&(d.segments==1)&(d.gps_points>=10)].copy()
    # Use one single-segment geometry sample for all spatial outcomes.
    z=z.dropna(subset=list(GEO))
    if len(z)<1000: raise ValueError("too few eligible single-segment routes")
    # Fine spatial accuracy cannot be assumed for large sampling gaps.
    z["route_group"]=z.city+"_"+z.sport+"_"+z.route_key.fillna("")
    h=z[z.route_key.notna()].copy()
    counts=h.groupby("route_group").agg(n=("city","size"),days=("date","nunique"),rain_min=("prec","min"),rain_max=("prec","max"),len_min=("distance_km","min"),len_max=("distance_km","max"))
    # Conservative coarse fingerprint matches: >=3 days, length within 20%, rain variation.
    keep=counts[(counts.n>=3)&(counts.days>=3)&(counts.len_max<=1.2*counts.len_min)&(counts.rain_max>counts.rain_min)].index
    h=h[h.route_group.isin(keep)].copy()
    h.groupby("sport").agg(n=("city","size"),routes=("route_group","nunique"),cities=("city","nunique")).to_csv(OUT/"repeated_route_support.csv")
    (OUT/"summary.json").write_text(json.dumps(dict(eligible_years=len(q),complete7=len(d),geometry_n=len(z),temporal_n=int(z[list(PACE)].notna().all(axis=1).sum()),repeated_route_n=len(h),feature_errors=int(d.feature_error.fillna(True).sum()),primary_shape_outcomes=PRIMARY,note="Same uploaded route population only; coarse repeated route fingerprints, not individual identities; speed is elapsed route speed or 30s GPS-window variability; daily weather at track median coordinate."),indent=2))
    return z,h
def main():
    z,h=prepare()
    for s,q in z.groupby("sport"):
        for y,kind in {**GEO,**PACE}.items():
            primary=y in PRIMARY
            tag="primary_trajectory" if primary else "absolute_geometry"
            run(q,y,kind,s,tag,boot=primary and y in ["extent_ratio","gyration_ratio","speed_cv","low_speed_fraction"])
            if primary:
                run(q,y,kind,s,"strict_city_yearmonth",mode="strict")
                run(q[~q.year.between(2020,2022)],y,kind,s,"exclude_pandemic")
                run(q[(q.median_gap_s<=10)&(q.max_gap_s<=60)],y,kind,s,"dense_sampling")
                for v in ["tmax","tmin"]:run(q,y,kind,s,"alternative_"+v,variables=[v]+WEATHER[1:])
            if y in ["elapsed_speed_kmh","speed_cv","low_speed_fraction","duration_min","distance_km"]:
                run(h[h.sport==s],y,kind,s,"repeated_route",mode="route")
        # Exact log distance = log elapsed duration + log elapsed speed - log 60.
        # Identical sample, design, weights and FE allow coefficient decomposition.
        X=sv.design(q,WEATHER)
        try:
            md=fit(q,"distance_km",X,"log","main"); mt=fit(q,"duration_min",X,"log","main");ms=fit(q,"elapsed_speed_kmh",X,"log","main")
            for v in WEATHER:
                b=md.params[v];c=mt.params[v];e=ms.params[v]
                DECOMP.append(dict(sport=s,variable=v,n=len(q),distance_beta=b,duration_beta=c,speed_beta=e,identity_residual=b-c-e,**{"speed_"+k:a for k,a in estimate(ms,{v:1},q.city.nunique(),"log").items()}))
            if max(abs(md.params-mt.params-ms.params))>1e-7:raise ValueError("decomposition identity failed")
        except Exception as e:ERR.append(dict(spec="decomposition",sport=s,error=str(e)))
        flush()
    for y in PRIMARY: pooled(z,y,({**GEO,**PACE})[y],"primary_heterogeneity")
    flush()
    if ERR: raise RuntimeError("Some models failed; see errors.json")
if __name__=="__main__": main()
