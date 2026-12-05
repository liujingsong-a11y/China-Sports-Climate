"""All-city/all-sport spatial support and distribution diagnostics.
Exploratory conditional occupancy, not participation or personal route changes.
Public artifact contains aggregate summaries only; no cells, raw points, dates,
route identifiers, map tiles, coordinates, or geographic figures.
"""
import os, sys, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
import weather_hotspots as h
import staged_analysis as st
import national_analysis as na

OUT=Path("sport_spatial_summary"); OUT.mkdir(exist_ok=True)
SPORTS=("running","cycling","hiking","mountaineering")
RES=(250,500,1000,2000)
EXPECTED_ELIGIBLE=65725
EXPECTED=65722
EXPECTED_SPORT_COUNTS={'running':22315,'cycling':20521,'hiking':10936,'mountaineering':11950}

def tracks():
    h.CELL=250
    h.mp.set_start_method("fork",force=True)
    na.parse=h.parse
    os.environ.pop("SPORTS_TRAJECTORY_FEATURES",None)
    (st.PUBLIC/"tracks").mkdir(exist_ok=True)
    st.tracks()

def gini(x):
    x=np.sort(np.asarray(x,dtype=float))
    n=len(x)
    return float((2*np.arange(1,n+1)-n-1)@x/(n*x.sum())) if n and x.sum()>0 else np.nan

def diagnostics(p0,p1,xy):
    p0=np.asarray(p0,float);p1=np.asarray(p1,float)
    if min(p0.sum(),p1.sum())<=0:return None
    a=p0/p0.sum(); b=p1/p1.sum()
    c0=a@xy;c1=b@xy
    r0=np.sqrt(a@np.sum((xy-c0)**2,axis=1))
    r1=np.sqrt(b@np.sum((xy-c1)**2,axis=1))
    # Common empirical upper-quartile threshold across the two conditions;
    # tied values are retained; an empty union is undefined.
    t=np.quantile(np.r_[p0,p1],.75)
    k0=p0>=t;k1=p1>=t
    return dict(gini0=gini(p0),gini1=gini(p1),gini_delta=gini(p1)-gini(p0),
                tv_normalized=float(.5*np.abs(a-b).sum()),
                hotspot_jaccard=float((k0&k1).sum()/(k0|k1).sum()),
                centroid_shift_km=float(np.linalg.norm(c1-c0)/1000),
                rms0_km=float(r0/1000),rms1_km=float(r1/1000),
                rms_delta_km=float((r1-r0)/1000),
                mean_delta_pp=float(100*np.mean(p1-p0)),
                mean_abs_delta_pp=float(100*np.mean(np.abs(p1-p0))),
                occupied_cell_sum0=float(p0.sum()),occupied_cell_sum1=float(p1.sum()))

def local_xy(rows,m):
    x=np.array([r["grid_x"]+.5 for r in rows])*m
    y=np.array([r["grid_y"]+.5 for r in rows])*m
    lon,lat=h.INV.transform(x,y)
    proj=CRS.from_proj4(f"+proj=aeqd +lat_0={np.mean(lat)} +lon_0={np.mean(lon)} +datum=WGS84 +units=m +no_defs")
    xx,yy=Transformer.from_crs(4326,proj,always_xy=True).transform(lon,lat)
    return np.column_stack([xx,yy])

def bootstrap(q,rows,xy,seed,B=999):
    """Joint date-block resampling within year-month; fixed observed cell support.
    Recompute both strata's sample counts and common weights on each draw.
    Intervals conditional on selected cells, not selection-adjusted tests."""
    key={(r["grid_x"],r["grid_y"]):i for i,r in enumerate(rows)}
    ncell=len(rows); blocks=[]
    for _,z in q.groupby(["year","month"],sort=True):
        cnt=z.groupby("group").size().reindex([0,1],fill_value=0)
        if cnt.min()<5:continue
        dates=sorted(z.date.unique()); di={pd.Timestamp(d):i for i,d in enumerate(dates)}
        n=np.zeros((len(dates),2)); a=np.zeros((len(dates),2,ncell))
        for r in z.itertuples():
            j=di[pd.Timestamp(r.date)];g=int(r.group);n[j,g]+=1
            for c in r.cells:
                k=key.get(c)
                if k is not None:a[j,g,k]+=1
        blocks.append((n,a))
    rng=np.random.default_rng(seed)
    mass=np.zeros((B,2,ncell)); den=np.zeros(B)
    for n,a in blocks:
        d=len(n)
        w=rng.multinomial(d,np.full(d,1/d),size=B)
        count=w@n; common=count.min(axis=1);den+=common
        raw=(w@a.reshape(d,-1)).reshape(B,2,ncell)
        ratio=np.divide(common[:,None],count,out=np.zeros_like(count),where=count>0)
        mass+=raw*ratio[:,:,None]
    vals=defaultdict(list)
    for i in range(B):
        if den[i]<=0:continue
        r=diagnostics(mass[i,0]/den[i],mass[i,1]/den[i],xy)
        if r is None:continue
        for k in ("gini_delta","rms_delta_km","mean_delta_pp","tv_normalized","centroid_shift_km","hotspot_jaccard"):
            vals[k].append(r[k])
    out={"bootstrap_valid":len(vals["gini_delta"]),"bootstrap_attempted":B}
    if out["bootstrap_valid"]>=.95*B:
        for k,a in vals.items():
            lo,hi=np.quantile(a,[.025,.975]);out[k+"_lo"]=float(lo);out[k+"_hi"]=float(hi)
    return out

def maps():
    q=pd.read_pickle(st.PRIVATE/"base.pkl")
    q=q[q.year.between(2016,2024)].copy()
    audit={"eligible":len(q),"cities":int(q.city.nunique())}
    for v in ("prec","tmean"):
        q[v]=pd.read_pickle(st.PRIVATE/(v+".pkl"))[v]
        audit[v+"_matched"]=int(q[v].notna().sum())
    q=q.dropna(subset=["prec","tmean"])
    audit["complete_two"]=len(q)
    audit["source_sport_counts"]=q.sport.value_counts().to_dict()
    q["sport"]=q.sport.replace({"mountain_biking":"cycling","road_cycling":"cycling"})
    audit["sport_counts"]=q.sport.value_counts().to_dict()
    (OUT/"coverage.json").write_text(json.dumps(audit,indent=2))
    print("Coverage audit:",audit,flush=True)
    if len(q)!=EXPECTED or audit["cities"]!=30 or audit["eligible"]!=EXPECTED_ELIGIBLE or audit["sport_counts"]!=EXPECTED_SPORT_COUNTS:
        raise RuntimeError("Reference sample not replicated; inspect coverage before inference")
    records=[]; estimates=[]
    for mode in ("rain","temperature"):
        z=h.classify(q,mode)
        for (city,sport),grp in q.groupby(["city","sport"],sort=True):
            source=z[(z.city==city)&(z.sport==sport)]
            for m in RES:
                d=source.copy()
                d["cells"]=d.cells.map(lambda a:sorted(set((x//(m//250),y//(m//250)) for x,y in a)))
                a=h.aggregate(d)
                meta=dict(city=city,sport=sport,mode=mode,resolution_m=m,source_n=len(grp),
                          weather_n0=int((source.group==0).sum()),weather_n1=int((source.group==1).sum()))
                if a is None:
                    records.append(dict(**meta,status="insufficient_group_support",cells=0));continue
                rows=a.pop("data")
                records.append(dict(**meta,**a,status="ok" if len(rows)>=5 else "insufficient_cell_support"))
                if len(rows)<5:continue
                p0=np.array([r["p0"] for r in rows]);p1=np.array([r["p1"] for r in rows])
                xy=local_xy(rows,m)
                e=diagnostics(p0,p1,xy)
                assert e is not None and np.allclose([r["difference_pp"] for r in rows],100*(p1-p0))
                seed=20261206+len(estimates)
                # Bootstrap all qualifying cases at primary 250m and coarser 2km;
                # 500m and 1km point estimates remain scale sensitivity checks.
                b=bootstrap(d,rows,xy,seed) if m in (250,2000) else {}
                estimates.append(dict(**meta,**a,**e,**b,positive_cells=int((p1>p0).sum()),
                         negative_cells=int((p1<p0).sum()),equal_cells=int((p1==p0).sum()),
                         min_delta_pp=float(100*(p1-p0).min()),max_delta_pp=float(100*(p1-p0).max())))
            pd.DataFrame(records).to_csv(OUT/"support.csv",index=False)
            pd.DataFrame(estimates).to_csv(OUT/"diagnostics.csv",index=False)
            print(mode,city,sport,"screened",flush=True)
    pd.DataFrame(records).to_csv(OUT/"support.csv",index=False)
    pd.DataFrame(estimates).to_csv(OUT/"diagnostics.csv",index=False)
    (OUT/"README.txt").write_text(
       "All four sports and 30 archive cities screened. Road cycling and mountain biking pooled into cycling; sample checked against reference sport counts. Same weather strata, common year-month weights, "
       "minimum 10 tracks and 5 dates per group per cell as previous analysis. At least 5 shared supported cells for diagnostic reporting. "
       "Metrics apply only to shared supported cells; Gini is not participation inequality, TV normalizes cell occupancy mass, "
       "Jaccard compares cells above a pooled upper quartile, local AEQD distances are based on weighted cell centres. "
       "999 date-block bootstrap draws within year-month, jointly resampling dates in both groups and recalculating weights; "
       "percentile intervals conditional on observed support and not corrected hypothesis tests. No inference of zero activity "
       "outside support, no personal trajectories, no exact locations or third-party basemap tiles published. "
       "Map release requires separate GPS data rights and applicable map review. Analysis is observational.")

def test():
    rows=[dict(grid_x=5221+i,grid_y=1419,p0=.1,p1=.1) for i in range(5)]
    xy=local_xy(rows,2000)
    x=np.arange(1.,6.)
    e=diagnostics(x,x,xy)
    assert abs(e["gini_delta"])<1e-12 and e["tv_normalized"]==0 and e["hotspot_jaccard"]==1
    assert e["centroid_shift_km"]==0 and e["rms_delta_km"]==0
    dates=pd.date_range("2020-01-01",periods=10)
    q=pd.DataFrame([dict(date=d,year=2020,month=1,group=g,cells=[(r["grid_x"],r["grid_y"]) for r in rows]) for d in dates for g in (0,1)])
    b=bootstrap(q,rows,xy,7,B=99)
    assert b["bootstrap_valid"]==99 and abs(b["gini_delta_lo"])<1e-12 and abs(b["gini_delta_hi"])<1e-12
    print("Synthetic diagnostic and joint date-block bootstrap tests passed")

if __name__=="__main__":
    {"tracks":tracks,"maps":maps,"test":test}[sys.argv[1]]()
