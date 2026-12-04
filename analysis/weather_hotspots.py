"""Weather-stratified route-occupancy maps. Exploratory, aggregate only.
Existing eligibility and deduplication are retained. Never export raw coordinates,
dates, individual routes or route fingerprints. Cells are 2 km equal-area.
"""
import os, json, multiprocessing as mp
from pathlib import Path
from collections import defaultdict, Counter
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from pyproj import Transformer
import national_analysis as na
import staged_analysis as st

CELL=2000
PROJ=Transformer.from_crs(4326,6933,always_xy=True)
INV=Transformer.from_crs(6933,4326,always_xy=True)
ORIGINAL=na.parse
OUT=Path("weather_hotspots"); OUT.mkdir(exist_ok=True)
def parse(raw,sport):
    row,reason=ORIGINAL(raw,sport)
    if row is None: return row,reason
    pts=[]
    for p in ET.fromstring(raw).findall(".//{*}trkpt"):
        try:
            ts=p.findtext("{*}time")
            if not ts: continue
            import datetime
            if datetime.datetime.fromisoformat(ts.replace("Z","+00:00")).tzinfo is None: continue
            lat,lon=float(p.attrib["lat"]),float(p.attrib["lon"])
            if 18<=lat<=54 and 72<=lon<=136: pts.append((lon,lat))
        except (ValueError,KeyError): continue
    if not pts: return None,"no_mappable_points"
    x,y=PROJ.transform(*np.asarray(pts).T)
    cells=np.unique(np.floor(np.column_stack([x,y])/CELL).astype(np.int32),axis=0)
    row["cells"]=[tuple(map(int,z)) for z in cells]
    return row,None

def aggregate(q):
    # Same city/sport/year/month distribution in both weather strata.
    # Retain strata with at least five tracks per group; min count sets common weights.
    counts=q.groupby(["year","month","group"]).size().unstack(fill_value=0).reindex(columns=[0,1],fill_value=0)
    counts=counts[(counts[0]>=5)&(counts[1]>=5)]
    if counts.empty:return None
    z=q.merge(counts.assign(common=counts.min(axis=1)).reset_index(),on=["year","month"])
    z["weight"]=z.common/np.where(z.group==0,z[0],z[1])
    den=z.groupby("group").weight.sum().to_dict()
    n=z.groupby("group").size().to_dict()
    days=z.groupby("group").date.nunique().to_dict()
    if min(n.values())<50 or min(days.values())<10:return None
    mass=[defaultdict(float),defaultdict(float)]
    raw=[Counter(),Counter()]
    dates=[defaultdict(set),defaultdict(set)]
    for r in z.itertuples():
        g=int(r.group)
        for cell in r.cells:
            mass[g][cell]+=r.weight
            raw[g][cell]+=1
            dates[g][cell].add(r.date)
    # Compare only cells with >=10 trajectories and >=5 dates IN EACH group.
    eligible=sorted(set(raw[0])&set(raw[1]))
    rows=[]
    for x,y in eligible:
        k=(x,y)
        if min(raw[0][k],raw[1][k])<10 or min(len(dates[0][k]),len(dates[1][k]))<5: continue
        p0=mass[0][k]/den[0];p1=mass[1][k]/den[1]
        rows.append(dict(grid_x=x,grid_y=y,p0=p0,p1=p1,difference_pp=100*(p1-p0),count0=raw[0][k],count1=raw[1][k]))
    return dict(n0=int(n[0]),n1=int(n[1]),days0=int(days[0]),days1=int(days[1]),strata=len(counts),common_weight=float(den[0]),cells=len(rows),data=rows)

def classify(df,mode):
    z=df.copy()
    if mode=="rain":
        z["group"]=np.where(z.prec<.1,0,np.where(z.prec>=5,1,-1))
    else:
        # Quantiles of recorded activity weather, not climate percentiles.
        g=z.groupby(["city","month"]).tmean
        lo=g.transform("quantile",q=.25);hi=g.transform("quantile",q=.75)
        z["group"]=np.where((z.tmean<=lo)&(lo<hi),0,np.where((z.tmean>=hi)&(lo<hi),1,-1))
    return z[z.group>=0].copy()

def plot(rows,meta,mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    from matplotlib.colors import Normalize,TwoSlopeNorm
    from matplotlib.ticker import MaxNLocator
    z=pd.DataFrame(rows); x0=z.grid_x.min();y0=z.grid_y.min()
    x=(z.grid_x-x0)*2;y=(z.grid_y-y0)*2
    fig,axs=plt.subplots(1,3,figsize=(10.8,4.3),layout="constrained")
    titles=["Dry (<0.1 mm)","Rain (>=5 mm)","Rain minus dry"] if mode=="rain" else ["Lower temperature quartile","Upper temperature quartile","Upper minus lower"]
    mx=100*max(z.p0.max(),z.p1.max());md=max(1e-6,abs(z.difference_pp).max())
    for i,ax in enumerate(axs):
        patches=[Rectangle((xx,yy),2,2) for xx,yy in zip(x,y)]
        val=100*z[["p0","p1"][i]].to_numpy() if i<2 else z.difference_pp.to_numpy()
        pc=PatchCollection(patches,cmap="viridis" if i<2 else "RdBu_r",norm=Normalize(0,mx) if i<2 else TwoSlopeNorm(0,-md,md),edgecolor="none")
        pc.set_array(val);ax.add_collection(pc)
        ax.set_xlim(-1,x.max()+3);ax.set_ylim(-1,y.max()+3);ax.set_aspect("equal")
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel("Easting offset (km)");ax.set_ylabel("Northing offset (km)" if i==0 else "")
        ax.set_title(chr(97+i)+"  "+titles[i],loc="left",fontsize=10)
        ax.set_facecolor("#f2f3f4");ax.grid(color="white",linewidth=.6)
        ax.set_axisbelow(True)
        fig.colorbar(pc,ax=ax,orientation="horizontal",shrink=.9,label="Weighted tracks visiting cell (%)" if i<2 else "Difference (percentage points)")
    fig.suptitle(f"{meta['city']} archive | {meta['sport']} | {meta['n0']:,} vs {meta['n1']:,} tracks\n2 km equal-area grid; common year-month composition; shared supported cells only",fontsize=12)
    name=OUT/f"{mode}_{meta['city']}_{meta['sport']}"
    fig.savefig(str(name)+".png",dpi=300);fig.savefig(str(name)+".svg");plt.close(fig)

def main():
    q=pd.read_pickle(st.PRIVATE/"base.pkl")
    q=q[q.year.between(2016,2024)].copy()
    expected=65722
    audit={"eligible_tracks":len(q)}
    for v in ("prec","tmean"):
        q[v]=pd.read_pickle(st.PRIVATE/(v+".pkl"))[v]
        audit[v+"_matched"]=int(q[v].notna().sum())
    q=q.dropna(subset=["prec","tmean"])
    audit["complete_two"]=len(q)
    (OUT/"coverage.json").write_text(json.dumps(audit,indent=2))
    if len(q)!=expected:raise RuntimeError("Two-weather coverage differs from reference; inspect audit before mapping")
    records=[]; outputs=[]
    for mode in ["rain","temperature"]:
        for (city,sport),z in classify(q,mode).groupby(["city","sport"]):
            a=aggregate(z)
            if not a: continue
            rows=a.pop("data")
            m=dict(mode=mode,city=city,sport=sport,**a)
            records.append(m)
            if a["cells"]>=5:outputs.append((m,rows))
    pd.DataFrame(records).to_csv(OUT/"support.csv",index=False)
    # Choose by common support, not apparent effect or significance. Up to two city/sport panels per mode.
    for mode in ["rain","temperature"]:
        chosen=sorted([p for p in outputs if p[0]["mode"]==mode],key=lambda p:(-p[0]["common_weight"],p[0]["city"],p[0]["sport"]))[:2]
        for m,rows in chosen:
            pd.DataFrame(rows).to_csv(OUT/f"{mode}_{m['city']}_{m['sport']}_cells.csv",index=False)
            plot(rows,m,mode)
    (OUT/"README.txt").write_text("Descriptive observed GPS-point occupancy, not route interpolation or population participation. Each track counted at most once per cell. Weather at route median coordinate and day. Within archive/sport, matched year-month strata weighted by smaller group count. Gray cells include absent and suppressed cells; cannot infer zero use. No individual route or identity export. Weather quantiles refer to recorded activities, not local climatological daily quantiles. Maps selected by common support, not effect size. No causal or cell-level significance claims. Coordinates in equal-area grid EPSG:6933; cell index times 2000 m gives lower-left. No basemap supplied.")
    if not outputs:raise RuntimeError("No adequately supported hotspot maps; support audit retained")

if __name__=="__main__":
    import sys
    if sys.argv[1]=="tracks":
        mp.set_start_method("fork",force=True)
        na.parse=parse
        os.environ.pop("SPORTS_TRAJECTORY_FEATURES",None)
        (st.PUBLIC/"tracks").mkdir(exist_ok=True)
        st.tracks()
    elif sys.argv[1]=="maps":main()
    else:raise ValueError(sys.argv[1])
