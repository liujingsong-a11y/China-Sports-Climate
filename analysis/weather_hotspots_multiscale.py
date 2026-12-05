"""Independent map-resolution study using actual GPS samples.
No individual tracks or route coordinates are uploaded; only supported cells.
"""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import weather_hotspots as h
import staged_analysis as st
import national_analysis as na

OUT=Path("multiscale_maps"); OUT.mkdir(exist_ok=True)
CITIES=("Nanning","Nanjing")
RES=(250,500,1000,2000)
def tracks():
    # Restrict the re-extraction to the two preselected archive cities.
    pairs=[(c,e) for c,e in zip(na.CITIES,na.EXPECTED) if c in CITIES]
    assert len(pairs)==2
    na.CITIES=[c for c,e in pairs]; na.EXPECTED=[e for c,e in pairs]
    h.CELL=250
    h.mp.set_start_method("fork",force=True)
    na.parse=h.parse
    os.environ.pop("SPORTS_TRAJECTORY_FEATURES",None)
    st.tracks()

def maps():
    q=pd.read_pickle(st.PRIVATE/"base.pkl")
    q=q[q.year.between(2016,2024)].copy()
    audit={"eligible":len(q),"cities":sorted(q.city.unique().tolist())}
    for v in ("prec","tmean"):
        q[v]=pd.read_pickle(st.PRIVATE/(v+".pkl"))[v]
        audit[v+"_matched"]=int(q[v].notna().sum())
    q=q.dropna(subset=["prec","tmean"])
    audit["complete_two"]=len(q)
    (OUT/"coverage.json").write_text(json.dumps(audit,indent=2))
    if len(q)!=audit["eligible"]:raise RuntimeError("Incomplete weather match; do not compare maps")
    results=[]
    for m in RES:
        q["cells_res"]=q.cells.map(lambda a:sorted(set((x//(m//250),y//(m//250)) for x,y in a)))
        for mode in ("rain","temperature"):
            z=h.classify(q,mode)
            for city in CITIES:
                d=z[(z.city==city)&(z.sport=="cycling")].drop(columns="cells").rename(columns={"cells_res":"cells"})
                a=h.aggregate(d)
                if a is None:
                    results.append(dict(resolution_m=m,mode=mode,city=city,cells=0,status="insufficient_group_support"))
                    continue
                rows=a.pop("data")
                results.append(dict(resolution_m=m,mode=mode,city=city,**a,status="ok"))
                if rows:pd.DataFrame(rows).to_csv(OUT/f"{mode}_{city}_{m}_cells.csv",index=False)
        q.drop(columns="cells_res",inplace=True)
    pd.DataFrame(results).to_csv(OUT/"support.csv",index=False)
    # No fine-grid export is interpreted as zero occupancy.
    (OUT/"README.txt").write_text("Observed GPS sample occupancy only. Identical year-month weights and group thresholds at all resolutions. Each displayed cell requires >=10 distinct tracks and >=5 dates in EACH weather group. No inference of zero use for suppressed or absent cells. Temperature quartiles are computed within city and month among recorded activities. Source archive membership, not administrative boundaries. 250 m equal-area EPSG:6933 base cells; integer aggregation to coarser grids. Compare 2000 m results with prior archived outputs before interpreting finer results.")

if __name__=="__main__":
    if sys.argv[1]=="tracks":tracks()
    elif sys.argv[1]=="maps":maps()
    else:raise ValueError(sys.argv[1])
