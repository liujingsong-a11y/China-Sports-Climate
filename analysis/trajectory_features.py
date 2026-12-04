"""Trajectory geometry and observed temporal dynamics. Private per-route features.
Uses historical eligibility unchanged; no public coordinates, dates or route signatures.
"""
import datetime as dt
import hashlib
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull, QhullError
import national_analysis as na

def features(raw, row):
    root=ET.fromstring(raw)
    segs=[]; elev=[]; raw_n=0
    for seg in root.findall(".//{*}trkseg"):
        p=[]
        for node in seg.findall("{*}trkpt"):
            raw_n+=1
            try:
                stamp=dt.datetime.fromisoformat(node.findtext("{*}time").replace("Z","+00:00"))
                lat,lon=float(node.attrib["lat"]),float(node.attrib["lon"])
                if stamp.tzinfo is None or not (18<=lat<=54 and 72<=lon<=136): continue
            except (AttributeError,ValueError,KeyError): continue
            try: h=float(node.findtext("{*}ele"))
            except (TypeError,ValueError): h=np.nan
            p.append((lat,lon,stamp.timestamp(),h))
        if p: segs.append(np.asarray(p,float))
    a=np.concatenate(segs); origin=a[0,:2]
    # Local equirectangular geometry; audit approximation versus haversine.
    def xy(v):
        return np.column_stack([(v[:,1]-origin[1])*111.195*np.cos(np.radians(origin[0])),(v[:,0]-origin[0])*111.195])
    total=row["distance_km"]; dur=row["duration_min"]*60
    dists=[]; secs=[]; samples=[]; geom=[]; tspeeds=[]; tweights=[]
    length=0.; observed=0.; elev_gain=0.; elev_valid=0.; elev_total=0.
    maxradius=float(na.distance(np.repeat(origin[None,:],len(a),axis=0),a[:,:2]).max())
    for p in segs:
        if len(p)<2: continue
        d=na.distance(p[:-1,:2],p[1:,:2]); sec=np.diff(p[:,2]); x=xy(p)
        dists.extend(d); secs.extend(sec); length+=np.linalg.norm(np.diff(x,axis=0),axis=1).sum()
        # Arc-length weighted geometry, with uniform 25m sampling within each segment.
        arc=np.r_[0,np.cumsum(d)]; keep=np.r_[True,np.diff(arc)>1e-8]
        if arc[-1]>0:
            m=max(2,min(10000,int(np.ceil(arc[-1]/.025))+1))
            grid=np.linspace(0,arc[-1],m)
            z=np.column_stack([np.interp(grid,arc[keep],x[keep,k]) for k in (0,1)])
            w=np.full(m,arc[-1]/(m-1)); w[[0,-1]]*=.5
            geom.append(z); samples.append(w)
        # Fixed 30s nonoverlapping windows, split on invalid or >30s GPS gaps.
        good=(sec>0)&(sec<=30)
        edges=np.flatnonzero(np.diff(np.r_[False,good,False]))
        for l,r in edges.reshape(-1,2):
            tt=p[l:r+1,2]; dd=np.r_[0,np.cumsum(d[l:r])]
            observed+=tt[-1]-tt[0]
            if tt[-1]-tt[0]<30: continue
            grid=tt[0]+30*np.arange(int((tt[-1]-tt[0])//30)+1)
            speeds=np.diff(np.interp(grid,tt,dd))*120
            tspeeds.extend(speeds); tweights.extend(np.full(len(speeds),30.))
        hv=np.isfinite(p[:,3]); eh=hv[:-1]&hv[1:]&(sec>0)&(sec<=30)
        elev_valid+=int(eh.sum()); elev_total+=len(sec)
        elev_gain+=np.maximum(0,np.diff(p[:,3])[eh]).sum()
    x=xy(a); z=np.concatenate(geom); w=np.concatenate(samples)
    centroid=np.average(z,axis=0,weights=w)
    gyr=float(np.sqrt(np.average(np.sum((z-centroid)**2,axis=1),weights=w)))
    try: area=float(ConvexHull(x).volume)
    except QhullError: area=0.
    end=float(na.distance(a[:1,:2],a[-1:,:2])[0])
    positive=np.array(secs); positive=positive[positive>0]
    speed=np.asarray(tspeeds); windows=len(speed); cov=windows*30/dur
    # Distance normalization removes mechanical route-size scaling; not causal adjustment.
    # No speed/stop extrapolation to unobserved intervals.
    result=dict(gps_points=len(a),raw_points=raw_n,segments=len(segs),median_gap_s=float(np.median(positive)) if len(positive) else np.nan,
       max_gap_s=float(positive.max()) if len(positive) else np.nan,window_coverage=cov,observed_fraction=observed/dur,
       projection_error=abs(length-total)/total,extent_km=maxradius,gyration_km=gyr,hull_km2=area,extent_ratio=maxradius/total,
       gyration_ratio=gyr/total,hull_ratio=area/total**2,endpoint_ratio=end/total,
       near_return=float(end<=min(.2,.1*total)),elapsed_speed_kmh=total/(dur/3600),
       speed_cv=float(speed.std()/speed.mean()) if windows>=10 and cov>=.8 and speed.mean()>0 else np.nan,
       low_speed_fraction=float((speed<1).mean()) if windows>=10 and cov>=.8 else np.nan,
       elevation_fraction=float(np.isfinite(a[:,3]).mean()),raw_ascent_m=elev_gain if elev_total and elev_valid/elev_total>=.95 else np.nan)
    # Private route fingerprint: single segment, 16 arc-length anchors on a 250m
    # absolute grid, direction invariant. Conservative coarse matching, not DTW.
    result["route_key"]=None
    if len(segs)==1 and result["projection_error"]<=.01:
        p=segs[0]; d=na.distance(p[:-1,:2],p[1:,:2]); arc=np.r_[0,np.cumsum(d)]; keep=np.r_[True,np.diff(arc)>1e-8]
        grid=np.linspace(0,arc[-1],16)
        anchors=np.column_stack([np.interp(grid,arc[keep],p[keep,k]) for k in (0,1)])
        cells=np.round(anchors/.0025).astype(np.int32)
        key=min(cells.tobytes(),cells[::-1].tobytes())
        result["route_key"]=hashlib.sha256(key).hexdigest()
    return result

def parse(raw,sport):
    row,reason=na.parse(raw,sport)
    if row is None: return row,reason
    try: row.update(features(raw,row));row["feature_error"]=False
    except (ValueError,IndexError,ArithmeticError,RuntimeError) as e: row["feature_error"]=True
    return row,reason

def selftest():
    from datetime import datetime,timedelta,timezone
    start=datetime(2020,1,1,tzinfo=timezone.utc)
    def make(gap=5):
        points=[]
        for i in range(121):
            t=(start+timedelta(seconds=i*gap)).isoformat()
            points.append(f'<trkpt lat="35" lon="{110+i*.0001}"><ele>{100+i*.1}</ele><time>{t}</time></trkpt>')
        return ("<gpx><trk><trkseg>"+"".join(points)+"</trkseg></trk></gpx>").encode()
    a,why=parse(make(),"running")
    assert a and not a["feature_error"],why
    assert .99<a["extent_ratio"]<1.01 and a["window_coverage"]>.99 and a["speed_cv"]<.001 and a["hull_km2"]<1e-8,a
    b,why=parse(make(60),"hiking")
    assert b and np.isnan(b["speed_cv"]) and b["window_coverage"]==0,b
    print("Trajectory tests passed: straight path, regular speed, collinear hull and missing interval.")
if __name__=="__main__": selftest()
