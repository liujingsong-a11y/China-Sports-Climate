import io, pathlib, requests, pandas as pd, numpy as np
from concurrent.futures import ThreadPoolExecutor
out=pathlib.Path("uva-audit-results");out.mkdir(exist_ok=True)
root="https://raw.githubusercontent.com/HAI-lab-UVA/Human-Rhythms-Dataset/main/"
names=["a48.csv","a4k.csv","acy.csv","aiz.csv","arl.csv","b69.csv","bg7.csv","bjb.csv","bln.csv","blw.csv","bn0.csv","bp6.csv","bxn.csv","ceg.csv","csv.csv","cuf.csv","cv9.csv","d3i.csv","d70.csv","dbf.csv","dca.csv","del.csv","dlv.csv","e6n.csv","e89.csv","e8d.csv","ea5.csv","eg5.csv","eix.csv","ep3.csv","etz.csv","ezs.csv","f1z.csv","f49.csv","f56.csv","f98.csv","fce.csv","fv6.csv","gtw.csv","gw6.csv","gz2.csv","h0y.csv","h58.csv","ha1.csv","heh.csv","hht.csv","hti.csv","hx1.csv","i48.csv","i4j.csv","iss.csv","itd.csv","ixj.csv","izr.csv","j6r.csv","jm2.csv","jpo.csv","js7.csv","jy4.csv","jzq.csv","kev.csv","kgv.csv","koj.csv","kt9.csv","kxo.csv","l6d.csv","l8d.csv","l93.csv","lce.csv","lh5.csv","lr2.csv","mda.csv","mjk.csv","mst.csv","mvm.csv","n1a.csv","n3n.csv","nbh.csv","nbm.csv","ng4.csv","nko.csv","nme.csv","nu0.csv","o15.csv","odl.csv","of0.csv","ok9.csv","oma.csv","op9.csv","p8k.csv","plu.csv","plx.csv","q1i.csv","q6d.csv","qhl.csv","qmq.csv","qoh.csv","qt5.csv","qup.csv","qyv.csv","r2p.csv","ruy.csv","rve.csv","s1i.csv","sih.csv","siz.csv","sk5.csv","spe.csv","su5.csv","t52.csv","t6s.csv","t7n.csv","tay.csv","tf5.csv","tgh.csv","tmw.csv","ttl.csv","tve.csv","um6.csv","una.csv","uvn.csv","uxg.csv","v31.csv","v6e.csv","vaf.csv","vb5.csv","vdw.csv","vgy.csv","vqk.csv","vsm.csv","w08.csv","w47.csv","w7j.csv","w80.csv","wgn.csv","wo0.csv","wu1.csv","wy3.csv","x50.csv","x5u.csv","x68.csv","x7x.csv","xbk.csv","xfe.csv","xhq.csv","xle.csv","xm7.csv","xmh.csv","xtn.csv","xur.csv","xzj.csv","y18.csv","y2b.csv","y98.csv","yab.csv","yeb.csv","yfi.csv","z27.csv","z8b.csv","za7.csv","zcx.csv","zhj.csv","zrq.csv","zrw.csv","zvy.csv","zwp.csv"]
def inspect(n):
    # Inspect the header and aggregate coverage only; never publish personal records.
    url=root+"Cleaned_Raw_Data/Fitbit/Steps/"+n
    with requests.get(url,stream=True,timeout=120) as r:
        r.raise_for_status()
        line=next(r.iter_lines()).decode("utf-8-sig")
    return line
with ThreadPoolExecutor(max_workers=6) as p: headers=list(p.map(inspect,names))
summary=pd.Series(headers).value_counts().rename_axis("header").reset_index(name="files")
summary.to_csv(out/"step_schema.csv",index=False)
print("STEP_SCHEMAS",summary.to_csv(index=False),flush=True)
for name in ["Daily_Weather.csv","Hourly_Weather.csv"]:
    url="https://media.githubusercontent.com/media/HAI-lab-UVA/Human-Rhythms-Dataset/main/Additional_Data/Weather/"+name
    r=requests.get(url,timeout=120);r.raise_for_status()
    if r.content.startswith(b"version https://git-lfs"):raise RuntimeError("LFS pointer instead of data")
    w=pd.read_csv(io.BytesIO(r.content))
    print("WEATHER",name,"shape",w.shape,"columns",list(w.columns),flush=True)
    w.to_csv(out/name,index=False)
# Coverage audit: parse only if explicit date-time and step-count columns are available.
def coverage(n):
    r=requests.get(root+"Cleaned_Raw_Data/Fitbit/Steps/"+n,timeout=180);r.raise_for_status()
    q=pd.read_csv(io.BytesIO(r.content))
    keys={str(c).lower().replace("_","").replace(" ",""):c for c in q.columns}
    step=next((keys[k] for k in ["steps","stepcount","value"] if k in keys),None)
    date=next((keys[k] for k in ["datetime","localdatetime","timestamp","dateandtime"] if k in keys),None)
    if date is not None:
        if pd.api.types.is_numeric_dtype(q[date]):
            vals=pd.to_numeric(q[date],errors="coerce")
            unit="ms" if vals.abs().median()>1e11 else "s"
            dt=pd.to_datetime(vals,unit=unit,errors="coerce")
        else:dt=pd.to_datetime(q[date],errors="coerce")
    elif "date" in keys and "time" in keys:
        dt=pd.to_datetime(q[keys["date"]].astype(str)+" "+q[keys["time"]].astype(str),errors="coerce")
    else:return dict(status="unrecognized_schema",rows=len(q))
    if step is None:return dict(status="unrecognized_steps",rows=len(q))
    if not pd.api.types.is_datetime64_any_dtype(dt):return dict(status="mixed_timestamp_timezone",rows=len(q))
    st=pd.to_numeric(q[step],errors="coerce")
    good=dt.notna()&st.notna()&(st>=0)
    a=pd.DataFrame({"date":dt[good].dt.normalize(),"steps":st[good],"time":dt[good]})
    by=a.groupby("date").agg(rows=("steps","size"),steps=("steps","sum"),unique_time=("time","nunique"))
    valid=by[(by.unique_time>=1200)&(by.steps>0)&(by.steps<=100000)]
    return dict(status="parsed",rows=len(q),valid_rows=int(good.sum()),days=len(by),positive_days=int((by.steps>0).sum()),dense_days=len(valid),duplicate_rows=int(a.time.duplicated().sum()),first=str(dt.min()),last=str(dt.max()))
with ThreadPoolExecutor(max_workers=4) as p: results=list(p.map(coverage,names))
f=pd.DataFrame(results)
print("STATUS",f.status.value_counts().to_dict(),flush=True)
print("AGGREGATE_COVERAGE",f.select_dtypes("number").describe().to_csv(),flush=True)
# No participant-level coverage records persisted.
f.status.value_counts().to_csv(out/"status_counts.csv")
f.select_dtypes("number").describe().to_csv(out/"coverage_summary.csv")
if "dense_days" in f:
    print("ELIGIBLE_DENSE",[(k,int((f.dense_days>=k).sum())) for k in [30,60,90,120,180]],flush=True)
