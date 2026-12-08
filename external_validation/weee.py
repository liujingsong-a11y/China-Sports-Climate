"""WEEE 17-participant metabolic replication, DOI 10.5281/zenodo.6420886.
Audit first; use only documented absolute timestamps and synchronized raw triaxial data.
No VT1 or true daily steps. No interpolation across activity transitions or sensor gaps.
"""
import sys,zipfile,re,io
from pathlib import Path
import pandas as pd,numpy as np
from scipy.signal import butter,sosfiltfilt
from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(20261208)
def ci(v):
 v=np.asarray(v,float);v=v[np.isfinite(v)]
 if len(v)<2:return [np.nan]*3
 return [float(v.mean()),*np.quantile(rng.choice(v,(10000,len(v)),replace=True).mean(axis=1),[.025,.975])]
def exact(v):
 v=np.asarray(v,float);v=v[np.isfinite(v)];n=len(v)
 if not n:return np.nan
 s=1-2*((np.arange(2**n)[:,None]>>np.arange(n))&1)
 return float(np.mean(np.abs(s@v/n)>=abs(v.mean())-1e-10))
def numeric_time(x):
 n=pd.to_numeric(x,errors='coerce')
 if n.notna().mean()>.95:
  m=n.abs().median()
  if 1e9<m<2e9:return n.to_numpy()
  if 1e12<m<2e12:return n.to_numpy()/1000
  if 1e15<m<2e15:return n.to_numpy()/1e6
  return None
 t=pd.to_datetime(x,errors='coerce',format='mixed',utc=True)
 if t.notna().mean()<.95 or t.dt.year.median()<2019:return None
 return np.where(t.notna(),t.astype('int64').to_numpy()/1e9,np.nan)
def read(z,n,**kw):
 with z.open(n) as f:return pd.read_csv(f,low_memory=False,**kw)
def key(s):return re.sub('[^a-z0-9]','',str(s).lower())
rows=[];audit=[]
with zipfile.ZipFile(src) as z:
 names=[n for n in z.namelist() if not n.endswith('/') and not '__MACOSX' in n]
 print('WEEE FILE TYPES:',sorted(set(re.sub(r'P\d+','P#',n,flags=re.I) for n in names))[:150],flush=True)
 # Print headers only, not raw personal records.
 for n in names:
  if re.search(r'(study_information|P01/.*(acc|DataAverage)).*\.csv$',n,re.I):
   with z.open(n) as f:print('WEEE HEADER:',n,f.readline().decode('utf-8-sig',errors='replace').strip()[:800],flush=True)
 people=sorted(set(m.group(1).upper() for n in names if (m:=re.search(r'(?:^|/)(P\d+)(?:/|$)',n,re.I))))
 for person in people:
  nn=[n for n in names if re.search(r'(?:^|/)'+person+r'/',n,re.I)]
  vo=[n for n in nn if re.search(r'/VO2/.*DataAverage\.csv$',n,re.I)]
  vv=[]
  for vn in vo:
   v=read(z,vn);cols={key(c):c for c in v.columns}
   yc=cols.get('vo2mlkgmin');tc=cols.get('time')
   if not yc or not tc:audit.append((person,'VO2 columns',list(v.columns)));continue
   t=numeric_time(v[tc])
   if t is None:audit.append((person,'VO2 no absolute time'));continue
   vv.append(pd.DataFrame({'t':t,'vo2':pd.to_numeric(v[yc],errors='coerce')}).dropna())
  if not vv:continue
  v=pd.concat(vv,ignore_index=True)
  v=v[v.vo2.between(1,100)]
  # Duplicate exports: retain exact agreement, discard conflicting overlapping timestamps.
  v=v[v.groupby('t').vo2.transform('nunique')==1].drop_duplicates('t').sort_values('t')
  if len(v)<60:continue
  # E4 raw 32 Hz: documented initial epoch then sampling frequency then axis samples.
  e=[n for n in nn if re.search(r'/E4/ACC\.csv$',n,re.I)]
  sensors=[]
  if len(e)==1:
   a=read(z,e[0],header=None)
   a=a.apply(pd.to_numeric,errors='coerce')
   t0=float(a.iloc[0,0]);fs=float(a.iloc[1,0])
   if 1e9<t0<2e9 and fs==32 and a.shape[1]==3:
    sensors.append(('wrist',fs,t0+np.arange(len(a)-2)/fs,a.iloc[2:].to_numpy(float)))
   else:audit.append((person,'E4 schema invalid'))
  # Only use raw Zephyr triaxial acceleration if explicit timestamps, axis columns and 100 Hz verified.
  for n in nn:
   if not re.search(r'/ZEPHYR/.*acc.*\.csv$',n,re.I):continue
   a=read(z,n);cols={key(c):c for c in a.columns}
   tc=next((cols[k] for k in ('timestamp','time','times','datetime') if k in cols),None)
   axes=next(([cols[k] for k in ks] for ks in [('x','y','z'),('ax','ay','az'),('accelx','accely','accelz'),('accelerometerx','accelerometery','accelerometerz'),('vertical','lateral','sagittal')] if all(k in cols for k in ks)),None)
   if not tc or not axes:audit.append((person,'Zephyr raw schema',list(a.columns)));continue
   t=numeric_time(a[tc])
   if t is None or not .008<np.nanmedian(np.diff(t))<.012:audit.append((person,'Zephyr timing unverified',str(a[tc].dtype),str(a[tc].iloc[0])[:30],str(a[tc].iloc[1])[:30]));continue
   sensors.append(('chest',100,t,a[axes].apply(pd.to_numeric,errors='coerce').to_numpy(float)))
  # E4/Zephyr and VO2 must overlap in recorded absolute time; never fit an offset to outcome.
  for site,fs,t,x in sensors:
   if not np.isfinite(t).all() or np.any(np.diff(t)<=0):audit.append((person,site,'invalid timestamps'));continue
   start=max(t[0],v.t.min());end=min(t[-1],v.t.max())
   if end-start<600:audit.append((person,site,'overlap seconds',float(end-start)));continue
   sos=butter(4,5,fs=fs,output='sos')
   n0=len(rows)
   # Non-overlapping fixed 60 s windows; no inferred activity labels.
   for s in np.arange(np.ceil(start/60)*60,end-60+1,60):
    vv=v[(v.t>=s)&(v.t<s+60)]
    if len(vv)<6 or vv.t.max()-vv.t.min()<40:continue
    f=[]
    for u in np.arange(s,s+60,5):
     i,j=np.searchsorted(t,[u,u+5]);w=x[i:j]
     if len(w)<.98*5*fs or not np.isfinite(w).all():continue
     if np.max(np.abs(np.diff(t[i:j])-1/fs))>.003:continue
     norm=np.linalg.norm(w,axis=1)
     rms=np.sqrt(np.mean(np.sum((w-w.mean(axis=0))**2,axis=1)))
     mad=np.mean(abs(norm-norm.mean()))
     jerk=np.sqrt(np.mean(np.sum(np.diff(w,axis=0)**2,axis=1)))*fs
     k=int(fs*.5);wf=sosfiltfilt(sos,w,axis=0)[k:-k]
     jlp=np.sqrt(np.mean(np.sum(np.diff(wf,axis=0)**2,axis=1)))*fs
     f.append([rms,mad,jerk,jlp])
    if len(f)<10:continue
    rows.append(dict(person=person,site=site,vo2=float(vv.vo2.median()),**dict(zip(['rms','mad','jerk','jerk_lp5'],np.log1p(np.mean(f,axis=0))))))
   audit.append((person,site,'windows',len(rows)-n0))
print('WEEE AUDIT:',audit,flush=True)
d=pd.DataFrame(rows)
if d.empty:raise RuntimeError('No aligned windows: audit absolute timestamps and file schemas')
print('WEEE SAMPLE:',d.groupby('site').agg(people=('person','nunique'),windows=('person','size')).to_string())
corr=[];assoc=[];pred=[];contrast=[]
for site,q in d.groupby('site'):
 if q.person.nunique()<5:continue
 fs=['rms','mad','jerk','jerk_lp5'];per=[]
 for p,v in q.groupby('person'):
  if len(v)<10:continue
  per.append(dict(person=p,**{k:v.vo2.corr(v[k],method='spearman') for k in fs}))
 r=pd.DataFrame(per)
 for k in fs:
  a=ci(r[k]);corr.append(dict(site=site,feature=k,n=r[k].notna().sum(),rho=a[0],lo=a[1],hi=a[2]))
 for k in ['jerk','jerk_lp5']:
  for b in ['rms','mad']:
   v=(r[k]-r[b]).dropna();a=ci(v);contrast.append(dict(site=site,feature=k,reference=b,n=len(v),difference=a[0],lo=a[1],hi=a[2],p=exact(v)))
   slopes=[]
   for _,v in q.groupby('person'):
    if len(v)<10:continue
    X=v[[b,k]].to_numpy();sd=X.std(axis=0)
    if min(sd)<1e-9:continue
    X=(X-X.mean(axis=0))/sd
    if np.linalg.matrix_rank(X)<2:continue
    slopes.append(np.linalg.lstsq(X,v.vo2.to_numpy()-v.vo2.mean(),rcond=None)[0][-1])
   a=ci(slopes);assoc.append(dict(site=site,feature=k,control=b,n=len(slopes),vo2_per_sd=a[0],lo=a[1],hi=a[2],p=exact(slopes)))
 q=q.reset_index(drop=True);g=q.person.to_numpy();y=q.vo2.to_numpy()
 for k,cols in [(k,[k]) for k in fs]+[('rms_jerk',['rms','jerk'])]:
  pp=np.full(len(q),np.nan)
  for tr,te in LeaveOneGroupOut().split(q,y,g):
   m=make_pipeline(StandardScaler(),Ridge(alpha=1.))
   m.fit(q.iloc[tr][cols],y[tr],ridge__sample_weight=1/q.iloc[tr].groupby('person').person.transform('size').to_numpy()*len(tr)/len(np.unique(g[tr])))
   pp[te]=m.predict(q.iloc[te][cols])
  e=pd.DataFrame(dict(person=g,err=abs(y-pp))).groupby('person').err.mean();a=ci(e);pred.append(dict(site=site,model=k,n=len(e),mae=a[0],lo=a[1],hi=a[2]))
for name,v in [('correlations',corr),('independent',assoc),('contrasts',contrast),('loso',pred)]:
 t=pd.DataFrame(v)
 if len(t) and 'p' in t:t['holm_all']=multipletests(t.p,method='holm')[1]
 t.to_csv(out/('weee_'+name+'.csv'),index=False);print('WEEE '+name.upper()+':');print(t.to_string(index=False))
