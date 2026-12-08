"""PPG-DaLiA independent ECG-HR construct replication. DOI 10.24432/C53890.
No VT1 or daily steps. Official synchronized signals only; chest ACC 700 Hz.
Nonoverlapping 60 s homogeneous activity windows, HR labels whose full 8 s support lies inside.
"""
import sys,zipfile,re,pickle,io,shutil,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import resample_poly,butter,sosfiltfilt
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
# Only allow NumPy arrays and Python2 byte encodings, not arbitrary pickle globals.
class Restricted(pickle.Unpickler):
 def find_class(self,module,name):
  if (module,name) in [('numpy','ndarray'),('numpy','dtype'),('_codecs','encode')]:
   return super().find_class(module,name)
  if module in ('numpy.core.multiarray','numpy._core.multiarray') and name in ('_reconstruct','scalar'):
   return super().find_class(module,name)
  raise pickle.UnpicklingError('unexpected global '+module+'.'+name)
src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(20261208)
def ci(v):
 v=np.asarray(v,float);v=v[np.isfinite(v)]
 if len(v)<2:return [np.nan]*3
 return [float(v.mean()),*np.quantile(rng.choice(v,(10000,len(v)),replace=True).mean(axis=1),[.025,.975])]
def exact(v):
 v=np.asarray(v,float);v=v[np.isfinite(v)];n=len(v)
 if n==0:return np.nan
 s=1-2*((np.arange(2**n)[:,None]>>np.arange(n))&1)
 return float(np.mean(np.abs(s@v/n)>=abs(v.mean())-1e-10))
def subjects(z):
 for n in z.namelist():
  if re.search(r'(?:^|/)S\d+\.pkl$',n,re.I):
   with z.open(n) as f:yield n,Restricted(f,encoding='latin1').load()
  elif n.rsplit('/',1)[-1].lower()=='data.zip':
   with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'data.zip'
    with z.open(n) as f,p.open('wb') as w:shutil.copyfileobj(f,w)
    with zipfile.ZipFile(p) as zz:yield from subjects(zz)
sos=butter(4,10,fs=100,output='sos')
rows=[];audit=[]
with zipfile.ZipFile(src) as z:
 for n,d in subjects(z):
  sid=re.search(r'S(\d+)\.pkl$',n,re.I).group(1)
  a=np.asarray(d['signal']['chest']['ACC'],dtype=float)
  wrist=np.asarray(d['signal']['wrist']['ACC'],dtype=float)
  act=np.asarray(d['activity']).ravel();hr=np.asarray(d['label']).ravel()
  assert a.ndim==2 and a.shape[1]==3
  assert abs(len(a)/700-len(act)/4)<10
  assert abs(len(hr)*2+6-len(a)/700)<10
  # Label centers 4+2*k. Exclude transition windows and 20 s following transitions.
  # Work in native signal units; ENMO omitted until unit calibration is confirmed.
  act_end=min(len(act)//4,len(a)//700,len(wrist)//32,int(len(hr)*2+6))
  x=resample_poly(a,1,7,axis=0)
  centers=4+2*np.arange(len(hr))
  start=len(rows)
  for t in range(0,act_end-60+1,60):
   if t<20:continue
   aa=act[(t-20)*4:(t+60)*4]
   if not len(aa) or not np.isfinite(aa).all() or len(np.unique(aa))!=1 or not 1<=aa[0]<=8:continue
   yy=hr[(centers>=t+4)&(centers<=t+56)]
   yy=yy[np.isfinite(yy)&(yy>=35)&(yy<=220)]
   if len(yy)<24:continue
   features=[]
   for u in range(t,t+60,5):
    v=x[u*100:(u+5)*100]
    if len(v)!=500 or not np.isfinite(v).all():continue
    norm=np.linalg.norm(v,axis=1)
    rms=np.sqrt(np.mean(np.sum((v-v.mean(axis=0))**2,axis=1)))
    mad=np.mean(abs(norm-norm.mean()))
    jerk=np.sqrt(np.mean(np.sum(np.diff(v,axis=0)**2,axis=1)))*100
    vf=sosfiltfilt(sos,v,axis=0)[50:-50]
    jlp=np.sqrt(np.mean(np.sum(np.diff(vf,axis=0)**2,axis=1)))*100
    vd=resample_poly(v,1,4,axis=0)[12:-12]
    j25=np.sqrt(np.mean(np.sum(np.diff(vd,axis=0)**2,axis=1)))*25
    w=wrist[u*32:(u+5)*32]
    if len(w)!=160 or not np.isfinite(w).all():continue
    wrms=np.sqrt(np.mean(np.sum((w-w.mean(axis=0))**2,axis=1)))
    wjerk=np.sqrt(np.mean(np.sum(np.diff(w,axis=0)**2,axis=1)))*32
    features.append([rms,mad,jerk,jlp,j25,wrms,wjerk])
   if len(features)<10:continue
   vals=np.log1p(np.mean(features,axis=0))
   rows.append(dict(person=sid,activity=int(aa[0]),hr=float(np.median(yy)),**dict(zip(['rms','mad','jerk','jerk_lp10','jerk_25hz','wrist_rms','wrist_jerk'],vals))))
  audit.append(dict(person=sid,seconds=act_end,windows=len(rows)-start))
  print('PPG SUBJECT QC:',audit[-1],flush=True)
  del d,a,x,wrist,act,hr
d=pd.DataFrame(rows)
if d.empty:raise ValueError('No eligible synchronized windows')
print('PPG SAMPLE:',dict(people=d.person.nunique(),windows=len(d),activities=d.activity.value_counts().to_dict()))
cols=['rms','mad','jerk','jerk_lp10','jerk_25hz','wrist_rms','wrist_jerk']
q=d.groupby(['person','activity'],as_index=False)[['hr']+cols].mean()
corr=[];comparisons=[];assoc=[];pred=[]
for label,z in [('activity_means',q),('all_windows',d)]:
 per=[]
 for p,v in z.groupby('person'):
  if len(v)<5:continue
  per.append(dict(person=p,**{k:v.hr.corr(v[k],method='spearman') for k in cols}))
 r=pd.DataFrame(per)
 for k in cols:
  a=ci(r[k]);corr.append(dict(sample=label,feature=k,n=int(r[k].notna().sum()),rho=a[0],lo=a[1],hi=a[2]))
 for k,b in [('jerk','rms'),('jerk','mad'),('jerk_lp10','rms'),('jerk_25hz','rms'),('wrist_jerk','wrist_rms')]:
  v=(r[k]-r[b]).dropna();a=ci(v);comparisons.append(dict(sample=label,contrast=k+'-'+b,n=len(v),difference=a[0],lo=a[1],hi=a[2],p=exact(v)))
 # Independent contribution, participant-level slopes; windows demeaned by activity as additional sensitivity.
 for typ in (['raw'] if label=='activity_means' else ['raw','within_activity']):
  for k,b in [('jerk','rms'),('jerk_lp10','rms'),('jerk_25hz','rms'),('wrist_jerk','wrist_rms')]:
   vv=[]
   for p,v in z.groupby('person'):
    if len(v)<5:continue
    w=v[['hr',b,k]].copy()
    if typ=='within_activity':w=w-w.groupby(v.activity).transform('mean')
    X=w[[b,k]].to_numpy();sd=X.std(axis=0)
    if min(sd)<1e-9:continue
    X=(X-X.mean(axis=0))/sd
    if np.linalg.matrix_rank(X)<2:continue
    vv.append(np.linalg.lstsq(X,w.hr.to_numpy()-w.hr.mean(),rcond=None)[0][-1])
   a=ci(vv);assoc.append(dict(sample=label,adjustment=typ,feature=k,n=len(vv),bpm_per_sd=a[0],lo=a[1],hi=a[2],p=exact(vv)))
 # New LOSO proxy prediction, not frozen BUT CGM model.
 z=z.reset_index(drop=True);g=z.person.to_numpy();y=z.hr.to_numpy();errs={}
 for k,fs in [(k,[k]) for k in cols]+[('rms_jerk',['rms','jerk'])]:
  pp=np.full(len(z),np.nan)
  for tr,te in LeaveOneGroupOut().split(z,y,g):
   m=make_pipeline(StandardScaler(),Ridge(alpha=1.))
   m.fit(z.iloc[tr][fs],y[tr],ridge__sample_weight=1/z.iloc[tr].groupby('person').person.transform('size').to_numpy()*len(tr)/len(np.unique(g[tr])))
   pp[te]=m.predict(z.iloc[te][fs])
  errs[k]=pd.DataFrame(dict(person=g,err=abs(y-pp))).groupby('person').err.mean()
  a=ci(errs[k]);pred.append(dict(sample=label,model=k,n=len(errs[k]),mae=a[0],lo=a[1],hi=a[2]))
 for k,b in [('jerk','rms'),('jerk','mad'),('jerk_lp10','rms'),('jerk_25hz','rms'),('wrist_jerk','wrist_rms')]:
  v=errs[b]-errs[k];a=ci(v);comparisons.append(dict(sample=label+'_MAE',contrast=k+'-'+b,n=len(v),difference=a[0],lo=a[1],hi=a[2],p=exact(v)))
for name,vals in [('correlations',corr),('contrasts',comparisons),('independent',assoc),('loso',pred)]:
 t=pd.DataFrame(vals)
 if 'p' in t:t['holm_all']=multipletests(t.p,method='holm')[1]
 t.to_csv(out/('ppg_'+name+'.csv'),index=False);print('PPG '+name.upper()+':');print(t.to_string(index=False))
