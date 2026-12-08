"""External construct replication: PAMAP2, DOI 10.24432/C5NW2H, CC BY 4.0.
No VT1, true step count, or free-living daily endpoint in this cohort.
Analyze fixed 60 s blocks after excluding first 30 s and final 10 s per activity bout.
Compare within-participant associations, not a transferred daily classifier.
"""
import sys, zipfile, io, re, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import resample_poly, butter, sosfiltfilt
from scipy.stats import wilcoxon
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
src=Path(sys.argv[1]); out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(20261208)
def ci(v):
 v=np.asarray(v,float);v=v[np.isfinite(v)]
 if len(v)<2:return [float(v.mean()),np.nan,np.nan] if len(v) else [np.nan]*3
 b=rng.choice(v,(10000,len(v)),replace=True).mean(axis=1)
 return [float(v.mean()),*np.quantile(b,[.025,.975])]
def paired(v):
 v=np.asarray(v,float);v=v[np.isfinite(v)]
 if not len(v) or np.allclose(v,0):return 1.
 # exact sign-flip on participant effects; symmetry assumption, no window pseudoreplication.
 n=len(v);signs=1-2*((np.arange(2**n)[:,None]>>np.arange(n))&1)
 return float(np.mean(np.abs(signs@v/n)>=abs(v.mean())-1e-12))
def dat_files(z):
 for name in z.namelist():
  if re.search(r'(?:Protocol|Optional)/subject\d+\.dat$',name,re.I):
   yield name,z.read(name)
  elif name.lower().endswith('.zip'):
   with zipfile.ZipFile(io.BytesIO(z.read(name))) as nested:yield from dat_files(nested)
rows=[];audit=[];sos=butter(4,10,fs=100,output='sos')
with zipfile.ZipFile(src) as z:
 for name,data in dat_files(z):
  person=re.search(r'subject(\d+)',name,re.I).group(1);session='optional' if 'optional/' in name.lower() else 'protocol'
  a=pd.read_csv(io.BytesIO(data),sep=r'\s+',header=None,usecols=[0,1,2,21,22,23])
  a.columns=['t','activity','hr','x','y','z']
  a['bout']=(a.activity.ne(a.activity.shift())|a.t.diff().gt(.025)|a.t.diff().le(0)).cumsum()
  # Timestamp jumps split bouts. Sensor HR remains sparse, no interpolation across gaps.
  for _,q in a.groupby('bout',sort=False):
   activity=int(q.activity.iloc[0]);duration=q.t.iloc[-1]-q.t.iloc[0]
   if activity==0 or duration<100:continue
   start=q.t.iloc[0]+30;end=q.t.iloc[-1]-10
   for t in np.arange(start,end-60+.001,60):
    v=q[(q.t>=t)&(q.t<t+60)]
    hr=v.hr.dropna();hr=hr[hr.between(35,220)]
    if len(hr)<60 or hr.index.size<60:continue
    # Require HR coverage in every 15-second quadrant.
    if min(((v.loc[hr.index,'t']>=t+j)&(v.loc[hr.index,'t']<t+j+15)).sum() for j in (0,15,30,45))<10:continue
    features=[]
    for u in np.arange(t,t+60,5):
     w=v[(v.t>=u)&(v.t<u+5)]
     if len(w)<490 or not np.isfinite(w[['x','y','z']]).all().all():continue
     if np.max(np.abs(np.diff(w.t)-.01))>.003:continue
     # Use actual contiguous rows; trim edge effects in processed derivatives.
     x=w[['x','y','z']].to_numpy(float);norm=np.linalg.norm(x,axis=1)
     rms=np.sqrt(np.mean(np.sum((x-x.mean(axis=0))**2,axis=1)))
     jerk=np.sqrt(np.mean(np.sum(np.diff(x,axis=0)**2,axis=1)))*100
     wf=sosfiltfilt(sos,x,axis=0)
     jlp=np.sqrt(np.mean(np.sum(np.diff(wf[50:-50],axis=0)**2,axis=1)))*100
     wd=resample_poly(x,1,4,axis=0)
     j25=np.sqrt(np.mean(np.sum(np.diff(wd[12:-12],axis=0)**2,axis=1)))*25
     features.append([rms,np.mean(np.abs(norm-norm.mean())),np.maximum(norm-9.80665,0).mean(),jerk,jlp,j25])
    if len(features)<10:continue
    f=np.mean(features,axis=0)
    rows.append(dict(person=person,session=session,activity=activity,hr=float(hr.median()),**dict(zip(['rms','mad','enmo','jerk','jerk_lp10','jerk_25hz'],np.log1p(f)))))
  audit.append(dict(person=person,session=session,rows=len(a)))
print('PAMAP2 AUDIT:',json.dumps(audit))
d=pd.DataFrame(rows)
if d.empty:raise RuntimeError('No valid blocks; inspect timestamps and archive schema')
d['context']=np.where(d.activity.isin([4,5,7,12,13]),'locomotor',np.where(d.activity.isin([6,16,17,18,19,20,24]),'other_active','sedentary'))
features=['rms','mad','enmo','jerk','jerk_lp10','jerk_25hz']
print('EXTERNAL SAMPLE:',json.dumps({'people':d.person.nunique(),'blocks':len(d),'activities':{str(k):{'people':int(v.person.nunique()),'blocks':len(v)} for k,v in d.groupby('activity')},'contexts':d.context.value_counts().to_dict()}))
# One mean per participant x activity, so longer tasks cannot dominate.
q=d.groupby(['person','activity','context'],as_index=False)[['hr']+features].mean()
corr=[];comps=[]
for lab,z in [('all',q),('active',q[q.context!='sedentary']),('locomotor',q[q.context=='locomotor']),('other_active',q[q.context=='other_active'])]:
 per=[]
 for person,v in z.groupby('person'):
  if len(v)<3 or v.hr.nunique()<2:continue
  per.append(dict(person=person,**{k:v.hr.corr(v[k],method='spearman') if v[k].nunique()>1 else np.nan for k in features}))
 p=pd.DataFrame(per)
 if p.empty:continue
 for k in features:
  a=ci(p[k]);corr.append(dict(sample=lab,feature=k,n=int(p[k].notna().sum()),rho=a[0],lo=a[1],hi=a[2]))
 for k in ['rms','mad','enmo']:
  v=(p.jerk-p[k]).dropna();a=ci(v);comps.append(dict(sample=lab,contrast='jerk-'+k,n=len(v),difference=a[0],lo=a[1],hi=a[2],p=paired(v)))
# Participant-specific associations after controlling magnitude, using activity means;
# leave-one-person sign check, exact sign-flip tests of per-person residual slopes.
assoc=[]
for lab,z in [('all',q),('active',q[q.context!='sedentary'])]:
 for k in ['jerk','jerk_lp10','jerk_25hz']:
  slopes=[]
  for _,v in z.groupby('person'):
   if len(v)<5:continue
   X=v[['rms',k]].to_numpy(float);sd=X.std(axis=0)
   if np.any(sd<1e-9):continue
   X=(X-X.mean(axis=0))/sd
   if np.linalg.matrix_rank(X)<2:continue
   slopes.append(np.linalg.lstsq(X,v.hr.to_numpy()-v.hr.mean(),rcond=None)[0][-1])
  a=ci(slopes);assoc.append(dict(sample=lab,feature=k,n=len(slopes),bpm_per_within_person_sd=a[0],lo=a[1],hi=a[2],p=paired(slopes)))
# LOSO absolute HR estimation from activity means, no calibration from test participants.
# This is newly fitted external proxy prediction; not transport of original model.
pred=[]
for lab,z0 in [('all',q),('active',q[q.context!='sedentary'])]:
 z=z0.reset_index(drop=True);g=z.person.to_numpy();y=z.hr.to_numpy()
 if len(np.unique(g))<5:continue
 sets={'rms':['rms'],'mad':['mad'],'enmo':['enmo'],'jerk':['jerk'],'jerk_lp10':['jerk_lp10'],'jerk_25hz':['jerk_25hz'],'rms_jerk':['rms','jerk']}
 for name,cols in sets.items():
  pp=np.full(len(z),np.nan)
  for tr,te in LeaveOneGroupOut().split(z,y,g):
   m=make_pipeline(StandardScaler(),Ridge(alpha=1.))
   m.fit(z.iloc[tr][cols],y[tr]);pp[te]=m.predict(z.iloc[te][cols])
  a=pd.DataFrame({'person':g,'err':abs(y-pp)}).groupby('person').err.mean()
  v=ci(a);pred.append(dict(sample=lab,model=name,n=len(a),mae=v[0],lo=v[1],hi=v[2]))
for name,ls in [('correlations',corr),('paired',comps),('independent',assoc),('loso',pred)]:
 t=pd.DataFrame(ls)
 if len(t) and 'p' in t:t['holm_all']=multipletests(t.p,method='holm')[1]
 t.to_csv(out/(name+'.csv'),index=False);print('EXTERNAL '+name.upper()+':');print(t.to_string(index=False))
