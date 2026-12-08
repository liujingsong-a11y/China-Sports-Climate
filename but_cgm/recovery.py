"""Exploratory BUT CGM recovery analysis; DOI 10.13026/hv8f-3w60, CC BY 4.0.
Participant-level bootstrap; no clinical recovery criteria implied."""
import pandas as pd, numpy as np, json, sys
from pathlib import Path
root=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(exist_ok=True,parents=True)
def read(p):
 with p.open('r',encoding='utf-8-sig',errors='replace') as f: header=f.readline()
 sep=max([';',',','\t'],key=header.count)
 d=pd.read_csv(p,sep=sep,encoding='utf-8-sig',low_memory=False)
 d.columns=[str(x).strip().strip('"').strip() for x in d.columns]
 aliases={'timestamp':'Timestamp','datetime':'Timestamp','date/time':'Timestamp','glycemia':'Glycemia','glycaemia':'Glycemia','glucose':'Glycemia','time':'Time','date':'Date','duration':'Duration','carbs':'Carbs','qrs':'QRS','rr':'RR','hr':'HR','note':'Note','data':'Data'}
 d=d.rename(columns={x:aliases.get(x.casefold(),x) for x in d.columns})
 if p.name.endswith('_CGM.csv'):
  if 'Timestamp' not in d and 'Date' in d: d=d.rename(columns={'Date':'Timestamp'})
  if 'Timestamp' not in d and 'Time' in d: d=d.rename(columns={'Time':'Timestamp'})
  if 'Glycemia' not in d:
   hits=[x for x in d.columns if any(k in x.casefold() for k in ('glucose','glycemia','glycaemia'))]
   if len(hits)==1: d=d.rename(columns={hits[0]:'Glycemia'})
  required=['Timestamp','Glycemia']
 elif p.name.endswith('_meals.csv'):
  if 'Time' not in d and 'Timestamp' in d: d=d.rename(columns={'Timestamp':'Time'})
  if 'Time' not in d and 'Date' in d: d=d.rename(columns={'Date':'Time'})
  required=['Time','Carbs']
 elif p.name.endswith('_HR.csv'): required=['QRS','RR','HR']
 elif p.name.endswith('_activities.csv'): required=['Date','Duration']
 else: required=[]
 if any(x not in d for x in required): raise ValueError(f'{p.name.split("_")[-1]} schema: {list(d.columns)}; requires {required}')
 return d
def time(s): return pd.to_datetime(s,errors='coerce',format='mixed')
def num(s): return pd.to_numeric(s,errors='coerce')
M=pd.Timedelta(minutes=1)
rows=[]; audit=[]; history=[]; hist_audit=[]; accrows=[]; accaudit=[]
import subprocess, hashlib, tempfile
subprocess.run([sys.executable,'-m','pip','install','h5py','scikit-learn','-q'],check=True)
import h5py
manifest={}
for line in (root/'SHA256SUMS.txt').read_text().splitlines():
 if line.strip():
  digest,name=line.split(maxsplit=1); manifest[name.lstrip('*').removeprefix('./')]=digest.lower()

# Round 12: daily step totals versus CPET-calibrated heart-rate exposure.
# Separate measurement agreement (not criterion validity) from incremental glycemic association.
# Previously completed event analyses remain below; this run deliberately analyzes only person-days.
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.linalg import qr
from patsy import dmatrices
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from statsmodels.stats.multitest import multipletests
dayrows=[]; daudit=[]; schemas=set()
# R15: source-wide day-level feature inventory; no raw participant rows in output.
import re, warnings
from collections import Counter
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
r15audit=Counter(); r15schemas=set(); r15features={}
def normkey(x):return re.sub(r'[^a-z0-9]+','_',str(x).lower()).strip('_')
def findcol(df,choices):
 z={normkey(k):k for k in df.columns}
 return next((z[k] for k in choices if k in z),None)
def safe_read(path):
 if not path.exists():r15audit['missing '+path.name.split('_')[-1]]+=1;return pd.DataFrame()
 try:
  z=read(path);r15schemas.add((re.sub(r'^\d{6}_','',path.name),tuple(map(str,z.columns))));return z
 except Exception as e:r15audit['read '+type(e).__name__]+=1;return pd.DataFrame()
def id_col(z,kind):
 opts=['measurement_id','measurement','measurementid','record_id','session_id','session','record','id','subject_id','participant_id','subject','participant','person','subjectid','participantid']
 good=[]
 for col in z.columns:
  if normkey(col) not in opts:continue
  v=z[col].astype(str).str.strip().str.replace(r'\.0$','',regex=True)
  if len(v) and v.str.fullmatch(r'\d{'+str(kind)+r'}').mean()>=.8:good.append(col)
 return good[0] if good else None
def ids(z,col):return z[col].astype(str).str.strip().str.replace(r'\.0$','',regex=True)
def day_col(z):
 return findcol(z,['date','day','measurement_date','date_of_measurement','date_of_waking_up','wake_date','sleep_date','timestamp','datetime','time'])
def is_excluded(k):
 return bool(re.search(r'(^|_)(id|identifier|name|email|address|phone|birth|date|timestamp|time|note|notes|comment|comments|description|free_text|text|brand|device|model|serial)(_|$)',k)) or k in ('subject','participant','measurement','session','record','person')
def numeric_or_category(v):
 if pd.isna(v):return np.nan
 st=str(v).strip()
 if not st or st.lower() in ('nan','n/a','na','none','unknown','not available','-'):return np.nan
 try:
  x=float(st.replace(',','.'))
  return x if np.isfinite(x) else np.nan
 except: return st if len(st)<=80 else np.nan
def feature_row(z,block,exclude=()):
 result={}
 if len(z)!=1:return result
 for col in z.columns:
  k=normkey(col)
  if col in exclude or is_excluded(k):continue
  v=numeric_or_category(z.iloc[0][col])
  if pd.notna(v):result[block+'__'+k]=v
 return result
subject=safe_read(root/'subject-info.csv')
quest=safe_read(root/'daily_questionnaire.csv')
# Do not join on approximate identities or row order.
def static_row(person,session):
 z=subject
 if z.empty:return {}
 for length,key in ((3,person),(6,session)):
  col=id_col(z,length)
  if col is not None:
   rr=z[ids(z,col)==key]
   if len(rr)==1:return feature_row(rr,'subject',[col])
 r15audit['subject join unavailable or nonunique']+=1;return {}
def question_row(person,session,day):
 z=quest
 if z.empty:return {}
 dc=day_col(z)
 if dc is None:r15audit['question date unrecognized']+=1;return {}
 for length,key in ((6,session),(3,person)):
  col=id_col(z,length)
  if col is None:continue
  rr=z[(ids(z,col)==key)&(time(z[dc]).dt.normalize()==day)]
  if len(rr)==1:return feature_row(rr,'question',[col,dc])
 r15audit['question join unavailable or nonunique']+=1;return {}
def cpet_row(cp):
 ret={}
 for _,r in cp.iterrows():
  key=normkey(r.get('Data',''))
  if not key:continue
  for level in ('VT1','VT2','VO2peak'):
   v=num(pd.Series([r.get(level,np.nan)])).iloc[0]
   if np.isfinite(v):ret['cpet__'+key+'_'+level.lower()]=float(v)
 return ret
def sleep_row(z,day):
 if z.empty:return {}
 dc=day_col(z)
 if dc is None:r15audit['sleep date unrecognized']+=1;return {}
 rr=z[time(z[dc]).dt.normalize()==day]
 if len(rr)!=1:r15audit['sleep missing/nonunique day']+=1;return {}
 ret=feature_row(rr,'sleep',[dc])
 start=findcol(rr,['start','sleep_start','start_time','start_datetime','sleep_start_time','bedtime','sleep_onset'])
 end=findcol(rr,['end','sleep_end','end_time','end_datetime','sleep_end_time','wake_time','wake_up_time'])
 if start and end:
  def as_clock(v):
   t=str(v).strip()
   if re.fullmatch(r'\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?',t):
    if t.count(':')==1:t+=':00'
    return day+pd.to_timedelta(t,errors='coerce')
   return time(pd.Series([v])).iloc[0]
  a,b=as_clock(rr.iloc[0][start]),as_clock(rr.iloc[0][end])
  if pd.notna(a) and pd.notna(b):
   if a>b:a-=pd.Timedelta(days=1)
   dur=(b-a)/M
   if 60<=dur<=960:
    ret['sleep__duration_minutes_from_bounds']=dur
    ret['sleep__onset_sin']=np.sin(2*np.pi*(a.hour+a.minute/60)/24)
    ret['sleep__onset_cos']=np.cos(2*np.pi*(a.hour+a.minute/60)/24)
    ret['sleep__wake_sin']=np.sin(2*np.pi*(b.hour+b.minute/60)/24)
    ret['sleep__wake_cos']=np.cos(2*np.pi*(b.hour+b.minute/60)/24)
 # Convert duration formatted as hh:mm:ss; leave original numeric duration only when clearly labeled.
 for col in rr.columns:
  if 'duration' not in normkey(col):continue
  v=rr.iloc[0][col]
  if isinstance(v,str) and re.fullmatch(r'\d{1,2}:\d{2}(:\d{2})?',v.strip()):
   t=v.strip();t=t+':00' if t.count(':')==1 else t
   val=pd.to_timedelta(t,errors='coerce')/M
   if 60<=val<=960:ret['sleep__duration_minutes']=val
   ret.pop('sleep__'+normkey(col),None)
 return ret
def acc_day_features(f,s,day,mn22=None,vt22=None):
 key=f'{s}/{s}_{day:%Y-%m-%d}_ACC.h5'
 if key not in manifest:r15audit['ACC not listed']+=1;return {}
 try:
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'acc.h5'
   subprocess.run(['aws','s3','cp','--no-sign-request','s3://physionet-open/but-cgm/1.0.0/'+key,str(p),'--only-show-errors'],check=True)
   with p.open('rb') as ff:
    if hashlib.file_digest(ff,'sha256').hexdigest()!=manifest[key]:raise ValueError('ACC checksum')
   v=[]; v21=[]; v26=[]
   from scipy.signal import butter, sosfiltfilt, resample_poly
   sos21={hz:butter(4,hz,fs=100,output='sos') for hz in (5,10,20)}
   with h5py.File(p,'r') as ff:
    fs=float(np.asarray(ff['sampling_freq']).ravel()[0])
    if fs!=100:raise ValueError('ACC rate')
    if any(ff['ACC_'+ax].shape[0]!=8640000 for ax in 'XYZ'):raise ValueError('ACC size')
    # Read one hour at a time; 5 s blocks. No artificial gaps or full-day RAM requirement.
    for h0 in range(24):
     l=h0*360000;u=l+360000
     a=np.column_stack([np.asarray(ff['ACC_'+ax][l:u]).ravel() for ax in 'XYZ']).reshape(-1,500,3)
     ok=np.isfinite(a).all(axis=(1,2))
     w=a[ok].astype(float);z=np.full((len(a),3),np.nan)
     if len(w):
      cen=w-w.mean(axis=1,keepdims=True)
      rm=np.sqrt(np.mean(np.sum(cen**2,axis=2),axis=1))
      jk=np.sqrt(np.mean(np.sum(np.diff(w,axis=1)**2,axis=2),axis=1))*fs
      nm=np.linalg.norm(w,axis=2).mean(axis=1)
      z[ok]=np.column_stack([rm,jk,nm]);z[z[:,2]<=0]=np.nan
     v.append(z)
     # R26: candidate physical-unit scales audited from recording median; no outcome-dependent selection.
     en=np.full((len(a),3),np.nan)
     if len(w):
      norms=np.linalg.norm(w,axis=2)
      for k,scale in enumerate((1.,9.80665,1000.)):
       en[ok,k]=np.maximum(norms/scale-1.,0).mean(axis=1)*1000.
     v26.append(en)
     # Common valid 5 s windows; zero-phase filter separately within each window.
     # Trim 0.5 s edges for filtered and downsampled derivatives.
     h21=np.full((len(a),12),np.nan)
     if len(w):
      norm=np.linalg.norm(w,axis=2)
      # Official acceleration units checked separately; ENMO here expressed in raw units
      # using 1 g conversion only when units are verified. Use norm MAD without assumption.
      h21[ok,0]=np.mean(np.abs(norm-norm.mean(axis=1,keepdims=True)),axis=1)
      h21[ok,1]=np.sqrt(np.mean(np.diff(norm,axis=1)**2,axis=1))*100
      h21[ok,2]=np.sqrt(np.mean(np.sum(np.diff(w[:,50:-50],axis=1)**2,axis=2),axis=1))*100
      for k,hz in enumerate((5,10,20)):
       wf=sosfiltfilt(sos21[hz],w,axis=1)
       h21[ok,3+k]=np.sqrt(np.mean(np.sum(np.diff(wf[:,50:-50],axis=1)**2,axis=2),axis=1))*100
      for k,rate in enumerate((50,25,10)):
       wr=resample_poly(w,1,100//rate,axis=1)
       trim=int(rate*.5)
       h21[ok,6+k]=np.sqrt(np.mean(np.sum(np.diff(wr[:,trim:-trim],axis=1)**2,axis=2),axis=1))*rate
      h21[ok,9]=np.median(np.linalg.norm(np.diff(w,axis=1),axis=2),axis=1)*100
      h21[ok,10]=np.mean(norm,axis=1)
      h21[ok,11]=np.max(np.abs(w),axis=(1,2))
      h21[~np.isfinite(z).all(axis=1)]=np.nan
     v21.append(h21)
   z=np.concatenate(v);good=np.isfinite(z).all(axis=1)
   if good.mean()<.75:r15audit['ACC low coverage']+=1;return {'acc__coverage':float(good.mean())}
   w=z[good]; mv=w[:,0];jk=w[:,1]
   r15audit['ACC checksum verified']+=1
   h=np.concatenate(v21)
   keys21=['mad_norm','jerk_norm','jerk_trim','jerk_lp5','jerk_lp10','jerk_lp20','jerk_50hz','jerk_25hz','jerk_10hz','jerk_median','norm_mean','max_abs']
   extras21={'r21__'+k:float(np.log1p(np.nanmean(h[:,j]))) for j,k in enumerate(keys21)}
   # Robust daily aggregate suppresses influence of rare extreme windows.
   extras21['r21__jerk_winsor']=float(np.log1p(np.mean(np.minimum(jk,np.quantile(jk,.99)))))
   extras21['r21__jerk_p90']=float(np.log1p(np.quantile(jk,.90)))
   extras21['r21__jerk_daytime']=float(np.log1p(np.nanmean(z[4320:16560,1])))
   extras21['r21__jerk_night']=float(np.log1p(np.nanmean(z[:4320,1])))
   # R22 matched minutes: require >=10 of 12 five-second ACC windows and a valid ECG minute.
   if mn22 is not None and vt22 is not None:
    minute_good=good.reshape(1440,12).sum(axis=1)>=10
    shared=minute_good & np.isin(np.arange(1440),mn22.index.to_numpy())
    ix=np.repeat(shared,12)&good
    extras21['r22__joint_minutes']=int(shared.sum())
    if shared.sum()>=.75*1440 and min(shared[k:k+360].sum() for k in (0,360,720,1080))>=.6*360:
     hr=mn22.hr.reindex(np.arange(1440)).to_numpy()
     extras21['r22__joint_dose']=float((hr[shared]>vt22).mean()*1440)
     extras21['r22__joint_observed']=int((hr[shared]>vt22).sum())
     extras21['r22__joint_rms']=float(np.log1p(np.mean(z[ix,0])))
     extras21['r22__joint_jerk']=float(np.log1p(np.mean(z[ix,1])))
     extras21['r22__joint_jerk_lp10']=float(np.log1p(np.mean(h[ix,4])))
     extras21['r22__joint_jerk_25hz']=float(np.log1p(np.mean(h[ix,7])))
     extras21['r22__joint_mad']=float(np.log1p(np.mean(h[ix,0])))
     # Scale-free distribution controls plus conditional ENMO/IG approximation; no wear-time imputation.
     amp=z[ix,0];norm_med=float(np.median(z[good,2]));scales=np.array([1.,9.80665,1000.])
     sid=int(np.argmin(abs(np.log(norm_med/scales))))
     for pctl in (10,50,75,90,95,99):extras21['r26_q'+str(pctl)]=float(np.log1p(np.percentile(amp,pctl)))
     extras21['r26_cv']=float(np.std(amp)/max(np.mean(amp),1e-10))
     extras21['r26_scale_candidate']=float(scales[sid]);extras21['r26_norm_ratio']=norm_med/scales[sid]
     # Candidate-scale IG is explicitly a sensitivity, not calibrated GGIR output.
     if .8<=norm_med/scales[sid]<=1.2:
      e=np.concatenate(v26)[ix,sid];e=e[np.isfinite(e)]
      if len(e):
       edges=np.arange(0,16025,25.);cnt,_=np.histogram(e,bins=edges);mid=(edges[1:]+edges[:-1])/2;valid=cnt>0
       if valid.sum()>=5:
        extras21['r26_ig']=float(np.polyfit(np.log(mid[valid]),np.log(cnt[valid]*5/60),1)[0]);extras21['r26_ig_bins']=int(valid.sum())
       extras21['r26_enmo']=float(np.log1p(e.mean()));extras21['r26_enmo_q90']=float(np.log1p(np.quantile(e,.90)))
   return {**extras21,'acc__coverage':float(good.mean()),'acc__log_rms_mean':float(np.log1p(mv.mean())),'acc__log_rms_p90':float(np.log1p(np.quantile(mv,.9))),'acc__log_rms_median':float(np.log1p(np.median(mv))),'acc__rms_cv':float(mv.std()/max(mv.mean(),1e-9)),'acc__log_jerk_mean':float(np.log1p(jk.mean())),'acc__daytime_rms':float(np.log1p(np.nanmean(z[4320:16560,0]))),'acc__night_rms':float(np.log1p(np.nanmean(z[:4320,0])))}
 except Exception as e:r15audit['ACC '+type(e).__name__]+=1;return {}
def hrv_features(hh):
 # QRS timestamps at 1 kHz; empirically verify whether stored RR labels leading or trailing beat.
 # Use actual QRS differences, require matching stored RR, exclude rejected gaps.
 ret={};tmp=hh.sort_values('q').copy()
 q=tmp.q.to_numpy(float);r=tmp.rr.to_numpy(float);d=np.diff(q)
 if len(d)<100:return ret
 prev=float(np.mean(np.abs(d-r[:-1])<=10));nxt=float(np.mean(np.abs(d-r[1:])<=10))
 ret['hrv__rr_prev_agreement']=prev;ret['hrv__rr_next_agreement']=nxt
 if max(prev,nxt)<.70:r15audit['RR convention insufficient agreement']+=1;return ret
 r15audit['RR convention '+('previous' if prev>nxt else 'next')]+=1
 match=np.abs(d-(r[:-1] if prev>nxt else r[1:]))<=10
 good=match&(d>=273)&(d<=2000)
 mid=q[1:];bins=(mid//300000).astype(int)
 for name,cut in [('night_clock',21600000),('all_day',86400000)]:
  vals=[]
  for b in np.unique(bins[mid<cut]):
   ix=np.flatnonzero((bins==b)&(mid<cut))
   if len(ix)<120:continue
   ii=ix[good[ix]];dr=d[ii]
   if len(dr)<120 or dr.sum()<240000 or dr.sum()>305000 or len(ii)/len(ix)<.90:continue
   contiguous=np.diff(ii)==1
   dv=np.diff(dr)[contiguous]
   if len(dv)<100:continue
   vals.append((np.sqrt(np.mean(dv**2)),np.std(dr,ddof=1),np.mean(dr)))
  ret['hrv__'+name+'_valid_windows']=len(vals)
  if len(vals)>=(12 if name=='night_clock' else 48):
   a=np.array(vals)
   ret['hrv__'+name+'_lnrmssd']=float(np.log(np.median(a[:,0]))) if np.median(a[:,0])>0 else np.nan
   ret['hrv__'+name+'_lnsdnn']=float(np.log(np.median(a[:,1]))) if np.median(a[:,1])>0 else np.nan
   ret['hrv__'+name+'_rr_median']=float(np.median(a[:,2]))
 return ret

# Round 14: quantify simulated observation schedules relative to the dense minute-level HR reference.
# This is measurement agreement, not validation of consumer devices or biological activity.
sampling=[]; srng=np.random.default_rng(2026120714)
def simulate_day(person,session,day,mn,vt1,vt2):
 full=mn.hr.reindex(range(1440)).to_numpy(float)
 for region,arr in [('day',full),('daytime',full[360:1380])]:
  n=len(arr); valid=np.isfinite(arr)
  if valid.mean()<.8:continue
  for threshold_name,thr in [('VT1',vt1),('VT2',vt2),('VT1_minus5',vt1-5),('VT1_plus5',vt1+5)]:
   ref=float(np.mean(arr[valid]>thr)*n)
   for k in (2,5,10,15,30,60):
    # All phase offsets, sampled without looking at HR or missingness.
    regular=np.arange(n).reshape(-1,k).T if n%k==0 else None
    if regular is None:continue
    offsets=srng.integers(0,k,size=(100,n//k))+np.arange(0,n,k)[None,:]
    for mode,ix in [('periodic_all_phases',regular),('stratified_random',offsets)]:
     vals=arr[ix]; good=np.isfinite(vals); count=good.sum(axis=1)
     eligible=count>=.75*ix.shape[1]
     if not eligible.any():continue
     est=(vals[eligible]>thr).sum(axis=1)/count[eligible]*n
     errors=est-ref
     # Empirical expected error over each schedule's phase/randomization.
     rr=dict(person=person,session=session,day=day,region=region,threshold=threshold_name,interval=k,mode=mode,reference=ref,coverage=float(valid.mean()),schedule_coverage=float(eligible.mean()),bias=float(errors.mean()),mae=float(np.abs(errors).mean()),rmse2=float(np.mean(errors**2)),within5=float((np.abs(errors)<=5).mean()),within10=float((np.abs(errors)<=10).mean()),p90_abs=float(np.quantile(np.abs(errors),.9)),zero_when_positive=float((est==0).mean()) if ref>=5 else np.nan)
     for cut in (10,30):
      rr[f'disagree{cut}']=float(((est>=cut)!=(ref>=cut)).mean())
      rr[f'fn{cut}']=float((est<cut).mean()) if ref>=cut else np.nan
      rr[f'fp{cut}']=float((est>=cut).mean()) if ref<cut else np.nan
     sampling.append(rr)

def get_verified(f,key):
 p=f/Path(key).name
 if key not in manifest: raise ValueError('not in manifest')
 if not p.exists():
  subprocess.run(['aws','s3','cp','--no-sign-request','s3://physionet-open/but-cgm/1.0.0/'+key,str(p),'--only-show-errors'],check=True)
 with p.open('rb') as ff:
  if hashlib.file_digest(ff,'sha256').hexdigest()!=manifest[key]:raise ValueError('checksum')
 return p
for f in sorted(root.glob('[0-9][0-9][0-9][0-9][0-9][0-9]')):
 s=f.name;person=s[:3]
 try:
  p=get_verified(f,f'{s}/{s}_daily_steps_summary.csv')
  stp=read(p); schemas.add(tuple(stp.columns))
  dc=next((c for c in stp if c.lower() in ('date','timestamp','day','time','datetime')),None)
  sc=next((c for c in stp if c.lower().strip() in ('steps','step count','step_count','daily steps','daily_steps','number of steps','total steps','total_steps','stepcount','steps count')),None)
  if sc is None:
   matches=[c for c in stp if 'step' in c.lower()]
   if len(matches)==1:sc=matches[0]
  if dc is None or sc is None:
   daudit.append('steps schema: '+str(list(stp.columns)));continue
  # Only positive counts, one unambiguous value per calendar date.
  stp['day']=time(stp[dc]).dt.normalize();stp['steps']=num(stp[sc])
  stp=stp.dropna(subset=['day','steps'])
  stp=stp[stp.steps.between(1,100000)]
  stp=stp[stp.groupby('day').steps.transform('nunique')==1].drop_duplicates('day')
  if stp.empty:daudit.append('no valid steps');continue
  cp=read(get_verified(f,f'{s}/{s}_CPET_summary.csv'))
  rr=cp[cp.Data.astype(str).str.strip().str.upper()=='HR']
  if len(rr)!=1:daudit.append('CPET HR row');continue
  vt1,vt2,peak=[num(rr[c]).iloc[0] for c in ('VT1','VT2','VO2peak')]
  if not 30<vt1<vt2<peak<=220:daudit.append('CPET threshold invalid');continue
  g=safe_read(f/(s+'_CGM.csv'))
  if {'Timestamp','Glycemia'}.issubset(g.columns):
   g['t']=time(g.Timestamp);g['v']=num(g.Glycemia);g=g.dropna(subset=['t','v']);g=g[g.v.between(2,25)].groupby('t').v.median().sort_index()
  else:g=pd.Series([],index=pd.DatetimeIndex([]),dtype=float)
  meal=safe_read(f/(s+'_meals.csv'))
  if not {'Time','Carbs'}.issubset(meal.columns):meal=pd.DataFrame({'Time':pd.Series(dtype=str),'Carbs':pd.Series(dtype=float)})
  meal['t']=time(meal.Time);meal['c']=num(meal.Carbs)
  a=safe_read(f/(s+'_activities.csv'))
  if not {'Date','Duration'}.issubset(a.columns):a=pd.DataFrame({'Date':pd.Series(dtype=str),'Duration':pd.Series(dtype=str)})
  a['st']=time(a.Date);a['en']=a.st+pd.to_timedelta(a.Duration,errors='coerce')
  a=a.dropna(subset=['st','en']);a=a[a.en>a.st]
  ac=next((c for c in a if c.lower().strip() in ('activity','activity type','activity_type','type','sport','sport type','name','activity name')),None)
  sl=safe_read(f/(s+'_sleep.csv'))
  dm=safe_read(f/(s+'_daily_meal_summary.csv'))
  sb=static_row(person,s);cpb=cpet_row(cp)
  hr_dates=sorted(pd.Timestamp(m.group(1)) for hp0 in f.glob(s+'_*_HR.csv') if (m:=re.search(r'_(\d{4}-\d{2}-\d{2})_HR\.csv$',hp0.name)))
  if len(hr_dates)<3:daudit.append('insufficient HR dates');continue
  for _,row in stp.iterrows():
   day=row.day; end=day+pd.Timedelta(days=1)
   old_boundary=bool(len(g) and day>=g.index.min().normalize()+pd.Timedelta(days=1) and day<g.index.max().normalize())
   if not (hr_dates[0]<day<hr_dates[-1] or old_boundary):
    daudit.append('boundary day');continue
   hp=f/f'{s}_{day:%Y-%m-%d}_HR.csv'
   if not hp.exists():daudit.append('HR day unavailable');continue
   h=read(hp);q=num(h.QRS);rr=num(h.RR);hr=num(h.HR)
   med=rr.rolling(21,center=True,min_periods=5).median()
   ok=q.between(0,86399999)&rr.between(273,2000)&hr.between(30,220)&((rr-med).abs()<=.3*med)&((hr-60000/rr).abs()<=1)
   hh=pd.DataFrame({'q':q[ok],'rr':rr[ok],'hr':hr[ok]}).drop_duplicates('q').sort_values('q')
   if hh.empty:daudit.append('no valid HR');continue
   hh['minute']=(hh.q//60000).astype(int)
   mn=hh.groupby('minute').agg(rr=('rr','sum'),hr=('hr','median'))
   mn=mn[mn.rr.between(42000,72000)]
   if len(mn)<.75*1440 or min(((mn.index>=i)&(mn.index<i+360)).sum() for i in (0,360,720,1080))<.6*360:
    daudit.append('HR coverage');continue
   gg=g.loc[(g.index>=day)&(g.index<end)]
   # Unique occupied 5-minute slots, not raw row count.
   gg=gg.groupby(gg.index.floor('5min')).median()
   old_cgm=bool(old_boundary and len(gg)>=.8*288 and min(((gg.index>=day+i*60*M)&(gg.index<day+(i+6)*60*M)).sum() for i in (0,6,12,18))>=.6*72)
   if not old_cgm:daudit.append('R22 retained without old CGM criterion')
   mm=meal[(meal.t>=day)&(meal.t<end)]
   carbs=float(mm.c.sum()) if len(mm)>0 and mm.c.notna().all() else np.nan
   # Heart-rate exposure in valid minutes, not a direct measure of work or PA.
   above=float((mn.hr>vt1).mean()*1440);above2=float((mn.hr>vt2).mean()*1440)
   awake=mn[(mn.index>=360)&(mn.index<1380)]
   awake_dose=float((awake.hr>vt1).mean()*1020) if len(awake)>=.75*1020 else np.nan
   iv=a[(a.st<end)&(a.en>day)]
   # Exclude days with CPET testing as logged activity; do not count lab tests as habitual activity.
   if ac and iv[ac].astype(str).str.contains('cpet',case=False).any():
    daudit.append('CPET day');continue
   mins=0.;nonwalk=0.;logged=0
   for _,r in iv.iterrows():
    dur=(min(r.en,end)-max(r.st,day))/M
    mins+=dur
    if ac and not any(w in str(r[ac]).lower() for w in ('walk','run','hike','jog')):nonwalk+=dur
   if ac:
    for m in mn.index:
     t=day+int(m)*M
     if ((iv.st<=t)&(iv.en>t)).any():logged+=int(mn.loc[m,'hr']>vt1)
   dayrows.append(dict(person=person,session=s,day=day,steps=float(row.steps),dose=above,dose2=above2,awake=awake_dose,hr_minutes=len(mn),cgm_bins=len(gg),cv=100*float(gg.std(ddof=1)/gg.mean()),mean=float(gg.mean()),carbs=carbs,mealcount=len(mm),weekend=int(day.weekday()>=5),activity_minutes=mins,nonwalk_minutes=nonwalk if ac else np.nan,logged_dose=logged if ac else np.nan,observed_vt1=int((mn.hr>vt1).sum()),observed_vt2=int((mn.hr>vt2).sum()),dose_minus5=float((mn.hr>vt1-5).mean()*1440),dose_plus5=float((mn.hr>vt1+5).mean()*1440)))
   # Add every documented domain, retaining provenance in column prefixes.
   rec=dayrows[-1]
   rec.update(sb);rec.update(cpb);rec.update(question_row(person,s,day));rec.update(sleep_row(sl,day));rec.update(hrv_features(hh))
   rec['r22__old_cgm']=int(old_cgm)
   rec.update(acc_day_features(f,s,day,mn,vt1))
   rec.update({'hr__mean':float(mn.hr.mean()),'hr__sd':float(mn.hr.std()),'hr__p95':float(mn.hr.quantile(.95)),'hr__night_clock_mean':float(mn.loc[mn.index<360,'hr'].mean()),'hr__vt1':float(vt1),'hr__vt2':float(vt2),'hr__peak':float(peak),'cgm__sd':float(gg.std()),'cgm__median':float(gg.median()),'cgm__p05':float(gg.quantile(.05)),'cgm__p95':float(gg.quantile(.95)),'cgm__mean_abs_diff':float(np.abs(np.diff(gg.to_numpy())[np.diff(gg.index.asi8)==300000000000]).mean()) if len(gg)>1 else np.nan})
   # Macronutrient summaries are preferred over arbitrary inferred units.
   dc=day_col(dm)
   if dc:
    dr=dm[time(dm[dc]).dt.normalize()==day]
    rec.update(feature_row(dr,'nutrition',[dc]))
   for col in meal.columns:
    k=normkey(col)
    if any(t in k for t in ('calor','protein','carb','sugar','fat','energy','kcal')) and not is_excluded(k):
     vv=num(mm[col]);rec['meal__'+k]=float(vv.sum()) if len(vv) and vv.notna().all() else np.nan
   # Activity types and logged zone times. Use day overlap weighting for numeric zones only.
   if ac:
    for typ,grp in iv.groupby(ac):
     k=normkey(typ)
     if k and len(k)<=40:
      rec['sport__minutes_'+k]=float(sum((min(r.en,end)-max(r.st,day))/M for _,r in grp.iterrows()))
   # R14 simulation was completed separately; avoid rerunning it in the expensive feature pass.

   daudit.append('included')
 except Exception as e:daudit.append('session '+type(e).__name__+': '+str(e)[:100])
print('R12 STEPS SCHEMAS:',json.dumps([list(x) for x in sorted(schemas)]))
print('R12 AUDIT:',json.dumps(pd.Series(daudit,dtype=str).value_counts().to_dict()))
dd=pd.DataFrame(dayrows)
if dd.empty:
 print('R12 NO ELIGIBLE DAYS');sys.exit(0)
# Prevent overlapping repeated recording sessions from producing duplicate person-days.
dupe=int(dd.duplicated(['person','day'],keep=False).sum())
dd=dd[~dd.duplicated(['person','day'],keep=False)].copy()
print('R12 SAMPLE:',json.dumps({'days':len(dd),'people':int(dd.person.nunique()),'sessions':int(dd.session.nunique()),'duplicate_days_removed':dupe,'diet_complete':int(dd.carbs.notna().sum())}))
if dd.empty:sys.exit(0)

# R26: follow-up sensitivity, frozen comparisons before execution, not preregistered.
if '--legacy' not in sys.argv:
 from sklearn.linear_model import LogisticRegression
 from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
 from sklearn.neural_network import MLPClassifier
 from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
 from sklearn.impute import SimpleImputer
 from sklearn.preprocessing import StandardScaler
 from sklearn.pipeline import make_pipeline
 from sklearn.model_selection import GroupKFold
 from scipy.special import logit
 import warnings
 from sklearn.exceptions import ConvergenceWarning
 warnings.filterwarnings('ignore',category=ConvergenceWarning)
 def weights20(g):
  return 1/pd.Series(g).groupby(g).transform('size').to_numpy()
 def loss20(y,p,g):
  return float(np.average((y-p)**2,weights=weights20(g)))
 def fit20(cols,C,X,y,g):
  m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=C,max_iter=1000))
  m.fit(X[cols],y,logisticregression__sample_weight=weights20(g)/weights20(g).mean())
  return m
 def calibrate20(p,y,g):
  # Shrunk sigmoid recalibration, fit only from inner out-of-fold scores.
  x=logit(np.clip(p,1e-5,1-1e-5)).reshape(-1,1)
  m=LogisticRegression(C=1.,max_iter=1000)
  m.fit(x,y,sample_weight=weights20(g)/weights20(g).mean())
  return m
 def apply20(m,p):
  return m.predict_proba(logit(np.clip(p,1e-5,1-1e-5)).reshape(-1,1))[:,1]
 def choose20(y,p,g):
  # High sensitivity rule fixed before outer testing; specificity maximized subject to sensitivity >= 0.80.
  fpr,tpr,thr=roc_curve(y,p,sample_weight=weights20(g),drop_intermediate=False)
  ok=np.flatnonzero((tpr>=.80)&np.isfinite(thr))
  if not len(ok):return 0.
  return float(thr[ok[np.argmin(fpr[ok])]])
 def crossfit20(z,y,g,cols,seed):
  raw=np.full(len(z),np.nan);cal=raw.copy();dec=raw.copy();dec50=raw.copy();thr=raw.copy()
  outer=GroupKFold(n_splits=5,shuffle=True,random_state=seed)
  for tr,te in outer.split(z,y,g):
   if len(np.unique(y[tr]))<2:
    raw[te]=cal[te]=y[tr].mean();dec[te]=float(y[tr].mean()>=.5);dec50[te]=dec[te];thr[te]=.5;continue
   candidates=[]
   for C in (.01,.1,1.,10.):
    ip=np.full(len(tr),np.nan)
    for a,b in GroupKFold(n_splits=4,shuffle=True,random_state=seed).split(z.iloc[tr],y[tr],g[tr]):
     if len(np.unique(y[tr[a]]))<2:ip[b]=y[tr[a]].mean();continue
     m=fit20(cols,C,z.iloc[tr[a]],y[tr[a]],g[tr[a]])
     ip[b]=m.predict_proba(z.iloc[tr[b]][cols])[:,1]
    candidates.append((loss20(y[tr],ip,g[tr]),C,ip))
   _,C,ip=min(candidates,key=lambda x:x[0])
   m=fit20(cols,C,z.iloc[tr],y[tr],g[tr]);rp=m.predict_proba(z.iloc[te][cols])[:,1]
   cm=calibrate20(ip,y[tr],g[tr]);cp=apply20(cm,rp);ic=apply20(cm,ip)
   t=choose20(y[tr],ic,g[tr])
   raw[te]=rp;cal[te]=cp;dec[te]=(cp>=t);dec50[te]=(rp>=.5);thr[te]=t
  return dict(raw=raw,cal=cal,dec=dec,dec50=dec50,threshold=thr)
 def within20(y,p,g):
  vals=[];people=[]
  for person in np.unique(g):
   ix=np.flatnonzero(g==person);a=p[ix][y[ix]==1];b=p[ix][y[ix]==0]
   if len(a) and len(b):
    vals.append(float(np.mean((a[:,None]>b[None,:])+.5*(a[:,None]==b[None,:]))));people.append(person)
  return pd.Series(vals,index=people,dtype=float)
 def metrics20(y,p,g,d):
  w=weights20(g);pos=y==1;neg=~pos
  se=float(np.average(d[pos],weights=w[pos]));sp=float(np.average(1-d[neg],weights=w[neg]))
  ppv=float(np.average(y[d==1],weights=w[d==1])) if (d==1).any() else np.nan
  npv=float(np.average(1-y[d==0],weights=w[d==0])) if (d==0).any() else np.nan
  return dict(auc=float(roc_auc_score(y,p,sample_weight=w)),ap=float(average_precision_score(y,p,sample_weight=w)),brier=loss20(y,p,g),sensitivity=se,specificity=sp,ppv=ppv,npv=npv,balanced_accuracy=(se+sp)/2,within_auc=float(within20(y,p,g).mean()))

 def draw_weights19(groups,B=3000):
  ug,inv=np.unique(groups,return_inverse=True);counts=np.bincount(inv);weights=1/counts[inv]
  b=rng19.multinomial(len(ug),np.full(len(ug),1/len(ug)),size=B)
  return weights,b[:,inv]*weights[None,:],len(ug)
 def auc_boot19(y,p,w,W):
  i=np.flatnonzero(y==1);j=np.flatnonzero(y==0)
  if not len(i) or not len(j):return np.nan,np.full(len(W),np.nan)
  K=(p[i,None]>p[j][None,:]).astype(float)+.5*(p[i,None]==p[j][None,:])
  a=W[:,i];b=W[:,j];den=a.sum(axis=1)*b.sum(axis=1)
  est=np.einsum('ij,ij->i',a@K,b)/np.where(den>0,den,np.nan)
  point=float(w[i]@K@w[j]/(w[i].sum()*w[j].sum()))
  return point,est
 def avg_boot19(x,w,W):
  return float(np.average(x,weights=w)),(W@x)/W.sum(axis=1)

 rng19=np.random.default_rng(2026120926)
 dd['logsteps']=np.log1p(dd.steps)
 base=['logsteps','r22__joint_rms','r22__joint_mad']
 dist=base+['r26_q'+str(p) for p in (10,50,75,90,95,99)]+['r26_cv']
 ig=['r26_enmo','r26_enmo_q90','r26_ig']
 jerks=['r22__joint_jerk','r22__joint_jerk_lp10','r22__joint_jerk_25hz']
 req=['r22__joint_dose']+dist+jerks
 q=dd.dropna(subset=req).reset_index(drop=True)
 if q.person.nunique()<20:raise RuntimeError('insufficient main matched sample')
 print('R26 AUDIT:',dict(people=q.person.nunique(),days=len(q),scale_candidates=q.r26_scale_candidate.value_counts().to_dict(),ig_valid=int(q.r26_ig.notna().sum())))
 grids={'logistic':[.01,.1,1.,10.],'RF':[(3,5),(6,3),(None,5)],'HGB':[(3,.1),(7,1.),(15,5.)],'MLP':[((8,),.1),((16,8),1.),((16,8),.1)]}
 def model26(alg,param,seed):
  if alg=='logistic':m=LogisticRegression(C=param,max_iter=1000)
  elif alg=='RF':m=RandomForestClassifier(n_estimators=200,max_depth=param[0],min_samples_leaf=param[1],random_state=seed,n_jobs=2)
  elif alg=='HGB':m=HistGradientBoostingClassifier(max_leaf_nodes=param[0],l2_regularization=param[1],max_iter=100,min_samples_leaf=10,early_stopping=False,random_state=seed)
  else:m=MLPClassifier(hidden_layer_sizes=param[0],alpha=param[1],solver='lbfgs',max_iter=500,random_state=seed)
  return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),m)
 def fit26(alg,param,X,y,g,seed):
  m=model26(alg,param,seed);name=m.steps[-1][0];w=weights20(g);m.fit(X,y,**{name+'__sample_weight':w/w.mean()});return m
 def oof26(z,y,g,cols,alg,seed=20):
  p=np.full(len(z),np.nan);raw=p.copy()
  for tr,te in GroupKFold(n_splits=5,shuffle=True,random_state=seed).split(z,y,g):
   if len(np.unique(y[tr]))<2:p[te]=raw[te]=y[tr].mean();continue
   candidates=[]
   for param in grids[alg]:
    ip=np.full(len(tr),np.nan)
    for a,b in GroupKFold(n_splits=4,shuffle=True,random_state=seed).split(z.iloc[tr],y[tr],g[tr]):
     if len(np.unique(y[tr[a]]))<2:ip[b]=y[tr[a]].mean();continue
     m=fit26(alg,param,z.iloc[tr[a]][cols],y[tr[a]],g[tr[a]],seed)
     ip[b]=m.predict_proba(z.iloc[tr[b]][cols])[:,1]
    candidates.append((loss20(y[tr],ip,g[tr]),param,ip))
   _,param,ip=min(candidates,key=lambda x:x[0]);m=fit26(alg,param,z.iloc[tr][cols],y[tr],g[tr],seed)
   raw[te]=m.predict_proba(z.iloc[te][cols])[:,1];p[te]=apply20(calibrate20(ip,y[tr],g[tr]),raw[te])
  return p,raw
 allres=[];allcmp=[]
 samples=[('all',q,dist),('IG_complete',q.dropna(subset=ig).reset_index(drop=True),dist+ig)]
 for sample,z,features in samples:
  if z.person.nunique()<20:continue
  y=(z.r22__joint_dose.to_numpy()>=20).astype(int);g=z.person.to_numpy()
  if min(y.sum(),len(y)-y.sum())<20:continue
  w,W,n=draw_weights19(g,B=5000)
  sets={'base':base,'distribution':dist,'strong':features}
  if sample=='all':sets.pop('strong')
  sets0=sets.copy()
  for b,cols in sets0.items():
   # Compare the identical preprocessing and model class, not different algorithms.
   sets[b+'_jerk']=cols+[jerks[0]]
  for alg in grids:
   stats={}
   for name,cols in sets.items():
    p,raw=oof26(z,y,g,cols,alg)
    a,ab=auc_boot19(y,p,w,W);b,bb=avg_boot19((p-y)**2,w,W)
    stats[name]=(a,ab,b,bb)
    allres.append(dict(sample=sample,algorithm=alg,model=name,people=n,days=len(y),positive=int(y.sum()),auc=a,raw_auc=roc_auc_score(y,raw,sample_weight=w),brier=b,ap=average_precision_score(y,p,sample_weight=w)))
   for b in sets0:
    a=stats[b+'_jerk'];r=stats[b]
    for metric,delta,draw in [('AUC',a[0]-r[0],a[1]-r[1]),('Brier',r[2]-a[2],r[3]-a[3])]:
     v=draw[np.isfinite(draw)];lo,hi=np.quantile(v,[.025,.975]);p=min(1.,2*min((1+sum(v<=0))/(1+len(v)),(1+sum(v>=0))/(1+len(v))))
     allcmp.append(dict(sample=sample,algorithm=alg,reference=b,metric=metric,estimate=delta,lo=lo,hi=hi,p_boot=p))
  print('R26 SAMPLE COMPLETE:',sample,flush=True)
 for name,rows in [('benchmark',allres),('contrasts',allcmp)]:
  t=pd.DataFrame(rows)
  if 'p_boot' in t:t['holm_all']=multipletests(t.p_boot,method='holm')[1]
  t.to_csv(out/('r26_'+name+'.csv'),index=False);print('R26 '+name.upper()+':');print(t.to_string(index=False))
 sys.exit(0)

print('R12 DESCRIPTIVES:',dd[['steps','dose','dose2','hr_minutes','cgm_bins','cv','mean','carbs']].describe().to_string())
rng=np.random.default_rng(2026120713)
def ci_mean(a):
 a=np.asarray(a,float);a=a[np.isfinite(a)]
 if len(a)<2:return [float(a.mean()),None,None] if len(a) else [None,None,None]
 b=rng.choice(a,(4000,len(a)),replace=True).mean(axis=1)
 return [float(a.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975))]
# Within-person near-equal step days (within 10% AND <=1000 steps).
pairs=[]
for person,q in dd.groupby('person'):
 vals=q.to_dict('records')
 for i in range(len(vals)):
  for j in range(i):
   a,b=vals[i],vals[j];gap=abs(a['steps']-b['steps'])
   if gap<=1000 and gap<=.1*(a['steps']+b['steps'])/2:
    pairs.append(dict(person=person,step_gap=gap,dose_gap=abs(a['dose']-b['dose']),dose2_gap=abs(a['dose2']-b['dose2']),large_gap=float(abs(a['dose']-b['dose'])>=30),same_session=a['session']==b['session'],both_nonwalk_zero=a['nonwalk_minutes']==b['nonwalk_minutes']==0))
p=pd.DataFrame(pairs)
if not p.empty:
 for label,q in [('all',p),('same_session',p[p.same_session]),('no_logged_nonwalking',p[p.both_nonwalk_zero])]:
  if len(q):
   x=q.groupby('person')[['step_gap','dose_gap','dose2_gap','large_gap']].mean()
   print('R12 STEP-MATCHED:',label,json.dumps({'pairs':len(q),'people':len(x),'metrics':{c:ci_mean(x[c]) for c in x}}))
# Within-person rank correlation of steps and VT1 exposure; equal participant weighting.
cors=[]
for _,q in dd.groupby('person'):
 if len(q)>=3 and q.steps.nunique()>1 and q.dose.nunique()>1:
  cors.append(q.steps.corr(q.dose,method='spearman'))
print('R12 WITHIN CORRELATION:',json.dumps({'people':len(cors),'mean_rho_ci':ci_mean(cors)}))
dd['steps_k']=dd.steps/1000;dd['dose30']=dd.dose/30;dd['dose2_30']=dd.dose2/30;dd['awake30']=dd.awake/30
dd['carbs100']=dd.carbs/100;dd['hrcov']=dd.hr_minutes/1440;dd['cgmcov']=dd.cgm_bins/288
dd['activity60']=dd.activity_minutes/60;dd['nonwalk60']=dd.nonwalk_minutes/60
cov=['steps_k','carbs100','mealcount','weekend','hrcov','cgmcov']
results=[]
def fit12(data,label,outcome='cv',x='dose30',cs=None,equal=False,group='person'):
 cs=cov if cs is None else cs
 q=data.dropna(subset=[outcome,x]+cs).copy()
 q=q[q.groupby(group)[group].transform('size')>=2]
 if q.person.nunique()<15 or len(q)<q[group].nunique()+20:
  print('R12 SKIP:',label,len(q),q.person.nunique());return
 yy,zz=dmatrices(outcome+' ~ '+' + '.join(cs+['C('+group+')']),q,return_type='dataframe')
 y=yy.to_numpy().ravel();Z=zz.to_numpy();xx=q.loc[zz.index,x].to_numpy()
 w=1/q.loc[zz.index].groupby('person').person.transform('size').to_numpy() if equal else np.ones(len(y))
 _,R,piv=qr(Z*np.sqrt(w[:,None]),mode='economic',pivoting=True)
 d=np.abs(np.diag(R));rank=int((d>np.finfo(float).eps*max(Z.shape)*d[0]).sum());Z=Z[:,sorted(piv[:rank])]
 X=np.column_stack([Z,xx]);G=q.loc[zz.index,'person'].to_numpy()
 if np.linalg.matrix_rank(X)<=rank or len(y)-rank-1<10:print('R12 NONESTIMABLE:',label);return
 fit=sm.WLS(y,X,weights=w).fit(cov_type='cluster',cov_kwds={'groups':G},use_t=True)
 l,u=fit.conf_int()[-1]
 results.append(dict(spec=label,outcome=outcome,predictor=x,people=q.person.nunique(),days=len(q),coef=fit.params[-1],lo=l,hi=u,p=fit.pvalues[-1]))
 return q,y,Z,X,G,fit
main=fit12(dd,'primary_VT1_CV')
fit12(dd,'equal_participant',equal=True)
fit12(dd,'VT2_CV',x='dose2_30')
fit12(dd,'daytime_VT1_CV',x='awake30')
fit12(dd[dd.hr_minutes>=.85*1440],'higher_HR_coverage')
fit12(dd,'adjust_logged_activity',cs=cov+['activity60','nonwalk60'])
fit12(dd[dd.nonwalk_minutes==0],'no_logged_nonwalking')
fit12(dd,'same_session',group='session')
fit12(dd,'secondary_mean_glucose',outcome='mean')
# Lagged endpoint with exact calendar adjacency and same session; adjust prior CV.
lag=dd.merge(dd[['person','session','day','cv']].assign(day=lambda t:t.day-pd.Timedelta(days=1)).rename(columns={'cv':'next_cv'}),on=['person','session','day'],how='inner')
fit12(lag,'secondary_nextday_CV',outcome='next_cv',cs=cov+['cv'])
if main:
 q,y,Z,X,G,fit=main;uniq=np.unique(G);ix=[np.flatnonzero(G==p) for p in uniq]
 loo=[np.linalg.lstsq(X[G!=p],y[G!=p],rcond=None)[0][-1] for p in uniq]
 print('R12 LOO:',json.dumps({'min':float(min(loo)),'max':float(max(loo)),'positive_fraction':float(np.mean(np.asarray(loo)>0))}))
 null=sm.OLS(y,Z).fit();pinv=np.linalg.pinv(X);bread=np.linalg.pinv(X.T@X);n,k=X.shape;ng=len(ix);corr=ng/(ng-1)*(n-1)/(n-k)
 def t12(y):
  b=pinv@y;r=y-X@b;score=np.stack([X[j].T@r[j] for j in ix])
  se=np.sqrt(max(0.,corr*np.sum((score@bread[-1])**2)))
  return b[-1]/se if se>0 else np.nan
 obs=t12(y);ds=[]
 for _ in range(4999):
  sign=np.ones(n)
  for j,ss in zip(ix,rng.choice([-1.,1.],ng)):sign[j]=ss
  ds.append(t12(null.fittedvalues+null.resid*sign))
 ds=np.asarray(ds);ds=ds[np.isfinite(ds)]
 print('R12 WILD:',json.dumps({'t':obs,'p':float((1+(np.abs(ds)>=abs(obs)).sum())/(len(ds)+1)),'draws':len(ds)}))
# Participant-held-out same-day prediction (not future forecast).
pq=dd.dropna(subset=['cv','dose30']+cov).reset_index(drop=True)
if pq.person.nunique()>=15:
 pred={k:np.full(len(pq),np.nan) for k in ('steps','combined')}
 for tr,te in LeaveOneGroupOut().split(pq,groups=pq.person):
  for name,cols in [('steps',cov),('combined',cov+['dose30'])]:
   model=make_pipeline(StandardScaler(),Ridge(alpha=10));model.fit(pq.iloc[tr][cols],pq.cv.iloc[tr]);pred[name][te]=model.predict(pq.iloc[te][cols])
 e=pd.DataFrame({k:np.abs(v-pq.cv.to_numpy()) for k,v in pred.items()});e['person']=pq.person
 e=e.groupby('person').mean()
 print('R12 LOSO:',json.dumps({'people':len(e),'days':len(pq),'steps_mae':float(e.steps.mean()),'combined_mae':float(e.combined.mean()),'improvement_ci':ci_mean(e.steps-e.combined)}))
if results:
 t=pd.DataFrame(results);t['holm_all']=multipletests(t.p,method='holm')[1]
 t.to_csv(out/'daily_threshold_r12.csv',index=False);print('R12 MODELS:');print(t.to_string(index=False))

# Round 13: robustness of within-person step/threshold discordance, not criterion validity.
# Prespecified here for subsequent exploratory check; arbitrary cutoffs are not health guidelines.
r13=[]
for label,data,dose in [
 ('base',dd,'dose'),('observed_minutes',dd,'observed_vt1'),
 ('coverage_95pct',dd[dd.hr_minutes>=.95*1440],'dose'),
 ('daytime',dd,'awake'),('VT1_minus_5bpm',dd,'dose_minus5'),
 ('VT1_plus_5bpm',dd,'dose_plus5'),('no_logged_nonwalking',dd[dd.nonwalk_minutes==0],'dose')]:
 for tol,cap in [(0.05,500),(0.10,1000),(0.15,1500)]:
  pp=[]
  for person,q in data.dropna(subset=[dose]).groupby('person'):
   vals=q.to_dict('records')
   for i in range(len(vals)):
    for j in range(i):
     a,b=vals[i],vals[j]
     if a['session']!=b['session']:continue
     gap=abs(a['steps']-b['steps'])
     if gap>cap or gap>tol*(a['steps']+b['steps'])/2:continue
     d=abs(a[dose]-b[dose])
     pp.append(dict(person=person,gap=d,large=float(d>=30),stepgap=gap))
  if pp:
   pp=pd.DataFrame(pp);z=pp.groupby('person')[['gap','large','stepgap']].mean()
   m,l,u=ci_mean(z.gap);pr,pl,pu=ci_mean(z.large)
   r13.append(dict(spec=label,tolerance=tol,pairs=len(pp),people=len(z),mean_gap=m,lo=l,hi=u,large_gap=pr,large_lo=pl,large_hi=pu,step_gap=z.stepgap.mean()))
if r13:
 t13=pd.DataFrame(r13);t13.to_csv(out/'daily_discordance_r13.csv',index=False);print('R13 MATCHED ROBUSTNESS:');print(t13.to_string(index=False))
# Directional disagreement for substantially different step days, within session.
# Ties reported separately; each participant contributes equally.
order=[]
for person,q in dd.groupby('person'):
 vals=q.to_dict('records')
 for i in range(len(vals)):
  for j in range(i):
   a,b=vals[i],vals[j]
   if a['session']!=b['session']:continue
   sd=a['steps']-b['steps'];hd=a['dose']-b['dose']
   if abs(sd)<2000 or abs(sd)<.2*(a['steps']+b['steps'])/2:continue
   order.append(dict(person=person,reverse=float(sd*hd<0),tie=float(hd==0),reverse10=float(sd*hd<0 and abs(hd)>=10),reverse30=float(sd*hd<0 and abs(hd)>=30)))
if order:
 o=pd.DataFrame(order);z=o.groupby('person').mean(numeric_only=True)
 print('R13 ORDER:',json.dumps({'people':len(z),'pairs':len(o),'rates':{c:ci_mean(z[c]) for c in z}}))
# How often does a day meet an illustrative step cutoff but not HR-exposure cutoff, or vice versa?
# These are not equivalent constructs; do not label false positives or false negatives.
ct=[]
for step in (7000,8000,10000,12000):
 for minutes in (10,20,30):
  q=dd.copy();a=q.steps>=step;b=q.dose>=minutes
  q['highstep_lowhr']=(a&~b).astype(float);q['lowstep_highhr']=(~a&b).astype(float)
  q['both']=(a&b).astype(float);q['neither']=(~a&~b).astype(float)
  z=q.groupby('person')[['highstep_lowhr','lowstep_highhr','both','neither']].mean()
  z['discordance']=z.highstep_lowhr+z.lowstep_highhr
  for c in z:
   m,l,u=ci_mean(z[c]);ct.append(dict(step_cutoff=step,minutes_cutoff=minutes,metric=c,estimate=m,lo=l,hi=u,people=len(z),days=len(q)))
ct=pd.DataFrame(ct);ct.to_csv(out/'daily_cutoff_sensitivity_r13.csv',index=False)
print('R13 CUTOFFS:');print(ct[ct.metric=='discordance'].to_string(index=False))
# Within-day contribution of logged nonwalking activity: observational, not mechanism.
q=dd.dropna(subset=['nonwalk60']).copy()
fit13=[]
for x in ('nonwalk60','activity60'):
 cs=['steps_k','weekend','hrcov']
 q2=q.copy()
 if x=='nonwalk60':
  q2['walk60']=(q2.activity_minutes-q2.nonwalk_minutes)/60
  cs+=['walk60']
 q2=q2.dropna(subset=['dose',x]+cs);q2=q2[q2.groupby('person').person.transform('size')>=2]
 if q2.person.nunique()<15:continue
 fit=smf.ols('dose ~ '+x+' + '+' + '.join(cs)+' + C(person)',q2).fit(cov_type='cluster',cov_kwds={'groups':q2.person},use_t=True)
 l,u=fit.conf_int().loc[x];fit13.append(dict(predictor=x,n=q2.person.nunique(),days=len(q2),coef=fit.params[x],lo=l,hi=u,p=fit.pvalues[x]))
if fit13:
 t=pd.DataFrame(fit13);t['holm']=multipletests(t.p,method='holm')[1];t.to_csv(out/'daily_activity_context_r13.csv',index=False);print('R13 ACTIVITY CONTEXT:');print(t.to_string(index=False))

# Public artifact aggregate only.

# R14: aggregate results only, participant-equal weighting and participant-level bootstrap.
ss=pd.DataFrame(sampling)
if not ss.empty:
 ss=ss.merge(dd[['person','session','day']],on=['person','session','day'],how='inner',validate='many_to_one')
 print('R14 SAMPLE:',json.dumps({'people':ss.person.nunique(),'days':ss[['person','day']].drop_duplicates().shape[0]}))
 metrics=['schedule_coverage','bias','mae','rmse2','within5','within10','p90_abs','zero_when_positive','disagree10','disagree30','fn10','fn30','fp10','fp30']
 table=[]
 for subset,frame in [('all',ss),('coverage95',ss[ss.coverage>=.95]),('reference_at_least10',ss[ss.reference>=10])]:
  for key,gp in frame.groupby(['region','threshold','interval','mode']):
   pp=gp.groupby('person')[metrics].mean()
   for metric in metrics:
    vv=pp[metric].dropna().to_numpy()
    if len(vv)<8:continue
    vals=ci_mean(vv)
    if metric=='rmse2': vals=np.sqrt(np.maximum(vals,0)).tolist()
    table.append(dict(subset=subset,region=key[0],threshold=key[1],interval=key[2],mode=key[3],metric='rmse' if metric=='rmse2' else metric,people=len(vv),days=int(gp[metric].notna().sum()),mean=vals[0],lo=vals[1],hi=vals[2]))
 tt=pd.DataFrame(table);tt.to_csv(out/'sampling_r14.csv',index=False)
 sel=tt[(tt.subset=='all')&(tt.region=='day')&(tt.threshold=='VT1')&(tt.metric.isin(['mae','within5','disagree30','fn30','zero_when_positive','schedule_coverage']))]
 print('R14 MAIN:');print(sel.to_string(index=False))
 print('R14 SENSITIVITY:');print(tt[(tt.region=='day')&(tt.mode=='periodic_all_phases')&(tt.metric=='mae')].to_string(index=False))
 # Matched random versus systematic on identical person-days, metrics and threshold.
 pri=ss[(ss.region=='day')&(ss.threshold=='VT1')]
 pi=pri.pivot(index=['person','session','day','interval'],columns='mode',values='mae').dropna().reset_index()
 dif=[]
 for k,gp in pi.groupby('interval'):
  delta=(gp.periodic_all_phases-gp.stratified_random).groupby(gp.person).mean()
  v=ci_mean(delta);dif.append(dict(interval=k,people=len(delta),days=len(gp),random_mae_improvement=v[0],lo=v[1],hi=v[2]))
 pd.DataFrame(dif).to_csv(out/'sampling_strategy_r14.csv',index=False);print('R14 STRATEGY:');print(pd.DataFrame(dif).to_string(index=False))
 # Proposed accuracy targets, expressly not clinical thresholds: 90% of phase-specific estimates
 # within 5 minutes and <=5% discordance for 30-minute exposure, using lower/upper CIs.
 grid=tt[(tt.subset=='all')&(tt.region=='day')&(tt.threshold=='VT1')&(tt.mode=='periodic_all_phases')]
 targets=[]
 for k in (2,5,10,15,30,60):
  a=grid[(grid.interval==k)&(grid.metric=='within5')];b=grid[(grid.interval==k)&(grid.metric=='disagree30')]
  if len(a) and len(b):targets.append(dict(interval=k,within5=float(a.iloc[0]['mean']),lower=float(a.iloc[0].lo),discordance=float(b.iloc[0]['mean']),upper=float(b.iloc[0].hi),meets=bool(a.iloc[0].lo>=.9 and b.iloc[0].hi<=.05)))
 print('R14 DESIGN TARGETS:',json.dumps(targets))
else:print('R14 NO SAMPLING RECORDS')


# R17: focused, theory-based within-person analysis, exploratory not preregistered.
# The official questionnaire codebook identifies physical and mental scores as 1-5.
# "Objective" physical rating remains a self-report; sport objective code 3 is competition.
print('R17 AUDIT:',json.dumps(r15audit))
print('R17 HRV QC:')
hv=[v for v in dd if v.startswith('hrv__')]
if hv:print(dd[hv].describe().to_string())
d17=dd.copy()
for nm in ('physical_load_objective','physical_load_subjective','mental_load','sleep_quality','sport_activity_today','sport_load_objective','sport_load_subjective','physical_pain','illness_symptoms','digestive_issues'):
 col='question__'+nm
 d17[nm]=pd.to_numeric(d17[col],errors='coerce') if col in d17 else np.nan
 hi=5 if nm in ('physical_load_objective','physical_load_subjective','mental_load','sleep_quality') else (3 if nm.startswith('sport_load_') else 1)
 lo=1 if hi>1 else 0
 d17.loc[~d17[nm].between(lo,hi),nm]=np.nan
 print('R17 RATING:',nm,json.dumps({str(k):int(v) for k,v in d17[nm].value_counts().sort_index().items()}))
d17['logdose']=np.log1p(d17.dose)
d17['logsteps']=np.log1p(d17.steps)
d17['logactivity']=np.log1p(d17.activity_minutes)
d17['sleepdur']=pd.to_numeric(d17.get('sleep__duration_minutes',np.nan),errors='coerce')
d17.loc[~d17.sleepdur.between(60,960),'sleepdur']=np.nan
d17['acc']=d17.get('acc__log_rms_mean',np.nan)
d17['hrmean']=d17.get('hr__mean',np.nan)
d17['nightHR']=d17.get('hr__night_clock_mean',np.nan)
d17['nightHRV']=d17.get('hrv__night_clock_lnrmssd',np.nan)
d17['calories']=pd.to_numeric(d17.get('nutrition__calories',np.nan),errors='coerce')
d17['physical_rating_gap']=d17.physical_load_subjective-d17.physical_load_objective
d17['sport_hardness']=d17.sport_load_subjective
d17['sport_high']=np.where(d17.sport_load_objective.isin([1,2]),(d17.sport_load_objective==2).astype(float),np.nan)
d17['sport_race']=np.where(d17.sport_load_objective.notna(),(d17.sport_load_objective==3).astype(float),np.nan)
d17['logcarbs']=np.log1p(d17.carbs)
d17['logcalories']=np.log1p(d17.calories.where(d17.calories>=0))
# Day alignment: sleep file is indexed by waking date per official documentation.
future=d17[['person','session','day','logactivity','logdose','physical_load_subjective','mental_load','sleep_quality','nightHR','nightHRV','cv','sport_activity_today']].copy()
future['day']=future.day-pd.Timedelta(days=1)
future=future.rename(columns={v:'next_'+v for v in future if v not in ('person','session','day')})
lag17=d17.merge(future,on=['person','session','day'],how='inner',validate='one_to_one')
print('R17 SAMPLES:',json.dumps({'days':len(d17),'people':d17.person.nunique(),'consecutive_pairs':len(lag17),'paired_people':lag17.person.nunique()}))
# Descriptive agreement: neither source is a gold standard. No inference from silence in logs.
qa=d17.dropna(subset=['sport_activity_today']).copy()
qa['log_present']=(qa.activity_minutes>0).astype(int)
qa['both']=((qa.sport_activity_today==1)&(qa.log_present==1)).astype(float)
qa['question_only']=((qa.sport_activity_today==1)&(qa.log_present==0)).astype(float)
qa['log_only']=((qa.sport_activity_today==0)&(qa.log_present==1)).astype(float)
qa['neither']=((qa.sport_activity_today==0)&(qa.log_present==0)).astype(float)
a17=qa.groupby('person')[['both','question_only','log_only','neither']].mean()
print('R17 LOG AGREEMENT:',json.dumps({'days':len(qa),'people':len(a17),'rates':{v:ci_mean(a17[v]) for v in a17}}))
gap=d17.dropna(subset=['physical_rating_gap']).copy()
if len(gap):
 gap['positive']=(gap.physical_rating_gap>0).astype(float);gap['negative']=(gap.physical_rating_gap<0).astype(float);gap['equal']=(gap.physical_rating_gap==0).astype(float);gap['absolute']=gap.physical_rating_gap.abs()
 z=gap.groupby('person')[['positive','negative','equal','absolute']].mean()
 print('R17 RATING AGREEMENT:',json.dumps({'days':len(gap),'people':len(z),'rates':{v:ci_mean(z[v]) for v in z}}))
# A priori contrast families for this exploratory round:
# (A) internal vs external correlates of two self-reported daily physical load ratings;
# (B) mental load conditional on motion and cardiac exposure; (C) day-to-next-day association.
# Each tested continuous predictor scaled by pooled within-person SD; rating outcome stays in original units.
specs=[
 ('A','physical_load_objective','acc',['logdose','logactivity','weekend'],'day'),
 ('A','physical_load_objective','logdose',['acc','logactivity','weekend'],'day'),
 ('A','physical_load_subjective','acc',['logdose','logactivity','weekend'],'day'),
 ('A','physical_load_subjective','logdose',['acc','logactivity','weekend'],'day'),
 ('B','physical_load_subjective','mental_load',['physical_load_objective','acc','logdose','logactivity','sleepdur','weekend'],'day'),
 ('B','physical_load_subjective','sleepdur',['physical_load_objective','acc','logdose','logactivity','mental_load','weekend'],'day'),
 ('B','physical_rating_gap','mental_load',['acc','logdose','logactivity','sleepdur','weekend'],'day'),
 ('B','sleep_quality','sleepdur',['mental_load','weekend'],'day'),
 ('B','sleep_quality','nightHR',['sleepdur','mental_load','weekend'],'day'),
 ('B','sleep_quality','nightHRV',['sleepdur','nightHR','mental_load','weekend'],'day'),
 ('B','sport_hardness','logdose',['acc','logactivity','sport_high','weekend'],'sport'),
 ('B','sport_hardness','mental_load',['acc','logdose','logactivity','sport_high','weekend'],'sport'),
 ('C','next_logactivity','mental_load',['logactivity','acc','logdose','sleepdur','weekend'],'lag'),
 ('C','next_logactivity','physical_rating_gap',['logactivity','acc','logdose','sleepdur','weekend'],'lag'),
 ('C','next_logdose','mental_load',['logdose','logactivity','acc','sleepdur','weekend'],'lag'),
 ('C','next_logactivity','sleep_quality',['logactivity','acc','logdose','mental_load','sleepdur','weekend'],'lag'),
 ('C','next_nightHRV','logdose',['nightHRV','nightHR','acc','logactivity','mental_load','sleepdur','weekend'],'lag'),
 ('C','next_nightHR','logdose',['nightHR','acc','logactivity','mental_load','sleepdur','weekend'],'lag'),
 ('C','next_cv','mental_load',['cv','logdose','acc','logcarbs','sleepdur','weekend'],'lag'),
 ('C','next_cv','sleepdur',['cv','logdose','acc','logcarbs','mental_load','weekend'],'lag'),
 ('C','next_cv','nightHRV',['cv','logdose','acc','logcarbs','sleepdur','weekend'],'lag')]
r17=[]
def model17(data,block,y,x,controls,tag='primary',group='person',equal=False,wild=False):
 cols=list(dict.fromkeys([y,x]+controls));z=data.dropna(subset=cols).copy()
 z=z[z.groupby(group)[group].transform('size')>=2].copy()
 if z.person.nunique()<15 or len(z)<z[group].nunique()+len(cols)+12:return
 for v in [x]+controls:
  z[v+'_w']=z[v]-z.groupby(group)[v].transform('mean')
 scale=float(np.sqrt(np.mean(z[x+'_w']**2)))
 if not np.isfinite(scale) or scale<=1e-9:return
 z['main_x']=z[x+'_w']/scale
 yv=z[y].to_numpy(float)
 Z=pd.get_dummies(z[group],dtype=float).to_numpy()
 Z=np.column_stack([Z]+[z[v+'_w'].to_numpy() for v in controls])
 w=1/z.groupby('person').person.transform('size').to_numpy() if equal else np.ones(len(z))
 _,rr,piv=qr(Z*np.sqrt(w[:,None]),mode='economic',pivoting=True)
 diag=np.abs(np.diag(rr));rank=int((diag>np.finfo(float).eps*max(Z.shape)*diag[0]).sum())
 Z=Z[:,sorted(piv[:rank])]
 X=np.column_stack([Z,z.main_x.to_numpy()]);G=z.person.to_numpy()
 if np.linalg.matrix_rank(X)<X.shape[1] or len(z)-X.shape[1]<10:return
 fit=sm.WLS(yv,X,weights=w).fit(cov_type='cluster',cov_kwds={'groups':G},use_t=True)
 l,u=fit.conf_int()[-1]
 row=dict(family=block,outcome=y,predictor=x,spec=tag,n=z.person.nunique(),days=len(z),scale=scale,coef=float(fit.params[-1]),lo=float(l),hi=float(u),p=float(fit.pvalues[-1]))
 if wild:
  # Restricted wild cluster bootstrap, Rademacher weights; only for unweighted primary fits.
  base=sm.OLS(yv,Z).fit();groups=np.unique(G);ix=[np.flatnonzero(G==p) for p in groups]
  pinv=np.linalg.pinv(X);bread=np.linalg.pinv(X.T@X);n,k=X.shape;ng=len(ix);factor=ng/(ng-1)*(n-1)/(n-k)
  def tstat(y0):
   beta=pinv@y0;err=y0-X@beta
   score=np.array([np.sum((X[j]@bread[:,-1])*err[j]) for j in ix])
   return beta[-1]/np.sqrt(max(factor*np.sum(score**2),1e-18))
  obs=tstat(yv);draw=[]
  for _ in range(1999):
   mult=np.ones(n)
   for jj,sign in zip(ix,rng.choice([-1.,1.],ng)):mult[jj]=sign
   draw.append(tstat(base.fittedvalues+base.resid*mult))
  row['wild_p']=float((1+(np.abs(draw)>=abs(obs)).sum())/(len(draw)+1))
  loo=[np.linalg.lstsq(X[G!=g],yv[G!=g],rcond=None)[0][-1] for g in groups]
  row['loo_same_direction']=float(np.mean(np.sign(loo)==np.sign(row['coef'])))
 r17.append(row)
for block,y,x,cs,source in specs:
 data=lag17 if source=='lag' else d17[d17.sport_load_objective.isin([1,2])] if source=='sport' else d17
 model17(data,block,y,x,cs,wild=True)
 model17(data,block,y,x,cs,tag='equal_person',equal=True)
 model17(data,block,y,x,cs,tag='session_FE',group='session')
 model17(data[data.hr_minutes>=.90*1440],block,y,x,cs,tag='higher_coverage')
if r17:
 t=pd.DataFrame(r17);t['holm_primary']=np.nan;t['holm_wild']=np.nan
 idx=t.spec=='primary';t.loc[idx,'holm_primary']=multipletests(t.loc[idx,'p'],method='holm')[1]
 iw=idx&t.wild_p.notna();t.loc[iw,'holm_wild']=multipletests(t.loc[iw,'wild_p'],method='holm')[1]
 t['holm_all']=multipletests(t.p,method='holm')[1]
 t.to_csv(out/'r17_within_person.csv',index=False)
 print('R17 PRIMARY:');print(t[idx].to_string(index=False))
 print('R17 SENSITIVITY:');print(t[~idx].to_string(index=False))
else:print('R17 NO ESTIMABLE MODELS')

# R18: within-person concordance across evaluation dimensions; no gold standard claimed.
# Rank inversions conditional on comparable day pairs, and uncertainty by person.
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from itertools import combinations
r18=d17.copy()
metrics18={'steps':'steps','motion':'acc','cardiac':'dose','logged_duration':'activity_minutes','physical_rating':'physical_load_subjective','sport_rating':'sport_hardness'}
# Common complete-case sample for comparable matrix; sport rating is only defined on sport days.
core=['steps','motion','cardiac','logged_duration','physical_rating']
cc18=r18.dropna(subset=[metrics18[k] for k in core]).copy()
print('R18 COMPLETE SAMPLE:',json.dumps({'people':cc18.person.nunique(),'days':len(cc18)}))
out18=[]
def concordance18(z,label,names):
 for ka,kb in combinations(names,2):
  a,b=metrics18[ka],metrics18[kb];vals=[];n_pairs=0
  for person,q in z.dropna(subset=[a,b]).groupby('person'):
   if len(q)<3:continue
   aa=q[a].to_numpy(float);bb=q[b].to_numpy(float)
   i,j=np.triu_indices(len(q),1)
   da=np.sign(aa[i]-aa[j]);db=np.sign(bb[i]-bb[j]);valid=(da!=0)&(db!=0)
   if not valid.any():continue
   reverse=float(np.mean(da[valid]!=db[valid]))
   tie=float(np.mean((da==0)^(db==0)))
   tau=kendalltau(aa,bb).statistic
   vals.append((reverse,tie,tau));n_pairs+=int(valid.sum())
  if len(vals)<12:continue
  ar=np.asarray(vals)
  for k,metric in enumerate(['reverse_non_tied','one_metric_tie','kendall_tau_b']):
   v=ci_mean(ar[:,k]);out18.append(dict(sample=label,a=ka,b=kb,metric=metric,people=len(ar),comparable_pairs=n_pairs,mean=v[0],lo=v[1],hi=v[2]))
concordance18(cc18,'common_core',core)
concordance18(r18,'pairwise_available',list(metrics18))
concordance18(cc18[cc18.hr_minutes>=.95*1440],'high_HR_coverage',core)
concordance18(cc18[cc18.nonwalk_minutes==0],'no_logged_nonwalking',core)
# Same person, same monitoring session as sensitivity; calculate per-person averages across pairs.
t18=pd.DataFrame(out18)
if len(t18):
 t18.to_csv(out/'r18_concordance.csv',index=False)
 print('R18 CONCORDANCE:');print(t18.to_string(index=False))
# Objective load proxies and perception: equal-person within-person ranking, cross-validation.
# Predicting SAME-DAY VT1 exposure is estimation, not next-day forecasting or proof of criterion validity.
# Reference is ECG-derived threshold exposure; no cardiac features derived from target in predictors.
r18['logsteps']=np.log1p(r18.steps)
r18['logactivity']=np.log1p(r18.activity_minutes)
r18['lognonwalk']=np.log1p(r18.nonwalk_minutes)
r18['logdose']=np.log1p(r18.dose)
r18['fitness']=pd.to_numeric(r18.get('cpet__vo2_kg_vo2peak',np.nan),errors='coerce')
r18['age']=pd.to_numeric(r18.get('subject__age',np.nan),errors='coerce')
r18['bmi']=pd.to_numeric(r18.get('subject__bmi',np.nan),errors='coerce')
r18['logacc90']=pd.to_numeric(r18.get('acc__log_rms_p90',np.nan),errors='coerce')
r18['logjerk']=pd.to_numeric(r18.get('acc__log_jerk_mean',np.nan),errors='coerce')
r18['acc_cv']=pd.to_numeric(r18.get('acc__rms_cv',np.nan),errors='coerce')
r18['lnsdnn']=pd.to_numeric(r18.get('hrv__night_clock_lnsdnn',np.nan),errors='coerce')
blocks18={'steps':['logsteps'],'steps_activity':['logsteps','logactivity','lognonwalk'],'steps_motion':['logsteps','acc','logacc90','logjerk','acc_cv'],'steps_selfreport':['logsteps','physical_load_subjective','mental_load','sleep_quality'],'noncardiac_full':['logsteps','logactivity','lognonwalk','acc','logacc90','logjerk','acc_cv','physical_load_subjective','mental_load','sleep_quality','sleepdur','fitness','age','bmi','weekend','logcarbs','logcalories']}
# Robust nested cross-validation, model selection only within outer training people.
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
def pmae18(y,p,g):return float(pd.DataFrame({'e':np.abs(y-p),'g':g}).groupby('g').e.mean().mean())
def fit18(cols,alpha):
 return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),Ridge(alpha=alpha))
z18=r18.dropna(subset=['dose','logsteps']).reset_index(drop=True)
y18=z18.dose.to_numpy(float);g18=z18.person.to_numpy()
pr18={k:np.full(len(z18),np.nan) for k in blocks18}
pr18['training_median']=np.full(len(z18),np.nan)
if z18.person.nunique()>=20:
 for tr,te in GroupKFold(n_splits=5).split(z18,y18,g18):
  pr18['training_median'][te]=float(np.median(y18[tr]))
  for name,cols in blocks18.items():
   errors=[]
   for alpha in (1.,10.,100.,1000.):
    pred=np.full(len(tr),np.nan)
    for a,b in GroupKFold(n_splits=3).split(z18.iloc[tr],y18[tr],g18[tr]):
     m=fit18(cols,alpha);m.fit(z18.iloc[tr[a]][cols],np.log1p(y18[tr[a]]));pred[b]=np.maximum(0,np.expm1(m.predict(z18.iloc[tr[b]][cols])))
    errors.append(pmae18(y18[tr],pred,g18[tr]))
   m=fit18(cols,(1.,10.,100.,1000.)[int(np.argmin(errors))]);m.fit(z18.iloc[tr][cols],np.log1p(y18[tr]));pr18[name][te]=np.maximum(0,np.expm1(m.predict(z18.iloc[te][cols])))
 losses=pd.DataFrame({k:np.abs(p-y18) for k,p in pr18.items()});losses['person']=g18;losses=losses.groupby('person').mean()
 predrows=[]
 for name in pr18:
  v=ci_mean(losses.steps-losses[name])
  predrows.append(dict(model=name,people=len(losses),days=len(z18),mae=float(losses[name].mean()),improvement_vs_steps=v[0],lo=v[1],hi=v[2]))
 pt=pd.DataFrame(predrows);pt.to_csv(out/'r18_estimation.csv',index=False);print('R18 ESTIMATION:');print(pt.to_string(index=False))
 # Binary same-day exposure thresholds, not clinical activity recommendations.
 classrows=[]; oof19={}
 for cutoff in (10,20,30):
  yy=(y18>=cutoff).astype(int)
  if min(yy.sum(),len(yy)-yy.sum())<20:continue
  probs={name:np.full(len(z18),np.nan) for name in blocks18}
  for tr,te in GroupKFold(n_splits=5).split(z18,yy,g18):
   for name,cols in blocks18.items():
    scores=[]
    for C in (.01,.1,1.,10.):
     inp=np.full(len(tr),np.nan)
     for a,b in GroupKFold(n_splits=3).split(z18.iloc[tr],yy[tr],g18[tr]):
      if np.unique(yy[tr[a]]).size<2:inp[b]=yy[tr[a]].mean();continue
      m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=C,max_iter=1000))
      m.fit(z18.iloc[tr[a]][cols],yy[tr[a]]);inp[b]=m.predict_proba(z18.iloc[tr[b]][cols])[:,1]
     scores.append(float(pd.DataFrame({'e':(inp-yy[tr])**2,'g':g18[tr]}).groupby('g').e.mean().mean()))
    if np.unique(yy[tr]).size<2:probs[name][te]=yy[tr].mean();continue
    m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=(.01,.1,1.,10.)[int(np.argmin(scores))],max_iter=1000))
    m.fit(z18.iloc[tr][cols],yy[tr]);probs[name][te]=m.predict_proba(z18.iloc[te][cols])[:,1]
  oof19[cutoff]=(yy.copy(),{k:v.copy() for k,v in probs.items()})
  w=1/z18.groupby('person').person.transform('size').to_numpy()
  base=(probs['steps']-yy)**2
  for name,p in probs.items():
   delta=pd.DataFrame({'d':base-(p-yy)**2,'g':g18}).groupby('g').d.mean()
   v=ci_mean(delta)
   classrows.append(dict(cutoff=cutoff,model=name,people=z18.person.nunique(),days=len(z18),positive=int(yy.sum()),auc=roc_auc_score(yy,p,sample_weight=w),ap=average_precision_score(yy,p,sample_weight=w),brier=float(np.average((p-yy)**2,weights=w)),brier_improvement=v[0],lo=v[1],hi=v[2]))
 if classrows:
  ct18=pd.DataFrame(classrows);ct18.to_csv(out/'r18_classification.csv',index=False);print('R18 CLASSIFICATION:');print(ct18.to_string(index=False))
# Test differential measurement relation on same days and same scale (both ratings are 1-5).
# Explicit interaction via within-person rating difference outcome, not significance comparisons.
r18['rating_diff']=r18.physical_load_subjective-r18.physical_load_objective
before18=len(r17)
for x,controls in [('acc',['logdose','logactivity','weekend']),('logdose',['acc','logactivity','weekend']),('logsteps',['acc','logdose','logactivity','weekend'])]:
 model17(r18,'R18','rating_diff',x,controls,wild=True)
 model17(r18,'R18','rating_diff',x,controls,tag='equal_person',equal=True)
# Whether noncardiac signal adds independent same-day cardiac exposure information beyond steps.
for x,cs in [('acc',['logsteps','logactivity','lognonwalk','weekend']),('logactivity',['logsteps','acc','lognonwalk','weekend']),('physical_load_subjective',['logsteps','acc','logactivity','weekend']),('mental_load',['logsteps','acc','logactivity','physical_load_subjective','sleepdur','weekend'])]:
 model17(r18,'R18','logdose',x,cs,wild=True)
 model17(r18,'R18','logdose',x,cs,tag='equal_person',equal=True)
if len(r17)>before18:
 t=pd.DataFrame(r17[before18:]);t['holm_primary']=np.nan;idx=t.spec=='primary';t.loc[idx,'holm_primary']=multipletests(t.loc[idx,'p'],method='holm')[1];t['holm_all']=multipletests(t.p,method='holm')[1]
 t['holm_wild']=np.nan;iw=idx&t.wild_p.notna();t.loc[iw,'holm_wild']=multipletests(t.loc[iw,'wild_p'],method='holm')[1]
 t.to_csv(out/'r18_differential_models.csv',index=False);print('R18 DIFFERENTIAL MODELS:');print(t.to_string(index=False))


# R19: paired out-of-fold performance uncertainty and exploratory noninferiority.
# Margins chosen after R18, not confirmatory. Bootstrap conditions on fitted OOF predictions.
print('R19 DESIGN: fixed OOF paired participant bootstrap; exploratory margins AUC 0.03/0.05, Brier 0.01')
from scipy.stats import rankdata
rng19=np.random.default_rng(2026120819)
boot19=[];diag19=[];dc19=[];rank19=[]
def draw_weights19(groups,B=3000):
 ug,inv=np.unique(groups,return_inverse=True);counts=np.bincount(inv);weights=1/counts[inv]
 b=rng19.multinomial(len(ug),np.full(len(ug),1/len(ug)),size=B)
 return weights,b[:,inv]*weights[None,:],len(ug)
def auc_boot19(y,p,w,W):
 i=np.flatnonzero(y==1);j=np.flatnonzero(y==0)
 if not len(i) or not len(j):return np.nan,np.full(len(W),np.nan)
 K=(p[i,None]>p[j][None,:]).astype(float)+.5*(p[i,None]==p[j][None,:])
 a=W[:,i];b=W[:,j];den=a.sum(axis=1)*b.sum(axis=1)
 est=np.einsum('ij,ij->i',a@K,b)/np.where(den>0,den,np.nan)
 point=float(w[i]@K@w[j]/(w[i].sum()*w[j].sum()))
 return point,est
def avg_boot19(x,w,W):
 return float(np.average(x,weights=w)),(W@x)/W.sum(axis=1)
def interval19(a):
 a=np.asarray(a);a=a[np.isfinite(a)]
 return np.quantile(a,[.025,.05,.95,.975]).tolist() if len(a)>100 else [np.nan]*4
def subset19(label,mask,cut,yy,probs):
 y=yy[mask];g=g18[mask];P={k:v[mask] for k,v in probs.items()}
 if len(np.unique(g))<12 or min(y.sum(),len(y)-y.sum())<10:return
 w,W,n=draw_weights19(g)
 names=['steps','steps_motion','noncardiac_full','steps_activity','steps_selfreport']
 aucs={};br={};allboot={}
 for name in names:
  pred=P[name];aa,ab=auc_boot19(y,pred,w,W);bb,bd=avg_boot19((y-pred)**2,w,W)
  aucs[name]=(aa,ab);br[name]=(bb,bd)
  row=dict(subset=label,cutoff=cut,model=name,people=n,days=len(y),positives=int(y.sum()),auc=aa,brier=bb,ap=float(average_precision_score(y,pred,sample_weight=w)))
  ai=interval19(ab);bi=interval19(bd);row.update(auc_lo=ai[0],auc_hi=ai[3],brier_lo=bi[0],brier_hi=bi[3])
  # A fixed 0.5 cutoff, descriptive only, no tuning on test labels.
  predpos=pred>=.5;row['sensitivity_at_0_5']=float(np.average(predpos[y==1],weights=w[y==1]));row['specificity_at_0_5']=float(np.average(~predpos[y==0],weights=w[y==0]))
  row['predicted_positive_fraction']=float(np.average(predpos,weights=w))
  diag19.append(row)
  # Decision curve: utility depends on assumed risk threshold; not clinical recommendations.
  for risk in (.1,.2,.3,.4,.5):
   d=pred>=risk;u=(y*d)-(1-y)*d*risk/(1-risk)
   uall=y-(1-y)*risk/(1-risk)
   base=P['steps']>=risk;ub=y*base-(1-y)*base*risk/(1-risk)
   m,bs=avg_boot19(u,w,W);diff,ds=avg_boot19(u-ub,w,W);ci=interval19(ds)
   dc19.append(dict(subset=label,cutoff=cut,model=name,risk=risk,net_benefit=m,treat_all=float(np.average(uall,weights=w)),treat_none=0.,improvement_vs_steps=diff,lo=ci[0],hi=ci[3]))
 for a,b in [('steps_motion','steps'),('noncardiac_full','steps'),('steps_motion','noncardiac_full'),('steps_activity','steps'),('steps_selfreport','steps')]:
  for metric,direction,values in [('AUC',1,aucs),('Brier',-1,br)]:
   point=direction*(values[a][0]-values[b][0]);d=direction*(values[a][1]-values[b][1]);ci=interval19(d)
   margin=.05 if metric=='AUC' else .01
   boot19.append(dict(subset=label,cutoff=cut,model=a,reference=b,metric=metric,people=n,days=len(y),improvement=point,lo=ci[0],hi=ci[3],one_sided_lower=ci[1],margin=margin,superiority_nominal=bool(ci[0]>0),noninferiority_exploratory=bool(ci[1]>-margin),noninferiority_tight_auc=bool(ci[1]>-.03) if metric=='AUC' else False))
 # Within-person rank concordance with reference; exclude ties in both metrics.
 for name in names:
  vv=[];npairs=0
  for person in np.unique(g):
   ix=np.flatnonzero(g==person);ii,jj=np.triu_indices(len(ix),1);a=np.sign(y[ix[ii]]-y[ix[jj]]);b=np.sign(P[name][ix[ii]]-P[name][ix[jj]])
   good=a!=0
   if good.any():
    vv.append(float(np.mean((a[good]==b[good]).astype(float)+.5*(b[good]==0))));npairs+=int(good.sum())
  v=ci_mean(vv)
  rank19.append(dict(subset=label,cutoff=cut,model=name,people=len(vv),pairs=npairs,within_person_pair_auc=v[0],lo=v[1],hi=v[2]))
if 'oof19' in globals():
 dev=z18.get('subject__watch',pd.Series(np.nan,index=z18.index)).fillna('missing').astype(str).to_numpy()
 # Do not publish device-level performance if group too small. Device is not randomized.
 device_counts=pd.DataFrame({'device':dev,'person':g18}).groupby('device').person.nunique()
 print('R19 DEVICE COUNTS:',json.dumps({str(k):int(v) for k,v in device_counts.items()}))
 for cutoff,(yy,probs) in oof19.items():
  subset19('all',np.ones(len(yy),dtype=bool),cutoff,yy,probs)
  subset19('HR_coverage95',z18.hr_minutes.to_numpy()>=.95*1440,cutoff,yy,probs)
  subset19('no_logged_nonwalking',z18.nonwalk_minutes.to_numpy()==0,cutoff,yy,probs)
  for device,n in device_counts.items():
   if n>=12:subset19('device_'+str(device),dev==device,cutoff,yy,probs)
 if boot19:
  b19=pd.DataFrame(boot19);b19.to_csv(out/'r19_paired_performance.csv',index=False)
  # Direct percentile CIs above are marginal; do not claim familywise significance from them.
  print('R19 PAIRED PRIMARY:');print(b19[(b19.subset=='all')&(((b19.model=='steps_motion')&(b19.reference.isin(['steps','noncardiac_full'])))|((b19.model=='noncardiac_full')&(b19.reference=='steps')))].to_string(index=False))
  print('R19 SUBSET:');print(b19[(b19.subset!='all')&(b19.model=='steps_motion')&(b19.reference=='steps')].to_string(index=False))
 if diag19:
  d19=pd.DataFrame(diag19);d19.to_csv(out/'r19_diagnostic_performance.csv',index=False);print('R19 DIAGNOSTICS:');print(d19[d19.subset=='all'].to_string(index=False))
 if dc19:pd.DataFrame(dc19).to_csv(out/'r19_decision_curve.csv',index=False)
 if rank19:
  t19=pd.DataFrame(rank19);t19.to_csv(out/'r19_within_person_auc.csv',index=False);print('R19 WITHIN PERSON:');print(t19[t19.subset=='all'].to_string(index=False))
else:print('R19 NO OOF PREDICTIONS')
# Repeat complete model fitting with alternate group folds, assessing split sensitivity.
from sklearn.model_selection import GroupKFold
repeat19=[]
for seed in (13,57,91):
 for cutoff in (10,20,30):
  yy=(y18>=cutoff).astype(int)
  if min(yy.sum(),len(yy)-yy.sum())<20:continue
  selected=['steps','steps_motion','noncardiac_full']
  probs={k:np.full(len(yy),np.nan) for k in selected}
  for tr,te in GroupKFold(n_splits=5,shuffle=True,random_state=seed).split(z18,yy,g18):
   for name in selected:
    cols=blocks18[name];scores=[]
    for C in (.01,.1,1.,10.):
     pred=np.full(len(tr),np.nan)
     for a,b in GroupKFold(n_splits=3,shuffle=True,random_state=seed).split(z18.iloc[tr],yy[tr],g18[tr]):
      if len(np.unique(yy[tr[a]]))<2:pred[b]=yy[tr[a]].mean();continue
      m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=C,max_iter=1000))
      m.fit(z18.iloc[tr[a]][cols],yy[tr[a]]);pred[b]=m.predict_proba(z18.iloc[tr[b]][cols])[:,1]
     scores.append(float(pd.DataFrame({'e':(pred-yy[tr])**2,'g':g18[tr]}).groupby('g').e.mean().mean()))
    if len(np.unique(yy[tr]))<2:probs[name][te]=yy[tr].mean();continue
    m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=(.01,.1,1.,10.)[int(np.argmin(scores))],max_iter=1000))
    m.fit(z18.iloc[tr][cols],yy[tr]);probs[name][te]=m.predict_proba(z18.iloc[te][cols])[:,1]
  w=1/z18.groupby('person').person.transform('size').to_numpy()
  for name,pp in probs.items():
   repeat19.append(dict(seed=seed,cutoff=cutoff,model=name,auc=float(roc_auc_score(yy,pp,sample_weight=w)),brier=float(np.average((yy-pp)**2,weights=w))))
if repeat19:
 t19=pd.DataFrame(repeat19);t19.to_csv(out/'r19_repeat_nested.csv',index=False);print('R19 REPEATED CV:');print(t19.to_string(index=False))


# R20: compact feature sets; training-fold-only calibration and operating points.
# New models are exploratory; 20 min is a designated focal task for this round,
# not an independently preregistered endpoint. No claim of clinical cutoffs.
from sklearn.metrics import roc_curve, log_loss
from scipy.special import logit, expit
r20rng=np.random.default_rng(2026120820)
sets20={'steps':['logsteps'],'acc_mean':['acc'],'acc_p90':['logacc90'],'acc_jerk':['logjerk'],'acc_cv':['acc_cv'],
'acc_only':['acc','logacc90','logjerk','acc_cv'],'steps_acc_mean':['logsteps','acc'],
'steps_acc_p90':['logsteps','logacc90'],'steps_motion':blocks18['steps_motion'],
'noncardiac_full':blocks18['noncardiac_full']}
z20=z18.dropna(subset=['logsteps','acc','logacc90','logjerk','acc_cv']).reset_index(drop=True)
g20=z20.person.to_numpy();y20=z20.dose.to_numpy(float)
def weights20(g):
 return 1/pd.Series(g).groupby(g).transform('size').to_numpy()
def loss20(y,p,g):
 return float(np.average((y-p)**2,weights=weights20(g)))
def fit20(cols,C,X,y,g):
 m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=C,max_iter=1000))
 m.fit(X[cols],y,logisticregression__sample_weight=weights20(g)/weights20(g).mean())
 return m
def calibrate20(p,y,g):
 # Shrunk sigmoid recalibration, fit only from inner out-of-fold scores.
 x=logit(np.clip(p,1e-5,1-1e-5)).reshape(-1,1)
 m=LogisticRegression(C=1.,max_iter=1000)
 m.fit(x,y,sample_weight=weights20(g)/weights20(g).mean())
 return m
def apply20(m,p):
 return m.predict_proba(logit(np.clip(p,1e-5,1-1e-5)).reshape(-1,1))[:,1]
def choose20(y,p,g):
 # High sensitivity rule fixed before outer testing; specificity maximized subject to sensitivity >= 0.80.
 fpr,tpr,thr=roc_curve(y,p,sample_weight=weights20(g),drop_intermediate=False)
 ok=np.flatnonzero((tpr>=.80)&np.isfinite(thr))
 if not len(ok):return 0.
 return float(thr[ok[np.argmin(fpr[ok])]])
def crossfit20(z,y,g,cols,seed):
 raw=np.full(len(z),np.nan);cal=raw.copy();dec=raw.copy();dec50=raw.copy();thr=raw.copy()
 outer=GroupKFold(n_splits=5,shuffle=True,random_state=seed)
 for tr,te in outer.split(z,y,g):
  if len(np.unique(y[tr]))<2:
   raw[te]=cal[te]=y[tr].mean();dec[te]=float(y[tr].mean()>=.5);dec50[te]=dec[te];thr[te]=.5;continue
  candidates=[]
  for C in (.01,.1,1.,10.):
   ip=np.full(len(tr),np.nan)
   for a,b in GroupKFold(n_splits=4,shuffle=True,random_state=seed).split(z.iloc[tr],y[tr],g[tr]):
    if len(np.unique(y[tr[a]]))<2:ip[b]=y[tr[a]].mean();continue
    m=fit20(cols,C,z.iloc[tr[a]],y[tr[a]],g[tr[a]])
    ip[b]=m.predict_proba(z.iloc[tr[b]][cols])[:,1]
   candidates.append((loss20(y[tr],ip,g[tr]),C,ip))
  _,C,ip=min(candidates,key=lambda x:x[0])
  m=fit20(cols,C,z.iloc[tr],y[tr],g[tr]);rp=m.predict_proba(z.iloc[te][cols])[:,1]
  cm=calibrate20(ip,y[tr],g[tr]);cp=apply20(cm,rp);ic=apply20(cm,ip)
  t=choose20(y[tr],ic,g[tr])
  raw[te]=rp;cal[te]=cp;dec[te]=(cp>=t);dec50[te]=(rp>=.5);thr[te]=t
 return dict(raw=raw,cal=cal,dec=dec,dec50=dec50,threshold=thr)
def within20(y,p,g):
 vals=[];people=[]
 for person in np.unique(g):
  ix=np.flatnonzero(g==person);a=p[ix][y[ix]==1];b=p[ix][y[ix]==0]
  if len(a) and len(b):
   vals.append(float(np.mean((a[:,None]>b[None,:])+.5*(a[:,None]==b[None,:]))));people.append(person)
 return pd.Series(vals,index=people,dtype=float)
def metrics20(y,p,g,d):
 w=weights20(g);pos=y==1;neg=~pos
 se=float(np.average(d[pos],weights=w[pos]));sp=float(np.average(1-d[neg],weights=w[neg]))
 ppv=float(np.average(y[d==1],weights=w[d==1])) if (d==1).any() else np.nan
 npv=float(np.average(1-y[d==0],weights=w[d==0])) if (d==0).any() else np.nan
 return dict(auc=float(roc_auc_score(y,p,sample_weight=w)),ap=float(average_precision_score(y,p,sample_weight=w)),brier=loss20(y,p,g),sensitivity=se,specificity=sp,ppv=ppv,npv=npv,balanced_accuracy=(se+sp)/2,within_auc=float(within20(y,p,g).mean()))
rows20=[];contr20=[];rep20=[];cal20=[];sub20=[]
# Primary paired comparisons defined before computing this round: ACC-only vs steps;
# steps+ACC vs ACC-only; 1 ACC feature vs 4 ACC features.
comparisons20=[('acc_only','steps'),('steps_motion','acc_only'),('acc_mean','acc_only'),('steps_acc_mean','steps_motion')]
for cut in (10,20,30):
 y=(y20>=cut).astype(int)
 if min(y.sum(),len(y)-y.sum())<20:continue
 oo={}
 for name,cols in sets20.items():
  oo[name]=crossfit20(z20,y,g20,cols,seed=20)
  a=oo[name];m=metrics20(y,a['cal'],g20,a['dec'])
  rawm=metrics20(y,a['raw'],g20,a['dec50'])
  rows20.append(dict(cutoff=cut,model=name,features=len(cols),people=len(np.unique(g20)),days=len(y),positives=int(y.sum()),**m,raw_auc=rawm['auc'],raw_brier=rawm['brier'],default_sensitivity=rawm['sensitivity'],default_specificity=rawm['specificity'],threshold_median=float(np.median(a['threshold']))))
  # Descriptive calibration in held-out scores: equal-person weighting, no adjustment using outer labels.
  w=weights20(g20)
  for typ in ('raw','cal'):
   p=a[typ];q=np.clip(p,1e-5,1-1e-5)
   try:
    fcal=sm.GLM(y,sm.add_constant(logit(q)),family=sm.families.Binomial(),freq_weights=w/w.mean()).fit()
    intercept,slope=map(float,fcal.params)
   except Exception:intercept=slope=np.nan
   cal20.append(dict(cutoff=cut,model=name,probability=typ,mean_pred=float(np.average(p,weights=w)),observed=float(np.average(y,weights=w)),intercept=intercept,slope=slope,brier=loss20(y,p,g20)))
 # Paired participant bootstrap: inference conditional on predictions (not full refitting).
 w,W,n=draw_weights19(g20,B=5000)
 for a,b in comparisons20:
  aa=oo[a];bb=oo[b]
  for typ in ('AUC','Brier','within_AUC'):
   if typ=='AUC':
    pa,da=auc_boot19(y,aa['cal'],w,W);pb,db=auc_boot19(y,bb['cal'],w,W);point=pa-pb;bs=da-db
   elif typ=='Brier':
    point,bs=avg_boot19((y-bb['cal'])**2-(y-aa['cal'])**2,w,W)
   else:
    v=within20(y,aa['cal'],g20)-within20(y,bb['cal'],g20);v=v.dropna().to_numpy()
    point=float(v.mean());bs=r20rng.choice(v,size=(5000,len(v)),replace=True).mean(axis=1)
   finite=bs[np.isfinite(bs)]
   # Directional tail area relative to zero, approximate bootstrap p; Holm across declared contrasts.
   pv=float(min(1,2*min((1+np.sum(finite<=0))/(len(finite)+1),(1+np.sum(finite>=0))/(len(finite)+1))))
   q=np.quantile(finite,[.025,.05,.95,.975]);margin=.01 if typ=='Brier' else .05
   contr20.append(dict(cutoff=cut,model=a,reference=b,metric=typ,improvement=point,lo=q[0],hi=q[3],one_sided_lower=q[1],p_boot=pv,margin=margin,exploratory_noninferior=bool(q[1]>-margin)))
 # Subgroups: assess the already-trained models, not retrain in small strata.
 for label,mask in [('high_HR_coverage',z20.hr_minutes.to_numpy()>=.95*1440),('no_logged_nonwalking',z20.nonwalk_minutes.to_numpy()==0),('Garmin',z20.get('subject__watch',pd.Series('',index=z20.index)).astype(str).to_numpy()=='Garmin')]:
  if mask.sum()<30 or min(y[mask].sum(),mask.sum()-y[mask].sum())<10:continue
  for name in ('steps','acc_mean','acc_only','steps_motion','noncardiac_full'):
   a=oo[name];sub20.append(dict(cutoff=cut,subset=label,model=name,people=len(np.unique(g20[mask])),days=int(mask.sum()),**metrics20(y[mask],a['cal'][mask],g20[mask],a['dec'][mask])))
 # Repeat outer split as sensitivity; no pooling repeats as independent observations.
 for seed in (13,57,91):
  for name in ('steps','acc_mean','acc_only','steps_acc_mean','steps_motion','noncardiac_full'):
   a=crossfit20(z20,y,g20,sets20[name],seed)
   rep20.append(dict(cutoff=cut,seed=seed,model=name,**metrics20(y,a['cal'],g20,a['dec'])))
if rows20:
 t=pd.DataFrame(rows20);t.to_csv(out/'r20_models.csv',index=False);print('R20 MODELS:');print(t.to_string(index=False))
 t=pd.DataFrame(contr20);t['holm_all']=multipletests(t.p_boot,method='holm')[1]
 # Expose separate multiplicity across all 36 declared contrasts; do not use nominal CIs as corrected.
 t.to_csv(out/'r20_contrasts.csv',index=False);print('R20 CONTRASTS:');print(t.to_string(index=False))
 t=pd.DataFrame(rep20);t.to_csv(out/'r20_repeated_cv.csv',index=False);print('R20 REPEATED CV:');print(t.to_string(index=False))
 t=pd.DataFrame(cal20);t.to_csv(out/'r20_calibration.csv',index=False);print('R20 CALIBRATION:');print(t.to_string(index=False))
 if sub20:
  t=pd.DataFrame(sub20);t.to_csv(out/'r20_subgroups.csv',index=False);print('R20 SUBGROUPS:');print(t.to_string(index=False))
else:print('R20 NO ELIGIBLE MODELS')


# R21: independently specified robustness of previously discovered candidate; same cohort.
# Literature distinguishes mechanical external load from CPET-calibrated cardiac exposure.
# No assertion that derivative is unique or a physiological gold standard.
r21=z20.copy()
g21=r21.person.to_numpy()
w21,W21,n21=draw_weights19(g21,B=5000)
sets21={'steps':['logsteps'],'rms':['acc'],'p90':['logacc90'],'jerk':['logjerk'],'acc4':sets20['acc_only'],'full':sets20['noncardiac_full']}
for name in ('mad_norm','jerk_norm','jerk_trim','jerk_lp5','jerk_lp10','jerk_lp20','jerk_50hz','jerk_25hz','jerk_10hz','jerk_median','norm_mean','jerk_winsor','jerk_p90','jerk_daytime','jerk_night'):
 col='r21__'+name
 if col in r21 and r21[col].notna().mean()>=.95:sets21[name]=[col]
print('R21 FEATURE COVERAGE:',json.dumps({k:int(r21[v].notna().all(axis=1).sum()) for k,v in sets21.items()}))
# Primary 20-minute cutoff, other thresholds and +/-5 bpm reference sensitivity.
rows21=[];cmp21=[];sub21=[];repeat21=[];corr21=[];pre21=[]
for k,cols in sets21.items():
 if len(cols)==1:
  q=r21[['person','logjerk',cols[0]]].copy() if cols[0]!='logjerk' else None
  if q is not None:
   v=[]
   for _,a in q.groupby('person'):
    if len(a)>=3 and a.logjerk.nunique()>1 and a[cols[0]].nunique()>1:v.append(a.logjerk.corr(a[cols[0]],method='spearman'))
   if v:
    ci=ci_mean(v);corr21.append(dict(model=k,people=len(v),rho=ci[0],lo=ci[1],hi=ci[2]))
targets21=[('VT1',10,'dose'),('VT1',20,'dose'),('VT1',30,'dose'),('VT1_minus5',20,'dose_minus5'),('VT1_plus5',20,'dose_plus5'),('observed_VT1',20,'observed_vt1')]
for label,cut,target in targets21:
 y=(r21[target].to_numpy(float)>=cut).astype(int)
 if min(y.sum(),len(y)-y.sum())<20:continue
 oo={}
 names=list(sets21) if label=='VT1' and cut==20 else [k for k in ('steps','rms','jerk','acc4','full','jerk_lp10','jerk_25hz','jerk_winsor','mad_norm','jerk_night') if k in sets21]
 for k in names:
  a=crossfit20(r21,y,g21,sets21[k],seed=20);oo[k]=a
  rows21.append(dict(reference=label,cutoff=cut,model=k,people=n21,days=len(y),positive=int(y.sum()),**metrics20(y,a['cal'],g21,a['dec']),raw_auc=metrics20(y,a['raw'],g21,a['dec50'])['auc']))
 # Primary candidate vs common comparators, include filtered/downsampled versions vs raw jerk.
 comparisons=[('jerk',b) for b in ('steps','rms','acc4','full','mad_norm') if b in oo]
 if label=='VT1' and cut==20:
  comparisons += [(b,'jerk') for b in ('jerk_lp5','jerk_lp10','jerk_lp20','jerk_50hz','jerk_25hz','jerk_10hz','jerk_winsor','jerk_norm','jerk_trim') if b in oo]
 for a,b in comparisons:
  pa=oo[a]['cal'];pb=oo[b]['cal']
  aa,ab=auc_boot19(y,pa,w21,W21);ba,bb=auc_boot19(y,pb,w21,W21)
  point=aa-ba;bs=ab-bb;ci=interval19(bs);finite=bs[np.isfinite(bs)]
  # Approximate two-sided bootstrap tail area, conditional on fitted predictions.
  pv=min(1.,2*min((1+(finite<=0).sum())/(len(finite)+1),(1+(finite>=0).sum())/(len(finite)+1)))
  bi,bd=avg_boot19((y-pb)**2-(y-pa)**2,w21,W21);bc=interval19(bd)
  wi=(within20(y,pa,g21)-within20(y,pb,g21)).dropna();wb=r20rng.choice(wi.to_numpy(),size=(5000,len(wi)),replace=True).mean(axis=1);wc=interval19(wb)
  cmp21.append(dict(reference=label,cutoff=cut,model=a,comparator=b,auc_difference=point,lo=ci[0],hi=ci[3],p_boot=pv,one_sided_lower=ci[1],noninferior_margin05=bool(ci[1]>-.05),brier_improvement=bi,brier_lo=bc[0],brier_hi=bc[3],within_difference=float(wi.mean()),within_lo=wc[0],within_hi=wc[3]))
 if label=='VT1' and cut==20:
  for seed in (13,57,91):
   for k in ('steps','rms','jerk','acc4','full','jerk_lp10','jerk_25hz'):
    if k not in sets21:continue
    a=crossfit20(r21,y,g21,sets21[k],seed);repeat21.append(dict(seed=seed,model=k,**metrics20(y,a['cal'],g21,a['dec'])))
  for nam,mask in [('HR95',r21.hr_minutes.to_numpy()>=.95*1440),('ACC95',r21.acc__coverage.to_numpy()>=.95),('no_logged_nonwalking',r21.nonwalk_minutes.to_numpy()==0),('logged_nonwalking',r21.nonwalk_minutes.to_numpy()>0),('Garmin',r21.get('subject__watch',pd.Series('',index=r21.index)).astype(str).to_numpy()=='Garmin')]:
   if len(np.unique(g21[mask]))<12 or min(y[mask].sum(),mask.sum()-y[mask].sum())<10:continue
   for k in ('steps','rms','jerk','acc4','full','jerk_lp10','jerk_25hz'):
    if k in oo:
     a=oo[k];sub21.append(dict(subset=nam,model=k,people=len(np.unique(g21[mask])),days=int(mask.sum()),**metrics20(y[mask],a['cal'][mask],g21[mask],a['dec'][mask])))
# Within-person regression: independent association beyond magnitude, counts and logged duration.
r21['jerk_raw']=r21.logjerk
r21['jerk_lp10']=r21.get('r21__jerk_lp10',np.nan)
r21['jerk_25hz']=r21.get('r21__jerk_25hz',np.nan)
before21=len(r17)
for x in ('jerk_raw','jerk_lp10','jerk_25hz'):
 model17(r21,'R21','logdose',x,['acc','logsteps','logactivity','lognonwalk','weekend'],wild=True)
 model17(r21,'R21','logdose',x,['acc','logsteps','logactivity','lognonwalk','weekend'],tag='equal_person',equal=True)
if len(r17)>before21:
 t=pd.DataFrame(r17[before21:]);t['holm_all']=multipletests(t.p,method='holm')[1];t.to_csv(out/'r21_independent_association.csv',index=False);print('R21 INDEPENDENT ASSOCIATION:');print(t.to_string(index=False))
for name,rows in [('models',rows21),('contrasts',cmp21),('repeat',repeat21),('subgroups',sub21),('correlations',corr21)]:
 if rows:
  t=pd.DataFrame(rows)
  if name=='contrasts':t['holm_all']=multipletests(t.p_boot,method='holm')[1]
  t.to_csv(out/('r21_'+name+'.csv'),index=False);print('R21 '+name.upper()+':');print(t.to_string(index=False))


# R22: selection and temporal coverage sensitivity. Retain exact old CGM flag.
# New analyses still require a valid step record for paired comparisons.
# Compare original day-level and jointly observed ECG-ACC minutes.
q22=z20.copy()
print('R22 AUDIT:',json.dumps({'people':int(q22.person.nunique()),'days':len(q22),'old_CGM_days':int(q22.r22__old_cgm.sum()),'additional_days':int((q22.r22__old_cgm==0).sum()),'joint_days':int(q22.get('r22__joint_dose',pd.Series(np.nan,index=q22.index)).notna().sum())}))
r22rows=[];r22cmp=[]
for label,mask,target,sets in [
 ('expanded',np.ones(len(q22),bool),'dose',{'steps':['logsteps'],'rms':['acc'],'jerk':['logjerk'],'mad':['r21__mad_norm'],'jerk_lp10':['r21__jerk_lp10'],'jerk_25hz':['r21__jerk_25hz']}),
 ('old_CGM',q22.r22__old_cgm.to_numpy()==1,'dose',{'steps':['logsteps'],'rms':['acc'],'jerk':['logjerk'],'mad':['r21__mad_norm'],'jerk_lp10':['r21__jerk_lp10'],'jerk_25hz':['r21__jerk_25hz']}),
 ('joint_minutes',q22.get('r22__joint_dose',pd.Series(np.nan,index=q22.index)).notna().to_numpy(),'r22__joint_dose',{'steps':['logsteps'],'rms':['r22__joint_rms'],'jerk':['r22__joint_jerk'],'mad':['r22__joint_mad'],'jerk_lp10':['r22__joint_jerk_lp10'],'jerk_25hz':['r22__joint_jerk_25hz']}),
 ('joint_observed',q22.get('r22__joint_dose',pd.Series(np.nan,index=q22.index)).notna().to_numpy(),'r22__joint_observed',{'steps':['logsteps'],'rms':['r22__joint_rms'],'jerk':['r22__joint_jerk'],'mad':['r22__joint_mad'],'jerk_lp10':['r22__joint_jerk_lp10'],'jerk_25hz':['r22__joint_jerk_25hz']})]:
 if target not in q22 or any(col not in q22 for cols in sets.values() for col in cols):continue
 z=q22.loc[mask].dropna(subset=[target]+[col for cols in sets.values() for col in cols]).reset_index(drop=True)
 g=z.person.to_numpy()
 if len(np.unique(g))<20:continue
 w,W,n=draw_weights19(g,B=5000)
 for cut in (10,20,30):
  y=(z[target].to_numpy()>=cut).astype(int)
  if min(y.sum(),len(y)-y.sum())<20:continue
  oo={}
  for k,cols in sets.items():
   a=crossfit20(z,y,g,cols,seed=20);oo[k]=a
   r22rows.append(dict(sample=label,cutoff=cut,model=k,people=n,days=len(z),positive=int(y.sum()),**metrics20(y,a['cal'],g,a['dec'])))
  for a,b in [('jerk','steps'),('jerk','rms'),('jerk','mad'),('jerk_lp10','rms'),('jerk_25hz','rms')]:
   pa,ba=auc_boot19(y,oo[a]['cal'],w,W);pb,bb=auc_boot19(y,oo[b]['cal'],w,W)
   d=ba-bb;ci=interval19(d);finite=d[np.isfinite(d)]
   pv=min(1.,2*min((1+(finite<=0).sum())/(len(finite)+1),(1+(finite>=0).sum())/(len(finite)+1)))
   r22cmp.append(dict(sample=label,cutoff=cut,model=a,reference=b,people=n,days=len(z),auc_difference=pa-pb,lo=ci[0],hi=ci[3],p_boot=pv))
if r22rows:
 t=pd.DataFrame(r22rows);t.to_csv(out/'r22_matched_coverage.csv',index=False);print('R22 MODELS:');print(t.to_string(index=False))
if r22cmp:
 t=pd.DataFrame(r22cmp);t['holm_all']=multipletests(t.p_boot,method='holm')[1];t.to_csv(out/'r22_contrasts.csv',index=False);print('R22 CONTRASTS:');print(t.to_string(index=False))


# R23: formal heterogeneity of discrimination and errors by activity-log context.
# "Other activity" means a logged activity whose label is not walk/run/hike/jog.
# No-log days are not verified inactivity; this is not a causal or sport-specific test.
# The 20-min cutoff and contrasts were designated after R21 exploratory findings.
q23=z20.dropna(subset=['nonwalk_minutes','activity_minutes','dose','logsteps','acc','logjerk','r21__mad_norm','r21__jerk_lp10','r21__jerk_25hz']).reset_index(drop=True).copy()
q23['other23']=(q23.nonwalk_minutes>0).astype(int)
q23['context23']=np.where(q23.other23==1,'other_logged',np.where(q23.activity_minutes>0,'locomotor_only_logged','no_activity_logged'))
g23=q23.person.to_numpy();ug23,ig23=np.unique(g23,return_inverse=True)
rng23=np.random.default_rng(2026120823)
B23=5000
mult23=rng23.multinomial(len(ug23),np.full(len(ug23),1/len(ug23)),size=B23)
print('R23 SAMPLE:',json.dumps({'people':len(ug23),'days':len(q23),'contexts':{str(k):{'days':len(v),'people':int(v.person.nunique()),'mean_minutes':float(v.activity_minutes.mean())} for k,v in q23.groupby('context23')},'mixed_context_people':int((q23.groupby('person').other23.nunique()==2).sum())}))
# Report the activity label inventory; omit sparse cells and never infer true absence.
types23=[]
for col in q23.columns:
 if col.startswith('sport__minutes_'):
  q=q23[pd.to_numeric(q23[col],errors='coerce').fillna(0)>0]
  if q.person.nunique()>=5:types23.append(dict(label=col,people=int(q.person.nunique()),days=len(q),median_minutes=float(q[col].median())))
print('R23 LOG TYPES:',json.dumps(types23))
sets23={'steps':['logsteps'],'rms':['acc'],'mad':['r21__mad_norm'],'jerk':['logjerk'],'jerk_lp10':['r21__jerk_lp10'],'jerk_25hz':['r21__jerk_25hz']}
rows23=[];het23=[];within23=[];matched23=[]
def partweights23(mask):
 ix=np.flatnonzero(mask);gr=g23[ix];w=weights20(gr)
 W=mult23[:,ig23[ix]]*w[None,:]
 return ix,w,W
def stat23(y,pr,mask):
 ix,w,W=partweights23(mask);yy=y[ix];p=pr['cal'][ix];d=pr['dec'][ix]
 if len(np.unique(g23[ix]))<12 or min(yy.sum(),len(yy)-yy.sum())<10:return None
 au,ab=auc_boot19(yy,p,w,W)
 br,bb=avg_boot19((yy-p)**2,w,W)
 ca,cb=avg_boot19(p-yy,w,W) # negative = mean underprediction of probability
 pos=yy==1;neg=~pos
 fn,fb=avg_boot19(1-d[pos],w[pos],W[:,pos])
 fp,pb=avg_boot19(d[neg],w[neg],W[:,neg])
 return dict(AUC=(au,ab),Brier=(-br,-bb),calibration_gap=(ca,cb),FNR=(-fn,-fb),FPR=(-fp,-pb))
def diffrow23(point,draw):
 finite=np.asarray(draw);finite=finite[np.isfinite(finite)]
 if len(finite)<100:return None
 l,h=np.quantile(finite,[.025,.975])
 p=min(1.,2*min((1+(finite<=0).sum())/(len(finite)+1),(1+(finite>=0).sum())/(len(finite)+1)))
 return dict(estimate=float(point),lo=float(l),hi=float(h),p_boot=float(p))
for cut in (10,20,30):
 y=(q23.dose.to_numpy(float)>=cut).astype(int)
 if min(y.sum(),len(y)-y.sum())<20:continue
 # Pooled training; subgroup labels are not predictors. Same outer folds for all models.
 oo={k:crossfit20(q23,y,g23,cols,seed=20) for k,cols in sets23.items()}
 mixed=q23.person.isin(q23.groupby('person').other23.nunique().loc[lambda a:a==2].index).to_numpy()
 for lab,base in [('all',np.ones(len(y),bool)),('mixed_people',mixed),('old_CGM',q23.r22__old_cgm.to_numpy()==1),('HR95',q23.hr_minutes.to_numpy()>=.95*1440),('logged_days',q23.activity_minutes.to_numpy()>0)]:
  masks=[base&(q23.other23.to_numpy()==k) for k in (0,1)]
  sts=[]
  for group,mask in enumerate(masks):
   block={}
   for k,pr in oo.items():
    a=stat23(y,pr,mask)
    if a is None:continue
    block[k]=a
    row=dict(cutoff=cut,sample=lab,other_logged=group,model=k,people=len(np.unique(g23[mask])),days=int(mask.sum()),positive=int(y[mask].sum()),**metrics20(y[mask],pr['cal'][mask],g23[mask],pr['dec'][mask]))
    row['calibration_gap']=a['calibration_gap'][0]
    rows23.append(row)
   sts.append(block)
  # Direct interaction on performance: (jerk - comparator) in other days minus same in reference days.
  for k in ('jerk','jerk_lp10','jerk_25hz','rms','mad'):
   for ref in (('steps','rms','mad') if k=='jerk' else ('steps',)):
    if not all(k in a and ref in a for a in sts):continue
    for metric in ('AUC','Brier','FNR','FPR'):
     a,b=sts
     p0=a[k][metric][0]-a[ref][metric][0];p1=b[k][metric][0]-b[ref][metric][0]
     d0=a[k][metric][1]-a[ref][metric][1];d1=b[k][metric][1]-b[ref][metric][1]
     res=diffrow23(p1-p0,d1-d0)
     if res:het23.append(dict(cutoff=cut,sample=lab,model=k,comparator=ref,metric=metric,gain_reference_days=p0,gain_other_days=p1,**res))
  # Direct evidence for systematic probability underestimation, not inferred from AUC.
  for k in ('steps','jerk','rms','mad'):
   if all(k in a for a in sts):
    a,b=sts
    p0,d0=a[k]['calibration_gap'];p1,d1=b[k]['calibration_gap']
    res=diffrow23(p1-p0,d1-d0)
    if res:het23.append(dict(cutoff=cut,sample=lab,model=k,comparator='same_model',metric='calibration_gap',gain_reference_days=p0,gain_other_days=p1,**res))
 # Within-person comparison restricted to people with both positive and negative dates in BOTH contexts.
 for k in ('steps','rms','mad','jerk','jerk_lp10','jerk_25hz'):
  v=[]
  for person,q in q23.groupby('person'):
   ix=q.index.to_numpy();s=q23.other23.to_numpy()[ix];p=oo[k]['cal'][ix];yy=y[ix]
   a=[]
   for h in (0,1):
    x=p[(s==h)&(yy==1)];z=p[(s==h)&(yy==0)]
    if len(x) and len(z):a.append(float(np.mean((x[:,None]>z[None,:])+.5*(x[:,None]==z[None,:]))))
   if len(a)==2:v.append(a)
  if len(v)>=8:
   a=np.asarray(v);ci=ci_mean(a[:,1]-a[:,0]);within23.append(dict(cutoff=cut,model=k,people=len(a),auc_reference=float(a[:,0].mean()),auc_other=float(a[:,1].mean()),difference=ci[0],lo=ci[1],hi=ci[2]))
 # Same-session matched pairs with similar steps but different activity-log contexts.
 # Compare scores against binary outcome for discordant labels only.
 for tol in (.05,.10,.15):
  vals=[]
  for person,q in q23.groupby('person'):
   vv=[]
   for _,sess in q.groupby('session'):
    ii=sess.index.to_numpy();a,b=np.triu_indices(len(ii),1);i,j=ii[a],ii[b]
    st=q23.steps.to_numpy();s=q23.other23.to_numpy()
    good=(s[i]!=s[j])&(y[i]!=y[j])&(abs(st[i]-st[j])<=1000)&(abs(st[i]-st[j])<=tol*(st[i]+st[j])/2)
    i,j=i[good],j[good]
    for k in ('steps','rms','mad','jerk','jerk_lp10','jerk_25hz'):
     pp=oo[k]['cal'];ds=np.sign(pp[i]-pp[j]);dy=np.sign(y[i]-y[j]);ok=(ds==dy).astype(float)+.5*(ds==0)
     vv.extend((k,float(x)) for x in ok)
   if vv:
    d=pd.DataFrame(vv,columns=['model','accuracy']);v=d.groupby('model').accuracy.agg(['mean','size'])
    vals.extend(dict(person=person,model=k,score=r['mean'],pairs=r['size']) for k,r in v.iterrows())
  if vals:
   v=pd.DataFrame(vals)
   for k,a in v.groupby('model'):
    ci=ci_mean(a.score);matched23.append(dict(cutoff=cut,tolerance=tol,model=k,people=len(a),pairs=int(a.pairs.sum()),pair_accuracy=ci[0],lo=ci[1],hi=ci[2]))
# Regression interactions: center continuous predictors within person before multiplying by context.
# Interactions compare associations on the same standardized predictor scale.
q23['other_main']=q23.other23
for k in ('logsteps','acc','logjerk','r21__jerk_lp10','r21__jerk_25hz'):
 v=q23[k]-q23.groupby('person')[k].transform('mean')
 scale=float(np.sqrt(np.mean(v**2)))
 q23[k+'_wp']=v/scale if scale>0 else np.nan
 q23[k+'_int']=q23[k+'_wp']*q23.other23
before23=len(r17)
for k in ('logsteps','logjerk','r21__jerk_lp10','r21__jerk_25hz'):
 cs=['other_main','logsteps_wp','acc_wp','logactivity','weekend']
 if k+'_wp' not in cs:cs.append(k+'_wp')
 if k!='logsteps':cs.append('logsteps_int')
 # Main effects and both interactions when testing jerk conditional on step effect modification.
 for tag,z,equal in [('primary',q23,False),('equal_person',q23,True),('same_CGM',q23[q23.r22__old_cgm==1],False),('logged_days',q23[q23.activity_minutes>0],False)]:
  model17(z,'R23','logdose',k+'_int',cs,tag=tag,equal=equal,wild=(tag=='primary'))
if len(r17)>before23:
 t=pd.DataFrame(r17[before23:]);t['holm_all']=multipletests(t.p,method='holm')[1]
 mask=(t.spec=='primary')&t.wild_p.notna();t.loc[mask,'holm_wild_primary']=multipletests(t.loc[mask,'wild_p'],method='holm')[1]
 t.to_csv(out/'r23_regression_interactions.csv',index=False);print('R23 REGRESSION INTERACTIONS:');print(t.to_string(index=False))
for name,rows in [('subgroups',rows23),('heterogeneity',het23),('within_person',within23),('matched_pairs',matched23)]:
 if rows:
  t=pd.DataFrame(rows)
  if name=='heterogeneity':
   t['holm_all']=multipletests(t.p_boot,method='holm')[1]
   primary=(t.cutoff==20)&(t['sample']=='all')&(t.metric=='AUC')&(t.model=='jerk')&(t.comparator.isin(['steps','rms','mad']))
   if primary.any():t.loc[primary,'holm_focal']=multipletests(t.loc[primary,'p_boot'],method='holm')[1]
  t.to_csv(out/('r23_'+name+'.csv'),index=False)
  print('R23 '+name.upper()+':')
  if name=='heterogeneity':print(t[(t.cutoff==20)&(t['sample'].isin(['all','mixed_people','logged_days']))&(t.model.isin(['jerk','steps']))].to_string(index=False))
  elif name=='subgroups':print(t[(t.cutoff==20)&(t['sample'].isin(['all','mixed_people','logged_days']))].to_string(index=False))
  else:print(t.to_string(index=False))


# R24: incremental validity conditional on mature magnitude features, not merely superiority to steps.
# Exploratory follow-up motivated by R21-23, not prospective registration.
from sklearn.linear_model import Ridge
rng24=np.random.default_rng(2026120824)
rows24=[];cmp24=[];diag24=[];reg24=[];reps24=[]
before24=len(r17)
for label,target,rms,mad,jr,jl,j25 in [
 ('joint_scaled','r22__joint_dose','r22__joint_rms','r22__joint_mad','r22__joint_jerk','r22__joint_jerk_lp10','r22__joint_jerk_25hz'),
 ('joint_observed','r22__joint_observed','r22__joint_rms','r22__joint_mad','r22__joint_jerk','r22__joint_jerk_lp10','r22__joint_jerk_25hz'),
 ('daily','dose','acc','r21__mad_norm','logjerk','r21__jerk_lp10','r21__jerk_25hz')]:
 controls=['logsteps',rms,mad,'logactivity','lognonwalk','weekend']
 z=q22.dropna(subset=[target,jr,jl,j25]+controls).reset_index(drop=True).copy()
 g=z.person.to_numpy()
 if len(np.unique(g))<20:continue
 z['r24_log_target']=np.log1p(z[target])
 # VIF conditional on subject fixed effects; partial R2 and residual-SD association.
 for k in [jr,jl,j25]:
  for spec,cs in [('magnitude',[rms,mad]),('counts_magnitude',['logsteps',rms,mad]),('full',controls)]:
   y=z.r24_log_target.to_numpy();X=z[[k]+cs].to_numpy(float)
   X=X-pd.DataFrame(X).groupby(g).transform('mean').to_numpy()
   y=y-pd.Series(y).groupby(g).transform('mean').to_numpy()
   sd=np.sqrt(np.mean(X**2,axis=0));keep=sd>1e-10
   if not keep[0]:continue
   X=X[:,keep]/sd[keep]
   j=X[:,0];C=X[:,1:]
   res=j-C@np.linalg.lstsq(C,j,rcond=None)[0]
   yr=y-C@np.linalg.lstsq(C,y,rcond=None)[0]
   den=res@res
   if den<1e-8:continue
   beta=res@yr/den;vif=(j@j)/den
   pr2=(res@yr)**2/(den*(yr@yr)) if yr@yr>1e-10 else np.nan
   # leave-one-participant-out refit with fixed overall scale, diagnostic only
   loo=[]
   for person in np.unique(g):
    ii=g!=person
    loo.append(np.linalg.lstsq(X[ii],y[ii],rcond=None)[0][0])
   diag24.append(dict(sample=label,feature=k,controls=spec,people=len(np.unique(g)),days=len(z),vif=vif,partial_r2=pr2,beta=beta,residual_sd_beta=beta/np.sqrt(vif),loo_min=min(loo),loo_max=max(loo),loo_positive=float(np.mean(np.array(loo)>0))))
   # Primary cluster-robust FE model; wild bootstrap restricted to the focal full controls.
   if spec=='full':
    model17(z,'R24_'+label,'r24_log_target',k,cs,tag='primary',wild=True)
    model17(z,'R24_'+label,'r24_log_target',k,cs,tag='equal_person',equal=True)
 # Identical outer folds across baseline and augmented models.
 bases={'magnitude':[rms,mad],'steps_magnitude':['logsteps',rms,mad],'full':controls}
 sets={**bases}
 for b,cols in bases.items():
  for name,x in [('raw',jr),('lp10',jl),('25hz',j25)]:sets[b+'_'+name]=cols+[x]
 w,W,n=draw_weights19(g,B=5000)
 for cut in (10,20,30):
  y=(z[target].to_numpy()>=cut).astype(int)
  if min(y.sum(),len(y)-y.sum())<20:continue
  oo={k:crossfit20(z,y,g,cols,seed=20) for k,cols in sets.items()}
  stats={}
  for k,o in oo.items():
   m=metrics20(y,o['cal'],g,o['dec'])
   rows24.append(dict(sample=label,cutoff=cut,model=k,people=n,days=len(z),positive=int(y.sum()),raw_auc=roc_auc_score(y,o['raw'],sample_weight=w),**m))
   stats[k]={}
   for typ in ('cal','raw'):
    stats[k][typ]=auc_boot19(y,o[typ],w,W)
  for b in bases:
   for variant in ('raw','lp10','25hz'):
    k=b+'_'+variant
    for typ in ('AUC_cal','AUC_raw','Brier','within_AUC'):
     if typ.startswith('AUC'):
      key=typ.split('_')[1];pa,aa=stats[k][key];pb,bb=stats[b][key];point=pa-pb;draw=aa-bb
     elif typ=='Brier':point,draw=avg_boot19((y-oo[b]['cal'])**2-(y-oo[k]['cal'])**2,w,W)
     else:
      v=(within20(y,oo[k]['cal'],g)-within20(y,oo[b]['cal'],g)).dropna().to_numpy()
      if len(v)<5:continue
      point=float(v.mean());draw=rng24.choice(v,(5000,len(v)),replace=True).mean(axis=1)
     r=diffrow23(point,draw)
     if r:cmp24.append(dict(sample=label,cutoff=cut,model=k,reference=b,metric=typ,**r))
  if cut==20 and label=='joint_scaled':
   for seed in (13,57,91):
    for k in ('steps_magnitude','steps_magnitude_raw','steps_magnitude_lp10','steps_magnitude_25hz','full','full_raw','full_lp10','full_25hz'):
     o=crossfit20(z,y,g,sets[k],seed)
     reps24.append(dict(seed=seed,model=k,**metrics20(y,o['cal'],g,o['dec'])))
 # Continuous minutes: no dichotomization. Nested grouped Ridge tuning, direct target, nonnegative clip.
 y=z[target].to_numpy(float)
 errors={}
 for k,cols in sets.items():
  pred=np.full(len(z),np.nan)
  for tr,te in GroupKFold(n_splits=5,shuffle=True,random_state=20).split(z,y,g):
   cand=[]
   for a in (.1,1.,10.,100.):
    ip=np.full(len(tr),np.nan)
    for it,iv in GroupKFold(n_splits=4,shuffle=True,random_state=20).split(z.iloc[tr],y[tr],g[tr]):
     m=make_pipeline(StandardScaler(),Ridge(alpha=a));tt=tr[it]
     m.fit(z.iloc[tt][cols],y[tt],ridge__sample_weight=weights20(g[tt])/weights20(g[tt]).mean())
     ip[iv]=np.clip(m.predict(z.iloc[tr[iv]][cols]),0,1440)
    cand.append((np.average(abs(y[tr]-ip),weights=weights20(g[tr])),a))
   a=min(cand)[1];m=make_pipeline(StandardScaler(),Ridge(alpha=a))
   m.fit(z.iloc[tr][cols],y[tr],ridge__sample_weight=weights20(g[tr])/weights20(g[tr]).mean())
   pred[te]=np.clip(m.predict(z.iloc[te][cols]),0,1440)
  errors[k]=abs(y-pred)
  r=interval19(avg_boot19(errors[k],w,W)[1])
  reg24.append(dict(sample=label,model=k,people=n,days=len(z),mae=np.average(errors[k],weights=w),lo=r[0],hi=r[3]))
 for b in bases:
  for variant in ('raw','lp10','25hz'):
   k=b+'_'+variant;point,draw=avg_boot19(errors[b]-errors[k],w,W)
   r=diffrow23(point,draw)
   if r:cmp24.append(dict(sample=label,cutoff=0,model=k,reference=b,metric='MAE_minutes',**r))
if len(r17)>before24:
 t=pd.DataFrame(r17[before24:]);t['holm_all']=multipletests(t.p,method='holm')[1]
 ix=t.wild_p.notna()
 if ix.any():t.loc[ix,'holm_wild']=multipletests(t.loc[ix,'wild_p'],method='holm')[1]
 t.to_csv(out/'r24_FE.csv',index=False);print('R24 FE:');print(t.to_string(index=False))
for name,ls in [('models',rows24),('incremental',cmp24),('collinearity',diag24),('continuous',reg24),('repeat',reps24)]:
 if not ls:continue
 t=pd.DataFrame(ls)
 if name=='incremental':
  t['holm_all']=multipletests(t.p_boot,method='holm')[1]
  # Focused family defined in this follow-up after earlier exploratory findings.
  ix=(t['sample']=='joint_scaled')&(t.reference=='steps_magnitude')&(((t.cutoff==20)&(t.metric.isin(['AUC_cal','Brier'])))|(t.metric=='MAE_minutes'))
  if ix.any():t.loc[ix,'holm_focal']=multipletests(t.loc[ix,'p_boot'],method='holm')[1]
 t.to_csv(out/('r24_'+name+'.csv'),index=False);print('R24 '+name.upper()+':')
 if name in ('models','incremental'):print(t[(t['sample']=='joint_scaled')&t.cutoff.isin([0,20])].to_string(index=False))
 else:print(t.to_string(index=False))

sys.exit(0)

# R15 analysis: inventory, next-calendar-day outcomes, group-aware nested validation.
print('R15 AUDIT:',json.dumps(r15audit))
print('R15 SCHEMAS:',json.dumps([(k,list(v)) for k,v in sorted(r15schemas)]))
for col in [k for k in dd if k.startswith('sport__minutes_')]:
 dd[col]=dd[col].fillna(0)
blocks={'steps':['steps'],'activity':['activity_minutes','nonwalk_minutes']+[k for k in dd if k.startswith('sport__')],
 'cardiac':['dose','dose2','awake','hr_minutes','observed_vt1','observed_vt2','logged_dose']+[k for k in dd if k.startswith('hr__')],
 'autonomic':[k for k in dd if k.startswith('hrv__')],
 'acceleration':[k for k in dd if k.startswith('acc__')],
 'nutrition':['carbs','mealcount']+[k for k in dd if k.startswith(('nutrition__','meal__'))],
 'sleep':[k for k in dd if k.startswith('sleep__')],
 'subjective':[k for k in dd if k.startswith('question__')],
 'fitness':[k for k in dd if k.startswith('cpet__')],
 'baseline':[k for k in dd if k.startswith('subject__')],
 'glucose':['cv','mean','cgm_bins']+[k for k in dd if k.startswith('cgm__')]}
inventory=[]; kept={}; type_map={}
for block,cols in blocks.items():
 kept[block]=[]
 for col in dict.fromkeys(cols):
  if col not in dd:continue
  x=dd[col];n=int(x.notna().sum());people=int(dd.loc[x.notna(),'person'].nunique())
  unique=int(x.nunique(dropna=True));numx=pd.to_numeric(x,errors='coerce')
  kind='numeric' if n and numx.notna().sum()>=.95*n and unique>5 else 'category'
  # Numeric measurements with few distinct values remain numeric if domain is quantitative.
  if n and numx.notna().sum()>=.95*n and block not in ('baseline','subjective'):kind='numeric'
  # Categorical high cardinality likely identifiers/free text; exclude.
  use=n>=.25*len(dd) and people>=12 and unique>=2 and (kind=='numeric' or unique<=12)
  inventory.append(dict(block=block,feature=col,days=n,people=people,unique=unique,kind=kind,eligible=bool(use)))
  if use:
   kept[block].append(col);type_map[col]=kind
   if kind=='numeric':dd[col]=numx
   else:dd[col]=x.map(lambda a:str(a) if pd.notna(a) else np.nan)
inv=pd.DataFrame(inventory);inv.to_csv(out/'r15_feature_inventory.csv',index=False)
print('R15 COVERAGE:');print(inv.groupby('block').agg(available=('feature','size'),eligible=('eligible','sum'),median_days=('days','median')).to_string())
print('R15 FEATURES:');print(inv.to_string(index=False))
# Same-day description is separated from next-day prediction; no self-prediction.
# Use only exact within-session calendar adjacency and current-day covariates.
future=dd[['person','session','day','dose','cv','activity_minutes']].copy()
future['day']=future.day-pd.Timedelta(days=1)
future=future.rename(columns={'dose':'next_dose','cv':'next_cv','activity_minutes':'next_activity'})
q=dd.merge(future,on=['person','session','day'],how='inner',validate='one_to_one')
print('R15 NEXTDAY SAMPLE:',json.dumps({'days':len(q),'people':q.person.nunique()}))
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
def unique_cols(seq):return list(dict.fromkeys(seq))
basecols=['weekend']
type_map['weekend']='numeric'
allcols=unique_cols(basecols+[x for v in kept.values() for x in v])
def estimator(cols,alpha):
 nc=[v for v in cols if type_map[v]=='numeric'];cc=[v for v in cols if type_map[v]=='category']
 # Drop entirely missing training features via imputer; all transforms fit inside fold.
 prep=ColumnTransformer([('n',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler()),nc),('c',make_pipeline(SimpleImputer(strategy='constant',fill_value='__missing__',keep_empty_features=True),OneHotEncoder(handle_unknown='ignore',min_frequency=3)),cc)])
 return make_pipeline(prep,Ridge(alpha=alpha,solver='lsqr'))
def person_mae(y,p,g):
 return float(pd.DataFrame({'err':np.abs(y-p),'g':g}).groupby('g').err.mean().mean())
summary=[]; ablations=[]
if len(q)>=80 and q.person.nunique()>=20:
 # Predefined families: persistence versus added modality blocks, full, leave-one-block-out.
 for target,persist in [('next_dose','dose'),('next_cv','cv'),('next_activity','activity_minutes')]:
  z=q.dropna(subset=[target,persist]).reset_index(drop=True);y=z[target].to_numpy(float);groups=z.person.to_numpy()
  specs={'persistence':unique_cols(basecols+[persist]),'full':allcols}
  for b,cols in kept.items():
   if cols:
    specs['add_'+b]=unique_cols(basecols+[persist]+cols)
    specs['drop_'+b]=unique_cols(basecols+[persist]+[v for v in allcols if v not in cols])
  preds={k:np.full(len(z),np.nan) for k in specs}
  # Nested group folds: tune separately per outer fold and model; no participant leakage.
  for tr,te in GroupKFold(n_splits=5).split(z,y,groups):
   for name,cols in specs.items():
    if not cols:continue
    scores=[]
    for alpha in (1.,10.,100.,1000.):
     inn=np.full(len(tr),np.nan)
     for ti,vi in GroupKFold(n_splits=3).split(z.iloc[tr],y[tr],groups[tr]):
      mod=estimator(cols,alpha);mod.fit(z.iloc[tr[ti]],y[tr[ti]]);inn[vi]=mod.predict(z.iloc[tr[vi]])
     scores.append(person_mae(y[tr],inn,groups[tr]))
    best=(1.,10.,100.,1000.)[int(np.argmin(scores))]
    model=estimator(cols,best);model.fit(z.iloc[tr],y[tr]);preds[name][te]=model.predict(z.iloc[te])
  loss=pd.DataFrame({k:np.abs(v-y) for k,v in preds.items()});loss['person']=groups
  loss=loss.groupby('person').mean()
  for name in specs:
   diff=loss.persistence-loss[name];ci=ci_mean(diff)
   summary.append(dict(target=target,model=name,people=len(loss),days=len(z),features=len(specs[name]),mae=float(loss[name].mean()),improvement_vs_persistence=ci[0],lo=ci[1],hi=ci[2]))
   if name.startswith('drop_'):
    ci2=ci_mean(loss[name]-loss.full);ablations.append(dict(target=target,block=name[5:],people=len(loss),days=len(z),full_mae_advantage=ci2[0],lo=ci2[1],hi=ci2[2]))
 if summary:
  tab=pd.DataFrame(summary);tab.to_csv(out/'r15_nested_prediction.csv',index=False);print('R15 NESTED PREDICTION:');print(tab.to_string(index=False))
 if ablations:
  tab=pd.DataFrame(ablations);tab.to_csv(out/'r15_modality_ablation.csv',index=False);print('R15 MODALITY ABLATION:');print(tab.to_string(index=False))
else:print('R15 INSUFFICIENT NEXTDAY SAMPLE')
sys.exit(0)

accfiles={k for k in manifest if k.endswith('_ACC.h5')}
acc_downloaded=set()
def load_acc_day(session,day):
 key=f'{session}/{session}_{day:%Y-%m-%d}_ACC.h5'
 if key not in accfiles: return None
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp)/'acc.h5'
  subprocess.run(['aws','s3','cp','--no-sign-request','s3://physionet-open/but-cgm/1.0.0/'+key,str(p),'--only-show-errors'],check=True)
  with p.open('rb') as ff: assert hashlib.file_digest(ff,'sha256').hexdigest()==manifest[key], 'ACC checksum mismatch'
  acc_downloaded.add(key)
  with h5py.File(p,'r') as ff:
   fs=float(np.asarray(ff['sampling_freq']).ravel()[0]); assert fs==100
   a=np.column_stack([np.asarray(ff['ACC_'+ax]).ravel() for ax in 'XYZ'])
   assert len(a)==8640000
  # Five-second blocks, gravity/orientation robust within-block dynamic RMS (native units).
  a=a.reshape(-1,500,3); good=np.isfinite(a).all(axis=(1,2))
  a=a[good]; center=a-a.mean(axis=1,keepdims=True)
  rms=np.sqrt(np.mean(np.sum(center*center,axis=2),axis=1))
  jerk=np.sqrt(np.mean(np.sum(np.diff(a,axis=1)**2,axis=2),axis=1))*fs
  norm=np.linalg.norm(a,axis=2).mean(axis=1)
  # Reject all-zero blocks; NaN padding already rejected.
  # Spectral locomotor proxies, not validated step counts. Gravity projection is estimated
  # independently in each 5-second block. Sum spectral energy across nearby bins.
  tab=np.full((17280,9),np.nan); tab[good,:3]=np.column_stack([rms,jerk,norm])
  freq=np.fft.rfftfreq(500,1/fs); band=np.flatnonzero((freq>=.4)&(freq<=8)); stepband=np.flatnonzero((freq>=.8)&(freq<=4))
  window=np.hanning(500); spec=np.full((len(a),6),np.nan)
  for k in range(0,len(a),256):
   zz=a[k:k+256]; cc=center[k:k+256]; gm=zz.mean(axis=1); gmnorm=np.linalg.norm(gm,axis=1)
   vertical=np.sum(cc*(gm/np.maximum(gmnorm[:,None],1e-6))[:,None,:],axis=2)
   mag=np.linalg.norm(zz,axis=2); mag=mag-mag.mean(axis=1,keepdims=True)
   pv=np.abs(np.fft.rfft(vertical*window,axis=1))**2
   pm=np.abs(np.fft.rfft(mag*window,axis=1))**2
   ix=np.arange(len(zz)); pk=stepband[np.argmax(pv[:,stepband],axis=1)]
   mk=stepband[np.argmax(pm[:,stepband],axis=1)]
   den=pv[:,band].sum(axis=1); frac=np.divide(pv[ix,pk-1]+pv[ix,pk]+pv[ix,pk+1],den,out=np.full(len(zz),np.nan),where=den>0)
   prob=pv[:,band]/np.maximum(den[:,None],1e-20)
   entropy=-np.sum(prob*np.log(np.maximum(prob,1e-20)),axis=1)/np.log(len(band))
   left=np.log(np.maximum(pv[ix,pk-1],1e-20)); mid=np.log(np.maximum(pv[ix,pk],1e-20)); right=np.log(np.maximum(pv[ix,pk+1],1e-20)); denom=left-2*mid+right
   off=np.clip(np.divide(.5*(left-right),denom,out=np.zeros(len(zz)),where=np.abs(denom)>1e-10),-.5,.5)
   dom=(freq[pk]+off*fs/500)*60
   lag=np.rint(fs/(dom/60)).astype(int)
   ac=np.full(len(zz),np.nan)
   for l in np.unique(lag):
    jj=np.flatnonzero(lag==l); v1=vertical[jj,:-l]; v2=vertical[jj,l:]
    normprod=np.sqrt(np.sum(v1*v1,axis=1)*np.sum(v2*v2,axis=1))
    ac[jj]=np.divide(np.sum(v1*v2,axis=1),normprod,out=np.full(len(jj),np.nan),where=normprod>0)
   ok=(den>0)&(gmnorm>0)&np.isfinite(frac)&(rms[k:k+len(zz)]>0)
   agreement=np.abs(freq[pk]-freq[mk])<=.4
   confident=ok&(frac>=.35)&agreement
   spec[k:k+len(zz)]=np.column_stack([np.where(confident,dom,np.nan),np.where(ok,frac,np.nan),np.where(ok,entropy,np.nan),np.where(ok,ac,np.nan),np.where(ok,dom,np.nan),np.where(ok,confident.astype(float),np.nan)])
  tab[good,3:]=spec; tab[tab[:,2]<=0]=np.nan
  return tab

for f in sorted(root.glob('[0-9][0-9][0-9][0-9][0-9][0-9]')):
 s=f.name; person=s[:3]
 try:
  a=read(f/(s+'_activities.csv')); a['st']=time(a.Date); a['en']=a.st+pd.to_timedelta(a.Duration,errors='coerce'); a=a.dropna(subset=['st','en']).sort_values('st')
  g=read(f/(s+'_CGM.csv')); g['t']=time(g.Timestamp); g['v']=num(g.Glycemia); g=g.dropna(subset=['t','v']); g=g[g.v.between(2,25)].groupby('t').v.median().sort_index()
  meal=read(f/(s+'_meals.csv')); meal['t']=time(meal.Time); meal['c']=num(meal.Carbs)
  if not meal.t.notna().any(): raise ValueError('no meal timestamps')
  parts=[]
  for p in f.glob('*_HR.csv'):
   h=read(p); q=num(h.QRS); rr=num(h.RR); hr=num(h.HR); med=rr.rolling(21,center=True,min_periods=5).median()
   ok=q.between(0,86399999)&rr.between(273,2000)&hr.between(30,220)&((rr-med).abs()<=.3*med)&((hr-60000/rr).abs()<=1)
   t=pd.Timestamp(p.name.split('_')[-2])+pd.to_timedelta(q.where(ok),unit='ms')
   parts.append(pd.DataFrame({'t':t,'hr':hr.where(ok),'rr':rr.where(ok)}).dropna())
  if not parts: raise ValueError('no HR files')
  h=pd.concat(parts).drop_duplicates('t').set_index('t').sort_index()
  vt1=np.nan
  p=f/(s+'_CPET_summary.csv')
  if p.exists():
   cp=read(p); r=cp[cp.Data.astype(str).str.strip()=='HR']
   if len(r):
    v1,v2,peak=[num(r[c]).iloc[0] for c in ['VT1','VT2','VO2peak']]
    if 30<v1<v2<peak<=220: vt1=v1
  def bins(anchor,edges):
   vals=[]
   for l,u in zip(edges[:-1],edges[1:]):
    lo=anchor+l*M; hi=anchor+u*M; x=h.iloc[h.index.searchsorted(lo):h.index.searchsorted(hi)]; y=g.iloc[g.index.searchsorted(lo):g.index.searchsorted(hi)]
    vals.append((x.hr.median() if x.rr.sum()>=.7*(u-l)*60000 else np.nan,y.median() if len(y) else np.nan))
   return np.array(vals)
  acccache={}
  def acc_event(i,r):
   st,en=r.st,r.en; dur=(en-st)/M
   if not 15<=dur<=180 or 'CPET' in str(r.get('Note','')).upper(): return 'duration/CPET'
   other=a.drop(index=i)
   if ((other.st<en)&(other.en>st-30*M)).any(): return 'overlap'
   if ((meal.t>=st)&(meal.t<en)).any(): return 'meal during exercise'
   pre=g.iloc[g.index.searchsorted(st-30*M):g.index.searchsorted(st)]
   ex=g.iloc[g.index.searchsorted(st):g.index.searchsorted(en)]
   if len(pre)<5 or len(ex)<max(3,.75*dur/5): return 'CGM coverage'
   x=h.iloc[h.index.searchsorted(st):h.index.searchsorted(en)]
   if not .7<=x.rr.sum()/(dur*60000)<=1.2: return 'HR coverage'
   prev=meal.loc[(meal.t>=st-180*M)&(meal.t<st)].sort_values('t')
   if prev.c.isna().any(): return 'missing carbs'
   typcol=next((k for k in a.columns if k.lower().strip() in ('activity','activity type','activity_type','type','sport','sport type','name','activity name')),None)
   if typcol is None: return 'activity schema: '+str(list(a.columns))
   typ=str(r[typcol]).strip().lower()
   if typ in ('nan','none',''): return 'missing activity type'
   if 'cpet' in typ: return 'CPET'
   # Align complete one-minute windows to both signals; require 80% valid ACC blocks per minute.
   values=[]; rhythm=[]; minute_positions=[]
   for k in range(int(dur)):
    lo=st+k*M; hi=lo+M; day=lo.normalize()
    if hi>day+pd.Timedelta(days=1): continue
    if day not in acccache: acccache[day]=load_acc_day(s,day)
    ar=acccache[day]
    if ar is None: continue
    sec=(lo-day).total_seconds(); l=int(np.ceil(sec/5)); u=int(np.floor((sec+60)/5))
    aa=ar[l:u]; aa=aa[np.isfinite(aa[:,:3]).all(axis=1)]
    if len(aa)<10: continue
    hh=h.iloc[h.index.searchsorted(lo):h.index.searchsorted(hi)]
    if not 42000<=hh.rr.sum()<=72000: continue
    values.append([np.mean(aa[:,0]),np.mean(aa[:,1]),float(np.median(aa[:,2])),hh.hr.median()]); minute_positions.append(k)
    if typ in ('walking','running'): rhythm.extend(aa[:,3:].tolist())
   if len(values)<.7*int(dur): return 'paired ACC/HR coverage'
   v=np.asarray(values); base=float(pre.mean())
   # Motion variability uses minute-level dynamic acceleration, not a direct measure of work.
   motion=float(np.mean(v[:,0])); jerk=float(np.mean(v[:,1]))
   if motion<=0 or jerk<=0: return 'nonpositive motion'
   rec=dict(person=person,session=s,activity=typ,duration=dur,logmotion=np.log(motion),logjerk=np.log(jerk),motioncv=float(v[:,0].std()/motion),hr=float(v[:,3].mean()),relhr=float(v[:,3].mean()/vt1) if np.isfinite(vt1) else np.nan,base=base,slope=float(np.polyfit((pre.index-st).total_seconds()/60,pre.values,1)[0]),carbs=float(prev.c.sum()) if len(prev) else 0.,meal_gap=float((st-prev.t.iloc[-1])/M) if len(prev) else 180.,clock=st.hour+st.minute/60,glucose=float(ex.mean()),endglucose=float(ex.tail(min(3,len(ex))).mean()),abschange=float(np.abs(ex-base).mean()),coverage=len(values)/int(dur),gravity=float(np.median(v[:,2])))
   # Baseline-independent within-exercise variation, for sensitivity to mathematical coupling.
   rec['glucose_sd']=float(ex.std(ddof=1))
   intervals=np.diff(ex.index.asi8)/60e9; diffs=np.diff(ex.to_numpy())
   valid=(intervals>=4)&(intervals<=6)
   rec['glucose_masd']=float(np.mean(np.abs(diffs[valid]))) if valid.sum()>=3 else np.nan
   rec['base_sd']=float(pre.std(ddof=1))
   if rhythm:
    ry=np.asarray(rhythm)
    valid=np.isfinite(ry[:,5]); goodfreq=np.isfinite(ry[:,0])
    rec['rhythm_blocks']=len(ry); rec['rhythm_coverage']=float(goodfreq.mean())
    rec['spectral_concentration']=float(np.nanmedian(ry[:,1]))
    rec['spectral_entropy']=float(np.nanmedian(ry[:,2]))
    rec['periodicity']=float(np.nanmedian(ry[:,3]))
    rec['dominant_frequency_all']=float(np.nanmedian(ry[:,4]))
    rec['dominant_frequency']=float(np.nanmedian(ry[:,0])) if goodfreq.mean()>=.5 else np.nan
    rec['frequency_cv']=float(np.nanstd(ry[:,0])/np.nanmean(ry[:,0])) if goodfreq.mean()>=.5 else np.nan
   # Temporal-order analysis: use fixed elapsed-time thirds, not quantiles of valid samples.
   pos=np.asarray(minute_positions); third=int(dur//3)
   early=pos<third; late=pos>=int(dur)-third
   if third>=5 and early.sum()>=.8*third and late.sum()>=.8*third:
    rec['hr_timing10']=float((v[late,3].mean()-v[early,3].mean())/10)
    rec['motion_timing']=float(np.log(max(v[late,0].mean(),1e-9)/max(v[early,0].mean(),1e-9)))
    rec['hr_sd']=float(v[:,3].std()/10)
    if not ((other.st<en+45*M)&(other.en>en)).any() and not ((meal.t>=en)&(meal.t<en+45*M)).any():
     post=g.iloc[g.index.searchsorted(en+15*M):g.index.searchsorted(en+45*M)]
     last=g.iloc[g.index.searchsorted(en-15*M):g.index.searchsorted(en)]
     if len(post)>=5 and len(last)>=2:
      rec['post_glucose']=float(post.mean()); rec['late_glucose']=float(last.mean())
   # Round 9: fixed recovery windows, exclude meals and additional logged exercise.
   if 'hr_timing10' in rec:
    rec['vt1']=vt1
    rec['rel_timing10']=rec['hr_timing10']*100/vt1 if np.isfinite(vt1) else np.nan
    rec['motion_cv']=float(v[:,0].std()/v[:,0].mean())
    rec['timing_cov']=float(min(early.sum(),late.sum())/third)
    # Minute-level HR contrast after adjusting for coincident dynamic acceleration.
    lm=np.log(np.maximum(v[:,0],1e-9))
    if np.std(lm)>1e-6:
     X=np.column_stack([np.ones(len(lm)),lm])
     rr=v[:,3]-X@np.linalg.lstsq(X,v[:,3],rcond=None)[0]
     rec['hr_resid_timing10']=float((rr[late].mean()-rr[early].mean())/10)
    for lo,hi in [(0,15),(15,30),(30,45),(30,60),(15,45)]:
     if ((other.st<en+hi*M)&(other.en>en)).any() or ((meal.t>=en)&(meal.t<en+hi*M)).any(): continue
     zz=g.iloc[g.index.searchsorted(en+lo*M):g.index.searchsorted(en+hi*M)]
     if len(zz)>=int(np.ceil(.8*(hi-lo)/5)):
      rec[f'post_{lo}_{hi}']=float(zz.mean())
    # Negative control: glucose before exposure; do not adjust for the same outcome.
    pre2=g.iloc[g.index.searchsorted(st-60*M):g.index.searchsorted(st-30*M)]
    if len(pre2)>=5: rec['pre_control']=float(pre2.mean())
   # R10 selection audit and alternate timing proxy; no individual records exported.
   if 'hr_timing10' in rec:
    meal_excluded=bool(((meal.t>=en)&(meal.t<en+45*M)).any())
    activity_excluded=bool(((other.st<en+45*M)&(other.en>en)).any())
    rec['recovery_context_excluded']=meal_excluded or activity_excluded
    rec['selection_reason']='meal_and_activity' if meal_excluded and activity_excluded else ('meal' if meal_excluded else ('activity' if activity_excluded else ('included' if 'post_glucose' in rec else 'CGM_coverage')))
    # Fit HR slope over normalized elapsed time with a contemporaneous motion control.
    if np.std(lm)>1e-6:
     xnorm=pos/max(int(dur)-1,1)
     mx=np.column_stack([np.ones(len(lm)),xnorm,lm])
     if np.linalg.matrix_rank(mx)==3:
      rec['hr_motion_slope10']=float(np.linalg.lstsq(mx,v[:,3],rcond=None)[0][1]/10)
   # R11: pre-exercise low-movement HRV and fixed 15-30 min exercise glucose.
   # Equal-length epochs, no meals during the baseline, continuity check avoids bridging rejected RR.
   rec['hrv_status']='duration_or_baseline_meal'
   if dur>=30 and not ((meal.t>=st-30*M)&(meal.t<st)).any():
    rec['hrv_status']='exercise_window_coverage'
    gx=g.iloc[g.index.searchsorted(st+15*M):g.index.searchsorted(st+30*M)]
    vv=v[pos<30]
    if len(gx)>=3 and len(vv)>=24 and (pos<15).sum()>=12 and ((pos>=15)&(pos<30)).sum()>=12:
     rec['fixed_g']=float(gx.mean());rec['fixed_hr10']=float(vv[:,3].mean()/10)
     rec['fixed_motion']=float(np.log(max(vv[:,0].mean(),1e-9)))
     rec['fixed_vt1_dose']=float(np.mean(vv[:,3]>vt1)) if np.isfinite(vt1) else np.nan
     epochs=[]
     for offset in (-30,-25,-20,-15):
      lo=st+offset*M; hi=lo+5*M; day=lo.normalize()
      if hi>day+pd.Timedelta(days=1):continue
      if day not in acccache: acccache[day]=load_acc_day(s,day)
      ar=acccache[day]
      if ar is None:continue
      sec=(lo-day).total_seconds(); l=int(np.ceil(sec/5));u=int(np.floor((sec+300)/5))
      aa=ar[l:u];aa=aa[np.isfinite(aa[:,:3]).all(axis=1)&(aa[:,2]>0)]
      if len(aa)<54:continue
      ratio=aa[:,0]/aa[:,2]
      hh=h.iloc[h.index.searchsorted(lo):h.index.searchsorted(hi)]
      rr=hh.rr.to_numpy(); dt=np.diff(hh.index.asi8)/1e6
      if len(rr)<100 or not .95<=rr.sum()/300000<=1.02:continue
      # Infer dataset interval convention from timestamp agreement within this epoch.
      e1=np.abs(dt-rr[1:]);e0=np.abs(dt-rr[:-1])
      good=(e1<=12) if np.median(e1)<=np.median(e0) else (e0<=12)
      if good.mean()<.95:continue
      dr=np.diff(rr)[good]
      rmssd=np.sqrt(np.mean(dr**2))
      if not np.isfinite(rmssd) or rmssd<=0:continue
      hrmed=float(hh.hr.median())
      # Exclude nonstationary heart rate; no inference of posture or measured respiration.
      if abs(hh.hr.iloc[:len(hh)//2].median()-hh.hr.iloc[len(hh)//2:].median())>8:continue
      epochs.append([np.log(rmssd),np.log(max(np.std(rr,ddof=1),1e-9)),hrmed/10,float(np.median(ratio)),float(np.quantile(ratio,.9)),float(good.mean())])
     rec['hrv_status']='insufficient_valid_low_motion_epochs'
     if epochs:
      ep=np.asarray(epochs);rec['hrv_valid_epochs']=len(ep)
      for tag,cut,tail in [('strict',.03,.10),('relaxed',.05,.15)]:
       sub=ep[(ep[:,3]<=cut)&(ep[:,4]<=tail)]
       rec['hrv_n_'+tag]=len(sub)
       if len(sub)>=2:
        rec['lnrmssd_'+tag]=float(np.median(sub[:,0]));rec['lnsdnn_'+tag]=float(np.median(sub[:,1]))
        rec['prehr10_'+tag]=float(np.median(sub[:,2]));rec['premotion_'+tag]=float(np.median(sub[:,3]))
        rec['hrv_contiguity_'+tag]=float(np.min(sub[:,5]))
        if tag=='strict':rec['hrv_status']='included'
   accrows.append(rec)
   return 'included'
  def history_event(i,r):
   st,en=r.st,r.en; dur=(en-st)/M
   if not 15<=dur<=180 or 'CPET' in str(r.get('Note','')).upper(): return 'duration/CPET'
   if g.empty or st-24*60*M<g.index.min(): return 'history left censored'
   prior=g.iloc[g.index.searchsorted(st-24*60*M):g.index.searchsorted(st)]
   if len(prior)<.8*288: return 'history CGM coverage'
   other=a.drop(index=i)
   if ((other.st<en)&(other.en>st-30*M)).any(): return 'overlap'
   if ((meal.t>=st)&(meal.t<en)).any(): return 'meal during exercise'
   pre=g.iloc[g.index.searchsorted(st-30*M):g.index.searchsorted(st)]
   ex=g.iloc[g.index.searchsorted(st):g.index.searchsorted(en)]
   if len(pre)<5 or len(ex)<max(3,.75*dur/5): return 'CGM coverage'
   base=float(pre.mean()); slope=float(np.polyfit((pre.index-st).total_seconds()/60,pre.values,1)[0])
   x=h.iloc[h.index.searchsorted(st):h.index.searchsorted(en)]
   cov=x.rr.sum()/(dur*60000)
   if cov<.7 or cov>1.2 or not np.isfinite(vt1): return 'HR/VT1 coverage'
   dose=float(x.loc[x.hr>vt1,'rr'].sum()/x.rr.sum())
   prev=meal.loc[(meal.t>=st-180*M)&(meal.t<st)].sort_values('t')
   if prev.c.isna().any(): return 'missing carbs'
   carbs=float(prev.c.sum()) if len(prev) else 0.
   meal_gap=float((st-prev.t.iloc[-1])/M) if len(prev) else 180.
   rec=dict(person=person,session=s,event=int(i),duration=dur,dose=dose,base=base,slope=slope,carbs=carbs,meal_gap=meal_gap,clock=st.hour+st.minute/60,activity=str(r.get('Activity',r.get('Type',r.get('Sport','unknown')))),change=float(ex.mean()-base),abs_change=float(np.abs(ex-base).mean()),end_change=float(ex.tail(min(3,len(ex))).mean()-base))
   for w in (6,12,24):
    lo=st-w*60*M
    # Union of completed logged activity intervals, clipping at history boundary.
    iv=sorted([(max(t,lo),min(u,st)) for t,u in zip(other.st,other.en) if t<st and u>lo and u<=st and u>t])
    merged=[]
    for t,u in iv:
     if merged and t<=merged[-1][1]: merged[-1]=(merged[-1][0],max(u,merged[-1][1]))
     else: merged.append((t,u))
    rec[f'prior{w}']=sum((u-t)/M for t,u in merged)/60
   history.append(rec)
   return 'included'
  def meal_context(st):
   prev=meal.loc[(meal.t>=st-180*M)&(meal.t<st)].sort_values('t')
   if len(prev)==0: return 0.,180.
   if prev.c.isna().any(): return np.nan,np.nan
   return float(prev.c.sum()),float((st-prev.t.iloc[-1])/M)
  def controls(st,en):
   # Same session, same clock time, same duration; no logged exercise or meal during pseudo-event/recovery.
   target=meal_context(st); candidates=[]
   if not np.isfinite(target).all(): return []
   for shift in range(-12,13):
    if shift==0: continue
    cs=st+pd.Timedelta(days=shift); ce=en+pd.Timedelta(days=shift)
    if cs-30*M<h.index.min() or ce+60*M>h.index.max(): continue
    if ((a.st<ce+60*M)&(a.en>cs-30*M)).any(): continue
    if ((meal.t>=cs)&(meal.t<ce+60*M)).any(): continue
    ctx=meal_context(cs)
    if not np.isfinite(ctx).all(): continue
    # Calipers set before examining new outcomes; same recent meal status.
    if (target[1]<180)!=(ctx[1]<180): continue
    if abs(target[0]-ctx[0])>50 or abs(target[1]-ctx[1])>60: continue
    cb=bins(cs,np.arange(-30,1,5)); cz=bins(ce,np.arange(0,61,5))
    if (np.isfinite(cb).sum(axis=0)<5).any() or np.isfinite(cz[6:]).all(axis=1).sum()<5: continue
    score=abs(target[0]-ctx[0])/50+abs(target[1]-ctx[1])/60+abs(shift)*.01
    candidates.append((score,cb,cz,abs(target[0]-ctx[0]),abs(target[1]-ctx[1])))
   return sorted(candidates,key=lambda v:v[0])[:3]
  def paired_metrics(b,z,cb,cz):
   bb=np.nanmedian(b,axis=0); cc=np.nanmedian(cb,axis=0)
   x=z-bb; y=cz-cc; rec={}
   for label,lo,hi in [('early',0,6),('late',6,12)]:
    u=x[lo:hi]; v=y[lo:hi]; ok=np.isfinite(u).all(axis=1)&np.isfinite(v).all(axis=1)
    if ok.sum()<4: continue
    u=u[ok]; v=v[ok]
    for j,n in enumerate(('hr','g')):
     rec[f'{label}_{n}_ex_abs']=np.mean(np.abs(u[:,j])); rec[f'{label}_{n}_ctrl_abs']=np.mean(np.abs(v[:,j]))
     rec[f'{label}_{n}_excess_abs']=np.mean(np.abs(u[:,j])-np.abs(v[:,j]))
     rec[f'{label}_{n}_excess_signed']=np.mean(u[:,j]-v[:,j])
    for hb in (5,10,15):
     for gb in (.3,.5,.8):
      xx=(np.abs(u[:,0])>hb)!=(np.abs(u[:,1])>gb)
      yy=(np.abs(v[:,0])>hb)!=(np.abs(v[:,1])>gb)
      tag=f'{label}_h{hb}_g{gb}'
      rec[tag+'_ex']=xx.mean(); rec[tag+'_ctrl']=yy.mean()
      rec[tag+'_excess']=xx.mean()-yy.mean()
    # Continuous discrepancy, with prespecified scale sensitivity.
    for hs,gs in ((5,.3),(10,.5),(15,.8)):
     delta=np.abs(np.abs(u[:,0])/hs-np.abs(u[:,1])/gs)-np.abs(np.abs(v[:,0])/hs-np.abs(v[:,1])/gs)
     rec[f'{label}_continuous_h{hs}_g{gs}']=delta.mean()
   return rec
  for i,r in a.iterrows():
   try: accaudit.append(acc_event(i,r))
   except Exception as e: accaudit.append('ACC error: '+type(e).__name__+': '+str(e)[:130])
   try: hist_audit.append(history_event(i,r))
   except Exception as e: hist_audit.append('history parse error: '+type(e).__name__)
   st,en=r.st,r.en; dur=(en-st)/M
   key={'person':person,'session':s,'event':int(i)}
   reason=None
   if not 10<=dur<=240 or 'CPET' in str(r.get('Note','')).upper(): reason='duration/CPET'
   other=a.drop(index=i)
   if reason is None and ((other.st<en+60*M)&(other.en>st-30*M)).any(): reason='overlapping activity'
   if reason is None and ((meal.t>=st)&(meal.t<en+60*M)).any(): reason='meal during exercise/recovery'
   if reason: audit.append(dict(key,reason=reason)); continue
   b=bins(st,np.arange(-30,1,5)); z=bins(en,np.arange(0,61,5)); ok=np.isfinite(z[6:]).all(axis=1)
   if (np.isfinite(b).sum(axis=0)<5).any() or ok.sum()<5: audit.append(dict(key,reason='paired coverage')); continue
   bh,bg=np.nanmedian(b,axis=0); x=h.iloc[h.index.searchsorted(st):h.index.searchsorted(en)]; coverage=x.rr.sum()/(dur*60000)
   carbs=meal.loc[(meal.t>=st-180*M)&(meal.t<st),'c']
   rec=dict(key,duration=dur,base_hr=bh,base_g=bg,carbs=carbs.sum(min_count=1) if len(carbs) else 0.,vt1=vt1,dose=x.loc[x.hr>vt1,'rr'].sum()/x.rr.sum() if np.isfinite(vt1) and coverage>=.7 else np.nan)
   for hb in (5,10,15):
    for gb in (.3,.5,.8):
     ho=np.abs(z[6:,0]-bh)>hb; go=np.abs(z[6:,1]-bg)>gb
     rec[f'diff_h{hb}_g{gb}']=np.mean(go[ok].astype(float)-ho[ok].astype(float))
   ho=np.abs(z[6:,0]-bh)>10; go=np.abs(z[6:,1]-bg)>.5
   rec['g_only']=np.mean((go&~ho)[ok]); rec['hr_only']=np.mean((ho&~go)[ok])
   for k in range(4):
    pp=z[6:9,0]; gg=z[6+k:9+k,1]; good=np.isfinite(pp)&np.isfinite(gg)
    rec[f'lag{k*5}']=np.mean((np.abs(gg[good]-bg)>.5).astype(float)-(np.abs(pp[good]-bh)>10).astype(float)) if good.sum()==3 else np.nan
   candidates=controls(st,en)
   rec['matched_controls']=len(candidates)
   if candidates:
    metrics=pd.DataFrame([paired_metrics(b,z,cb,cz) for _,cb,cz,_,_ in candidates])
    rec.update({'paired_'+k:float(v) for k,v in metrics.mean().items()})
    rec['paired_carb_gap']=float(np.mean([v[3] for v in candidates]))
    rec['paired_mealtime_gap']=float(np.mean([v[4] for v in candidates]))
   rows.append(rec); audit.append(dict(key,reason='included'))
 except Exception as e: audit.append({'session':s,'reason':'session error: '+str(e)})
d=pd.DataFrame(rows); au=pd.DataFrame(audit)
counts={'sessions':len(list(root.glob('[0-9][0-9][0-9][0-9][0-9][0-9]'))),'events':len(d),'people':int(d.person.nunique()) if len(d) else 0,'audit':au.reason.value_counts().to_dict() if len(au) else {}}
(out/'counts.json').write_text(json.dumps(counts,indent=2)); print(json.dumps(counts,indent=2))
# Public repository: aggregate results only; no individual event exports.
if d.empty: sys.exit('No eligible events; inspect audit counts')
rng=np.random.default_rng(20261206); res=[]
for c in [c for c in d if c.startswith(('diff_','lag')) or c in ('g_only','hr_only')]:
 v=d.groupby('person')[c].mean().dropna().to_numpy(); n=len(v)
 if n<2: continue
 boot=rng.choice(v,(4000,n),replace=True).mean(axis=1)
 res.append(dict(metric=c,n=n,events=int(d[c].notna().sum()),mean=v.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
pd.DataFrame(res).to_csv(out/'sensitivity.csv',index=False); print(pd.DataFrame(res).to_string(index=False))
import statsmodels.formula.api as smf
q=d.rename(columns={'diff_h10_g0.5':'mismatch'}).dropna(subset=['dose','carbs']); q=q[q.groupby('person').person.transform('size')>=2]
if q.person.nunique()>=15 and len(q)>q.person.nunique()+8:
 m=smf.ols('mismatch ~ dose + duration + carbs + base_hr + base_g + C(person)',q).fit(cov_type='cluster',cov_kwds={'groups':q.person})
 names=['dose','duration','carbs','base_hr','base_g']; ci=m.conf_int(); result=pd.DataFrame({'coef':m.params,'se':m.bse,'p':m.pvalues,'lo':ci[0],'hi':ci[1]}).loc[names]
 result.to_csv(out/'model.csv'); print(result.to_string())

# Equal participant weighting; control reuse handled within participant cluster.
matched=d[d.matched_controls>0]
print('MATCHED:',len(matched),'events;',matched.person.nunique(),'people;',int(matched.matched_controls.sum()),'matches')
res2=[]
for col in [c for c in d if c.startswith('paired_')]:
 v=matched.groupby('person')[col].mean().dropna().to_numpy(); n=len(v)
 if n<2: continue
 boot=rng.choice(v,(4000,n),replace=True).mean(axis=1)
 res2.append(dict(metric=col,n=n,events=int(matched[col].notna().sum()),mean=v.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
pd.DataFrame(res2).to_csv(out/'matched_controls.csv',index=False)
print(pd.DataFrame(res2).to_string(index=False))
# Matched-event continuous outcomes across participants (no causal interpretation).
for phase in ('early','late'):
 cols=[f'paired_{phase}_hr_excess_abs',f'paired_{phase}_g_excess_abs']
 if not all(k in matched for k in cols): continue
 pp=matched.groupby('person')[cols].mean().dropna()
 if len(pp)<10: continue
 from scipy.stats import spearmanr
 rho,pv=spearmanr(pp.iloc[:,0],pp.iloc[:,1])
 draws=[]
 for _ in range(4000):
  ix=rng.integers(0,len(pp),len(pp)); q=pp.iloc[ix]
  if q.iloc[:,0].nunique()>1 and q.iloc[:,1].nunique()>1: draws.append(spearmanr(q.iloc[:,0],q.iloc[:,1]).statistic)
 print('MATCHED participant correlation:',phase,'n=',len(pp),'rho=',rho,'p=',pv,'CI=',np.quantile(draws,[.025,.975]).tolist())

# Independent exploratory history analysis: report every model, not only significant ones.
hd=pd.DataFrame(history)
print('HISTORY AUDIT:',json.dumps(pd.Series(hist_audit,dtype=str).value_counts().to_dict()))
if not hd.empty:
 print('HISTORY SAMPLE:',len(hd),'events;',hd.person.nunique(),'people')
 hd['sinclock']=np.sin(2*np.pi*hd.clock/24); hd['cosclock']=np.cos(2*np.pi*hd.clock/24)
 from statsmodels.stats.multitest import multipletests
 results=[]
 for w in (6,12,24):
  pred=f'prior{w}'
  for outcome in ('change','abs_change','end_change'):
   q=hd.dropna(subset=[pred,outcome,'base','slope','dose','duration','carbs','meal_gap'])
   q=q[q.groupby('person')[pred].transform('nunique')>1].copy()
   if q.person.nunique()<12 or len(q)<q.person.nunique()+12: continue
   for spec,covars in [('minimal','dose + duration + base + slope + C(person)'),('adjusted','dose + duration + base + slope + carbs + meal_gap + sinclock + cosclock + C(person)')]:
    fit=smf.ols(f'{outcome} ~ {pred} + {covars}',q).fit(cov_type='cluster',cov_kwds={'groups':q.person},use_t=True)
    l,u=fit.conf_int().loc[pred]
    results.append(dict(window=w,outcome=outcome,spec=spec,people=q.person.nunique(),events=len(q),coef=fit.params[pred],lo=l,hi=u,p=fit.pvalues[pred]))
 if results:
  rr=pd.DataFrame(results); rr['p_fdr']=multipletests(rr.p,method='fdr_bh')[1]; rr.to_csv(out/'history_models.csv',index=False); print('HISTORY MODELS:'); print(rr.to_string(index=False))
# Probe one raw ACC file without publishing raw signals; only HDF5 schema.
try:
 import subprocess
 p=subprocess.run(['aws','s3','ls','--no-sign-request','s3://physionet-open/but-cgm/1.0.0/103001/'],capture_output=True,text=True,check=True)
 fn=next(line.split()[-1] for line in p.stdout.splitlines() if line.endswith('_ACC.h5'))
 subprocess.run(['aws','s3','cp','--no-sign-request','s3://physionet-open/but-cgm/1.0.0/103001/'+fn,'/tmp/but_acc_probe.h5','--only-show-errors'],check=True)
 subprocess.run([sys.executable,'-m','pip','install','h5py','-q'],check=True)
 import h5py
 schema=[]
 with h5py.File('/tmp/but_acc_probe.h5','r') as ff:
  def inspect(name,obj):
   if isinstance(obj,h5py.Dataset): schema.append(dict(name=name,shape=obj.shape,dtype=str(obj.dtype),attrs=list(obj.attrs.keys())))
  ff.visititems(inspect)
 print('ACC SCHEMA:',json.dumps(schema)); (out/'acc_schema.json').write_text(json.dumps(schema))
except Exception as e: print('ACC PROBE FAILED:',type(e).__name__,str(e)[:200])

# ACC/HR/CGM: primary within-person conditional association and held-out-participant prediction.
ad=pd.DataFrame(accrows)
print('ACC AUDIT:',json.dumps(pd.Series(accaudit,dtype=str).value_counts().to_dict()))
print('ACC VERIFIED DAY FILES:',len(acc_downloaded))
if not ad.empty:
 print('ACC SAMPLE:',len(ad),'events;',ad.person.nunique(),'people')
 print('ACC MOTION QC:',ad[['coverage','gravity','logmotion','logjerk']].describe().to_string())
 print('ACC ACTIVITY COUNTS:',json.dumps(ad.activity.value_counts().to_dict()))
 ad['sinclock']=np.sin(2*np.pi*ad.clock/24); ad['cosclock']=np.cos(2*np.pi*ad.clock/24)
 from statsmodels.stats.multitest import multipletests
 from sklearn.model_selection import LeaveOneGroupOut
 from sklearn.compose import ColumnTransformer
 from sklearn.preprocessing import OneHotEncoder,StandardScaler
 from sklearn.pipeline import make_pipeline
 from sklearn.linear_model import Ridge
 # Restrict to activity classes represented in >=3 people; person fixed effects + type.
 ad=ad[ad.activity.map(ad.groupby('activity').person.nunique())>=3].copy()
 ar=[]
 for motion in ('logmotion','logjerk'):
  for outcome in ('glucose','endglucose','abschange'):
   for hrvar in ('hr','relhr'):
    q=ad.dropna(subset=[motion,hrvar,outcome]).copy()
    q=q[q.groupby('person').person.transform('size')>=2]
    if q.person.nunique()<15 or len(q)<q.person.nunique()+20: continue
    q['hr10']=q[hrvar]/10 if hrvar=='hr' else q[hrvar]*10
    for spec,extra in [('minimal','duration + base + slope'),('adjusted','duration + base + slope + carbs + meal_gap + sinclock + cosclock')]:
     fit=smf.ols(f'{outcome} ~ hr10 + {motion} + {extra} + C(activity) + C(person)',q).fit(cov_type='cluster',cov_kwds={'groups':q.person},use_t=True)
     for pred in ('hr10',motion):
      l,u=fit.conf_int().loc[pred]
      ar.append(dict(motion=motion,outcome=outcome,hr_metric=hrvar,spec=spec,predictor=pred,people=q.person.nunique(),events=len(q),coef=fit.params[pred],lo=l,hi=u,p=fit.pvalues[pred]))
 if ar:
  tab=pd.DataFrame(ar); tab['fdr']=multipletests(tab.p,method='fdr_bh')[1]
  tab.to_csv(out/'acc_models.csv',index=False); print('ACC MODELS:'); print(tab.to_string(index=False))
 # LOSO comparison using exactly the same rows and train-only scaling, no subject IDs.
 features=['duration','base','slope','carbs','meal_gap','sinclock','cosclock','logmotion']
 q=ad.dropna(subset=features+['hr','glucose']).reset_index(drop=True)
 if q.person.nunique()>=15:
  y=q.glucose.to_numpy(); groups=q.person.to_numpy()
  preds={k:np.full(len(q),np.nan) for k in ('context','motion','heart','combined')}
  specs={'context':features[:-1],'motion':features,'heart':features[:-1]+['hr'],'combined':features+['hr']}
  for tr,te in LeaveOneGroupOut().split(q,y,groups):
   for k,cols in specs.items():
    prep=ColumnTransformer([('numeric',StandardScaler(),cols),('activity',OneHotEncoder(handle_unknown='ignore'),['activity'])])
    model=make_pipeline(prep,Ridge(alpha=1.0))
    model.fit(q.iloc[tr],y[tr]); preds[k][te]=model.predict(q.iloc[te])
  losses=pd.DataFrame({k:np.abs(v-y) for k,v in preds.items()}); losses['person']=groups
  loss=losses.groupby('person').mean()
  print('ACC LOSO participant-weighted MAE:',loss.mean().to_dict())
  cv=[]
  for ref in ('context','motion','heart'):
   delta=(loss[ref]-loss['combined']).to_numpy(); n=len(delta); boot=rng.choice(delta,(4000,n),replace=True).mean(axis=1)
   cv.append(dict(comparison='combined vs '+ref,n=n,events=len(q),mae_improvement=delta.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
  pd.DataFrame(cv).to_csv(out/'acc_loso.csv',index=False); print('ACC LOSO:'); print(pd.DataFrame(cv).to_string(index=False))

# Round 6: targeted robustness of the previously observed opposing coefficients.
# Same dataset, exploratory follow-up, not independent confirmation.
if not ad.empty:
 from scipy.stats import t as tdist
 from statsmodels.stats.multitest import multipletests
 from threadpoolctl import threadpool_limits
 import statsmodels.api as sm
 from patsy import dmatrices
 from sklearn.model_selection import LeaveOneGroupOut
 from sklearn.compose import ColumnTransformer
 from sklearn.preprocessing import StandardScaler, OneHotEncoder
 from sklearn.pipeline import make_pipeline
 from sklearn.linear_model import Ridge
 limits=threadpool_limits(limits=1)
 covars='duration + base + slope + carbs + meal_gap + sinclock + cosclock'
 full=ad.dropna(subset=['hr','logmotion','logjerk','abschange','base_sd','duration','base','slope','carbs','meal_gap','sinclock','cosclock']).copy()
 full=full[full.groupby('person').person.transform('size')>=2].copy()
 if full.person.nunique()>=15:
  scales={}
  for col in ('hr','logmotion','logjerk'):
   scales[col]=float((full[col]-full.groupby('person')[col].transform('mean')).std(ddof=1))
   full['z_'+col]=(full[col]-full[col].mean())/scales[col]
  full['person_activity']=full.person.astype(str)+'|'+full.activity.astype(str)
  print('ROBUST SCALE:',json.dumps(scales))
  rob=[]
  def estimate(data,label,outcome='abschange',motion='z_logmotion',fe='C(person) + C(activity)',extra='',weights=False):
   q=data.dropna(subset=[outcome,motion,'z_hr']).copy()
   group='person_activity' if 'C(person_activity)' in fe else 'person'
   q=q[q.groupby(group)[group].transform('size')>=2].copy()
   if q.person.nunique()<10 or len(q)<q[group].nunique()+12: return None
   formula=f'{outcome} ~ z_hr + {motion} + {covars} + {fe}'+extra
   if weights:
    mod=smf.wls(formula,q,weights=1/q.groupby('person').person.transform('size'))
   else: mod=smf.ols(formula,q)
   fit=mod.fit(cov_type='cluster',cov_kwds={'groups':q.person},use_t=True)
   for name in ('z_hr',motion):
    lo,hi=fit.conf_int().loc[name]
    rob.append(dict(spec=label,outcome=outcome,predictor=name,n=q.person.nunique(),events=len(q),coef=fit.params[name],lo=lo,hi=hi,p=fit.pvalues[name]))
   contrast=np.zeros(len(fit.params)); contrast[list(fit.params.index).index('z_hr')]=1; contrast[list(fit.params.index).index(motion)]=-1
   tt=fit.t_test(contrast)
   lo,hi=tt.conf_int().ravel()
   rob.append(dict(spec=label,outcome=outcome,predictor='hr_minus_motion',n=q.person.nunique(),events=len(q),coef=float(np.ravel(tt.effect)[0]),lo=lo,hi=hi,p=float(np.ravel(tt.pvalue)[0])))
   return q,fit
  primary=estimate(full,'primary_RMS')
  estimate(full,'Jerk_substitute',motion='z_logjerk')
  estimate(full,'equal_participant_weight',weights=True)
  estimate(full,'same_person_same_activity',fe='C(person_activity)')
  estimate(full[full.activity.isin(['walking','running'])],'walking_running')
  estimate(full[~full.activity.str.contains('cycling|biking',case=False,regex=True)],'exclude_cycling')
  estimate(full[full.activity=='walking'],'walking_only')
  estimate(full[full.activity=='running'],'running_only')
  estimate(full,'adjust_baseline_variability',extra=' + base_sd')
  trim=full.copy()
  l,u=trim.abschange.quantile([.025,.975]); trim['abschange']=trim.abschange.clip(l,u)
  estimate(trim,'winsorized_outcome')
  estimate(full,'baseline_independent_SD',outcome='glucose_sd')
  estimate(full,'baseline_independent_successive_difference',outcome='glucose_masd')
  # Independent-of-glucose heart-rate expectation model, fitted on other participants.
  hrfeatures=['logmotion','duration','sinclock','cosclock']
  preds=np.full(len(full),np.nan); q=full.reset_index(drop=True)
  for tr,te in LeaveOneGroupOut().split(q,groups=q.person):
   pp=ColumnTransformer([('numeric',StandardScaler(),hrfeatures),('activity',OneHotEncoder(handle_unknown='ignore'),['activity'])])
   mdl=make_pipeline(pp,Ridge(alpha=1))
   mdl.fit(q.iloc[tr],q.hr.iloc[tr]); preds[te]=mdl.predict(q.iloc[te])
  q['hrres10']=(q.hr-preds)/10
  print('HR RESIDUAL LOSO MAE:',float(np.mean(np.abs(q.hr-preds))))
  rr=smf.ols('abschange ~ hrres10 + z_logmotion + '+covars+' + C(person) + C(activity)',q).fit(cov_type='cluster',cov_kwds={'groups':q.person},use_t=True)
  l,u=rr.conf_int().loc['hrres10']
  rob.append(dict(spec='held_out_HR_residual',outcome='abschange',predictor='hrres10',n=q.person.nunique(),events=len(q),coef=rr.params.hrres10,lo=l,hi=u,p=rr.pvalues.hrres10))
  # Leave-one-person sensitivity using fixed original scales; no p-value selection.
  loo=[]
  if primary:
   for person in full.person.unique():
    sub=full[full.person!=person]
    mm=smf.ols('abschange ~ z_hr + z_logmotion + '+covars+' + C(person) + C(activity)',sub).fit()
    loo.append([mm.params.z_hr,mm.params.z_logmotion,mm.params.z_hr-mm.params.z_logmotion])
  if loo:
   arr=np.array(loo); print('ROBUST LEAVE ONE PERSON OUT:',json.dumps({'min':arr.min(axis=0).tolist(),'max':arr.max(axis=0).tolist(),'positive_hr':float((arr[:,0]>0).mean()),'negative_motion':float((arr[:,1]<0).mean()),'positive_contrast':float((arr[:,2]>0).mean())}))
  # Mixed-effects model with person-mean covariates (within/between decomposition).
  try:
   mx=full.copy()
   cols=['z_hr','z_logmotion','duration','base','slope','carbs','meal_gap','sinclock','cosclock']
   for v in cols:
    mx[v+'_b']=mx.groupby('person')[v].transform('mean')
    mx[v+'_w']=mx[v]-mx[v+'_b']
   mixed_formula='abschange ~ '+' + '.join([v+s for v in cols for s in ('_w','_b')])+' + C(activity)'
   mm=smf.mixedlm(mixed_formula,mx,groups=mx.person).fit(reml=False,method='powell',maxiter=300,disp=False)
   print('ROBUST MIXED CONVERGED:',mm.converged)
   if mm.converged:
    for p in ('z_hr_w','z_logmotion_w'):
     l,u=mm.conf_int().loc[p]
     rob.append(dict(spec='mixed_within_between',outcome='abschange',predictor=p,n=mx.person.nunique(),events=len(mx),coef=mm.params[p],lo=l,hi=u,p=mm.pvalues[p]))
  except Exception as e: print('ROBUST MIXED FAILED:',type(e).__name__,str(e)[:150])
  # Huber M-estimation with participant cluster bootstrap, resampling intact participant blocks.
  try:
   formula='abschange ~ z_hr + z_logmotion + '+covars+' + C(person) + C(activity)'
   yy,xx=dmatrices(formula,full,return_type='dataframe')
   groups=full.loc[xx.index,'person'].to_numpy()
   # Full-data Huber IRLS, then bootstrap with duplicated participant frequency weights.
   hub=sm.RLM(yy.to_numpy().ravel(),xx.to_numpy(),M=sm.robust.norms.HuberT()).fit(maxiter=60)
   ix=[xx.columns.get_loc('z_hr'),xx.columns.get_loc('z_logmotion')]
   boots=[]; ps=np.unique(groups); lookup={p:np.flatnonzero(groups==p) for p in ps}
   rrng=np.random.default_rng(20261207)
   for _ in range(600):
    ids=np.concatenate([lookup[p] for p in rrng.choice(ps,len(ps),replace=True)])
    # Exclude absent dummy columns, retain intercept; rank-deficiency handled via pinv.
    z=xx.to_numpy()[ids]; target=yy.to_numpy().ravel()[ids]
    keep=np.any(z!=0,axis=0); keep[ix]=True
    try:
     fit=sm.RLM(target,z[:,keep],M=sm.robust.norms.HuberT()).fit(maxiter=40)
     coef=np.zeros(z.shape[1]);coef[keep]=fit.params
     if np.isfinite(coef[ix]).all(): boots.append(coef[ix])
    except Exception: continue
   if len(boots)>=500:
    b=np.array(boots)
    for j,p in enumerate(('z_hr','z_logmotion')):
     l,u=np.quantile(b[:,j],[.025,.975])
     rob.append(dict(spec='Huber_cluster_bootstrap',outcome='abschange',predictor=p,n=len(ps),events=len(full),coef=hub.params[ix[j]],lo=l,hi=u,p=np.nan))
    print('ROBUST HUBER BOOTSTRAPS:',len(boots))
   else: print('ROBUST HUBER INSUFFICIENT BOOTSTRAPS:',len(boots))
  except Exception as e: print('ROBUST HUBER FAILED:',type(e).__name__,str(e)[:150])
  if rob:
   rt=pd.DataFrame(rob);rt['p_holm_all']=np.nan
   valid=rt.p.notna(); rt.loc[valid,'p_holm_all']=multipletests(rt.loc[valid,'p'],method='holm')[1]
   rt['p_holm_primary']=np.nan; pri=(rt.spec=='primary_RMS')&rt.p.notna()
   if pri.any(): rt.loc[pri,'p_holm_primary']=multipletests(rt.loc[pri,'p'],method='holm')[1]
   rt.to_csv(out/'targeted_robustness.csv',index=False); print('TARGETED ROBUSTNESS:');print(rt.to_string(index=False))
  # Held-out participant prediction for the candidate outcome itself.
  y=q.abschange.to_numpy(); features=['duration','base','slope','carbs','meal_gap','sinclock','cosclock']
  specs={'context':features,'motion':features+['logmotion'],'heart':features+['hr'],'combined':features+['hr','logmotion']}
  pp={k:np.full(len(q),np.nan) for k in specs}
  for tr,te in LeaveOneGroupOut().split(q,groups=q.person):
   for name,cols in specs.items():
    prep=ColumnTransformer([('numeric',StandardScaler(),cols),('activity',OneHotEncoder(handle_unknown='ignore'),['activity'])])
    mdl=make_pipeline(prep,Ridge(alpha=1))
    mdl.fit(q.iloc[tr],y[tr]); pp[name][te]=mdl.predict(q.iloc[te])
  loss=pd.DataFrame({k:np.abs(v-y) for k,v in pp.items()}); loss['person']=q.person
  loss=loss.groupby('person').mean(); print('TARGET OUTCOME LOSO MAE:',loss.mean().to_dict())
  cv=[]
  for ref in ('context','motion','heart'):
   delta=(loss[ref]-loss['combined']).to_numpy(); n=len(delta); boot=rng.choice(delta,(4000,n),replace=True).mean(axis=1)
   cv.append(dict(comparison='combined vs '+ref,n=n,events=len(q),mae_improvement=delta.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
  pd.DataFrame(cv).to_csv(out/'target_outcome_loso.csv',index=False); print('TARGET OUTCOME LOSO:'); print(pd.DataFrame(cv).to_string(index=False))

# Round 7: gait rhythmicity as a candidate incremental correlate, not a validated cadence measure.
# All tests are exploratory on the previously analyzed cohort; no independent replication.
if not ad.empty and 'spectral_concentration' in ad:
 gait=ad[ad.activity.isin(['walking','running'])].copy()
 gait['person_activity']=gait.person.astype(str)+'|'+gait.activity
 gait['run']=(gait.activity=='running').astype(int)
 gait['hr10']=gait.hr/10
 gait['freq10']=gait.dominant_frequency/10
 gait['freqall10']=gait.dominant_frequency_all/10
 gait['conc10']=gait.spectral_concentration*10
 gait['entropy10']=gait.spectral_entropy*10
 gait['period10']=gait.periodicity*10
 gait['freqcv10']=gait.frequency_cv*10
 gait['motioncv10']=gait.motioncv*10
 gvars=['freq10','conc10','entropy10','period10','freqcv10','freqall10','motioncv10']
 print('RHYTHM QC:')
 print(gait.groupby('activity').agg(events=('person','size'),people=('person','nunique'),freq_eligible=('freq10','count'),coverage_median=('rhythm_coverage','median'),frequency_median=('dominant_frequency','median'),all_frequency_median=('dominant_frequency_all','median'),concentration_median=('spectral_concentration','median'),entropy_median=('spectral_entropy','median'),periodicity_median=('periodicity','median')).to_string())
 print('RHYTHM CORRELATIONS:'); print(gait[['freq10','conc10','entropy10','period10','freqcv10','logmotion','hr10']].corr(method='spearman').to_string())
 gresults=[]
 gcontext='duration + base + slope + base_sd + carbs + meal_gap + sinclock + cosclock'
 def fit_rhythm(data,label,feature,outcome,fe,extra='',equal=False):
  q=data.dropna(subset=[feature,outcome,'hr10','logmotion','duration','base','slope','base_sd','carbs','meal_gap','sinclock','cosclock']).copy()
  group='person_activity' if 'C(person_activity)' in fe else 'person'
  q=q[q.groupby(group)[group].transform('size')>=2].copy()
  if q.person.nunique()<12 or len(q)<q[group].nunique()+15: return
  formula=f'{outcome} ~ {feature} + hr10 + logmotion + {gcontext} + {fe}'+extra
  if equal:
   mod=smf.wls(formula,q,weights=1/q.groupby('person').person.transform('size'))
  else: mod=smf.ols(formula,q)
  fit=mod.fit(cov_type='cluster',cov_kwds={'groups':q.person},use_t=True)
  for p in [feature]+([feature+':run'] if feature+':run' in fit.params else []):
   l,u=fit.conf_int().loc[p]
   gresults.append(dict(spec=label,feature=feature,outcome=outcome,predictor=p,n=q.person.nunique(),events=len(q),coef=fit.params[p],lo=l,hi=u,p=fit.pvalues[p]))
  return q,fit
 for feature in gvars:
  for outcome in ('abschange','glucose_sd','glucose_masd'):
   fit_rhythm(gait,'same_person_same_activity',feature,outcome,'C(person_activity)')
 for feature in ('freq10','conc10','period10'):
  fit_rhythm(gait,'person_FE',feature,'abschange','C(person) + C(activity)')
  fit_rhythm(gait,'equal_weight',feature,'abschange','C(person_activity)',equal=True)
  fit_rhythm(gait[gait.activity=='walking'],'walking_only',feature,'abschange','C(person)')
  fit_rhythm(gait[gait.activity=='running'],'running_only',feature,'abschange','C(person)')
  fit_rhythm(gait,'activity_interaction',feature,'abschange','C(person_activity)',extra=f' + {feature}:run + hr10:run + logmotion:run')
 # Direct formal test of the original RMS walking/running contrast.
 iq=gait.dropna(subset=['abschange','logmotion','hr10','base_sd']).copy()
 iq=iq[iq.groupby('person_activity').person.transform('size')>=2]
 if iq.person.nunique()>=12 and len(iq)>iq.person_activity.nunique()+15:
  it=smf.ols('abschange ~ logmotion + logmotion:run + hr10 + hr10:run + '+gcontext+' + C(person_activity)',iq).fit(cov_type='cluster',cov_kwds={'groups':iq.person},use_t=True)
  for p in ('logmotion:run','hr10:run'):
   l,u=it.conf_int().loc[p]
   gresults.append(dict(spec='RMS_activity_interaction',feature='logmotion',outcome='abschange',predictor=p,n=iq.person.nunique(),events=len(iq),coef=it.params[p],lo=l,hi=u,p=it.pvalues[p]))
 # Mixed-effects sensitivity with within-person/activity centered motion and cardiac covariates.
 for feature in ('freq10','conc10','period10'):
  try:
   mq=gait.dropna(subset=[feature,'abschange','hr10','logmotion','duration','base','slope','base_sd','carbs','meal_gap','sinclock','cosclock']).copy()
   mq=mq[mq.groupby('person_activity').person.transform('size')>=2]
   if mq.person.nunique()<12: continue
   vlist=[feature,'hr10','logmotion','duration','base','slope','base_sd','carbs','meal_gap','sinclock','cosclock']
   for vv in vlist:
    mq[vv+'_b']=mq.groupby('person_activity')[vv].transform('mean')
    mq[vv+'_w']=mq[vv]-mq[vv+'_b']
   mf='abschange ~ '+' + '.join(vv+suffix for vv in vlist for suffix in ('_w','_b'))+' + C(activity)'
   mm=smf.mixedlm(mf,mq,groups=mq.person).fit(reml=False,method='powell',maxiter=250,disp=False)
   print('RHYTHM MIXED CONVERGED:',feature,mm.converged)
   if mm.converged:
    p=feature+'_w';l,u=mm.conf_int().loc[p]
    gresults.append(dict(spec='mixed_within_between',feature=feature,outcome='abschange',predictor=p,n=mq.person.nunique(),events=len(mq),coef=mm.params[p],lo=l,hi=u,p=mm.pvalues[p]))
  except Exception as e: print('RHYTHM MIXED FAILED:',feature,type(e).__name__,str(e)[:120])
 if gresults:
  gt=pd.DataFrame(gresults);gt['p_holm_all']=multipletests(gt.p.fillna(1),method='holm')[1];gt['p_fdr_all']=multipletests(gt.p.fillna(1),method='fdr_bh')[1]
  gt.to_csv(out/'rhythm_models.csv',index=False);print('RHYTHM MODELS:');print(gt.to_string(index=False))
 # Out-of-participant prediction with same eligible rows for all models.
 gf=['duration','base','slope','base_sd','carbs','meal_gap','sinclock','cosclock','hr10','logmotion']
 gextra=['freq10','conc10','period10']
 pq=gait.dropna(subset=gf+gextra+['abschange']).reset_index(drop=True)
 if pq.person.nunique()>=15:
  yp=pq.abschange.to_numpy(); pp={k:np.full(len(pq),np.nan) for k in ('context','cardiac_motion','rhythm')}
  for tr,te in LeaveOneGroupOut().split(pq,groups=pq.person):
   for name,cols in [('context',gf[:-2]),('cardiac_motion',gf),('rhythm',gf+gextra)]:
    prep=ColumnTransformer([('numeric',StandardScaler(),cols),('activity',OneHotEncoder(handle_unknown='ignore'),['activity'])])
    mdl=make_pipeline(prep,Ridge(alpha=1));mdl.fit(pq.iloc[tr],yp[tr]);pp[name][te]=mdl.predict(pq.iloc[te])
  losses=pd.DataFrame({k:np.abs(v-yp) for k,v in pp.items()});losses['person']=pq.person
  losses=losses.groupby('person').mean()
  print('RHYTHM LOSO MAE:',losses.mean().to_dict(),'n=',len(losses),'events=',len(pq))
  gr=[]
  for ref in ('context','cardiac_motion'):
   delta=(losses[ref]-losses.rhythm).to_numpy();nn=len(delta);boot=rng.choice(delta,(4000,nn),replace=True).mean(axis=1)
   gr.append(dict(comparison='rhythm vs '+ref,n=nn,events=len(pq),mae_improvement=delta.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
  pd.DataFrame(gr).to_csv(out/'rhythm_loso.csv',index=False);print('RHYTHM LOSO:');print(pd.DataFrame(gr).to_string(index=False))

# Round 8: temporal ordering of cardiac load, not average intensity or historical duration.
# Primary endpoint is future CGM 15-45 min after a meal/exercise-free recovery interval.
# All inference is exploratory; no causal claims; report missingness and all tests.
if not ad.empty and 'hr_timing10' in ad and 'post_glucose' in ad:
 from statsmodels.stats.multitest import multipletests
 cols=['hr_timing10','motion_timing','hr_sd','hr','logmotion','duration','base','slope','base_sd','carbs','meal_gap','sinclock','cosclock','post_glucose','late_glucose']
 tq=ad.dropna(subset=cols).copy()
 tq['hr10']=tq.hr/10
 tq['person_activity']=tq.person.astype(str)+'|'+tq.activity.astype(str)
 print('TIMING AUDIT:',json.dumps({'available_events':len(ad),'timing_eligible':int(ad.hr_timing10.notna().sum()),'complete_recovery_events':len(tq),'people':int(tq.person.nunique())}))
 timing=[]
 def timing_fit(d,label,group='person',add='',equal=False):
  q=d[d.groupby(group)[group].transform('size')>=2].copy()
  if q.person.nunique()<15 or len(q)<q[group].nunique()+20:
   print('TIMING SKIP:',label,len(q),q.person.nunique());return
  # Adjust for total dose proxies, spread and external movement timing.
  formula='post_glucose ~ hr_timing10 + motion_timing + hr_sd + hr10 + logmotion + duration + base + slope + base_sd + carbs + meal_gap + sinclock + cosclock + late_glucose + C('+group+')'+add
  if group=='person': formula+=' + C(activity)'
  mod=smf.wls(formula,q,weights=1/q.groupby('person').person.transform('size')) if equal else smf.ols(formula,q)
  fit=mod.fit(cov_type='cluster',cov_kwds={'groups':q.person},use_t=True)
  if fit.df_resid<10 or np.linalg.matrix_rank(fit.model.exog)<fit.model.exog.shape[1]:
   print('TIMING RANK/DF WARNING:',label,fit.df_resid);return
  l,u=fit.conf_int().loc['hr_timing10']
  timing.append(dict(spec=label,n=q.person.nunique(),events=len(q),coef=fit.params.hr_timing10,lo=l,hi=u,p=fit.pvalues.hr_timing10))
 timing_fit(tq,'primary_same_person')
 timing_fit(tq,'same_person_same_activity',group='person_activity')
 timing_fit(tq,'equal_participant_weight',equal=True)
 timing_fit(tq[tq.activity.isin(['walking','running'])],'walking_running')
 if timing:
  tt=pd.DataFrame(timing);tt['holm']=multipletests(tt.p,method='holm')[1]
  tt.to_csv(out/'temporal_order_models.csv',index=False);print('TIMING MODELS:');print(tt.to_string(index=False))
 else: print('TIMING NO ESTIMABLE MODELS')
else: print('TIMING NO ELIGIBLE RECOVERY OUTCOME')

# Round 9: targeted robustness on same cohort, no independent replication.
if not ad.empty and 'hr_timing10' in ad and 'post_glucose' in ad:
 import statsmodels.api as sm
 from patsy import dmatrices
 from scipy.linalg import qr
 from statsmodels.stats.multitest import multipletests
 from sklearn.model_selection import LeaveOneGroupOut
 from sklearn.compose import ColumnTransformer
 from sklearn.preprocessing import OneHotEncoder,StandardScaler
 from sklearn.pipeline import make_pipeline
 from sklearn.linear_model import Ridge
 ad['hr10']=ad.hr/10
 ad['person_activity']=ad.person.astype(str)+'|'+ad.activity.astype(str)
 cov=['motion_timing','hr_sd','hr10','logmotion','duration','base','slope','base_sd','carbs','meal_gap','sinclock','cosclock','late_glucose']
 primary=ad.dropna(subset=['hr_timing10','post_glucose']+cov).copy()
 primary=primary[primary.groupby('person').person.transform('size')>=2]
 results=[]
 def fit9(data,label,outcome='post_glucose',x='hr_timing10',cs=None,group='person',equal=False,cluster='person'):
  cs=cov if cs is None else cs
  q=data.dropna(subset=[outcome,x]+cs).copy()
  q=q[q.groupby(group)[group].transform('size')>=2]
  if q.person.nunique()<12 or len(q)<q[group].nunique()+12:
   print('R9 SKIP:',label,len(q),q.person.nunique());return
  nuisance=' + '.join(cs+['C('+group+')']+(['C(activity)'] if group=='person' else []))
  # Retain full estimable nuisance column space even if redundant dummy/constant columns exist.
  yy,zz=dmatrices(outcome+' ~ '+nuisance,q,return_type='dataframe')
  Z=zz.to_numpy(); y=yy.to_numpy().ravel(); xx=q.loc[zz.index,x].to_numpy()
  w=1/q.loc[zz.index].groupby('person').person.transform('size').to_numpy() if equal else np.ones(len(y))
  _,R,piv=qr(Z*np.sqrt(w[:,None]),mode='economic',pivoting=True)
  diag=np.abs(np.diag(R)); tol=np.finfo(float).eps*max(Z.shape)*(diag[0] if len(diag) else 1)
  rank=int((diag>tol).sum()); Z=Z[:,sorted(piv[:rank])]
  X=np.column_stack([Z,xx])
  if np.linalg.matrix_rank(X)<=rank or len(y)-rank-1<10:
   print('R9 NONESTIMABLE:',label,len(y),rank);return
  groups=q.loc[zz.index,cluster].to_numpy()
  mod=sm.WLS(y,X,weights=w).fit(cov_type='cluster',cov_kwds={'groups':groups},use_t=True)
  l,u=mod.conf_int()[-1]
  results.append(dict(spec=label,outcome=outcome,predictor=x,n=q.person.nunique(),events=len(q),df_resid=mod.df_resid,coef=mod.params[-1],lo=l,hi=u,p=mod.pvalues[-1]))
  return q,X,Z,y,w,groups,mod
 p9=fit9(primary,'replicate_primary')
 fit9(primary,'same_person_activity',group='person_activity')
 fit9(primary,'equal_person_weights',equal=True)
 fit9(primary[primary.activity.isin(['walking','running'])],'walking_running_rank_repaired')
 fit9(primary[~primary.activity.str.contains('cycling|biking',case=False,regex=True)],'exclude_cycling')
 fit9(primary,'without_end_glucose',cs=[v for v in cov if v!='late_glucose'])
 fit9(primary,'parsimonious_same_activity',group='person_activity',cs=['motion_timing','hr10','logmotion','duration','base','slope','carbs','meal_gap','late_glucose'])
 fit9(primary,'motion_adjusted_HR_timing',x='hr_resid_timing10')
 fit9(primary,'motion_variability_adjusted',cs=cov+['motion_cv'])
 fit9(primary[primary.timing_cov>=.9],'high_coverage')
 fit9(primary,'CPET_relative_timing',x='rel_timing10')
 for lo,hi in [(0,15),(15,30),(30,45),(30,60)]:
  endpoint=f'post_{lo}_{hi}'
  if endpoint in ad:
   fit9(ad,f'window_{lo}_{hi}',outcome=endpoint)
   fit9(primary,f'primary_cohort_window_{lo}_{hi}',outcome=endpoint)
 # Negative-control association (pre-exercise outcome): omit baseline and late glucose to avoid conditioning on downstream measures.
 if 'pre_control' in ad:
  fit9(primary,'pre_exercise_negative_control',outcome='pre_control',cs=['motion_timing','hr_sd','hr10','logmotion','duration','carbs','meal_gap','sinclock','cosclock'])
 if p9:
  q,X,Z,y,w,groups,model=p9
  uniq=np.unique(groups); indices={p:np.flatnonzero(groups==p) for p in uniq}
  loo=[]
  for p in uniq:
   keep=groups!=p
   loo.append(float(np.linalg.lstsq(X[keep],y[keep],rcond=None)[0][-1]))
  print('R9 LEAVE ONE OUT:',json.dumps({'n':len(loo),'min':min(loo),'max':max(loo),'positive_fraction':float(np.mean(np.asarray(loo)>0))}))
  # Restricted-null wild cluster bootstrap-t with Rademacher weights; identical design per draw.
  null=sm.OLS(y,Z).fit(); fitted=null.fittedvalues; e=null.resid
  bootrng=np.random.default_rng(20261207)
  pinv=np.linalg.pinv(X); bread=np.linalg.pinv(X.T@X); n,k=X.shape; G=len(uniq)
  correction=G/(G-1)*(n-1)/(n-k)
  def tval(yb):
   beta=pinv@yb; residual=yb-X@beta
   score=np.stack([X[idx].T@residual[idx] for idx in indices.values()])
   se=np.sqrt(max(0.,correction*np.sum((score@bread[-1])**2)))
   return beta[-1]/se if se>0 else np.nan
  observed=tval(y); ts=[]
  for _ in range(4999):
   v=np.ones(n)
   for p,sign in zip(uniq,bootrng.choice([-1.,1.],G)): v[indices[p]]=sign
   ts.append(tval(fitted+e*v))
  ts=np.asarray(ts); ts=ts[np.isfinite(ts)]
  wp=float((1+np.sum(np.abs(ts)>=abs(observed)))/(len(ts)+1))
  print('R9 WILD CLUSTER:',json.dumps({'clusters':G,'draws':len(ts),'t':observed,'p':wp}))
  # Within-between mixed model using participant centered predictors; no claim of replication.
  try:
   mq=primary.copy()
   vv=['hr_timing10']+cov
   for v in vv:
    mq[v+'_b']=mq.groupby('person')[v].transform('mean'); mq[v+'_w']=mq[v]-mq[v+'_b']
   terms=[v+s for v in vv for s in ('_w','_b') if mq[v+s].std()>1e-10]
   formula='post_glucose ~ '+' + '.join(terms)+' + C(activity)'
   mm=smf.mixedlm(formula,mq,groups=mq.person).fit(reml=False,method='powell',maxiter=300,disp=False)
   print('R9 MIXED CONVERGED:',mm.converged)
   if mm.converged:
    l,u=mm.conf_int().loc['hr_timing10_w']
    results.append(dict(spec='mixed_within_between',outcome='post_glucose',predictor='hr_timing10_w',n=mq.person.nunique(),events=len(mq),coef=mm.params.hr_timing10_w,lo=l,hi=u,p=mm.pvalues.hr_timing10_w))
  except Exception as e: print('R9 MIXED FAILED:',type(e).__name__,str(e)[:150])
  # Leave-one-participant-out prediction, all eligible participants (including one-event participants).
  pq=ad.dropna(subset=['hr_timing10','post_glucose']+cov).reset_index(drop=True)
  pred={name:np.full(len(pq),np.nan) for name in ['base','timing']}
  for tr,te in LeaveOneGroupOut().split(pq,groups=pq.person):
   for name,cols9 in [('base',cov),('timing',cov+['hr_timing10'])]:
    prep=ColumnTransformer([('numeric',StandardScaler(),cols9),('activity',OneHotEncoder(handle_unknown='ignore'),['activity'])])
    mdl=make_pipeline(prep,Ridge(alpha=10));mdl.fit(pq.iloc[tr],pq.post_glucose.iloc[tr]);pred[name][te]=mdl.predict(pq.iloc[te])
  loss=pd.DataFrame({k:np.abs(v-pq.post_glucose.to_numpy()) for k,v in pred.items()});loss['person']=pq.person
  loss=loss.groupby('person').mean(); delta=(loss.base-loss.timing).to_numpy()
  b=bootrng.choice(delta,(4000,len(delta)),replace=True).mean(axis=1)
  print('R9 LOSO:',json.dumps({'people':len(loss),'events':len(pq),'base_mae':float(loss.base.mean()),'timing_mae':float(loss.timing.mean()),'improvement':float(delta.mean()),'ci':np.quantile(b,[.025,.975]).tolist()}))
 if results:
  r9=pd.DataFrame(results);r9['holm_all']=multipletests(r9.p.fillna(1),method='holm')[1]
  r9.to_csv(out/'timing_robustness_r9.csv',index=False);print('R9 MODELS:');print(r9.to_string(index=False))

# Round 10: finalize prespecified targeted falsification/sensitivity checks.
# All rounds used the same data; no retrospective claim of confirmatory preregistration.
if not ad.empty and 'hr_timing10' in ad and 'post_glucose' in ad and 'fit9' in globals():
 from sklearn.linear_model import LogisticRegression
 from sklearn.model_selection import LeaveOneGroupOut
 from statsmodels.stats.multitest import multipletests
 results=[]
 # Analyze differences between mutually exclusive time windows on identical events.
 # The contrast regression directly tests differences between coefficients, not p-value differences.
 wins=['post_0_15','post_15_30','post_30_45']
 if all(c in primary for c in wins):
  common=primary.dropna(subset=wins).copy()
  common=common[common.groupby('person').person.transform('size')>=2]
  print('R10 COMMON WINDOW:',len(common),common.person.nunique())
  for c in wins: fit9(common,'common_'+c,outcome=c)
  common['middle_minus_early']=common.post_15_30-common.post_0_15
  common['middle_minus_late']=common.post_15_30-common.post_30_45
  fit9(common,'contrast_middle_vs_early',outcome='middle_minus_early')
  fit9(common,'contrast_middle_vs_late',outcome='middle_minus_late')
 # Test same-person, same-activity association without fitting unrelated subgroup interactions.
 same=fit9(primary,'same_activity_full',group='person_activity')
 def wild10(ret,label,seed):
  if ret is None:return
  q,X,Z,y,w,groups,model=ret
  if not np.allclose(w,1):return
  uniq=np.unique(groups);ix=[np.flatnonzero(groups==p) for p in uniq]
  null=sm.OLS(y,Z).fit(); e=null.resid; f=null.fittedvalues
  pinv=np.linalg.pinv(X); bread=np.linalg.pinv(X.T@X); n,k=X.shape;G=len(ix)
  correction=G/(G-1)*(n-1)/(n-k)
  def tval(yb):
   b=pinv@yb; r=yb-X@b
   scores=np.stack([X[j].T@r[j] for j in ix])
   se=np.sqrt(max(0.,correction*np.sum((scores@bread[-1])**2)))
   return b[-1]/se if se>0 else np.nan
  rng10=np.random.default_rng(seed);obs=tval(y); draws=[]
  for _ in range(4999):
   sign=np.ones(n)
   for j,ss in zip(ix,rng10.choice([-1.,1.],G)):sign[j]=ss
   draws.append(tval(f+e*sign))
  d=np.asarray(draws);d=d[np.isfinite(d)]
  print('R10 WILD:',label,json.dumps({'clusters':G,'t':obs,'p':float((1+(np.abs(d)>=abs(obs)).sum())/(len(d)+1)),'draws':len(d)}))
 wild10(same,'same_activity',202612071)
 if same is not None:
  q,X,Z,y,w,groups,model=same
  vals=[]
  for person in np.unique(groups):
   ok=groups!=person
   vals.append(float(np.linalg.lstsq(X[ok],y[ok],rcond=None)[0][-1]))
  print('R10 SAME ACTIVITY LOO:',json.dumps({'min':min(vals),'max':max(vals),'positive_fraction':float(np.mean(np.asarray(vals)>0))}))
 fit9(primary,'slope_motion_adjusted',x='hr_motion_slope10',cs=[v for v in cov if v!='motion_timing'])
 fit9(primary,'HR_residual_with_activity_FE',x='hr_resid_timing10',group='person_activity')
 # Separate context restriction from missing CGM; inverse-observation weighting only addresses
 # measured predictors of CGM completeness among meal/exercise-free recovery events.
 eligible=ad[ad.hr_timing10.notna()].copy()
 print('R10 SELECTION REASONS:',json.dumps(eligible.selection_reason.value_counts().to_dict()))
 print('R10 SELECTION PEOPLE:',json.dumps(eligible.groupby('selection_reason').person.nunique().to_dict()))
 basevars=['hr_timing10','motion_timing','hr_sd','hr10','logmotion','duration','base','slope','base_sd','carbs','meal_gap','sinclock','cosclock']
 qq=eligible.dropna(subset=basevars).copy()
 qq['observed']=qq.post_glucose.notna().astype(int)
 for c in basevars:
  a0=qq.loc[qq.observed==0,c];a1=qq.loc[qq.observed==1,c]
  denom=np.sqrt((a0.var()+a1.var())/2)
  if np.isfinite(denom) and denom>0:print('R10 SELECTION SMD:',c,float((a1.mean()-a0.mean())/denom))
 free=qq[qq.recovery_context_excluded==False].copy().reset_index(drop=True)
 print('R10 CONTEXT ELIGIBLE:',len(free),free.person.nunique(),'observed',int(free.observed.sum()))
 if free.observed.nunique()==2 and free.observed.value_counts().min()>=10:
  prob=np.full(len(free),np.nan)
  for tr,te in LeaveOneGroupOut().split(free,groups=free.person):
   if free.observed.iloc[tr].nunique()<2:continue
   prep=ColumnTransformer([('numeric',StandardScaler(),basevars),('activity',OneHotEncoder(handle_unknown='ignore'),['activity'])])
   mdl=make_pipeline(prep,LogisticRegression(C=.1,max_iter=1000))
   mdl.fit(free.iloc[tr],free.observed.iloc[tr]);prob[te]=mdl.predict_proba(free.iloc[te])[:,1]
  free['ipw']=free.observed.mean()/np.clip(prob,.1,.99)
  q=free[free.observed==1].dropna(subset=['ipw','late_glucose']).copy()
  q=q[q.groupby('person').person.transform('size')>=2]
  if q.person.nunique()>=12:
   yy,xx=dmatrices('post_glucose ~ hr_timing10 + '+' + '.join(cov)+' + C(person) + C(activity)',q,return_type='dataframe')
   ww=q.loc[xx.index,'ipw']; model=sm.WLS(yy,xx,weights=ww).fit(cov_type='cluster',cov_kwds={'groups':q.loc[xx.index,'person']},use_t=True)
   l,u=model.conf_int().loc['hr_timing10']
   ess=float(ww.sum()**2/(ww**2).sum())
   print('R10 IPW DIAGNOSTICS:',json.dumps({'ess_events':ess,'max_weight':float(ww.max()),'min_weight':float(ww.min())}))
   results.append(dict(spec='IPW_observation_sensitivity',outcome='post_glucose',predictor='hr_timing10',n=q.person.nunique(),events=len(q),coef=model.params.hr_timing10,lo=l,hi=u,p=model.pvalues.hr_timing10))
 else: print('R10 IPW NOT ESTIMABLE: insufficient incomplete CGM events in context-eligible sample')
 if results:
  r10=pd.DataFrame(results)
  # One family of direct time contrasts; separate nominal estimates for other diagnostics.
  r10['holm_time_contrasts']=np.nan
  idx=r10.spec.str.startswith('contrast_')
  if idx.any():r10.loc[idx,'holm_time_contrasts']=multipletests(r10.loc[idx,'p'],method='holm')[1]
  r10.to_csv(out/'timing_final_r10.csv',index=False)
  print('R10 MODELS:');print(r10.to_string(index=False))

# Round 11: distinct exploratory hypothesis: pre-exercise HRV and glucose response
# at fixed elapsed exercise time, conditional on exercise dose and baseline context.
# Primary outcome: average CGM at 15-30 min; primary predictor lnRMSSD per doubling.
# No participant/event-level records exported.
if not ad.empty and 'hrv_status' in ad:
 import statsmodels.api as sm
 from patsy import dmatrices
 from scipy.linalg import qr
 from statsmodels.stats.multitest import multipletests
 from sklearn.model_selection import LeaveOneGroupOut
 from sklearn.compose import ColumnTransformer
 from sklearn.preprocessing import StandardScaler,OneHotEncoder
 from sklearn.pipeline import make_pipeline
 from sklearn.linear_model import Ridge
 print('R11 AUDIT:',json.dumps(ad.hrv_status.value_counts().to_dict()))
 if 'lnrmssd_strict' in ad:
  h11=ad.copy(); h11['person_activity']=h11.person.astype(str)+'|'+h11.activity
  for tag in ['strict','relaxed']:
   if 'lnrmssd_'+tag in h11:
    h11['rmssd2_'+tag]=h11['lnrmssd_'+tag]/np.log(2)
    h11['sdnn2_'+tag]=h11['lnsdnn_'+tag]/np.log(2)
  cv=['fixed_hr10','fixed_motion','base','slope','carbs','meal_gap','sinclock','cosclock']
  qcols=['rmssd2_strict','fixed_g','prehr10_strict','premotion_strict']+cv
  qp=h11.dropna(subset=qcols).copy()
  print('R11 STRICT SAMPLE:',len(qp),qp.person.nunique())
  print('R11 QC:',qp[['lnrmssd_strict','hrv_n_strict','hrv_contiguity_strict','premotion_strict']].describe().to_string())
  r11=[]
  def model11(data,label,x='rmssd2_strict',tag='strict',group='person',extra=None,equal=False,y='fixed_g',custom=None):
   cs=custom if custom is not None else cv+['prehr10_'+tag,'premotion_'+tag]+(extra or [])
   q=data.dropna(subset=[x,y]+cs).copy()
   q=q[q.groupby(group)[group].transform('size')>=2]
   if q.person.nunique()<15 or len(q)<q[group].nunique()+15:
    print('R11 SKIP:',label,len(q),q.person.nunique());return
   f=y+' ~ '+' + '.join(cs+['C('+group+')']+(['C(activity)'] if group=='person' else []))
   yy,zz=dmatrices(f,q,return_type='dataframe')
   yv=yy.to_numpy().ravel();Z=zz.to_numpy();xx=q.loc[zz.index,x].to_numpy()
   w=1/q.loc[zz.index].groupby('person').person.transform('size').to_numpy() if equal else np.ones(len(yv))
   _,R,piv=qr(Z*np.sqrt(w[:,None]),mode='economic',pivoting=True)
   dd=np.abs(np.diag(R));rank=int((dd>np.finfo(float).eps*max(Z.shape)*dd[0]).sum());Z=Z[:,sorted(piv[:rank])]
   X=np.column_stack([Z,xx]);G=q.loc[zz.index,'person'].to_numpy()
   if np.linalg.matrix_rank(X)<=rank or len(yv)-rank-1<10:
    print('R11 NONESTIMABLE:',label,len(yv),rank);return
   fit=sm.WLS(yv,X,weights=w).fit(cov_type='cluster',cov_kwds={'groups':G},use_t=True)
   l,u=fit.conf_int()[-1]
   r11.append(dict(spec=label,n=q.person.nunique(),events=len(q),coef=fit.params[-1],lo=l,hi=u,p=fit.pvalues[-1]))
   return q,yv,Z,X,G,fit
  main11=model11(qp,'primary')
  model11(qp,'same_activity',group='person_activity')
  model11(qp,'equal_person_weight',equal=True)
  model11(qp[qp.activity.isin(['walking','running'])],'walking_running')
  model11(qp,'CPET_dose',extra=['fixed_vt1_dose'])
  model11(qp,'alternate_SDNN',x='sdnn2_strict')
  if 'rmssd2_relaxed' in h11:model11(h11,'relaxed_motion_QC',x='rmssd2_relaxed',tag='relaxed')
  model11(qp[qp.hrv_n_strict>=3],'three_or_more_epochs')
  # Secondary hypothesis: does day-specific HRV modify the within-person dose response?
  iq=qp.copy()
  iq['rmssd_w']=iq.rmssd2_strict-iq.groupby('person').rmssd2_strict.transform('mean')
  iq['dose_w']=iq.fixed_hr10-iq.groupby('person').fixed_hr10.transform('mean')
  iq['hrv_x_dose']=iq.rmssd_w*iq.dose_w
  model11(iq,'secondary_interaction',x='hrv_x_dose',extra=['rmssd_w','dose_w'])
  if main11:
   q,yv,Z,X,G,fit=main11
   uniq=np.unique(G);ix=[np.flatnonzero(G==p) for p in uniq];rng11=np.random.default_rng(2026120711)
   loo=[np.linalg.lstsq(X[G!=p],yv[G!=p],rcond=None)[0][-1] for p in uniq]
   print('R11 LOO:',json.dumps({'min':float(min(loo)),'max':float(max(loo)),'positive_fraction':float(np.mean(np.asarray(loo)>0))}))
   null=sm.OLS(yv,Z).fit();pinv=np.linalg.pinv(X);bread=np.linalg.pinv(X.T@X);n,k=X.shape;ng=len(ix)
   corr=ng/(ng-1)*(n-1)/(n-k)
   def t11(y):
    b=pinv@y;r=y-X@b;score=np.stack([X[j].T@r[j] for j in ix])
    se=np.sqrt(max(0.,corr*np.sum((score@bread[-1])**2)))
    return b[-1]/se if se>0 else np.nan
   obs=t11(yv); draws=[]
   for _ in range(4999):
    sign=np.ones(n)
    for j,ss in zip(ix,rng11.choice([-1.,1.],ng)):sign[j]=ss
    draws.append(t11(null.fittedvalues+null.resid*sign))
   dd=np.asarray(draws);dd=dd[np.isfinite(dd)]
   print('R11 WILD:',json.dumps({'t':obs,'p':float((1+np.sum(np.abs(dd)>=abs(obs)))/(len(dd)+1)),'draws':len(dd)}))
  if qp.person.nunique()>=15:
   pq=qp.reset_index(drop=True); baseline=cv+['prehr10_strict','premotion_strict']
   pred={k:np.full(len(pq),np.nan) for k in ['baseline','HRV']}
   for tr,te in LeaveOneGroupOut().split(pq,groups=pq.person):
    for k,cs in [('baseline',baseline),('HRV',baseline+['rmssd2_strict'])]:
     pp=ColumnTransformer([('numeric',StandardScaler(),cs),('activity',OneHotEncoder(handle_unknown='ignore'),['activity'])])
     m=make_pipeline(pp,Ridge(alpha=10));m.fit(pq.iloc[tr],pq.fixed_g.iloc[tr]);pred[k][te]=m.predict(pq.iloc[te])
   err=pd.DataFrame({k:np.abs(v-pq.fixed_g.to_numpy()) for k,v in pred.items()});err['person']=pq.person
   err=err.groupby('person').mean(); d=(err.baseline-err.HRV).to_numpy()
   b=np.random.default_rng(2026120712).choice(d,(4000,len(d)),replace=True).mean(axis=1)
   print('R11 LOSO:',json.dumps({'people':len(err),'events':len(pq),'baseline_mae':float(err.baseline.mean()),'hrv_mae':float(err.HRV.mean()),'improvement':float(d.mean()),'ci':np.quantile(b,[.025,.975]).tolist()}))
  if r11:
   tab11=pd.DataFrame(r11);tab11['holm_all']=multipletests(tab11.p,method='holm')[1]
   tab11.to_csv(out/'preexercise_hrv_r11.csv',index=False);print('R11 MODELS:');print(tab11.to_string(index=False))
 else:print('R11 NO STRICT HRV EPOCHS')
