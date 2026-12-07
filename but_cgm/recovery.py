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
  v=z[col].astype(str).str.strip().str.replace(r'\.0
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
  g=read(f/(s+'_CGM.csv'));g['t']=time(g.Timestamp);g['v']=num(g.Glycemia)
  g=g.dropna(subset=['t','v']);g=g[g.v.between(2,25)].groupby('t').v.median().sort_index()
  if g.empty:daudit.append('CGM missing');continue
  meal=read(f/(s+'_meals.csv'));meal['t']=time(meal.Time);meal['c']=num(meal.Carbs)
  a=read(f/(s+'_activities.csv'));a['st']=time(a.Date);a['en']=a.st+pd.to_timedelta(a.Duration,errors='coerce')
  a=a.dropna(subset=['st','en']);a=a[a.en>a.st]
  ac=next((c for c in a if c.lower().strip() in ('activity','activity type','activity_type','type','sport','sport type','name','activity name')),None)
  sl=safe_read(f/(s+'_sleep.csv'))
  dm=safe_read(f/(s+'_daily_meal_summary.csv'))
  sb=static_row(person,s);cpb=cpet_row(cp)
  for _,row in stp.iterrows():
   day=row.day; end=day+pd.Timedelta(days=1)
   # Do not extrapolate partial first/last recording dates.
   if day<g.index.min().normalize()+pd.Timedelta(days=1) or day>=g.index.max().normalize():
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
   if len(gg)<.8*288 or min(((gg.index>=day+i*60*M)&(gg.index<day+(i+6)*60*M)).sum() for i in (0,6,12,18))<.6*72:
    daudit.append('CGM coverage');continue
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
   rec.update(acc_day_features(f,s,day))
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
,'',regex=True)
  if len(v) and v.str.fullmatch(r'\d{'+str(kind)+r'}').mean()>=.8:good.append(col)
 return good[0] if good else None
def ids(z,col):return z[col].astype(str).str.strip().str.replace(r'\.0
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
  g=read(f/(s+'_CGM.csv'));g['t']=time(g.Timestamp);g['v']=num(g.Glycemia)
  g=g.dropna(subset=['t','v']);g=g[g.v.between(2,25)].groupby('t').v.median().sort_index()
  if g.empty:daudit.append('CGM missing');continue
  meal=read(f/(s+'_meals.csv'));meal['t']=time(meal.Time);meal['c']=num(meal.Carbs)
  a=read(f/(s+'_activities.csv'));a['st']=time(a.Date);a['en']=a.st+pd.to_timedelta(a.Duration,errors='coerce')
  a=a.dropna(subset=['st','en']);a=a[a.en>a.st]
  ac=next((c for c in a if c.lower().strip() in ('activity','activity type','activity_type','type','sport','sport type','name','activity name')),None)
  for _,row in stp.iterrows():
   day=row.day; end=day+pd.Timedelta(days=1)
   # Do not extrapolate partial first/last recording dates.
   if day<g.index.min().normalize()+pd.Timedelta(days=1) or day>=g.index.max().normalize():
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
   if len(gg)<.8*288 or min(((gg.index>=day+i*60*M)&(gg.index<day+(i+6)*60*M)).sum() for i in (0,6,12,18))<.6*72:
    daudit.append('CGM coverage');continue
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
   simulate_day(person,s,day,mn,vt1,vt2)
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
,'',regex=True)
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
def acc_day_features(f,s,day):
 key=f'{s}/{s}_{day:%Y-%m-%d}_ACC.h5'
 if key not in manifest:r15audit['ACC not listed']+=1;return {}
 try:
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'acc.h5'
   subprocess.run(['aws','s3','cp','--no-sign-request','s3://physionet-open/but-cgm/1.0.0/'+key,str(p),'--only-show-errors'],check=True)
   with p.open('rb') as ff:
    if hashlib.file_digest(ff,'sha256').hexdigest()!=manifest[key]:raise ValueError('ACC checksum')
   v=[]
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
   z=np.concatenate(v);good=np.isfinite(z).all(axis=1)
   if good.mean()<.75:r15audit['ACC low coverage']+=1;return {'acc__coverage':float(good.mean())}
   w=z[good]; mv=w[:,0];jk=w[:,1]
   r15audit['ACC checksum verified']+=1
   return {'acc__coverage':float(good.mean()),'acc__log_rms_mean':float(np.log1p(mv.mean())),'acc__log_rms_p90':float(np.log1p(np.quantile(mv,.9))),'acc__log_rms_median':float(np.log1p(np.median(mv))),'acc__rms_cv':float(mv.std()/max(mv.mean(),1e-9)),'acc__log_jerk_mean':float(np.log1p(jk.mean())),'acc__daytime_rms':float(np.log1p(np.nanmean(z[4320:16560,0]))),'acc__night_rms':float(np.log1p(np.nanmean(z[:4320,0])))}
 except Exception as e:r15audit['ACC '+type(e).__name__]+=1;return {}
def hrv_features(hh):
 # Adjacent normal-like intervals after QRS quality filtering. Not diagnostic HRV.
 ret={};tmp=hh.copy();tmp['bin']=(tmp.q//300000).astype(int)
 for name,part in [('night_clock',tmp[tmp.q<21600000]),('all_day',tmp)]:
  rr=[]
  for _,z in part.groupby('bin'):
   r=z.rr.to_numpy(float);q=z.q.to_numpy(float)
   if r.sum()<270000 or r.sum()>315000 or len(r)<120:continue
   adjacent=np.abs(np.diff(q)-r[1:])<=3
   if adjacent.mean()<.95:continue
   dr=np.diff(r)[adjacent]
   if len(dr)<100:continue
   rr.append((np.sqrt(np.mean(dr**2)),np.std(r,ddof=1),np.mean(r)))
  if len(rr)>= (12 if name=='night_clock' else 48):
   a=np.array(rr);ret['hrv__'+name+'_lnrmssd']=float(np.log1p(np.median(a[:,0])));ret['hrv__'+name+'_lnsdnn']=float(np.log1p(np.median(a[:,1])));ret['hrv__'+name+'_rr_median']=float(np.median(a[:,2]))
  ret['hrv__'+name+'_valid_windows']=len(rr)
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
  g=read(f/(s+'_CGM.csv'));g['t']=time(g.Timestamp);g['v']=num(g.Glycemia)
  g=g.dropna(subset=['t','v']);g=g[g.v.between(2,25)].groupby('t').v.median().sort_index()
  if g.empty:daudit.append('CGM missing');continue
  meal=read(f/(s+'_meals.csv'));meal['t']=time(meal.Time);meal['c']=num(meal.Carbs)
  a=read(f/(s+'_activities.csv'));a['st']=time(a.Date);a['en']=a.st+pd.to_timedelta(a.Duration,errors='coerce')
  a=a.dropna(subset=['st','en']);a=a[a.en>a.st]
  ac=next((c for c in a if c.lower().strip() in ('activity','activity type','activity_type','type','sport','sport type','name','activity name')),None)
  for _,row in stp.iterrows():
   day=row.day; end=day+pd.Timedelta(days=1)
   # Do not extrapolate partial first/last recording dates.
   if day<g.index.min().normalize()+pd.Timedelta(days=1) or day>=g.index.max().normalize():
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
   if len(gg)<.8*288 or min(((gg.index>=day+i*60*M)&(gg.index<day+(i+6)*60*M)).sum() for i in (0,6,12,18))<.6*72:
    daudit.append('CGM coverage');continue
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
   simulate_day(person,s,day,mn,vt1,vt2)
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
