"""WEEE 17-participant metabolic replication, DOI 10.5281/zenodo.6420886.
Audit first; use only documented absolute timestamps and synchronized raw triaxial data.
No VT1 or true daily steps. No interpolation across activity transitions or sensor gaps.
"""
import sys,zipfile,re,io
from pathlib import Path
import pandas as pd,numpy as np
from scipy.signal import butter,sosfiltfilt,resample_poly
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

# Common-rate feature extraction; unit conversion for E4 from manufacturer (64 counts/g).
# Zephyr BioHarness 3 Log Data Descriptions (2016), section 5.10, p61: 12-bit counts, zero=2048, 83 counts/g, 4095 invalid.
# https://www.zephyranywhere.com/media/download/bioharness-log-data-descriptions-07-apr-2016.pdf
def harmonized(w,fs,site):
 x=w/64. if site=='wrist' else (w-2048.)/83.
 if fs==100:x=resample_poly(x,1,4,axis=0)
 elif fs==32:x=resample_poly(x,25,32,axis=0)
 else:return None
 # Anti-aliasing plus identical 5 Hz low pass. Trim edges for both bands.
 sos=butter(4,5,fs=25,output='sos')
 y=sosfiltfilt(sos,x,axis=0)[13:-13];x=x[13:-13]
 if len(x)<90:return None
 norm=np.linalg.norm(x,axis=1)
 r=np.sqrt(np.mean(np.sum((x-x.mean(axis=0))**2,axis=1)))
 mad=np.mean(abs(norm-norm.mean()))
 enmo=np.mean(np.maximum(norm-1,0))
 j=np.sqrt(np.mean(np.sum(np.diff(x,axis=0)**2,axis=1)))*25
 jl=np.sqrt(np.mean(np.sum(np.diff(y,axis=0)**2,axis=1)))*25
 # Conventional spectrum: detrend and Hann taper, vector power summed across axes.
 xx=x-x.mean(axis=0);freq=np.fft.rfftfreq(len(x),1/25)
 power=np.sum(abs(np.fft.rfft(xx*np.hanning(len(x))[:,None],axis=0))**2,axis=1);power[0]=0
 p=power/max(power.sum(),1e-20);dom=freq[np.argmax(p)]
 cent=np.sum(freq*p);frms=np.sqrt(np.sum(freq**2*p));entropy=-np.sum(p*np.log(np.maximum(p,1e-20)))/np.log(len(p))
 bands=[p[(freq>=lo)&(freq<hi)].sum() for lo,hi in [(0,1),(1,3),(3,5),(5,12.6)]]
 # Parseval audit: exact identity for circular finite difference (unwindowed).
 # This is a redundant representation, NOT a competing independent feature.
 n=len(x);P=np.sum(abs(np.fft.fft(xx,axis=0))**2,axis=1)/n**2
 spec=np.sqrt(np.sum(P*4*25**2*np.sin(np.pi*np.fft.fftfreq(n))**2))
 circular=25*np.sqrt(np.mean(np.sum((np.roll(xx,-1,axis=0)-xx)**2,axis=1)))
 err=abs(spec-circular)/max(circular,1e-12)
 return [r,mad,enmo,j,jl,dom,cent,frms,entropy,*bands,j/max(r,1e-8),err]
hcols=['h_rms','h_mad','h_enmo','h_jerk','h_lp5','h_dom','h_cent','h_frms','h_entropy','h_band0','h_band1','h_band2','h_band3','h_ratio','h_parseval_error']

rows=[];audit=[];unit_audit=[]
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
   # Zephyr documented DD/MM/YYYY timestamp; ISO year-first strings and epochs retain original parser.
   rawtime=a[tc].astype(str).str.strip()
   slash=rawtime.str.match(r'^\d{1,2}/\d{1,2}/\d{4}\s')
   if slash.mean()>.95:
    dt=pd.to_datetime(rawtime,format='%d/%m/%Y %H:%M:%S.%f',errors='coerce',utc=True)
    if dt.notna().mean()<.95:dt=pd.to_datetime(rawtime,format='%d/%m/%Y %H:%M:%S',errors='coerce',utc=True)
    t=np.where(dt.notna(),dt.astype('int64').to_numpy()/1e9,np.nan)
    audit.append((person,'Zephyr documented day-first format'))
   else:t=numeric_time(a[tc])
   if t is None or not .008<np.nanmedian(np.diff(t))<.012:audit.append((person,'Zephyr timing unverified',str(a[tc].dtype),str(a[tc].iloc[0])[:30],str(a[tc].iloc[1])[:30]));continue
   xx=a[axes].apply(pd.to_numeric,errors='coerce').to_numpy(float)
   xx[(xx<0)|(xx>=4095)]=np.nan
   sensors.append(('chest',100,t,xx))
  # E4/Zephyr and VO2 must overlap in recorded absolute time; never fit an offset to outcome.
  for site,fs,t,x in sensors:
   if not np.isfinite(t).all() or np.any(np.diff(t)<=0):audit.append((person,site,'invalid timestamps'));continue
   start=max(t[0],v.t.min());end=min(t[-1],v.t.max())
   if end-start<600:audit.append((person,site,'overlap seconds',float(end-start)));continue
   gx=x/64. if site=='wrist' else (x-2048.)/83.
   mednorm=float(np.nanmedian(np.linalg.norm(gx,axis=1)))
   unit_ok=.65<=mednorm<=1.6
   unit_audit.append(dict(site=site,median_norm_g=mednorm,eligible=bool(unit_ok)))
   sos=butter(4,5,fs=fs,output='sos')
   n0=len(rows)
   # Non-overlapping fixed 60 s windows; no inferred activity labels.
   for s in np.arange(np.ceil(start/60)*60,end-60+1,60):
    vv=v[(v.t>=s)&(v.t<s+60)]
    if len(vv)<6 or vv.t.max()-vv.t.min()<40:continue
    f=[];hf=[]
    for u in np.arange(s,s+60,5):
     i,j=np.searchsorted(t,[u,u+5]);w=x[i:j]
     if len(w)<.98*5*fs or not np.isfinite(w).all():continue
     if np.max(np.abs(np.diff(t[i:j])-1/fs))>.003:continue
     # Correct chest magnitude geometry before native feature extraction; keep prior wrist scale for reproducibility.
     wn=(w-2048.)/83. if site=='chest' else w
     norm=np.linalg.norm(wn,axis=1)
     rms=np.sqrt(np.mean(np.sum((wn-wn.mean(axis=0))**2,axis=1)))
     mad=np.mean(abs(norm-norm.mean()))
     jerk=np.sqrt(np.mean(np.sum(np.diff(wn,axis=0)**2,axis=1)))*fs
     k=int(fs*.5);wf=sosfiltfilt(sos,wn,axis=0)[k:-k]
     jlp=np.sqrt(np.mean(np.sum(np.diff(wf,axis=0)**2,axis=1)))*fs
     f.append([rms,mad,jerk,jlp])
     if unit_ok:
      h=harmonized(w,fs,site)
      if h is not None:hf.append(h)
    if len(f)<10:continue
    h=dict(zip(hcols,np.mean(hf,axis=0))) if len(hf)>=10 else dict.fromkeys(hcols,np.nan)
    for k in hcols[:5]+['h_ratio']:h[k]=np.log1p(h[k])
    rows.append(dict(person=person,site=site,window=int(s),vo2=float(vv.vo2.median()),**dict(zip(['rms','mad','jerk','jerk_lp5'],np.log1p(np.mean(f,axis=0)))),**h))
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


# Extension: paired prediction contrasts, collinearity and strictly matched sensor-site tests.
# Fixed out-of-fold predictions share training folds; bootstrap CIs conditional on these fits.
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
rng=np.random.default_rng(2026120829)
def summary_delta(v):
 v=np.asarray(v,float);v=v[np.isfinite(v)]
 a=ci(v)
 return dict(n=len(v),estimate=a[0],lo=a[1],hi=a[2],p=exact(v),positive_fraction=float(np.mean(v>0)))
common=d.pivot(index=['person','window','vo2'],columns='site',values=['rms','mad','jerk','jerk_lp5']).dropna().reset_index()
print('WEEE MATCHED SITE AUDIT:',dict(people=int(common['person'].nunique()),windows=len(common)))
matched=d.merge(common[['person','window']].set_axis(['person','window'],axis=1),on=['person','window'])
# Read documented activity starts; do not align by maximizing physiological correlations.
stage_cols=['Start_Sit','Start_Stand','Start_Cycle1','Start_Cycle2','Start_Run1','Start_Run2']
with zipfile.ZipFile(src) as z:
 n=next(n for n in z.namelist() if n.lower().endswith('/study_information.csv'))
 info=read(z,n)
stages={}
for _,r in info.iterrows():
 person=str(r['Participant']).strip().upper()
 if re.fullmatch(r'\d+(?:\.0)?',person):person='P%02d'%int(float(person))
 elif re.fullmatch(r'P\d+',person):person='P%02d'%int(person[1:])
 ts=numeric_time(pd.Series([r.get(k) for k in stage_cols]))
 if ts is None or not np.isfinite(ts).all() or np.any(np.diff(ts)<60):continue
 stages[person]=ts
def stage_of(r):
 ts=stages.get(r.person)
 if ts is None:return None
 k=np.searchsorted(ts,r.window,side='right')-1
 # last block bounded by protocol recording end; 90s wash-in and no crossing next start
 if k<0 or r.window<ts[k]+90 or (k+1<len(ts) and r.window+60>ts[k+1]):return None
 return stage_cols[k].replace('Start_','')
d['stage']=d.apply(stage_of,axis=1)
print('WEEE STAGE AUDIT:',dict(documented_people=len(stages),labelled_people=d.loc[d.stage.notna(),'person'].nunique(),labelled_windows=int(d.stage.notna().sum()),stage_counts=d.stage.value_counts().to_dict()))
matched=d.merge(common[['person','window']].set_axis(['person','window'],axis=1),on=['person','window'])
predrows=[];tests=[];vifs=[];coeff=[];effects={}
def model_error(q,cols,alpha):
 q=q.reset_index(drop=True);y=q.vo2.to_numpy();g=q.person.to_numpy();p=np.full(len(q),np.nan)
 for tr,te in LeaveOneGroupOut().split(q,y,g):
  w=1/q.iloc[tr].groupby('person').person.transform('size').to_numpy()*len(tr)/len(np.unique(g[tr]))
  if alpha=='nested':
   xx=q.iloc[tr][cols].to_numpy();yy=y[tr];gg=g[tr]
   losses=[]
   for a in (.01,.1,1.,10.,100.):
    ip=np.full(len(tr),np.nan)
    for it,iv in GroupKFold(n_splits=min(5,len(np.unique(gg)))).split(xx,yy,gg):
     m=make_pipeline(StandardScaler(),Ridge(alpha=a))
     wi=1/pd.Series(gg[it]).map(pd.Series(gg[it]).value_counts()).to_numpy()*len(it)/len(np.unique(gg[it]))
     m.fit(xx[it],yy[it],ridge__sample_weight=wi);ip[iv]=m.predict(xx[iv])
    losses.append(pd.DataFrame(dict(person=gg,err=abs(yy-ip))).groupby('person').err.mean().mean())
   a=(.01,.1,1.,10.,100.)[np.argmin(losses)]
  else:a=alpha
  m=make_pipeline(StandardScaler(),Ridge(alpha=a))
  m.fit(q.iloc[tr][cols],y[tr],ridge__sample_weight=w)
  p[te]=m.predict(q.iloc[te][cols])
 return pd.DataFrame(dict(person=g,err=abs(y-p))).groupby('person').err.mean()
sets={'rms':['rms'],'mad':['mad'],'rms_mad':['rms','mad'],'jerk':['jerk'],'lp5':['jerk_lp5'],'rms_jerk':['rms','jerk'],'rms_lp5':['rms','jerk_lp5'],'mad_jerk':['mad','jerk'],'rms_mad_jerk':['rms','mad','jerk']}
for sample,data in [('all',d),('matched',matched),('steady_stage',d.dropna(subset=['stage']))]:
 for site,q in data.groupby('site'):
  if q.person.nunique()<8:continue
  for alpha in (1.,'nested'):
   errors={k:model_error(q,cols,alpha) for k,cols in sets.items()}
   for k,e in errors.items():
    a=ci(e);predrows.append(dict(sample=sample,site=site,alpha=alpha,model=k,n=len(e),mae=a[0],lo=a[1],hi=a[2]))
   for k,b in [('rms_jerk','rms'),('rms_lp5','rms'),('mad_jerk','mad'),('rms_mad_jerk','rms_mad'),('jerk','rms'),('jerk','mad')]:
    e=errors[b]-errors[k];r=summary_delta(e)
    tests.append(dict(sample=sample,site=site,alpha=alpha,model=k,reference=b,metric='MAE_gain',relative_gain=float(e.mean()/errors[b].mean()),**r))
    if sample=='matched':effects[(site,alpha,k,b)]=e
  for adj in (['none','within_stage'] if sample=='steady_stage' else ['none']):
   for k in ['jerk','jerk_lp5']:
    for bs in [['rms'],['mad'],['rms','mad']]:
     pp=[]
     for p,v in q.groupby('person'):
      w=v[['vo2']+bs+[k]].copy()
      if adj=='within_stage':w=w-w.groupby(v.stage).transform('mean')
      if len(w)<10:continue
      X=w[bs+[k]].to_numpy();y=w.vo2.to_numpy();sd=X.std(axis=0)
      if min(sd)<1e-9 or y.std()<1e-9:continue
      X=(X-X.mean(axis=0))/sd;y=y-y.mean()
      Z=X[:,:-1];j=X[:,-1];res=j-Z@np.linalg.lstsq(Z,j,rcond=None)[0]
      yr=y-Z@np.linalg.lstsq(Z,y,rcond=None)[0]
      den=float(res@res)
      if den<1e-8:continue
      vif=float(len(j)/den);beta=float(res@yr/den)
      # residualized association uses one SD of the residual signal, not raw jerk.
      residual_beta=beta*np.sqrt(den/len(j))
      partial_r2=float((res@yr)**2/(den*(yr@yr))) if yr@yr>1e-12 else np.nan
      pp.append(dict(person=p,vif=vif,beta=beta,residual_beta=residual_beta,partial_r2=partial_r2))
     a=pd.DataFrame(pp)
     if len(a)<5:continue
     reference='+'.join(bs)
     vifs.append(dict(sample=sample,site=site,adjustment=adj,feature=k,controls=reference,n=len(a),median_vif=a.vif.median(),max_vif=a.vif.max(),over5=int((a.vif>5).sum()),over10=int((a.vif>10).sum()),median_partial_r2=a.partial_r2.median()))
     for sub,b in [('all',a),('vif_le_10',a[a.vif<=10]),('vif_le_5',a[a.vif<=5])]:
      if len(b)<5:continue
      for metric in ('beta','residual_beta'):
       r=summary_delta(b[metric]);coeff.append(dict(sample=sample,site=site,adjustment=adj,feature=k,controls=reference,subset=sub,metric=metric,**r))
# Same participants AND windows for direct site comparisons. Compare gains on same VO2 units.
site_tests=[]
for (site,alpha,k,b),w in effects.items():
 if site!='wrist' or ('chest',alpha,k,b) not in effects:continue
 z=pd.concat([w.rename('wrist'),effects[('chest',alpha,k,b)].rename('chest')],axis=1).dropna()
 r=summary_delta(z.wrist-z.chest);site_tests.append(dict(alpha=alpha,model=k,reference=b,wrist_gain=z.wrist.mean(),chest_gain=z.chest.mean(),**r))
for name,ls in [('paired_mae',tests),('nested_mae',predrows),('vif',vifs),('residual_associations',coeff),('matched_site_interaction',site_tests)]:
 t=pd.DataFrame(ls)
 if len(t) and 'p' in t:
  t['holm_all']=multipletests(t.p,method='holm')[1]
  if name=='paired_mae':
   idx=(t['sample']=='all')&(t.site=='wrist')&(t.alpha.astype(str)=='1.0')&(t.model=='rms_jerk')&(t.reference=='rms')
   if idx.any():t.loc[idx,'p_focal']=t.loc[idx,'p']
 t.to_csv(out/('weee_'+name+'.csv'),index=False)
 print('WEEE EXT '+name.upper()+':')
 if name=='residual_associations':
  print(t[(t['sample']=='all')&(t.metric=='residual_beta')&(t.subset.isin(['all','vif_le_5']))].to_string(index=False))
 elif name=='paired_mae':
  print(t[(t['sample'].isin(['all','steady_stage']))&(t.model.isin(['rms_jerk','rms_mad_jerk','mad_jerk']))].to_string(index=False))
 else:print(t.to_string(index=False))


# R25: strong frequency + magnitude baselines, activity-adjusted models, common-rate paired sites.
print('R25 UNIT AUDIT:',pd.DataFrame(unit_audit).groupby('site').agg(recordings=('eligible','size'),eligible=('eligible','sum'),min_g=('median_norm_g','min'),max_g=('median_norm_g','max')).to_string())
h=d.dropna(subset=hcols).copy()
print('R25 SPECTRAL IDENTITY:',dict(max_relative_parseval_error=float(h.h_parseval_error.max()),people=h.person.nunique(),rows=len(h)))
h['h_stage']=h.stage
# Match exactly the same individual, minute and calorimetry endpoint; avoid mixed denominators.
ids=h.groupby(['person','window','vo2']).site.nunique().reset_index(name='nsite')
hm=h.merge(ids[ids.nsite==2][['person','window','vo2']],on=['person','window','vo2'])
print('R25 MATCHED:',dict(people=hm.person.nunique(),windows=int(len(hm)/2)))
mag=['h_rms','h_mad','h_enmo']
freq=['h_dom','h_cent','h_frms','h_entropy','h_band0','h_band1','h_band2','h_band3']
# Known activity stage is an oracle comparator, not a deployable wearable-only predictor.
stage_features=['stage_'+k.replace('Start_','') for k in stage_cols]
for name in stage_features:
 h[name]=(h.stage==name[6:]).astype(float);hm[name]=(hm.stage==name[6:]).astype(float)
r25=[];p25=[];site25=[];a25=[];gain25={}
for sample,data in [('all',h),('matched',hm),('steady_stage',h.dropna(subset=['stage'])),('matched_stage',hm.dropna(subset=['stage']))]:
 for site,q in data.groupby('site'):
  if q.person.nunique()<8:continue
  sets={'mag':mag,'mag_freq':mag+freq}
  if sample in ('steady_stage','matched_stage'):
   sets.update({'stage_only':stage_features,'stage_mag':stage_features+mag,'stage_mag_freq':stage_features+mag+freq})
  base=sets.copy()
  for k,cols in base.items():
   if k=='stage_only':continue
   sets[k+'_jerk']=cols+['h_jerk']
   sets[k+'_lp5']=cols+['h_lp5']
  for alpha in (1.,'nested'):
   errors={k:model_error(q,cols,alpha) for k,cols in sets.items()}
   for k,e in errors.items():
    a=ci(e);p25.append(dict(sample=sample,site=site,alpha=alpha,model=k,n=len(e),mae=a[0],lo=a[1],hi=a[2]))
   for b in base:
    if b=='stage_only':continue
    for variant in ('jerk','lp5'):
     k=b+'_'+variant;e=errors[b]-errors[k];res=summary_delta(e)
     r25.append(dict(sample=sample,site=site,alpha=alpha,model=k,reference=b,relative_gain=e.mean()/errors[b].mean(),**res))
     if sample.startswith('matched'):gain25[(sample,site,alpha,k,b)]=e
  # Association after removing both between-activity and magnitude/frequency variance.
  for b in ('mag','mag_freq'):
   for variant in ('h_jerk','h_lp5'):
    for adj in (['none','within_stage'] if sample in ('steady_stage','matched_stage') else ['none']):
     vv=[]
     for person,v in q.groupby('person'):
      cols=base[b];w=v[['vo2',variant]+cols].copy()
      if adj=='within_stage':w=w-w.groupby(v.stage).transform('mean')
      X=w[[variant]+cols].to_numpy();y=w.vo2.to_numpy()
      # degrees of freedom guard: 10 residual df, full rank not required for compositional bands.
      X=X-X.mean(axis=0);y=y-y.mean()
      sd=X.std(axis=0);keep=sd>1e-9
      if not keep[0]:continue
      X=X[:,keep]/sd[keep];Z=X[:,1:]
      if len(y)-np.linalg.matrix_rank(Z)-2<10:continue
      j=X[:,0];r=j-Z@np.linalg.lstsq(Z,j,rcond=None)[0]
      yr=y-Z@np.linalg.lstsq(Z,y,rcond=None)[0];den=r@r
      if den<1e-8:continue
      vv.append([float(r@yr/den*np.sqrt(den/len(j))),float(j@j/den)])
     if len(vv)<5:continue
     arr=np.asarray(vv);a25.append(dict(sample=sample,site=site,adjustment=adj,reference=b,feature=variant,median_vif=float(np.median(arr[:,1])),**summary_delta(arr[:,0])))
for (sample,site,alpha,k,b),w in gain25.items():
 if site!='wrist' or (sample,'chest',alpha,k,b) not in gain25:continue
 v=pd.concat([w.rename('wrist'),gain25[(sample,'chest',alpha,k,b)].rename('chest')],axis=1).dropna()
 site25.append(dict(sample=sample,alpha=alpha,model=k,reference=b,wrist_gain=v.wrist.mean(),chest_gain=v.chest.mean(),**summary_delta(v.wrist-v.chest)))
for name,ls in [('strong_baselines',p25),('incremental',r25),('site_interaction',site25),('residual',a25)]:
 if not ls:continue
 t=pd.DataFrame(ls)
 if 'p' in t:t['holm_all']=multipletests(t.p,method='holm')[1]
 if name=='incremental':
  ix=(t['sample']=='all')&(t.site=='wrist')&(t.alpha.astype(str)=='nested')&(t.reference=='mag_freq')
  if ix.any():t.loc[ix,'holm_focal']=multipletests(t.loc[ix,'p'],method='holm')[1]
 t.to_csv(out/('r25_'+name+'.csv'),index=False);print('R25 '+name.upper()+':')
 if name=='strong_baselines':print(t[(t['sample'].isin(['all','steady_stage']))&(t.alpha.astype(str)=='nested')].to_string(index=False))
 else:print(t.to_string(index=False))
