"""D1NAMO v1.2.0 public CC BY-SA 4.0; noncommercial scientific analysis only.
Original 2018 data-use declaration applicability remains to be confirmed before publication.
Only aggregate metrics leave runner. Source DOI 10.5281/zenodo.5651217.
"""
import sys,re,hashlib,tempfile,json,collections,zipfile,requests
from pathlib import Path,PurePosixPath
import numpy as np,pandas as pd
from scipy.signal import resample_poly,butter,sosfiltfilt
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from statsmodels.stats.multitest import multipletests
from scipy.stats import binomtest
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
mag=['rms','mad','enmo'];freq=['dom','cent','frms','entropy','band0','band1','band2','band3'];cols=mag+freq+['jerk','lp5','spectral_exact']
sos=butter(4,5,fs=25,output='sos')
def features(a):
 # 100 Hz input in g, disjoint 5-second windows, no differences across gaps.
 good=np.isfinite(a).all(axis=(1,2))&(np.abs(a).max(axis=(1,2))<=16)&(np.linalg.norm(a,axis=2).mean(axis=1)>.2)
 z=np.full((len(a),len(cols)),np.nan)
 if not good.any():return z
 x=resample_poly(a[good],1,4,axis=1);y=sosfiltfilt(sos,x,axis=1)[:,13:-13];x=x[:,13:-13]
 v=x-x.mean(axis=1,keepdims=True);n=np.linalg.norm(x,axis=2);N=x.shape[1]
 P=np.sum(abs(np.fft.rfft(v*np.hanning(N)[None,:,None],axis=1))**2,axis=2);P[:,0]=0
 f=np.fft.rfftfreq(N,1/25);p=P/np.maximum(P.sum(axis=1,keepdims=True),1e-20)
 j=np.sqrt(np.mean(np.sum(np.diff(x,axis=1)**2,axis=2),axis=1))*25
 jl=np.sqrt(np.mean(np.sum(np.diff(y,axis=1)**2,axis=2),axis=1))*25
 # Exact discrete circular derivative identity with endpoint correction.
 k=np.arange(N);w=4*np.sin(np.pi*k/N)**2
 F=np.fft.fft(v,axis=1);s=(np.sum(w[None,:,None]*abs(F)**2,axis=(1,2))/N)-np.sum((x[:,0]-x[:,-1])**2,axis=1)
 je=25*np.sqrt(np.maximum(s,0)/(N-1))
 assert np.allclose(j,je,rtol=1e-8,atol=1e-10)
 z[good]=np.column_stack([np.sqrt(np.mean(np.sum(v*v,axis=2),axis=1)),np.mean(abs(n-n.mean(axis=1,keepdims=True)),axis=1),np.maximum(n-1,0).mean(axis=1),f[np.argmax(p,axis=1)],p@f,np.sqrt(p@(f*f)),-np.sum(p*np.log(np.maximum(p,1e-20)),axis=1)/np.log(len(f)),*[p[:,(f>=lo)&(f<hi)].sum(axis=1) for lo,hi in [(0,1),(1,3),(3,5),(5,12.6)]],j,jl,je])
 return z

audit=collections.Counter();tables=[]
diagnostics=collections.defaultdict(list)
def report():
 d={}
 for k,v in diagnostics.items():
  v=np.asarray(v,dtype=float);v=v[np.isfinite(v)]
  if len(v):d[k]={'n':len(v),'min':float(v.min()),'median':float(np.median(v)),'max':float(v.max())}
 p={'counts':dict(audit),'distributions':d}
 (out/'d1namo_diagnostic.json').write_text(json.dumps(p,indent=2))
 print('D1 DIAGNOSTIC',json.dumps(p),flush=True)

def times(v):
 r=pd.to_datetime(v,format='%d/%m/%Y %H:%M:%S.%f',errors='coerce')
 for fmt in ('%d/%m/%Y %H:%M:%S','%Y-%m-%d %H:%M:%S.%f','%Y-%m-%d %H:%M:%S'):
  mask=r.isna()&v.notna()
  if mask.any():r.loc[mask]=pd.to_datetime(v.loc[mask],format=fmt,errors='coerce')
 return r.astype('datetime64[ns]')
def acc_g(z):
 # Zephyr BioHarness 3 Log Data Descriptions, 2016-APR-07, section 5.10 p.61:
 # raw 12-bit counts, zero 2048, 83 counts/g, 4095 invalid.
 raw=z[['Vertical','Lateral','Sagittal']].apply(pd.to_numeric,errors='coerce').to_numpy(float)
 valid=np.isfinite(raw)&(raw>=0)&(raw<4095)&(raw==np.floor(raw))
 return np.where(valid,(raw-2048.)/83.,np.nan)
def epoch_features(z):
 t=times(z.Time)
 x=acc_g(z)
 ns=t.astype('int64').to_numpy(); bins=ns//5000000000
 cuts=np.r_[0,np.flatnonzero(np.diff(bins)!=0)+1,len(bins)]
 starts=cuts[:-1];ends=cuts[1:];sel=(ends-starts)==500
 audit['epochs_seen']+=len(starts)
 audit['epochs_exact_500']+=int(sel.sum())
 starts=starts[sel];ends=ends[sel]
 if not len(starts):return pd.DataFrame(columns=['epoch']+cols)
 ix=starts[:,None]+np.arange(500)
 dt=np.diff(ns[ix],axis=1)
 good=(dt>=8000000).all(axis=1)&(dt<=12000000).all(axis=1)&(ns[starts]!=np.iinfo('int64').min)
 audit['epochs_interval_pass']+=int(good.sum())
 starts=starts[good];ix=ix[good]
 if not len(starts):return pd.DataFrame(columns=['epoch']+cols)
 v=features(x[ix]);q=pd.DataFrame(v,columns=cols);q['epoch']=bins[starts]
 return q.dropna()
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)/'healthy.zip';h=hashlib.md5()
 m=requests.get('https://zenodo.org/api/records/5651217',timeout=60);m.raise_for_status();m=m.json()
 assert m['metadata']['license']['id']=='cc-by-sa-4.0'
 f=next(v for v in m['files'] if v['key']=='healthy_subset_sensor_data.zip')
 with requests.get(f['links']['self'],stream=True,timeout=(30,180)) as r:
  r.raise_for_status()
  with p.open('wb') as w:
   for b in r.iter_content(1048576):
    if b:w.write(b);h.update(b)
 assert h.hexdigest()=='13fa03609b597be114fb62f61d8cbaba' and p.stat().st_size==2624354019
 with zipfile.ZipFile(p) as z:
  pairs=collections.defaultdict(dict)
  for n in z.namelist():
   if not n.lower().endswith('.csv'):continue
   path=PurePosixPath(n);parts=path.parts
   audit['csv_seen']+=1
   if 'sensor_data' not in parts:audit['no_sensor_data_component']+=1;continue
   k=parts.index('sensor_data')
   if k<1:continue
   with z.open(n) as r:header=r.readline().decode('utf-8-sig').strip().split(',')
   header=[v.strip().strip('"') for v in header]
   kind='acc' if {'Time','Vertical','Lateral','Sagittal'}<=set(header) else 'hr' if {'Time','HR','HRConfidence'}<=set(header) else None
   if kind:
    audit['files_'+kind]+=1
    key=(parts[k-1],str(path.parent))
    if kind in pairs[key]:pairs[key]['duplicate']=True
    pairs[key][kind]=n
  audit['sessions_found']=len(pairs)
  audit['paired_sessions']=sum(set(p)=={'acc','hr'} for p in pairs.values())
  audit['people_detected']=len(set(k[0] for k in pairs))
  report()
  assert len(set(k[0] for k in pairs))<=20
  for (person,session),pair in sorted(pairs.items()):
   if set(pair)!={'acc','hr'}:audit['unpaired_or_duplicate']+=1;continue
   with z.open(pair['hr']) as r:
    hr=pd.read_csv(r,usecols=['Time','HR','HRConfidence'])
   t=times(hr.Time);v=pd.to_numeric(hr.HR,errors='coerce');c=pd.to_numeric(hr.HRConfidence,errors='coerce')
   diagnostics['hr_timestamp_valid_fraction'].append(t.notna().mean())
   diagnostics['hr_confidence_in_range_fraction'].append(c.between(0,100).mean())
   diagnostics['hr_confidence_median'].append(c[c.between(0,100)].median())
   diagnostics['hr_valid_bpm_fraction'].append(v.between(30,220).mean())
   # Out-of-range confidence values are invalid rows, not grounds to discard all otherwise valid rows.
   # No change to the prespecified 80% threshold.
   if not c.between(0,100).any():audit['confidence_scale_fail']+=1;continue
   valid=t.notna()&v.between(30,220)&c.between(80,100)
   diagnostics['hr_joint_valid_fraction'].append(valid.mean())
   hr=pd.DataFrame({'t':t[valid].dt.floor('s'),'hr':v[valid]}).groupby('t').hr.median()
   hr=hr[(hr.index.hour>=6)&(hr.index.hour<23)]
   mm=hr.groupby(hr.index.floor('min')).agg(['median','count']);mm=mm[mm['count']>=48]
   diagnostics['hr_valid_minutes_per_session'].append(len(mm))
   if len(mm)<120:audit['insufficient_hr']+=1;continue
   feats=[];carry=None;checked=False
   with z.open(pair['acc']) as r:
    for block in pd.read_csv(r,usecols=['Time','Vertical','Lateral','Sagittal'],chunksize=500000):
     if not checked:
      x=acc_g(block)
      diagnostics['converted_sample_valid_fraction'].append(np.isfinite(x).all(axis=1).mean())
      n=np.linalg.norm(x,axis=1);n=n[np.isfinite(n)&(n>0)]
      diagnostics['converted_first_block_norm_g_median'].append(np.median(n) if len(n) else np.nan)
      t0=times(block.Time);diagnostics['acc_timestamp_valid_fraction'].append(t0.notna().mean())
      dd=t0.diff().dt.total_seconds().dropna().to_numpy()*1000
      diagnostics['median_acc_interval_ms'].append(np.median(dd) if len(dd) else np.nan)
      diagnostics['acc_interval_8_12ms_fraction'].append(np.mean((dd>=8)&(dd<=12)) if len(dd) else np.nan)
      if not len(n) or not .8<=np.median(n)<=1.2:break
      checked=True
     if carry is not None:block=pd.concat([carry,block],ignore_index=True)
     t=times(block.Time);last=t.iloc[-1].floor('5s')
     if pd.isna(last):audit['bad_end_time']+=1;carry=None;continue
     mask=t>=last;carry=block.loc[mask].copy()
     if len(carry)>1000:carry=None;audit['bad_boundary']+=1
     feats.append(epoch_features(block.loc[~mask]))
   if not checked:audit['unit_gate']+=1;continue
   if carry is not None:feats.append(epoch_features(carry))
   if not feats:continue
   q=pd.concat(feats,ignore_index=True);q=q[~q.epoch.duplicated(keep=False)]
   if q.empty:audit['no_valid_epochs']+=1;continue
   q['t']=pd.to_datetime(q.epoch*5,unit='s').dt.floor('min')
   cnt=q.groupby('t').size();q=q.groupby('t')[cols].mean();q=q.loc[cnt[cnt>=10].index]
   audit['acc_valid_minutes']+=len(q)
   q=q.join(mm[['median']],how='inner').rename(columns={'median':'hr'})
   audit['matched_minutes_before_day_gate']+=len(q)
   if q.empty:audit['empty_time_join']+=1;continue
   q['person']=person;q['day']=q.index.strftime('%Y-%m-%d');q['minute']=q.index.hour*60+q.index.minute
   tables.append(q.reset_index(drop=True));audit['matched_sessions']+=1
   print('D1 progress matched sessions:',audit['matched_sessions'],flush=True)
report()
assert tables,'No matched signal records; see d1namo_diagnostic.json'
q=pd.concat(tables,ignore_index=True)
dup=q.duplicated(['person','day','minute'],keep=False);audit['duplicate_minutes_removed']=int(dup.sum());q=q.loc[~dup]
n=q.groupby(['person','day']).size();q=q.set_index(['person','day']).loc[lambda x:x.index.isin(n[n>=120].index)].reset_index()
n=q.groupby('person').day.nunique();q=q[q.person.isin(n[n>=2].index)].reset_index(drop=True)
print('D1 SAMPLE',dict(people=q.person.nunique(),days=q[['person','day']].drop_duplicates().shape[0],minutes=len(q),audit=dict(audit)),flush=True)
report()
assert q.person.nunique()>=10
for c in mag+['jerk','lp5','spectral_exact']:q[c]=np.log1p(q[c])
assert np.allclose(q.jerk,q.spectral_exact,rtol=1e-8,atol=1e-10)
g=q.person.to_numpy();y=q.hr.to_numpy()
def weights(g):
 return 1/pd.Series(g).groupby(g).transform('size').to_numpy()
def err(y,p,g):
 return pd.DataFrame({'person':g,'error':abs(y-p)}).groupby('person').error.mean()
def fit(z,cs,alpha):
 w=weights(g[z]);model=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
 model.fit(q.iloc[z][cs],y[z],ridge__sample_weight=w/w.mean());return model
rng=np.random.default_rng(2026120927)
sets={'mag':mag,'mag_freq':mag+freq,'mag_jerk':mag+['jerk'],'mag_freq_jerk':mag+freq+['jerk'],'mag_lp5':mag+['lp5'],'mag_freq_lp5':mag+freq+['lp5'],'mag_freq_exact':mag+freq+['spectral_exact']}
results=[];contrasts=[]
for seed in (27,41,83):
 errors={}
 for name,cs in sets.items():
  p=np.full(len(q),np.nan)
  for tr,te in GroupKFold(5,shuffle=True,random_state=seed).split(q,groups=g):
   best=(np.inf,None)
   for alpha in (.1,1.,10.,100.):
    v=np.full(len(tr),np.nan)
    for a,b in GroupKFold(4,shuffle=True,random_state=seed).split(q.iloc[tr],groups=g[tr]):
     v[b]=fit(tr[a],cs,alpha).predict(q.iloc[tr[b]][cs])
    loss=err(y[tr],v,g[tr]).mean()
    if loss<best[0]:best=(loss,alpha)
   p[te]=fit(tr,cs,best[1]).predict(q.iloc[te][cs])
  e=err(y,p,g);errors[name]=e
  results.append(dict(seed=seed,model=name,people=len(e),mae=e.mean(),rmse=np.sqrt(np.average((y-p)**2,weights=weights(g)))))
 for base in ['mag','mag_freq']:
  for variant in ['jerk','lp5']:
   d=(errors[base]-errors[base+'_'+variant]).to_numpy()
   lo,hi=np.quantile(rng.choice(d,(10000,len(d)),replace=True).mean(axis=1),[.025,.975])
   nz=d[d!=0];p=binomtest(int((nz>0).sum()),len(nz)).pvalue if len(nz) else 1.
   contrasts.append(dict(seed=seed,base=base,variant=variant,gain=d.mean(),lo=lo,hi=hi,p_sign=p,positive=int((d>0).sum()),n=len(d),min_leaveone=(d.sum()-d).min()/(len(d)-1)))
r=pd.DataFrame(results);c=pd.DataFrame(contrasts);c['holm_all_seeds']=multipletests(c.p_sign,method='holm')[1]
r.to_csv(out/'d1namo_models.csv',index=False);c.to_csv(out/'d1namo_contrasts.csv',index=False)
(out/'d1namo_sample.json').write_text(json.dumps(dict(people=q.person.nunique(),days=q[['person','day']].drop_duplicates().shape[0],minutes=len(q),audit=dict(audit)),indent=2))
print(r.to_string(index=False));print(c.to_string(index=False))
