"""R27: matched daytime 60-second HR benchmark, independent of VT1/steps/glucose.
No participant-level outputs; source hashes checked. Uses fixed protocol from D1NAMO_PROTOCOL.
"""
import sys,re,subprocess,hashlib,tempfile,json,collections
from pathlib import Path
import numpy as np,pandas as pd,h5py
from scipy.signal import resample_poly,butter,sosfiltfilt
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from statsmodels.stats.multitest import multipletests
from scipy.stats import binomtest
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
manifest={}
for line in (root/'SHA256SUMS.txt').read_text().splitlines():
 if line.strip():
  d,p=line.split(maxsplit=1);manifest[p.lstrip('*').removeprefix('./')]=d.lower()
def verified(p,key):
 with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==manifest[key]
def read_hr(p):
 with p.open(encoding='utf-8-sig') as f:header=f.readline()
 sep=max([',',';','\t'],key=header.count)
 d=pd.read_csv(p,sep=sep,encoding='utf-8-sig');d.columns=d.columns.str.strip().str.upper()
 q,rr,hr=[pd.to_numeric(d[c],errors='coerce') for c in ['QRS','RR','HR']]
 med=rr.rolling(21,center=True,min_periods=5).median()
 ok=q.between(0,86399999)&rr.between(273,2000)&hr.between(30,220)&((rr-med).abs()<=.3*med)&((hr-60000/rr).abs()<=1)
 h=pd.DataFrame({'q':q[ok],'rr':rr[ok],'hr':hr[ok]}).drop_duplicates('q').sort_values('q')
 h['minute']=(h.q//60000).astype(int)
 z=h.groupby('minute').agg(hr=('hr','median'),rr=('rr','sum'))
 return z[z.rr.between(48000,72000)&z.index.to_series().between(360,1379)]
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
for hp in sorted(root.glob('*/*_HR.csv')):
 m=re.fullmatch(r'(\d{6})_(\d{4}-\d{2}-\d{2})_HR.csv',hp.name)
 if not m:continue
 session,day=m.groups();person=session[:3];key=f'{session}/{session}_{day}_ACC.h5'
 if key not in manifest:audit['missing_ACC']+=1;continue
 try:
  verified(hp,f'{session}/{hp.name}');hr=read_hr(hp)
  if len(hr)<120:audit['HR_lt120']+=1;continue
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'acc.h5'
   subprocess.run(['aws','s3','cp','--no-sign-request','s3://physionet-open/but-cgm/1.0.0/'+key,str(p),'--only-show-errors'],check=True)
   verified(p,key)
   with h5py.File(p,'r') as h:
    assert float(np.asarray(h['sampling_freq']).ravel()[0])==100
    assert all(h['ACC_'+ax].shape[0]==8640000 for ax in 'XYZ')
    # Previous R26 identified mg consistently; independently verify median norm.
    samples=np.column_stack([np.asarray(h['ACC_'+ax][::1000]).ravel() for ax in 'XYZ'])
    n=np.linalg.norm(samples,axis=1);n=n[np.isfinite(n)&(n>0)]
    if not len(n) or not 800<=np.median(n)<=1200:audit['unit_gate']+=1;continue
    dayrows=[]
    for hour in range(6,23):
     idx=hr.index[(hr.index>=hour*60)&(hr.index<(hour+1)*60)]
     if not len(idx):continue
     l=hour*360000;r=l+360000
     a=np.column_stack([np.asarray(h['ACC_'+ax][l:r]).ravel() for ax in 'XYZ']).astype(float).reshape(60,12,500,3)/1000
     ix=idx.to_numpy()-hour*60
     v=features(a[ix].reshape(-1,500,3)).reshape(len(ix),12,len(cols))
     good=np.isfinite(v).all(axis=2).sum(axis=1)>=10
     if not good.any():continue
     z=pd.DataFrame(np.nanmean(v[good],axis=1),columns=cols)
     z['person']=person;z['day']=day;z['minute']=idx.to_numpy()[good];z['hr']=hr.loc[idx[good],'hr'].to_numpy()
     dayrows.append(z)
    if dayrows:
     q=pd.concat(dayrows,ignore_index=True)
     if len(q)>=120:tables.append(q);audit['included_record_days']+=1
     else:audit['joint_lt120']+=1
    else:audit['no_joint']+=1
 except Exception as e:audit['failed_'+type(e).__name__]+=1
print('R27 AUDIT',dict(audit),flush=True)
assert tables,'no valid data'
q=pd.concat(tables,ignore_index=True)
dup=q.duplicated(['person','day','minute'],keep=False);audit['duplicate_minutes_removed']=int(dup.sum());q=q.loc[~dup]
counts=q.groupby(['person','day']).size();eligible=counts[counts>=120].index
q=q.set_index(['person','day']).loc[lambda x:x.index.isin(eligible)].reset_index()
people=q.groupby('person').day.nunique();q=q[q.person.isin(people[people>=2].index)].reset_index(drop=True)
print('R27 SAMPLE',dict(people=q.person.nunique(),days=q[['person','day']].drop_duplicates().shape[0],minutes=len(q)),flush=True)
assert q.person.nunique()>=25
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
r.to_csv(out/'r27_models.csv',index=False);c.to_csv(out/'r27_contrasts.csv',index=False)
(out/'r27_sample.json').write_text(json.dumps(dict(people=q.person.nunique(),days=q[['person','day']].drop_duplicates().shape[0],minutes=len(q),audit=dict(audit)),indent=2))
print(r.to_string(index=False));print(c.to_string(index=False))
