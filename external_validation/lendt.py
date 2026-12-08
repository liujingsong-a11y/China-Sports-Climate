"""External Lendt 2024 indirect calorimetry replication; CC BY 4.0.
Source DOI 10.5281/zenodo.13477128; third-party harmonized v1.3.0, pinned to e5ccd57 (corrected unperformed/misaligned stages).
Independent original 49/20 participant split; stage-level outcome, not VT1 transfer.
No raw participant records exported. All comparisons designated before this run.
"""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import resample_poly,butter,sosfiltfilt
from huggingface_hub import HfApi,hf_hub_download
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from statsmodels.stats.multitest import multipletests
from sklearn.exceptions import ConvergenceWarning
import warnings
warnings.filterwarnings('ignore',category=ConvergenceWarning)
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
repo='josefheidler/har_ee_adults_2024-lendt';rev='e5ccd57'
api=HfApi();info=api.dataset_info(repo,revision=rev);sha=info.sha
files=[x for x in api.list_repo_files(repo,repo_type='dataset',revision=sha) if x.startswith('harmonized/') and x.endswith('.parquet')]
print('LENDT SOURCE:',dict(revision=sha,files=len(files)),flush=True)
assert len(files)==69
rng=np.random.default_rng(2026120927)
cols=['subject','split','timestamp','acc_x','acc_y','acc_z','label','variant','speed_kph','power_w','incline_pct','ee_kcal_min_kg']
mag=['rms','mad','enmo'];freq=['dom','cent','frms','entropy','band0','band1','band2','band3']
sos=butter(4,5,fs=25,output='sos')
def featurize(x):
 x=resample_poly(x,1,4,axis=0)
 y=sosfiltfilt(sos,x,axis=0)[13:-13];x=x[13:-13]
 n=np.linalg.norm(x,axis=1);v=x-x.mean(axis=0)
 rms=np.sqrt(np.mean(np.sum(v*v,axis=1)));mad=np.mean(abs(n-n.mean()));enmo=np.maximum(n-1,0).mean()
 j=np.sqrt(np.mean(np.sum(np.diff(x,axis=0)**2,axis=1)))*25
 jl=np.sqrt(np.mean(np.sum(np.diff(y,axis=0)**2,axis=1)))*25
 f=np.fft.rfftfreq(len(x),1/25);P=np.sum(abs(np.fft.rfft(v*np.hanning(len(v))[:,None],axis=0))**2,axis=1);P[0]=0;p=P/max(P.sum(),1e-20)
 return [rms,mad,enmo,j,jl,f[np.argmax(p)],sum(f*p),np.sqrt(sum(f*f*p)),-sum(p*np.log(np.maximum(p,1e-20)))/np.log(len(p)),*[p[(f>=a)&(f<b)].sum() for a,b in [(0,1),(1,3),(3,5),(5,12.6)]]]
rows=[];audit=[]
for file in sorted(files):
 p=hf_hub_download(repo,file,repo_type='dataset',revision=sha)
 d=pd.read_parquet(p,columns=cols)
 assert d.subject.nunique()==1 and d.split.nunique()==1
 split=d.split.iloc[0];sid=d.subject.iloc[0]
 assert split in ('train','test')
 # Only labelled contiguous protocol bouts with a single reference steady-state EE value.
 d=d[d.label.isin(['sit','stand','walk','run','bicycle'])].copy()
 if d.empty:continue
 # Arrow timestamp[us] is not nanoseconds. Convert differences using datetime semantics.
 d['seconds']=(pd.to_datetime(d.timestamp,utc=True)-pd.to_datetime(d.timestamp.iloc[0],utc=True)).dt.total_seconds()
 t=d.seconds.to_numpy(float)
 assert .009<=np.median(np.diff(t))<=.011, 'unexpected sampling interval'
 dt=np.diff(t,prepend=t[0]-1)
 key=d[['label','variant','speed_kph','power_w','incline_pct']].astype(str).agg('|'.join,axis=1)
 d['bout']=(key.ne(key.shift()).to_numpy()|(dt>2)|(dt<=0)).cumsum()
 n0=len(rows);bad=0;reasons={'duration':0,'EE':0,'ACC':0}
 for _,v in d.groupby('bout',sort=False):
  ts=v.seconds.to_numpy(float)
  duration=ts[-1]-ts[0]
  if not 350<=duration<=365:bad+=1;reasons['duration']+=1;continue
  # Check the final 180 s separately, matching the source calorimetry summary.
  tail=(ts>=ts[0]+180)&(ts<ts[0]+360)
  e=v.loc[tail,'ee_kcal_min_kg'].dropna().to_numpy()
  if len(e)<.9*180*100 or np.ptp(e)>1e-7 or not .005<=e[0]<=.5:bad+=1;reasons['EE']+=1;continue
  X=v[['acc_x','acc_y','acc_z']].to_numpy(float)
  fs=[];start=ts[0]+180;end=ts[0]+360
  for u in np.arange(start,end,5):
   l,r=np.searchsorted(ts,[u,u+5]);x=X[l:r]
   if len(x)<490 or len(x)>510 or not np.isfinite(x).all():continue
   if np.max(abs(np.diff(ts[l:r])-.01))>.003:continue
   fs.append(featurize(x))
  if len(fs)<30:bad+=1;reasons['ACC']+=1;continue
  f=np.mean(fs,axis=0);f[:5]=np.log1p(f[:5])
  rows.append(dict(person=sid,split=split,activity=v.label.iloc[0],ee=float(e[0]),**dict(zip(mag+['jerk','lp5']+freq,f))))
 audit.append(dict(split=split,stages=len(rows)-n0,rejected=bad,**reasons))
 print('LENDT QC:',len(audit),audit[-1],flush=True)
 # HF cache contains only public research data; never attach it to artifact.
 Path(p).unlink(missing_ok=True)
q=pd.DataFrame(rows);a=pd.DataFrame(audit)
print('LENDT REJECTION AUDIT:',a.groupby('split')[['duration','EE','ACC']].sum().to_string(),flush=True)
if q.empty:raise RuntimeError('No valid stages; see rejection audit')
print('LENDT SAMPLE:',q.groupby('split').agg(people=('person','nunique'),stages=('person','size')).to_string())
print('LENDT QC TOTAL:',a.groupby('split')[['stages','rejected']].sum().to_string())
assert q[q.split=='train'].person.nunique()>=40 and q[q.split=='test'].person.nunique()>=15
assert not set(q[q.split=='train'].person)&set(q[q.split=='test'].person)
act=['act_'+k for k in ['sit','stand','walk','run','bicycle']]
for k in act:q[k]=(q.activity==k[4:]).astype(float)
grids={'ridge':[.1,1.,10.,100.],'RF':[(3,5),(6,3),(None,5)],'HGB':[(3,.01),(7,.1),(15,1.)],'MLP':[((8,),.01),((16,8),.1),((16,8),1.)]}
def estimator(alg,p):
 if alg=='ridge':m=Ridge(alpha=p)
 elif alg=='RF':m=RandomForestRegressor(n_estimators=300,max_depth=p[0],min_samples_leaf=p[1],random_state=26,n_jobs=2)
 elif alg=='HGB':m=HistGradientBoostingRegressor(max_leaf_nodes=p[0],l2_regularization=p[1],max_iter=100,min_samples_leaf=10,early_stopping=False,random_state=26)
 else:m=MLPRegressor(hidden_layer_sizes=p[0],alpha=p[1],solver='lbfgs',max_iter=600,random_state=26)
 return make_pipeline(StandardScaler(),m)
def fit(alg,p,z,cols):
 m=estimator(alg,p);w=1/z.groupby('person').person.transform('size').to_numpy();m.fit(z[cols],z.ee.to_numpy()*100,**{m.steps[-1][0]+'__sample_weight':w/w.mean()});return m
def err(z,p):
 return pd.DataFrame({'person':z.person.to_numpy(),'e':abs(z.ee.to_numpy()-p/100)}).groupby('person').e.mean()
def exact(v):
 n=len(v);obs=abs(v.mean());total=0
 for a in range(0,2**n,4096):
  signs=1-2*((np.arange(a,min(a+4096,2**n))[:,None]>>np.arange(n))&1)
  total+=sum(abs(signs@v/n)>=obs-1e-12)
 return total/2**n
def ci(v):
 v=np.asarray(v);return np.quantile(rng.choice(v,(10000,len(v)),replace=True).mean(axis=1),[.025,.975])
tr=q[q.split=='train'].reset_index(drop=True);te=q[q.split=='test'].reset_index(drop=True)
sets={'mag':mag,'mag_freq':mag+freq,'stage_mag':act+mag,'stage_mag_freq':act+mag+freq}
sets0=sets.copy()
for k,cs in sets0.items():
 for f in ['jerk','lp5']:sets[k+'_'+f]=cs+[f]
res=[];cmp=[]
for alg,grid in grids.items():
 errs={}
 for k,cs in sets.items():
  choices=[]
  for p in grid:
   pred=np.full(len(tr),np.nan)
   for a,b in GroupKFold(n_splits=5,shuffle=True,random_state=26).split(tr,groups=tr.person):
    pred[b]=fit(alg,p,tr.iloc[a],cs).predict(tr.iloc[b][cs])
   choices.append((err(tr,pred).mean(),p))
  _,p=min(choices,key=lambda t:t[0]);pred=fit(alg,p,tr,cs).predict(te[cs]);v=err(te,pred);errs[k]=v
  lo,hi=ci(v);res.append(dict(algorithm=alg,model=k,n=len(v),mae=v.mean(),lo=lo,hi=hi,rmse=np.sqrt(np.mean((te.ee-pred/100)**2)),param=str(p)))
 for b in sets0:
  for f in ['jerk','lp5']:
   v=errs[b]-errs[b+'_'+f];lo,hi=ci(v);cmp.append(dict(algorithm=alg,base=b,variant=f,n=len(v),gain=v.mean(),relative_gain=v.mean()/errs[b].mean(),lo=lo,hi=hi,p=exact(v.to_numpy())))
 print('LENDT MODEL COMPLETE:',alg,flush=True)
for k,v in [('models',res),('contrasts',cmp)]:
 t=pd.DataFrame(v)
 if 'p' in t:t['holm_all']=multipletests(t.p,method='holm')[1]
 t.to_csv(out/('lendt_'+k+'.csv'),index=False);print('LENDT '+k.upper()+':');print(t.to_string(index=False))
