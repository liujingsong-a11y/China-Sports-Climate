"""R28: fixed-model external transfer BUT CGM -> D1NAMO.
No target labels for preprocessing, fitting, tuning, model selection or recalibration.
Target labels used only for the eligibility/QC rules previously used in R27/D1,
and final assessment. All participant-level data remain transient on runner.
Existing two feature extractors pinned to audited Git blob IDs.
"""
import sys, subprocess, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from statsmodels.stats.multitest import multipletests

root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
mag=['rms','mad','enmo'];freq=['dom','cent','frms','entropy','band0','band1','band2','band3']
sets={'mag':mag,'mag_freq':mag+freq,
      'mag_jerk':mag+['jerk'],'mag_freq_jerk':mag+freq+['jerk'],
      'mag_lp5':mag+['lp5'],'mag_freq_lp5':mag+freq+['lp5'],
      'mag_freq_exact':mag+freq+['spectral_exact']}
marker="for c in mag+['jerk','lp5','spectral_exact']:"
sources={
 'but':('external_validation/but_cgm_minute.py','40e5de1baa8cca9b9ff85a023ac46aec61d42760'),
 'd1':('external_validation/d1namo_minute.py','c6ac04628931a72f8b5de69cbade79277c62b93e')}
def get_code(key):
 path,sha=sources[key]
 assert subprocess.check_output(['git','hash-object',path],text=True).strip()==sha,'Source changed; review protocol'
 s=Path(path).read_text()
 assert s.count(marker)==1
 return path,s
p,b=get_code('but');p,d=get_code('d1')
def feature_code(s):
 return s[s.index("mag=['rms'"):s.index("audit=collections.Counter();tables=[]")].strip()
assert feature_code(b)==feature_code(d),'Inconsistent feature extraction'
def extract(key):
 p,s=get_code(key);old=sys.argv
 sys.argv=[p,str(root),str(out/'source_audit')] if key=='but' else [p,str(out/'target_audit')]
 env={'__name__':'__main__','__file__':p}
 try:exec(compile(s[:s.index(marker)],p,'exec'),env)
 finally:sys.argv=old
 q=env['q'].copy()
 cols=list(dict.fromkeys(c for cs in sets.values() for c in cs))
 assert not q.duplicated(['person','day','minute']).any()
 assert np.isfinite(q[cols+['hr']].to_numpy(float)).all()
 assert np.allclose(q.jerk,q.spectral_exact,rtol=1e-8,atol=1e-10)
 for c in mag+['jerk','lp5','spectral_exact']:q[c]=np.log1p(q[c])
 return q
def sample(q):
 return dict(people=q.person.nunique(),days=q[['person','day']].drop_duplicates().shape[0],minutes=len(q))
def weights(g):
 return 1/pd.Series(g).groupby(g).transform('size').to_numpy()
def errors(y,p,g):
 return pd.DataFrame({'person':g,'e':abs(y-p)}).groupby('person').e.mean()
def evaluate(y,p,g):
 w=weights(g);e=errors(y,p,g)
 bias=np.average(p-y,weights=w)
 mu=np.average(y,weights=w);pv=np.average(p,weights=w)
 sy=np.average((y-mu)**2,weights=w);sp=np.average((p-pv)**2,weights=w)
 slope=np.average((y-mu)*(p-pv),weights=w)/sp if sp>0 else np.nan
 return dict(mae=e.mean(),rmse=np.sqrt(np.average((y-p)**2,weights=w)),bias=bias,
             r2=1-np.average((y-p)**2,weights=w)/sy,calibration_slope=slope,
             calibration_intercept=mu-slope*pv)
train=extract('but');print('TRANSFER SOURCE',sample(train),flush=True)
assert train.person.nunique()==59 and len(train)==530503,'Source sample changed'
g=train.person.to_numpy();y=train.hr.to_numpy()
def fit_source(idx,cs,alpha):
 w=weights(g[idx]);m=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
 m.fit(train.iloc[idx][cs],y[idx],ridge__sample_weight=w/w.mean())
 return m
idx=np.arange(len(train));frozen={};fitrows=[]
# One prespecified tuning split. No target data have been opened yet.
folds=list(GroupKFold(5,shuffle=True,random_state=27).split(train,groups=g))
for name,cs in sets.items():
 losses=[]
 for alpha in (.1,1.,10.,100.):
  pred=np.full(len(train),np.nan)
  for tr,te in folds:
   assert not set(g[tr])&set(g[te])
   pred[te]=fit_source(tr,cs,alpha).predict(train.iloc[te][cs])
  losses.append((float(errors(y,pred,g).mean()),alpha))
 best,alpha=min(losses)
 frozen[name]=fit_source(idx,cs,alpha)
 fitrows.append(dict(model=name,alpha=alpha,source_tuning_cv_mae=best))
# Freeze all decisions before opening target data.
pd.DataFrame(fitrows).to_csv(out/'source_tuning.csv',index=False)
print('FROZEN SOURCE MODELS',pd.DataFrame(fitrows).to_string(index=False),flush=True)
source_mean=np.average(y,weights=weights(g))
test=extract('d1');print('TRANSFER TARGET',sample(test),flush=True)
assert test.person.nunique()==18 and len(test)==41143,'Target sample changed'
gt=test.person.to_numpy();yt=test.hr.to_numpy();preds={}
for name,cs in sets.items():preds[name]=frozen[name].predict(test[cs])
preds['source_mean']=np.full(len(test),source_mean)
assert np.allclose(preds['mag_freq_jerk'],preds['mag_freq_exact'],rtol=1e-7,atol=1e-7)
rows=[];ee={}
rng=np.random.default_rng(2026120928)
ids=np.unique(gt);n=len(ids)
boot=rng.integers(0,n,size=(10000,n))
for name,p in preds.items():
 e=errors(yt,p,gt).reindex(ids).to_numpy();ee[name]=e
 lo,hi=np.quantile(e[boot].mean(axis=1),[.025,.975])
 rows.append(dict(model=name,people=n,**evaluate(yt,p,gt),mae_lo=lo,mae_hi=hi))
contrasts=[]
for base in ('mag','mag_freq'):
 for v in ('jerk','lp5'):
  name=base+'_'+v;d=ee[base]-ee[name]
  draw=d[boot].mean(axis=1);lo,hi=np.quantile(draw,[.025,.975])
  nz=d[d!=0];p=binomtest(int((nz>0).sum()),len(nz)).pvalue if len(nz) else 1.
  contrasts.append(dict(base=base,variant=v,gain=d.mean(),gain_pct=100*d.mean()/ee[base].mean(),
      lo=lo,hi=hi,p_sign=p,positive=int((d>0).sum()),n=n,
      min_leaveone=(d.sum()-d).min()/(n-1),max_leaveone=(d.sum()-d).max()/(n-1)))
r=pd.DataFrame(rows);c=pd.DataFrame(contrasts);c['holm_four']=multipletests(c.p_sign,method='holm')[1]
r.to_csv(out/'transfer_models.csv',index=False);c.to_csv(out/'transfer_contrasts.csv',index=False)
# Descriptive shift only, not used for selecting or adapting model.
shift=[]
for v in list(dict.fromkeys(mag+freq+['jerk','lp5','hr'])):
 a=train.groupby('person')[v].mean();b=test.groupby('person')[v].mean()
 den=np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
 shift.append(dict(variable=v,source_person_mean=a.mean(),target_person_mean=b.mean(),
      standardized_mean_difference=(b.mean()-a.mean())/den if den>0 else np.nan))
pd.DataFrame(shift).to_csv(out/'cohort_shift.csv',index=False)
(out/'transfer_sample.json').write_text(json.dumps({'source':sample(train),'target':sample(test),
 'direction':'BUT CGM -> D1NAMO','source_sha':sources,'tuning_seed':27,
 'target_refit':False,'target_recalibration':False,
 'bootstrap':'10000 fixed-model participant resamples, conditional on fitted source model',
 'source_tuning_cv_not_unbiased_performance':True},indent=2))
print('TRANSFER MODELS\n'+r.to_string(index=False),flush=True)
print('TRANSFER CONTRASTS\n'+c.to_string(index=False),flush=True)
