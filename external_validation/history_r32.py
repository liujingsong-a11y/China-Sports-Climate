"""R32: historical-HR benchmark audit, exploratory after R31.
Exact R31 re-estimation on unchanged eligible windows and grouped splits.
Direct paired comparisons: historical HR vs conventional ACC, raw jerk and low-pass jerk.
Sensitivity at h=3: retain all four individual HR lags rather than their mean.
Participant-equal MAE, fixed-prediction 10,000 participant bootstrap, exact sign tests.
Holm across all 96 planned comparisons, plus 8 primary h=3 Ridge comparisons
(standard and richer HR-history, raw and filtered jerk, each external direction).
Practical margins 0.10 and 0.50 bpm are descriptive benchmarks, not validated MCIDs.
No target calibration or individual-level data export. No inference of causal effect.
Future eligibility is retrospective; this is not a deployment study."""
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


from sklearn.ensemble import HistGradientBoostingRegressor
# Forecast issued AFTER minute t closes. Outcome is HR in minute t+h.
# All windows (t-4 ... t+5) must be consecutive, no imputation or interpolation.
# Covariates: current and preceding four-minute mean, and current minus preceding mean.
# Outcome modeled as HR(t+h)-HR(t), reconstructed as future HR.
# The ACC-only secondary model instead predicts future absolute HR, no HR input.
kin=mag+freq
jcols=['jerk','lp5']
def design(q):
 z=q.sort_values(['person','day','minute']).reset_index(drop=True).copy()
 g=z.groupby(['person','day'],sort=False)
 valid=np.ones(len(z),dtype=bool)
 for d in [-5,-4,-3,-2,-1,1,2,3,4]:
  valid &= (g.minute.shift(d).to_numpy()==z.minute.to_numpy()-d)
 for c in ['hr']+kin+jcols:
  prev=sum(g[c].shift(k) for k in (1,2,3,4))/4
  z[c+'_prev']=prev
  z[c+'_trend']=z[c]-prev
 for h in (1,3,5):
  z['future'+str(h)]=g.hr.shift(-h)
 for k in (1,2,3,4):z['hr_lag'+str(k)]=g.hr.shift(k)
 # Time of day is known at prediction time; no per-person or per-day future means.
 z['sin_time']=np.sin(2*np.pi*z.minute/1440);z['cos_time']=np.cos(2*np.pi*z.minute/1440)
 z=z.loc[valid].reset_index(drop=True)
 assert len(z)>0
 assert np.isfinite(z.select_dtypes(include=np.number).to_numpy()).all()
 return z
def expand(cs):
 return [x for c in cs for x in (c,c+'_prev',c+'_trend')]
timecols=['sin_time','cos_time']
hrcols=expand(['hr'])+timecols
base=hrcols+expand(kin)
# current and previous average and difference are linearly dependent; Ridge handles this;
# use current + previous mean only to avoid redundant coordinates and arbitrary penalty.
def dedup(cs):return [c for c in cs if not c.endswith('_trend')]
reps={'hr_history':dedup(hrcols),'strong':dedup(base),
      'strong_jerk':dedup(base+expand(['jerk'])),
      'strong_lp5':dedup(base+expand(['lp5']))}
rich=['hr']+['hr_lag'+str(k) for k in (1,2,3,4)]+timecols
richreps={'rich_hr':rich,'rich_strong':rich+dedup(expand(kin)),
          'rich_jerk':rich+dedup(expand(kin+['jerk'])),
          'rich_lp5':rich+dedup(expand(kin+['lp5']))}
pairs=[('hr_history','strong'),('hr_history','strong_jerk'),('hr_history','strong_lp5')]
richpairs=[('rich_hr','rich_strong'),('rich_hr','rich_jerk'),('rich_hr','rich_lp5')]
algorithms={'Ridge':[.1,1.,10.,100.],
            'HGB':[(7,1.),(15,10.)]}
def fit(alg,param,z,cols,target,delta):
 est=Ridge(alpha=param) if alg=='Ridge' else HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=param[0],l2_regularization=param[1],min_samples_leaf=100,early_stopping=False,random_state=31)
 m=make_pipeline(StandardScaler(),est)
 w=weights(z.person.to_numpy())
 y=z[target].to_numpy()-(z.hr.to_numpy() if delta else 0)
 m.fit(z[cols],y,**{m.steps[-1][0]+'__sample_weight':w/w.mean()})
 return m
def predict(m,z,cols,delta):
 return m.predict(z[cols])+(z.hr.to_numpy() if delta else 0)
def tune(alg,z,cols,target,delta,seed):
 y=z[target].to_numpy();g=z.person.to_numpy()
 splits=list(GroupKFold(4,shuffle=True,random_state=seed).split(z,groups=g))
 best=[]
 for param in algorithms[alg]:
  pp=np.empty(len(z))
  for tr,te in splits:
   assert not set(g[tr])&set(g[te])
   pp[te]=predict(fit(alg,param,z.iloc[tr],cols,target,delta),z.iloc[te],cols,delta)
  best.append((errors(y,pp,g).mean(),param))
 param=min(best,key=lambda x:x[0])[1]
 return fit(alg,param,z,cols,target,delta),str(param)
def person_metrics(z,y,p):
 g=z.person.to_numpy()
 df=pd.DataFrame({'person':g,'ae':abs(y-p),'se':(y-p)**2,'err':p-y,
                  'delta':y-z.hr.to_numpy(),'pred_delta':p-z.hr.to_numpy()})
 # Uncentered future HR prediction and change prediction have identical errors.
 # Directional accuracy only when actual change >= 3 bpm in absolute value.
 df['dir_ok']=np.where(abs(df.delta)>=3,(np.sign(df.delta)==np.sign(df.pred_delta)).astype(float),np.nan)
 a=df.groupby('person')[['ae','se','err','dir_ok']].mean()
 df['ec']=df.err-df.groupby('person').err.transform('mean')
 a['within_rmse']=df.groupby('person').ec.apply(lambda v:np.sqrt(np.mean(v*v)))
 return a
def evaluate_direction(train,test,label,internal):
 g=test.person.to_numpy();ids=np.unique(g);n=len(ids)
 rng=np.random.default_rng(2026121031)
 B=rng.integers(0,n,size=(10000,n))
 if internal:
  assert train is test
  folds=list(GroupKFold(5,shuffle=True,random_state=31).split(train,groups=train.person))
 else:folds=None
 rows=[];contrasts=[]
 for h in (3,1,5):
  target='future'+str(h);y=test[target].to_numpy();scores={}
  p=test.hr.to_numpy();pm=person_metrics(test,y,p)
  rows.append(dict(direction=label,horizon=h,algorithm='persistence',model='current_hr',params='',people=n,minutes=len(test),**evaluate(y,p,g),within_rmse=pm.within_rmse.mean(),direction_accuracy=pm.dir_ok.mean()))
  for alg in algorithms:
   for key,cs in (reps|richreps if h==3 else reps).items():
    delta=True
    if internal:
     pp=np.full(len(test),np.nan);pars=[]
     for i,(tr,te) in enumerate(folds):
      m,param=tune(alg,train.iloc[tr],cs,target,delta,31+i)
      pp[te]=predict(m,test.iloc[te],cs,delta);pars.append(param)
     param=';'.join(pars)
    else:
     m,param=tune(alg,train,cs,target,delta,31)
     pp=predict(m,test,cs,delta)
    assert np.isfinite(pp).all()
    a=person_metrics(test,y,pp).reindex(ids);scores[key]=a
    rows.append(dict(direction=label,horizon=h,algorithm=alg,model=key,params=param,people=n,minutes=len(test),**evaluate(y,pp,g),within_rmse=a.within_rmse.mean(),direction_accuracy=a.dir_ok.mean()))
   for base,variant in pairs+(richpairs if h==3 else []):
    a=scores[base];b=scores[variant];d=(a.ae-b.ae).to_numpy()
    lo,hi=np.quantile(d[B].mean(axis=1),[.025,.975])
    nz=d[np.abs(d)>1e-10];pv=binomtest(int((nz>0).sum()),len(nz)).pvalue if len(nz) else 1.
    w=(a.within_rmse-b.within_rmse).to_numpy();wl,wh=np.quantile(w[B].mean(axis=1),[.025,.975])
    contrasts.append(dict(direction=label,horizon=h,algorithm=alg,base=base,variant=variant,n=n,mae_gain=d.mean(),relative_gain_pct=100*d.mean()/a.ae.mean(),lo=lo,hi=hi,p_sign=pv,positive=int((d>1e-10).sum()),min_leaveone=(d.sum()-d).min()/(n-1),within_rmse_gain=w.mean(),within_lo=wl,within_hi=wh,base_mae=a.ae.mean(),variant_mae=b.ae.mean(),direction_accuracy_gain=(b.dir_ok-a.dir_ok).mean(),ci_inside_0p1=bool(lo>-.1 and hi<.1),ci_inside_0p5=bool(lo>-.5 and hi<.5),ci_lower_above_0p1=bool(lo>.1),ci_upper_below_minus_0p1=bool(hi<-.1)))
   print('R32 COMPLETE',label,h,alg,flush=True)
 return rows,contrasts
but=extract('but');d1=extract('d1')
assert sample(but)==dict(people=59,days=623,minutes=530503)
assert sample(d1)==dict(people=18,days=66,minutes=41143)
but=design(but);d1=design(d1)
print('R32 SAMPLES',json.dumps({'BUT':sample(but),'D1':sample(d1)}),flush=True)
R=[];C=[]
for tr,te,lab,internal in [(but,but,'BUT_nested',True),(d1,d1,'D1_nested',True),(but,d1,'BUT_to_D1',False),(d1,but,'D1_to_BUT',False)]:
 r,c=evaluate_direction(tr,te,lab,internal);R+=r;C+=c
 pd.DataFrame(R).to_csv(out/'r32_models.csv',index=False)
 pd.DataFrame(C).to_csv(out/'r32_interim_contrasts.csv',index=False)
 print('R32 DIRECTION COMPLETE',lab,flush=True)
r=pd.DataFrame(R);c=pd.DataFrame(C)
assert len(c)==96
c['holm_all96']=multipletests(c.p_sign,method='holm')[1]
primary=(c.horizon==3)&(c.algorithm=='Ridge')&c.direction.isin(['BUT_to_D1','D1_to_BUT'])&c.variant.isin(['strong_jerk','strong_lp5','rich_jerk','rich_lp5'])
assert primary.sum()==8
c['holm_external_primary8']=np.nan
c.loc[primary,'holm_external_primary8']=multipletests(c.loc[primary,'p_sign'],method='holm')[1]
r.to_csv(out/'r32_models.csv',index=False);c.to_csv(out/'r32_contrasts.csv',index=False)
print('R32 MODELS\n'+r.to_string(index=False),flush=True)
print('R32 CONTRASTS\n'+c.to_string(index=False),flush=True)
