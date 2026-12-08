"""R30 exploratory amplitude-rate representation audit, after R28/R29.
The rate proxy is ratio of minute-average 5-s jerk RMS and acceleration RMS,
not mean instantaneous frequency or a new independent signal.
Compare same log-feature spaces under OLS and standardized Ridge.
Strong source-mean baseline, subject-level grouped CV and frozen transfer.
No target labels in training/tuning; target mean centering is diagnostic only.
No individual data exported."""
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
 # Floor only to define log at zero. Count affected minutes transparently.
 eps=1e-6
 A=np.maximum(q.rms.to_numpy(),eps);J=np.maximum(q.jerk.to_numpy(),2*np.pi*eps)
 print('R30 LOG FLOOR',key,dict(rms=int((q.rms<eps).sum()),jerk=int((q.jerk<2*np.pi*eps).sum())),flush=True)
 q['logA']=np.log(A);q['logJ']=np.log(J);q['logF']=np.log(J/(2*np.pi*A))
 assert np.allclose(q.logJ,q.logA+q.logF+np.log(2*np.pi),atol=1e-12)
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


from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.stats import spearmanr
# Separate comparable log-representations from R28's log1p feature convention.
core=['logA','mad','enmo']+freq
representations={'base':core,'joint':core+['logJ'],'rate':core+['logF']}
# A more flexible benchmark with identical input sets; same tuning budget.
algorithms={'OLS':[None],'Ridge':[.1,1.,10.,100.],'HGB':[(7,1.),(15,10.)]}
def fit(alg,param,z,cs):
 if alg=='OLS':est=LinearRegression()
 elif alg=='Ridge':est=Ridge(alpha=param)
 else:est=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=param[0],l2_regularization=param[1],min_samples_leaf=50,early_stopping=False,random_state=30)
 w=weights(z.person.to_numpy())
 m=make_pipeline(StandardScaler(),est)
 m.fit(z[cs],z.hr,**{m.steps[-1][0]+'__sample_weight':w/w.mean()})
 return m
def fit_tune(alg,z,cs,seed):
 g=z.person.to_numpy();y=z.hr.to_numpy()
 folds=list(GroupKFold(min(4,len(np.unique(g))),shuffle=True,random_state=seed).split(z,groups=g))
 scores=[]
 for p in algorithms[alg]:
  pred=np.full(len(z),np.nan)
  for tr,te in folds:
   pred[te]=fit(alg,p,z.iloc[tr],cs).predict(z.iloc[te][cs])
  scores.append((errors(y,pred,g).mean(),p))
 p=min(scores,key=lambda x:x[0])[1]
 return fit(alg,p,z,cs),str(p)
def run(train,test,label,internal=False):
 # Internal estimates nested grouped CV; external fit once on full source.
 n=len(np.unique(test.person));gt=test.person.to_numpy();yt=test.hr.to_numpy()
 ids=np.unique(gt);rng=np.random.default_rng(2026120930)
 B=rng.integers(n,size=(10000,n));models=[];contrasts=[];pp={}
 if internal:
  assert train is test
  outer=list(GroupKFold(5,shuffle=True,random_state=27).split(train,groups=train.person))
 for alg in algorithms:
  for key,cs in representations.items():
   if internal:
    p=np.full(len(test),np.nan);params=[]
    for i,(tr,te) in enumerate(outer):
     m,a=fit_tune(alg,train.iloc[tr],cs,27+i)
     p[te]=m.predict(test.iloc[te][cs]);params.append(a)
    a=';'.join(params)
   else:
    m,a=fit_tune(alg,train,cs,27);p=m.predict(test[cs])
   pp[(alg,key)]=p
   models.append(dict(direction=label,algorithm=alg,representation=key,params=a,**evaluate(yt,p,gt)))
  if alg=='OLS':
   # Equivalent feature spaces imply identical fitted/predicted values (up to numerical tolerance).
   assert np.allclose(pp[(alg,'joint')],pp[(alg,'rate')],atol=1e-6,rtol=1e-7),'OLS representation identity failed'
  for b,v in [('base','joint'),('base','rate'),('joint','rate')]:
   pb,pv=pp[(alg,b)],pp[(alg,v)]
   e=errors(yt,pb,gt).reindex(ids).to_numpy()-errors(yt,pv,gt).reindex(ids).to_numpy()
   lo,hi=np.quantile(e[B].mean(axis=1),[.025,.975]);nz=e[np.abs(e)>1e-9]
   p=binomtest(int((nz>0).sum()),len(nz)).pvalue if len(nz) else 1.
   # Within-person centered RMSE diagnostic: does the signal track individual variation?
   def within(pred):
    df=pd.DataFrame({'person':gt,'e':pred-yt})
    df['centered']=df.e-df.groupby('person').e.transform('mean')
    return df.groupby('person').centered.apply(lambda x:np.sqrt(np.mean(x*x))).reindex(ids).to_numpy()
   d=within(pb)-within(pv);l,h=np.quantile(d[B].mean(axis=1),[.025,.975])
   contrasts.append(dict(direction=label,algorithm=alg,base=b,variant=v,mae_gain=e.mean(),lo=lo,hi=hi,p_sign=p,n=n,positive=int((e>1e-9).sum()),within_centered_rmse_gain=d.mean(),within_lo=l,within_hi=h))
  print('R30 FINISHED',label,alg,flush=True)
 if internal:
  p=np.full(len(test),np.nan)
  for tr,te in outer:
   z=train.iloc[tr];p[te]=np.average(z.hr,weights=weights(z.person.to_numpy()))
 else:p=np.full(len(test),np.average(train.hr,weights=weights(train.person.to_numpy())))
 models.append(dict(direction=label,algorithm='constant',representation='source_mean',params='',**evaluate(yt,p,gt)))
 return models,contrasts
but=extract('but');d1=extract('d1')
assert sample(but)==dict(people=59,days=623,minutes=530503)
assert sample(d1)==dict(people=18,days=66,minutes=41143)
# First establish frozen external transfer; no selection from target labels.
R=[];C=[]
for tr,te,lab,internal in [(but,d1,'BUT_to_D1',False),(d1,but,'D1_to_BUT',False),(but,but,'BUT_nested',True),(d1,d1,'D1_nested',True)]:
 r,c=run(tr,te,lab,internal);R+=r;C+=c
 pd.DataFrame(R).to_csv(out/'r30_models.csv',index=False)
 t=pd.DataFrame(C);t['holm_observed_so_far']=multipletests(t.p_sign,method='holm')[1];t.to_csv(out/'r30_interim_contrasts.csv',index=False)
 print('R30 DIRECTION',lab,flush=True)
r=pd.DataFrame(R);c=pd.DataFrame(C);c['holm_all36']=multipletests(c.p_sign,method='holm')[1]
r.to_csv(out/'r30_models.csv',index=False);c.to_csv(out/'r30_contrasts.csv',index=False)
print('R30 MODELS\n'+r.to_string(index=False),flush=True)
print('R30 CONTRASTS\n'+c.to_string(index=False),flush=True)
