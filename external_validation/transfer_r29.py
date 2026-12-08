"""R29 bidirectional frozen Ridge transfer and bias decomposition; exploratory follow-up after R28.
Target labels only used in previously fixed eligibility rules and evaluation.
5,000 dual-cohort participant bootstraps refit Ridge at fixed source-selected alpha.
Target-mean centering is an oracle diagnostic, never a deployable prediction.
No participant-level output or cross-cohort calibration."""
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

def stats(q,cs):
 # Person-specific unweighted raw first and second moments; equal-person learning weights.
 a=q[cs+['hr']].to_numpy(float);g=q.person.to_numpy();ids=np.unique(g)
 ns=[];means=[];seconds=[]
 for u in ids:
  z=a[g==u];ns.append(len(z));means.append(z.mean(axis=0));seconds.append(z.T@z/len(z))
 return np.array(ns,dtype=float),np.array(means),np.array(seconds)
def fit_mom(ns,means,second,C,alpha):
 # Exact equivalence to R28: unweighted StandardScaler, equal-person Ridge,
 # sample weights normalized to mean one. C is a vector of cluster multiplicities.
 N=C@ns;v=C*ns/N
 mu0=v@means;Q0=np.einsum('i,ijk->jk',v,second)
 scale2=np.maximum(np.diag(Q0)-mu0**2,0)[:-1]
 scale2=np.where(scale2>1e-24,scale2,1.)
 w=C/C.sum();mu=w@means;Q=np.einsum('i,ijk->jk',w,second)
 cov=Q-np.outer(mu,mu)
 beta=np.linalg.solve(cov[:-1,:-1]+np.diag(alpha*scale2/N),cov[:-1,-1])
 intercept=mu[-1]-mu[:-1]@beta
 return np.r_[beta,-1.],intercept
def err_mom(mean,second,b,a):
 z=mean@b+a
 mse=np.einsum('ijk,j,k->i',second,b,b)+2*a*(mean@b)+a*a
 return z,mse
def metric_boot(source_stats,target_stats,alpha,cs,ct):
 ns,ms,Qs=source_stats;nt,mt,Qt=target_stats
 out=np.empty((len(cs),3))
 for j,(C,T) in enumerate(zip(cs,ct)):
  b,a=fit_mom(ns,ms,Qs,C,alpha)
  bias,mse=err_mom(mt,Qt,b,a);w=T/T.sum()
  B=w@bias;M=w@mse
  out[j]=M,B*B,max(0,M-B*B)
 return out
def ci(x):return np.quantile(x,[.025,.975])
def run_direction(train,test,label):
 g=train.person.to_numpy();y=train.hr.to_numpy()
 gt=test.person.to_numpy();yt=test.hr.to_numpy();n=len(np.unique(gt));k=len(np.unique(g))
 idx=np.arange(len(g));folds=list(GroupKFold(5,shuffle=True,random_state=27).split(train,groups=g))
 rng=np.random.default_rng(2026120929)
 S=rng.multinomial(k,np.ones(k)/k,size=5000)
 T=rng.multinomial(n,np.ones(n)/n,size=5000)
 B=rng.integers(0,n,size=(10000,n))
 pred={};E={};M={};A={};boot={};fixed={};rows=[];tuning=[]
 def fit_source(i,cs,alpha):
  w=weights(g[i]);m=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
  m.fit(train.iloc[i][cs],y[i],ridge__sample_weight=w/w.mean())
  return m
 for name,cs in sets.items():
  if name=='mag_freq_exact':continue
  losses=[]
  for alpha in (.1,1.,10.,100.):
   p=np.full(len(g),np.nan)
   for tr,te in folds:
    assert not set(g[tr])&set(g[te])
    p[te]=fit_source(tr,cs,alpha).predict(train.iloc[te][cs])
   losses.append((errors(y,p,g).mean(),alpha))
  best,alpha=min(losses);model=fit_source(idx,cs,alpha)
  p=model.predict(test[cs]);pred[name]=p
  st=stats(train,cs);tt=stats(test,cs)
  b,a=fit_mom(*st,np.ones(k),alpha)
  assert np.allclose(test[cs].to_numpy()@b[:-1]+a,p,rtol=1e-6,atol=1e-5),'Moment ridge check failed'
  z,m=err_mom(tt[1],tt[2],b,a);E[name]=z;M[name]=m
  A[name]=errors(yt,p,gt).reindex(np.unique(gt)).to_numpy()
  bias=z.mean();mse=m.mean()
  assert np.isclose(mse,evaluate(yt,p,gt)['rmse']**2,atol=1e-6)
  boot[name]=metric_boot(st,tt,alpha,S,T)
  # Conditional fixed-model target bootstrap, recompute cohort centering in each draw.
  mb=m[B].mean(axis=1);zb=z[B].mean(axis=1)
  fixed[name]=np.column_stack([mb,zb**2,mb-zb**2])
  rows.append(dict(direction=label,model=name,alpha=alpha,**evaluate(yt,p,gt),mse=mse,bias2=bias*bias,centered_rmse=np.sqrt(max(0,mse-bias*bias))))
  tuning.append(dict(direction=label,model=name,alpha=alpha,source_tuning_mae=best))
 p=np.full(len(test),np.average(y,weights=weights(g)))
 rows.append(dict(direction=label,model='source_mean',**evaluate(yt,p,gt)))
 contrasts=[];parts=[]
 for base in ('mag','mag_freq'):
  for v in ('jerk','lp5'):
   name=base+'_'+v;d=A[base]-A[name];nz=d[d!=0]
   lo,hi=ci(d[B].mean(axis=1));p=binomtest(int((nz>0).sum()),len(nz)).pvalue if len(nz) else 1.
   contrasts.append(dict(direction=label,base=base,variant=v,gain_mae=d.mean(),gain_pct=100*d.mean()/A[base].mean(),lo=lo,hi=hi,p_sign=p,positive=int((d>0).sum()),n=n,min_leaveone=(d.sum()-d).min()/(n-1)))
   point=np.array([M[base].mean()-M[name].mean(),E[base].mean()**2-E[name].mean()**2,0.])
   point[2]=point[0]-point[1]
   for method,draws in [('fixed_target',fixed),('dual_source_target_fixed_alpha',boot)]:
    diff=draws[base]-draws[name]
    for i,metric in enumerate(('mse','bias_squared','centered_mse')):
     l,h=ci(diff[:,i]);parts.append(dict(direction=label,base=base,variant=v,bootstrap=method,metric=metric,gain=point[i],lo=l,hi=h,positive_fraction=(diff[:,i]>0).mean()))
 return rows,contrasts,parts,tuning
but=extract('but');d1=extract('d1')
assert sample(but)==dict(people=59,days=623,minutes=530503)
assert sample(d1)==dict(people=18,days=66,minutes=41143)
R=[];C=[];P=[];U=[]
for train,test,label in [(but,d1,'BUT_to_D1'),(d1,but,'D1_to_BUT')]:
 r,c,p,u=run_direction(train,test,label);R+=r;C+=c;P+=p;U+=u
 print('R29 completed',label,flush=True)
r=pd.DataFrame(R);c=pd.DataFrame(C);p=pd.DataFrame(P);u=pd.DataFrame(U)
c['holm_eight']=multipletests(c.p_sign,method='holm')[1]
r.to_csv(out/'r29_models.csv',index=False);c.to_csv(out/'r29_mae.csv',index=False);p.to_csv(out/'r29_decomposition_boot.csv',index=False);u.to_csv(out/'r29_tuning.csv',index=False)
print('R29 MODELS\n'+r.to_string(index=False),flush=True)
print('R29 MAE\n'+c.to_string(index=False),flush=True)
print('R29 BIAS DECOMPOSITION\n'+p.to_string(index=False),flush=True)
