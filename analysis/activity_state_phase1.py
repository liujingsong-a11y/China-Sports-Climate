import io, pathlib, requests, pandas as pd, numpy as np
import statsmodels.formula.api as smf
from concurrent.futures import ThreadPoolExecutor
out=pathlib.Path("activity-state-results"); out.mkdir(exist_ok=True)
# Snapshot of the 189 public CSV filenames verified in the source repository.
names=["040O6R49.csv","0BRI7H1A.csv","0KYWZJJD.csv","0WHcHeWF.csv","18OO60ST.csv","1LSF766O.csv","1OWRT5Q6.csv","2DE2ZZWG.csv","2EWKWW61.csv","2SFJBYB7.csv","2c4Vh81K.csv","2e4zaRzB.csv","3BBW1T49.csv","3UDPMRWW.csv","3ZU8N3JM.csv","43502VOR.csv","449RkU7S.csv","4A38V726.csv","4DZK1O1Q.csv","4E8OY683.csv","4EHKFFEM.csv","4H94ZRLB.csv","4KMOGSHM.csv","5NZMP8QC.csv","6irS81NN.csv","7BM83RHM.csv","7DLWMAZQ.csv","7M6RZ3GT.csv","7PLCTSHQ.csv","7TO7SLDX.csv","815Q6UbU.csv","81HTA3QG.csv","82JZLE6I.csv","97GTFSOZ.csv","97U8H2PH.csv","98A2Y0GP.csv","9ABUULJA.csv","9DMAFY36.csv","9PUGXPF0.csv","AMxQnFZc.csv","ATMGRK36.csv","B71SBRSW.csv","BBC8XX8X.csv","BNTMK6N2.csv","BSHLISDC.csv","BSPLS9Y6.csv","BqOULUu1.csv","CE9AAS8Q.csv","CIJt0kaR.csv","CouHWIcj.csv","CulAZqXs.csv","D4Q7CF2L.csv","DCURR4T6.csv","DPY42Q2P.csv","DY6F8VH0.csv","E5qHyuQm.csv","EEHVK1ME.csv","ELIZ3C5C.csv","EPUA2N61.csv","EUNNPNWD.csv","F3K79SHK.csv","F3OILBVH.csv","FA1UEOMO.csv","G4G2YT50.csv","GDCVJQJJ.csv","GGOLK47P.csv","H9ejC4g2.csv","HA6IEVA1.csv","HHCOPZM3.csv","HOEGSM8Z.csv","HQ26V019.csv","HYYZ11KZ.csv","Hn1NiR3U.csv","IAG48OQC.csv","IIPIvR6t.csv","IPAKMJ8D.csv","IRQQSKH8.csv","ITIEVHLY.csv","IV5Q3A89.csv","Imsg4G7X.csv","J0R2RYFN.csv","J4VHZDHO.csv","JDtA0BeS.csv","JFG3ICTY.csv","JJZXXO9M.csv","JPHDGFDS.csv","JmVnnCZq.csv","KAK3GFHR.csv","KEJYOW83.csv","KNNVPG5Y.csv","KX4F9Z4U.csv","KkxyC4GR.csv","LzCGirUk.csv","M0KWBBRC.csv","MA05PAMM.csv","MA5WNAHX.csv","MNS1H4MX.csv","MZOUJ15R.csv","NFY37A0W.csv","NoghwMLU.csv","Nxlz6Vg6.csv","OAY4X6RN.csv","OUkQZ7Ry.csv","P5J1BSM9.csv","P6X2D9RL.csv","PGJ9SFA2.csv","PGXLA143.csv","PKPGC43B.csv","PLMQZF5R.csv","POC14YOF.csv","PQ7RFTPH.csv","PwkvNC3A.csv","Q5IxRFax.csv","QK9VXUOT.csv","QYJPMOVZ.csv","QiHmktA8.csv","QqDRO1ld.csv","RUEIO3MW.csv","S1CCGK7F.csv","S2EL42Y6.csv","SDgVsQk5.csv","SIYEOTOP.csv","SMKGQYDU.csv","SXFVWCSO.csv","T8EMI2WL.csv","TUVFQO1Z.csv","TXOB5QV6.csv","UYQFTCGI.csv","V5HLAGJ1.csv","VQP2FHBX.csv","VUTA2GJG.csv","W34JJ6L6.csv","W96GGRH1.csv","WHMT3F15.csv","WOHRQRFG.csv","WUiY7VnS.csv","WZUKCOHI.csv","We8SwVD8.csv","X5KM59BV.csv","X8VTV5M9.csv","XBKBGTUF.csv","XCERR0M0.csv","XEE7QG21.csv","XRFIAG7R.csv","XT0VRNXU.csv","XU2VT25P.csv","YR9JP26W.csv","ZX9KKPM9.csv","ZXZCKQFW.csv","a394NAPO.csv","ad1WvcIO.csv","aljfJ3zB.csv","bruxV7xX.csv","c58dRENF.csv","c7u4YoXE.csv","c97VXjXF.csv","cYgUFAvo.csv","cszfgJef.csv","dt3XuAge.csv","eHIvZLvC.csv","euJ0KMbP.csv","gp80tQOc.csv","hP0kzAG6.csv","iGQVAcbJ.csv","icI2WhyG.csv","jYyMv7w3.csv","kHOdMCtS.csv","knuXlhQd.csv","lMw0prGf.csv","lX1VgKTg.csv","ldHRYpSU.csv","lsHxRHKx.csv","luXjGznJ.csv","mk69UTLe.csv","nGWxT0Lx.csv","nVMS7Wh5.csv","q1ObMWHP.csv","q99TUGhU.csv","rQlHYof3.csv","rxB5ehLb.csv","s7UWqkSL.csv","szNrLTPu.csv","t4rs3OSV.csv","vAMg7fM0.csv","xGiUywe9.csv","xvFKwgu3.csv","y5nSYcCp.csv","yjQvB85c.csv","zF5pyDci.csv"]
files=[{"name":n,"download_url":"https://raw.githubusercontent.com/dingzhihuaSJTU/Human-Physical-Activity-dataset-HPA/57cc6a7f99f0c31f289bd774eda8dd7828557cee/ContinuousData/"+n} for n in names]
import hashlib
from collections import Counter
raw_audit=[]
def load(x):
    for attempt in range(4):
        try:
            r=requests.get(x["download_url"],timeout=120); r.raise_for_status(); break
        except requests.RequestException:
            if attempt==3: raise
            import time; time.sleep(2**attempt)
    d=pd.read_csv(io.BytesIO(r.content))
    a=d.iloc[:,1:].apply(pd.to_numeric,errors="coerce").to_numpy()
    if a.shape[1]!=96: raise ValueError(x["name"])
    inc=np.diff(a,axis=1,prepend=np.zeros((len(a),1)))
    good=np.isfinite(a).all(axis=1)&(inc>=0).all(axis=1)&(a[:,-1]>0)&(a[:,-1]<=100000)
    dates=pd.to_datetime(d.iloc[:,0],errors="coerce")
    for yr in range(2017,2024):
        sel=(dates.dt.year==yr).to_numpy()
        raw_audit.append(dict(year=yr,raw=int(sel.sum()),nonfinite=int((sel&~np.isfinite(a).all(axis=1)).sum()),nonmonotonic=int((sel&~(inc>=0).all(axis=1)).sum()),zero_or_negative=int((sel&(a[:,-1]<=0)).sum()),above_100000=int((sel&(a[:,-1]>100000)).sum()),valid_before_duplicate=int((sel&good).sum())))
    # Time when cumulative activity reaches half of daily steps, in quarter-hour bins.
    mid=np.argmax(a>=a[:,-1,None]/2,axis=1)
    share=np.divide(inc,np.maximum(a[:,-1,None],1))
    hh=inc.reshape(-1,24,4).sum(axis=2)/np.maximum(a[:,-1,None],1)
    return pd.DataFrame(dict(hhi=(share**2).sum(axis=1),hour_hhi=(hh**2).sum(axis=1),peak=share.max(axis=1),active=(inc>=100).sum(axis=1),id=x["name"],date=pd.to_datetime(d.iloc[:,0],errors="coerce"),steps=a[:,-1],mid=mid,morning=inc[:,20:36].sum(axis=1),midday=inc[:,36:68].sum(axis=1),evening=inc[:,68:88].sum(axis=1),**{f"h{k}":inc[:,4*k:4*k+4].sum(axis=1) for k in range(24)}))[good]
with ThreadPoolExecutor(max_workers=8) as pool: p=pd.concat(pool.map(load,files),ignore_index=True)
pd.DataFrame(raw_audit).groupby("year").sum().to_csv(out/"raw_screening.csv")
predup=p.copy()
p=p.dropna().drop_duplicates(["id","date"],keep=False)
p=p[p.date.between("2017-01-01","2023-12-31")].copy()
print("RAW_SCREENING",pd.DataFrame(raw_audit).groupby("year").sum().to_csv(),flush=True)
print("VALID_AFTER_DUPLICATE",p.groupby(p.date.dt.year).agg(people=("id","nunique"),person_days=("id","size")).to_csv(),flush=True)



# Phase 1: observed states and prospective risk, plus exploratory Gaussian HMM.
# No interpolation of missing days, no physiological or causal interpretation.
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from statsmodels.stats.multitest import multipletests
import warnings
rng=np.random.default_rng(7212)
def period(d):
    return np.select([d.dt.year.isin([2018,2019]),d.dt.year.isin([2020,2021,2022]),d.ge('2023-04-01')],['pre','pandemic','post'],default='other')
p=p.sort_values(['id','date']).copy()
p['period']=period(p.date)
p['logsteps']=np.log(p.steps)
p['loghhi']=np.log(p.hhi)
p['holdout']=p.id.map(lambda v:int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%4==0)
def build(w):
    a=[]
    for pid,g in p.groupby('id'):
        t=g.set_index('date').reindex(pd.date_range(g.date.min(),g.date.max(),freq='D'))
        t.index.name='date';t['id']=pid;t['holdout']=g.holdout.iloc[0]
        t['period']=period(t.index.to_series())
        t['baseline']=t.steps.shift().rolling(w,min_periods=int(np.ceil(w*.75))).median()
        t['ratio']=t.steps/t.baseline
        t['z']=np.log(t.ratio)
        t['state']=np.where(t.ratio.lt(.75),0,np.where(t.ratio.gt(1.25),2,1)).astype(float)
        t.loc[t.ratio.isna(),'state']=np.nan
        t['hhi_dev']=t.loghhi-t.loghhi.shift().rolling(w,min_periods=int(np.ceil(w*.75))).mean()
        t['recent_low']=t.state.eq(0).where(t.state.notna()).rolling(7,min_periods=7).mean()
        t['recent_mean']=t.z.rolling(7,min_periods=7).mean()
        t['recent_sd']=t.z.rolling(7,min_periods=7).std()
        t['dow']=t.index.dayofweek;t['month']=t.index.month
        for h in (7,14):
            future=np.column_stack([t.steps.shift(-i).to_numpy() for i in range(1,h+1)])
            valid=np.isfinite(future).all(axis=1)&t.baseline.notna()
            # Fixed as-of baseline: target does not adapt to future low activity.
            count=(future<t.baseline.to_numpy()[:,None]*.75).sum(axis=1)
            t['y'+str(h)]=np.where(valid,count>=int(np.ceil(h/2)),np.nan)
            t.loc[t.period.ne(t.period.shift(-h)),'y'+str(h)']=np.nan
        a.append(t.reset_index())
    return pd.concat(a,ignore_index=True)
def save(x,name):
    pd.DataFrame(x).to_csv(out/(name+'.csv'),index=False)
def segmented(t):
    t=t.sort_values(['id','date']).copy()
    t['segment']=(t.id.ne(t.id.shift())|t.date.diff().ne(pd.Timedelta(days=1))|t.period.ne(t.period.shift())).cumsum()
    return t
def bootstrap_group(g,num,den,B=1000):
    a=g.groupby('id')[[num,den]].sum().to_numpy()
    if len(a)<2 or a[:,1].sum()==0:return (np.nan,np.nan,np.nan)
    idx=rng.integers(0,len(a),size=(B,len(a)))
    q=a[idx].sum(axis=1); v=np.divide(q[:,0],q[:,1],out=np.full(B,np.nan),where=q[:,1]>0)
    return a[:,0].sum()/a[:,1].sum(),*np.nanquantile(v,[.025,.975])
trans=[];duration=[];coverage=[];episode_rows=[]
for w in (14,28,56):
    t=build(w)
    for pr,g in t[t.period.ne('other')].groupby('period'):
        coverage.append(dict(window=w,period=pr,observed=g.steps.notna().sum(),eligible=g.state.notna().sum(),people=g.loc[g.state.notna(),'id'].nunique(),future7=g.y7.notna().sum(),future14=g.y14.notna().sum()))
    z=segmented(t[t.state.notna()&t.period.ne('other')])
    common=set(z[z.period.eq('pre')].id)&set(z[z.period.eq('post')].id)
    for subset,x in [('all',z),('matched',z[z.id.isin(common)&z.period.isin(['pre','post'])])]:
        x=x.copy();x['next']=x.groupby('segment').state.shift(-1)
        for (pr,s),g in x[x.next.notna()].groupby(['period','state']):
            for target in (0,1,2):
                g=g.assign(num=g.next.eq(target).astype(int),den=1)
                est,lo,hi=bootstrap_group(g,'num','den')
                trans.append(dict(window=w,subset=subset,period=pr,state=s,target=target,n=len(g),people=g.id.nunique(),prob=est,lo=lo,hi=hi))
        # Incident observed low spells only. Left-censored initial runs excluded;
        # right censored at gaps/end of period. Recovery = first day not low.
        for _,g in x.groupby('segment'):
            v=g.state.to_numpy(); i=1
            while i<len(v):
                if v[i]==0 and v[i-1]!=0:
                    j=i+1
                    while j<len(v) and v[j]==0:j+=1
                    duration.append(dict(window=w,subset=subset,period=g.period.iloc[0],id=g.id.iloc[0],days=j-i,event=int(j<len(v)),hhi_dev=g.hhi_dev.iloc[i],ratio=g.ratio.iloc[i]))
                    i=j
                else:i+=1
save(coverage,'coverage');save(trans,'observed_transitions');save(duration,'low_episodes')
# Discrete Kaplan-Meier with participant bootstrap for recovery at 3/7/14 days.
def km(g,h):
    surv=1.
    for d in range(1,h+1):
        risk=(g.days>=d).sum()
        if risk:surv*=1-((g.days==d)&g.event.eq(1)).sum()/risk
    return 1-surv
dur=pd.DataFrame(duration); kmrows=[]
for (w,sub,pr),g in dur.groupby(['window','subset','period']):
    ids=g.id.unique()
    # sufficient statistics per participant, for efficient cluster bootstrap
    risk=np.array([[(g.loc[g.id.eq(pid),'days']>=d).sum() for d in range(1,15)] for pid in ids])
    ev=np.array([[((g.id.eq(pid))&(g.days.eq(d))&g.event.eq(1)).sum() for d in range(1,15)] for pid in ids])
    idx=rng.integers(0,len(ids),size=(1000,len(ids)))
    rr=risk[idx].sum(axis=1); ee=ev[idx].sum(axis=1)
    bs=1-np.cumprod(1-np.divide(ee,rr,out=np.zeros_like(ee,dtype=float),where=rr>0),axis=1)
    for h in (3,7,14):
        lo,hi=np.quantile(bs[:,h-1],[.025,.975])
        kmrows.append(dict(window=w,subset=sub,period=pr,horizon=h,episodes=len(g),people=len(ids),events=g.event.sum(),at_risk=int(risk[:,h-1].sum()),recovered=km(g,h),lo=lo,hi=hi))
save(kmrows,'recovery_km')
# Exploratory pooled HMM, fit only on pre-period non-held-out participants.
t=build(28); z=segmented(t[t.state.notna()&t.period.ne('other')])
train=z[z.period.eq('pre')&~z.holdout].copy()
def arrays(x):
    return x[['z']].to_numpy(),x.groupby('segment',sort=False).size().tolist()
X,L=arrays(train)
fits=[]; models={}
for k in range(2,6):
    for seed in (11,23,37):
        try:
            m=GaussianHMM(n_components=k,covariance_type='diag',n_iter=180,tol=.01,random_state=seed,min_covar=.001).fit(X,L)
            ll=m.score(X,L); hist=list(m.monitor_.history)
            delta=hist[-1]-hist[-2] if len(hist)>1 else np.nan
            conv=bool(len(hist)>1 and abs(delta)<.01 and np.isfinite(ll))
            bic=-2*ll+(k*k+2*k-1)*np.log(len(X))
            fits.append(dict(k=k,seed=seed,n=len(X),people=train.id.nunique(),ll=ll,bic=bic,iterations=len(hist),delta=delta,converged=conv,error=''))
            if conv and (k not in models or bic<models[k][0]):models[k]=(bic,m)
        except Exception as e:fits.append(dict(k=k,seed=seed,error=repr(e),converged=False))
save(fits,'hmm_fits')
hmmrows=[];hmmtrans=[];hmmscores=[]
if models:
    bestk=min(models,key=lambda k:models[k][0]);m=models[bestk][1]
    order=np.argsort(m.means_.ravel())
    for rank,k in enumerate(order):
        hmmrows.append(dict(k=bestk,rank=rank,mean_logratio=m.means_[k,0],mean_ratio=np.exp(m.means_[k,0]),variance=float(np.asarray(m.covars_[k]).ravel()[0]),expected_geometric_duration=1/max(1-m.transmat_[k,k],1e-12)))
        for rank2,k2 in enumerate(order):hmmtrans.append(dict(k=bestk,state=rank,target=rank2,prob=m.transmat_[k,k2]))
    for k,(_,model) in models.items():
        for (pr,held),g in z.groupby(['period','holdout']):
            A,ls=arrays(g)
            hmmscores.append(dict(k=k,period=pr,heldout=held,n=len(A),people=g.id.nunique(),loglik_per_day=model.score(A,ls)/len(A)))
save(hmmrows,'hmm_states');save(hmmtrans,'hmm_transitions');save(hmmscores,'hmm_scores')
# Prospective classification. Current-day/lag features only; 2018-19 training.
# Same test rows across feature sets; disjoint people in held-out split.
metrics=[]; gains=[]
cols=['z','recent_low','recent_mean','recent_sd','baseline','dow','month']
extra=['hhi_dev','loghhi','active','mid']
def scores(y,pr):
    return dict(auc=roc_auc_score(y,pr),ap=average_precision_score(y,pr),brier=brier_score_loss(y,pr),logloss=log_loss(y,pr,labels=[0,1]))
for h in (7,14):
    label='y'+str(h)
    u=t.dropna(subset=cols+extra+[label]).copy()
    for name,tr,te in [('pre_to_post',u[u.period.eq('pre')],u[u.period.eq('post')]),('unseen_to_post',u[u.period.eq('pre')&~u.holdout],u[u.period.eq('post')&u.holdout]),('2018_to_2019',u[u.date.dt.year.eq(2018)&(u.date+pd.to_timedelta(h,unit='D')).dt.year.eq(2018)],u[u.date.dt.year.eq(2019)])]:
        y=te[label].astype(int).to_numpy(); yt=tr[label].astype(int)
        if len(np.unique(y))<2 or yt.nunique()<2 or te.id.nunique()<5:continue
        preds={}
        for kind,features in [('prevalence',[]),('recent_low',['recent_low']),('volume',cols),('structure',cols+extra)]:
            if not features:pr=np.repeat(yt.mean(),len(te))
            else:
                model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=1))
                model.fit(tr[features],yt);pr=model.predict_proba(te[features])[:,1]
            preds[kind]=pr
            metrics.append(dict(split=name,horizon=h,features=kind,n=len(te),people=te.id.nunique(),train_n=len(tr),train_people=tr.id.nunique(),overlap=len(set(tr.id)&set(te.id)),prevalence=y.mean(),mean_pred=pr.mean(),**scores(y,pr)))
        g=te[['id','date']].copy();g['num']=(y-preds['volume'])**2-(y-preds['structure'])**2;g['den']=1
        est,lo,hi=bootstrap_group(g,'num','den')
        gains.append(dict(split=name,horizon=h,n=len(g),people=g.id.nunique(),brier_gain=est,lo=lo,hi=hi))
save(metrics,'risk_ml');save(gains,'risk_incremental')
print('COVERAGE',pd.DataFrame(coverage).to_csv(index=False),flush=True)
print('HMM',pd.DataFrame(fits).to_csv(index=False),flush=True)
print('RECOVERY',pd.DataFrame(kmrows).to_csv(index=False),flush=True)
print('RISK',pd.DataFrame(metrics).to_csv(index=False),flush=True)
print('FINISHED_PHASE1',flush=True)
