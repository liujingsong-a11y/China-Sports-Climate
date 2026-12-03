import io, pathlib, requests, pandas as pd, numpy as np
import statsmodels.formula.api as smf
from concurrent.futures import ThreadPoolExecutor
out=pathlib.Path("activity-state-validation-results"); out.mkdir(exist_ok=True)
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




# Phase 2: fixed-onset recovery, matched period contrasts and repeatability.
# All quantities describe recorded steps, not physiological recovery.
from scipy import stats
from statsmodels.stats.multitest import multipletests
from hmmlearn.hmm import GaussianHMM
rng=np.random.default_rng(62173)
p=p.sort_values(['id','date']).copy()
p['holdout']=p.id.map(lambda v:int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%4==0)
def period(d):
    return np.select([d.dt.year.isin([2018,2019]),d.dt.year.isin([2020,2021,2022]),d.ge('2023-04-01')],['pre','pandemic','post'],default='other')
def save(x,name):
    pd.DataFrame(x).to_csv(out/(name+'.csv'),index=False)
def build(w,minstep,frac):
    a=[]
    for pid,g in p.groupby('id'):
        t=g.set_index('date').reindex(pd.date_range(g.date.min(),g.date.max(),freq='D'))
        t.index.name='date';t['id']=pid;t['holdout']=g.holdout.iloc[0]
        t['period']=period(t.index.to_series())
        t.loc[~t.steps.between(minstep,100000 if minstep==1 else 30000),'steps']=np.nan
        t['base']=t.steps.shift().rolling(w,min_periods=int(np.ceil(w*frac))).median()
        t['ratio']=t.steps/t.base;t['z']=np.log(t.ratio)
        t['hhi_dev']=np.log(t.hhi)-np.log(t.hhi).shift().rolling(w,min_periods=int(np.ceil(w*frac))).mean()
        a.append(t.reset_index())
    return pd.concat(a,ignore_index=True)
def segmented(x):
    x=x.sort_values(['id','date']).copy()
    x['seg']=(x.id.ne(x.id.shift())|x.date.diff().ne(pd.Timedelta(days=1))|x.period.ne(x.period.shift())).cumsum()
    return x
def km(g,h):
    surv=1.
    for d in range(1,h+1):
        n=(g.days>=d).sum()
        if n:surv*=1-((g.days==d)&g.event.eq(1)).sum()/n
    return 1-surv
def pairdiff(a,b):
    d=(b-a).dropna().to_numpy(float)
    n=len(d)
    if n<10:return dict(n=n,diff=np.nan,lo=np.nan,hi=np.nan,p=np.nan)
    ix=rng.integers(0,n,size=(4000,n))
    lo,hi=np.quantile(d[ix].mean(axis=1),[.025,.975])
    return dict(n=n,diff=d.mean(),lo=lo,hi=hi,p=stats.ttest_1samp(d,0).pvalue)
def episodes(t,low,recover):
    # Onset must follow a non-low day. Threshold is fixed at onset.
    # Censor at recording gap or period boundary. No overlapping episodes.
    rows=[]
    for _,g in t.groupby('seg',sort=False):
        v=g.steps.to_numpy(); b=g.base.to_numpy(); rat=g.ratio.to_numpy()
        i=1
        while i<len(v):
            if rat[i]<low and rat[i-1]>=low:
                j=i+1
                while j<len(v) and v[j]<recover*b[i]:j+=1
                rows.append(dict(id=g.id.iloc[i],period=g.period.iloc[i],onset=g.date.iloc[i],days=j-i,event=int(j<len(v)),base=b[i],ratio=rat[i],hhi_dev=g.hhi_dev.iloc[i]))
                i=j
            else:i+=1
    return pd.DataFrame(rows)
def person_risk(g,h):
    # Complete h-day follow-up OR observed recovery before h.
    # For direct paired analysis, use only episodes with known outcome;
    # report exclusion alongside KM, which assumes noninformative censoring.
    known=g.event.eq(1)|g.days.ge(h)
    return g.loc[known].assign(hit=lambda x:(x.event.eq(1)&x.days.le(h)).astype(int)).groupby('id').hit.agg(['mean','size'])
contrasts=[]; summaries=[]; eligibility=[]; reliability=[]; eout=[]
configs=[(28,1,.75,.75,.75),(14,1,.75,.75,.75),(56,1,.75,.75,.75),(28,1000,.75,.75,.75),(28,1,1.,.75,.75),(28,1,.75,.75,.90),(28,1,.75,.50,.75),(28,1,.75,.85,.85)]
for ci,(w,m,frac,low,recover) in enumerate(configs):
    t=build(w,m,frac)
    z=segmented(t[t.ratio.notna()&t.period.ne('other')])
    z['low']=z.ratio.lt(low)
    z['nextlow']=z.groupby('seg').low.shift(-1)
    z['nextdate']=z.groupby('seg').date.shift(-1)
    # Compare the same calendar months in all periods.
    x=z[z.date.dt.month.ge(4)&z.nextdate.dt.month.ge(4)&z.nextlow.notna()].copy()
    e=episodes(z,low,recover)
    # For direct contrasts, retain April–December onset, avoiding follow-up across period.
    e=e[e.onset.dt.month.ge(4)].copy()
    if ci==0:save(e,'primary_fixed_episodes')
    for pr,g in z.groupby('period'):
        eligibility.append(dict(config=ci,period=pr,eligible=len(g),people=g.id.nunique(),low_fraction=g.low.mean()))
    for pr,g in x.groupby('period'):
        d=g[g.low]; a=e[e.period.eq(pr)]
        summaries.append(dict(config=ci,window=w,minstep=m,coverage=frac,low=low,recover=recover,period=pr,low_transitions=len(d),transition_people=d.id.nunique(),stay_low=d.nextlow.astype(float).mean(),episodes=len(a),episode_people=a.id.nunique(),censored=(a.event==0).sum(),km3=km(a,3),km7=km(a,7),km14=km(a,14),at_risk14=int((a.days>=14).sum())))
    for pa,pb in [('pre','pandemic'),('pre','post'),('pandemic','post')]:
        d=x[x.low].groupby(['id','period']).nextlow.agg(['mean','size'])
        d=d[d['size']>=10].reset_index().pivot(index='id',columns='period',values='mean')
        if pa in d and pb in d:contrasts.append(dict(config=ci,comparison=pa+'_to_'+pb,metric='stay_low',**pairdiff(d[pa],d[pb])))
        for h in [3,7,14]:
            aa=person_risk(e[e.period.eq(pa)],h);bb=person_risk(e[e.period.eq(pb)],h)
            aa=aa[aa['size']>=5];bb=bb[bb['size']>=5]
            contrasts.append(dict(config=ci,comparison=pa+'_to_'+pb,metric='recover'+str(h),**pairdiff(aa['mean'],bb['mean'])))
    if ci==0:
        # Repeatability in two nonoverlapping calendar halves, same persons.
        # Half-year rates require >=60 eligible days, >=10 low-day transitions.
        z['year']=z.date.dt.year;z['half']=np.where(z.date.dt.month<=6,1,2)
        v=[]
        for (pid,yr,half),g in z.groupby(['id','year','half']):
            if len(g)<60:continue
            q=g[g.nextdate.dt.year.eq(yr)&(np.where(g.nextdate.dt.month<=6,1,2)==half)&g.nextlow.notna()]
            d=q[q.low];n=q[~q.low]
            if len(d)<10 or len(n)<10:continue
            v.append(dict(id=pid,year=yr,half=half,n=len(g),mean_steps=g.steps.mean(),log_sd=g.z.std(),low_fraction=g.low.mean(),stay_low=d.nextlow.astype(float).mean(),enter_low=n.nextlow.astype(float).mean()))
        v=pd.DataFrame(v);save(v,'halfyear_metrics')
        for yr,g in v.groupby('year'):
            a=g[g.half.eq(1)].set_index('id');b=g[g.half.eq(2)].set_index('id')
            ids=a.index.intersection(b.index);a=a.loc[ids];b=b.loc[ids]
            if len(ids)<10:continue
            for key in ['mean_steps','log_sd','low_fraction','stay_low','enter_low']:
                y1=a[key].to_numpy();y2=b[key].to_numpy()
                for adj in [False,True] if key!='mean_steps' else [False]:
                    if adj:
                        # Remove cross-sectional linear association with mean steps separately by half.
                        def resid(y,x):
                            X=np.column_stack([np.ones(len(x)),np.log(x)])
                            return y-X@np.linalg.lstsq(X,y,rcond=None)[0]
                        y1a=resid(y1,a.mean_steps.to_numpy());y2a=resid(y2,b.mean_steps.to_numpy())
                    else:y1a=y1;y2a=y2
                    rr=stats.spearmanr(y1a,y2a)
                    # Conditional residual bootstrap; not full model uncertainty.
                    vals=[]
                    for _ in range(1000):
                        ix=rng.integers(0,len(ids),len(ids))
                        vals.append(stats.spearmanr(y1a[ix],y2a[ix]).statistic)
                    lo,hi=np.nanquantile(vals,[.025,.975])
                    reliability.append(dict(year=yr,metric=key,adjust_mean=adj,n=len(ids),rho=rr.statistic,p=rr.pvalue,lo=lo,hi=hi))
C=pd.DataFrame(contrasts);C['q']=np.nan
for _,ix in C.groupby('config').groups.items():
    valid=C.loc[ix].index[C.loc[ix,'p'].notna()]
    if len(valid):C.loc[valid,'q']=multipletests(C.loc[valid,'p'],method='fdr_bh')[1]
R=pd.DataFrame(reliability)
if len(R):
    R['q']=np.nan;ix=R.index[R.p.notna()]
    R.loc[ix,'q']=multipletests(R.loc[ix,'p'],method='fdr_bh')[1]
save(C,'paired_contrasts');save(R,'repeatability');save(summaries,'fixed_recovery_summary');save(eligibility,'eligibility')
print('PRIMARY',pd.DataFrame(summaries).query('config==0').to_csv(index=False),flush=True)
print('PAIRED',C.to_csv(index=False),flush=True)
print('REPEATABILITY',R.to_csv(index=False),flush=True)
# Recheck 2–5 state HMM with longer EM and multiple seeds.
t=build(28,1,.75);z=segmented(t[t.ratio.notna()&t.period.ne('other')])
def arrays(x):return x[['z']].to_numpy(),x.groupby('seg',sort=False).size().tolist()
train=z[z.period.eq('pre')&~z.holdout];X,L=arrays(train)
fits=[];scores=[];states=[]
for k in (2,3,4,5):
    best=None
    for seed in (11,23,37,51,83):
        try:
            m=GaussianHMM(n_components=k,covariance_type='diag',n_iter=800,tol=.01,min_covar=.001,random_state=seed,implementation='scaling').fit(X,L)
            ll=m.score(X,L);hist=list(m.monitor_.history);delta=hist[-1]-hist[-2]
            ok=bool(abs(delta)<.01 and np.isfinite(ll))
            bic=-2*ll+(k*k+2*k-1)*np.log(len(X))
            fits.append(dict(k=k,seed=seed,n=len(X),people=train.id.nunique(),ll=ll,bic=bic,iterations=len(hist),delta=delta,converged=ok))
            if ok and (best is None or bic<best[0]):best=(bic,m)
        except Exception as exc:fits.append(dict(k=k,seed=seed,converged=False,error=repr(exc)))
    if best:
        bic,m=best
        for rank,i in enumerate(np.argsort(m.means_.ravel())):
            states.append(dict(k=k,rank=rank,ratio=np.exp(m.means_[i,0]),variance=float(np.asarray(m.covars_[i]).ravel()[0]),geometric_duration=1/max(1-m.transmat_[i,i],1e-12)))
        for (pr,held),g in z.groupby(['period','holdout']):
            a,l=arrays(g);scores.append(dict(k=k,period=pr,heldout=held,n=len(a),people=g.id.nunique(),ll_day=m.score(a,l)/len(a)))
    save(fits,'hmm_fits');save(scores,'hmm_scores');save(states,'hmm_states')
    print('HMM_DONE',k,flush=True)
print('FINISHED_PHASE2',flush=True)
