import numpy as np, pandas as pd, itertools, hashlib, pathlib, json
root=pathlib.Path('data')
keys=['SEQN','PAXDAYM','PAXDAYWM']
mins=[f'min_{i:04d}' for i in range(1,1441)]
names=['scsslsteps','scrfsteps','PAXPREDM','PAXFLGSM','PAXMTSM']
manifest={line.split()[-1].lstrip('*').split('/')[-1]:line.split()[0] for line in (root/'SHA256SUMS.txt').read_text().splitlines() if len(line.split())>=2}
for v in names:
    p=root/(v+'.csv.xz')
    expected=manifest.get('nhanes_1440_'+v+'.csv.xz')
    # CSV and XPT names differ, so each hash is unique.
    if expected is None or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
        raise ValueError('Checksum mismatch or missing manifest entry: '+v)
from scipy.stats import t as student_t
demos=[]
for cycle,suffix in [(2011,'G'),(2013,'H')]:
    d=pd.read_sas(root/('DEMO_'+suffix+'.xpt'),format='xport')
    o=pd.read_sas(root/('OCQ_'+suffix+'.xpt'),format='xport')
    p=pd.read_sas(root/('PAQ_'+suffix+'.xpt'),format='xport')
    d=d[['SEQN','RIDAGEYR','RIAGENDR','RIDRETH3','DMDEDUC2','INDFMPIR','WTMEC2YR','SDMVSTRA','SDMVPSU']].merge(o[['SEQN','OCD150','OCQ180']],on='SEQN',how='left',validate='one_to_one')
    fields=['SEQN','PAQ605','PAQ610','PAD615','PAQ620','PAQ625','PAD630','PAQ635','PAQ640','PAD645','PAQ650','PAQ655','PAD660','PAQ665','PAQ670','PAD675','PAD680']
    d=d.merge(p[fields],on='SEQN',how='left',validate='one_to_one')
    d['cycle']=cycle
    demos.append(d)
demo=pd.concat(demos,ignore_index=True).set_index('SEQN',verify_integrity=True)
seen=set(); records=[]; pending=[]; current=None; total_days=0
def finish(rows):
    if not rows:return
    pid=rows[0][0]
    if pid in seen:raise ValueError('Non-contiguous person rows')
    seen.add(pid)
    if pid not in demo.index or demo.loc[pid,'RIDAGEYR']<20:return
    if len({r[1] for r in rows})!=len(rows):raise ValueError('Duplicate day')
    days=[]
    for _,day,weekday,s1,s2,wear,flag,mims in rows:
        if day not in range(2,9):continue
        good=(wear==1)&(flag==0)&np.isfinite(mims)&(mims>=0)
        if good.sum()<600 or weekday not in range(1,8):continue
        x=mims[good].astype(float)
        both=good&np.isfinite(s1)&np.isfinite(s2)&(s1>=0)&(s2>=0)
        steps1=s1[both].mean()*960 if both.sum()>=600 else np.nan
        steps2=s2[both].mean()*960 if both.sum()>=600 else np.nan
        # Intensity distribution, no clinical cutpoints.
        top=np.sort(x)[-30:].sum()/max(x.sum(),1e-12)
        evening=good&(np.arange(1440)>=1080)&(np.arange(1440)<1320)
        am=good&(np.arange(1440)>=480)&(np.arange(1440)<720)
        days.append([weekday in [1,7],good.sum(),x.mean(),x.sum(),np.quantile(x,.95),top,steps1,steps2,mims[evening].mean() if evening.sum()>=120 else np.nan,mims[am].mean() if am.sum()>=120 else np.nan])
    if not days:return
    a=np.array(days); wd=a[:,0]==0; we=~wd
    r={'SEQN':pid,'days':len(a),'weekdays':int(wd.sum()),'weekends':int(we.sum())}
    for j,key in enumerate(['wake','mims_rate','mims_sum','p95','top30_share','step1_960','step2_960','evening','morning'],1):
        x=a[:,j]
        r[key]=np.nanmean(x) if np.isfinite(x).any() else np.nan
        r[key+'_balanced']=(5*np.nanmean(x[wd])+2*np.nanmean(x[we]))/7 if np.isfinite(x[wd]).any() and np.isfinite(x[we]).any() else np.nan
    r['weekend_minus_weekday_mims']=np.mean(a[we,2])-np.mean(a[wd,2]) if wd.any() and we.any() else np.nan
    records.append(r)
readers=[pd.read_csv(root/(v+'.csv.xz'),usecols=keys+mins,chunksize=256) for v in names]
for parts in itertools.zip_longest(*readers):
    if any(x is None for x in parts):raise ValueError('File length mismatch')
    k=parts[0][keys].reset_index(drop=True)
    if any(not k.equals(x[keys].reset_index(drop=True)) for x in parts[1:]):raise ValueError('File keys mismatch')
    vals=[p[mins].to_numpy(dtype=np.float32) for p in parts[:3]]
    flag=parts[3][mins].replace({'TRUE':1,'FALSE':0,True:1,False:0}).to_numpy(dtype=np.float32)
    mims=parts[4][mins].to_numpy(dtype=np.float32)
    for i,(pid,day,weekday) in enumerate(k.itertuples(index=False,name=None)):
        pid=int(pid)
        if current is not None and pid!=current:finish(pending);pending=[]
        current=pid
        pending.append((pid,int(day),int(weekday),vals[0][i].copy(),vals[1][i].copy(),vals[2][i].copy(),flag[i].copy(),mims[i].copy()))
        total_days+=1
finish(pending)
d=demo.join(pd.DataFrame(records).set_index('SEQN'),how='left').reset_index()
def any_yes(a,b):
    # Unknown is not no. Positive on either item suffices for binary participation.
    return np.where((a==1)|(b==1),1,np.where((a==2)&(b==2),0,np.nan))
d['rec']=any_yes(d.PAQ650,d.PAQ665)
d['workhome']=any_yes(d.PAQ605,d.PAQ620)
d['transport']=d.PAQ635.where(d.PAQ635.isin([1,2])).map({1:1,2:0})
def weekly(q,days,minutes):
    return np.where(q==2,0,np.where((q==1)&days.between(1,7)&minutes.between(10,1439),days*minutes,np.nan))
d['rec_minutes_equiv']=2*weekly(d.PAQ650,d.PAQ655,d.PAD660)+weekly(d.PAQ665,d.PAQ670,d.PAD675)
d['workhome_minutes_equiv']=2*weekly(d.PAQ605,d.PAQ610,d.PAD615)+weekly(d.PAQ620,d.PAQ625,d.PAD630)
d['pirgrp']=pd.cut(d.INDFMPIR,[-np.inf,1.3,3.5,np.inf],right=False,labels=['low','middle','high'])
d['educ']=d.DMDEDUC2.map({1:'below_hs',2:'below_hs',3:'hs',4:'some_college',5:'college'})
d['agegrp']=pd.cut(d.RIDAGEYR,[20,40,60,100],right=False,labels=['20_39','40_59','60_plus'])
d['hours']=d.OCQ180.where(d.OCQ180.between(1,168))
d['employment']=np.where(d.OCD150.isin([1,2]),'employed',np.where(d.OCD150.isin([3,4]),'not_employed',None))
d=d[(d.WTMEC2YR>0)&(d.RIDAGEYR>=20)].reset_index(drop=True)
w=d.WTMEC2YR.to_numpy()/2
# Full design PSU structure before monitoring/questionnaire exclusion.
psu=demo.loc[demo.WTMEC2YR>0,['cycle','SDMVSTRA','SDMVPSU']].drop_duplicates()
clusters=list(psu.groupby(['cycle','SDMVSTRA']).SDMVPSU.apply(list).items())
df=sum(len(p)-1 for _,p in clusters if len(p)>1)
crit=float(student_t.ppf(.975,df))
keys_d=list(zip(d.cycle,d.SDMVSTRA,d.SDMVPSU))
cluster_indices={key:np.flatnonzero(np.array([a==key for a in keys_d])) for (c,s),p in clusters for key in [(c,s,u) for u in p]}
def var(z):
    z=np.asarray(z)
    v=np.zeros(z.shape[1:] or ())
    for (c,s),p in clusters:
        if len(p)<2:continue
        a=np.stack([z[cluster_indices[(c,s,u)]].sum(axis=0) for u in p])
        v+=len(a)/(len(a)-1)*((a-a.mean(axis=0))**2).sum(axis=0)
    return v
def est(x,mask):
    x=np.asarray(x,dtype=float); m=np.asarray(mask)&np.isfinite(x)
    if m.sum()<20:return {'n':int(m.sum()),'mean':None,'ci95':None}
    a=np.where(m,x,0); ww=w*m; mu=np.sum(ww*a)/ww.sum()
    z=ww*(a-mu)/ww.sum()
    e=crit*np.sqrt(var(z))
    return {'n':int(m.sum()),'mean':float(mu),'ci95':[float(mu-e),float(mu+e)]}
def wquant(x,mask,q):
    x=np.asarray(x); m=np.asarray(mask)&np.isfinite(x)
    a=x[m]; b=w[m]; i=np.argsort(a)
    return np.interp(q,(np.cumsum(b[i])-.5*b[i])/b.sum(),a[i])
valid=(d.days>=4)&(d.weekdays>=2)&(d.weekends>=1)&d.rec.notna()
print('FLOW',json.dumps({'subjects_read':len(seen),'days_read':total_days,'adult_examined':len(d),'adult_with_any_valid_day':int(d.days.notna().sum()),'adult_4_days':int((d.days>=4).sum()),'adult_4_days_weekday_weekend':int(((d.days>=4)&(d.weekdays>=2)&(d.weekends>=1)).sum()),'adult_rec_valid':int(d.rec.notna().sum()),'primary':int(valid.sum())}),flush=True)

# Follow-up: conditional socioeconomic gaps across objectively measured activity,
# standardized contrasts and validation. No causal interpretation.
from scipy.special import expit
from scipy.stats import f as f_dist
from scipy.optimize import minimize
from scipy.linalg import pinvh
from scipy.stats import norm
metric='mims_rate_balanced'
def frame(mask):
    return d.loc[mask].copy()
def wavg(x,ww):
    return np.sum(x*ww,axis=0)/np.sum(ww)
def logistic(A,y,ww):
    ww=ww/ww.mean()
    def fun(b):
        z=A@b
        return float(np.sum(ww*(np.logaddexp(0,z)-y*z))),A.T@(ww*(expit(z)-y))
    fit=minimize(fun,np.zeros(A.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-13,'gtol':1e-7})
    if not fit.success and np.max(np.abs(fit.jac))/len(y)>1e-5:raise RuntimeError(str(fit.message))
    return fit.x
def dummies(df,cols,refs):
    xs=[]
    for col,levels in cols.items():
        for level in levels:
            if level!=refs[col]:xs.append((col+'_'+str(level),(df[col].to_numpy()==level).astype(float)))
    return xs
levels={'educ':['below_hs','hs','some_college','college'],'pirgrp':['low','middle','high'],'RIDRETH3':[1,2,3,4,6,7],'employment':['employed','not_employed'],'workhome':[0,1],'transport':[0,1]}
refs={'educ':'college','pirgrp':'high','RIDRETH3':3,'employment':'employed','workhome':0,'transport':0}
def matrix(df,center,scale,interact=None,activity=True,work=True):
    age=(df.RIDAGEYR.to_numpy()-50)/10
    xs=[('intercept',np.ones(len(df))),('age10',age),('age10_sq',age**2),('female',(df.RIAGENDR.to_numpy()==2).astype(float)),('cycle2013',(df.cycle.to_numpy()==2013).astype(float))]
    cols={k:v for k,v in levels.items() if work or k not in ['workhome','transport']}
    xs+=dummies(df,cols,refs)
    if activity:
        z=(np.log1p(df[metric].to_numpy())-center)/scale
        xs.extend([('activity_z',z),('activity_z2',z*z)])
        if interact:
            for level in levels[interact]:
                if level==refs[interact]:continue
                a=(df[interact].to_numpy()==level).astype(float)
                xs.extend([(interact+'_'+str(level)+':z',a*z),(interact+'_'+str(level)+':z2',a*z*z)])
    return np.column_stack([v for k,v in xs]),[k for k,v in xs]
def covariance(A,y,b,ww,mask,logit):
    p=expit(A@b) if logit else A@b
    bread=pinvh(A.T@((ww*(p*(1-p) if logit else 1))[:,None]*A))
    influence=np.zeros((len(d),A.shape[1]))
    influence[np.asarray(mask)]=(ww[:,None]*A*(y-p)[:,None])@bread.T
    C=np.zeros((A.shape[1],A.shape[1]))
    for (c,s),pp in clusters:
        if len(pp)<2:continue
        a=np.stack([influence[cluster_indices[(c,s,u)]].sum(axis=0) for u in pp])
        a=a-a.mean(axis=0)
        C+=len(a)/(len(a)-1)*a.T@a
    return C
def ci(mu,g,C):
    se=np.sqrt(max(float(g@C@g),0))
    return {'estimate':float(mu),'ci95':[float(mu-crit*se),float(mu+crit*se)]}
def pred(df,b,ww,center,scale,interact,activity=True,work=True):
    A,_=matrix(df,center,scale,interact,activity,work)
    p=expit(A@b)
    return wavg(p,ww),wavg(A*(p*(1-p))[:,None],ww[:,None])
# IPW is a sensitivity analysis for monitoring selection among adults with complete
# observed questionnaire/covariate records, not a remedy for all missing data.
complete=d[list(levels)+['rec','RIDAGEYR','RIAGENDR','cycle']].notna().all(axis=1)
base_mask=valid & complete & d[metric].notna()
all_df=frame(complete)
sel=np.asarray(base_mask[complete],float)
A,_=matrix(all_df,0,1,activity=False)
A=np.column_stack([A,all_df.rec.to_numpy()])
sel_b=logistic(A,sel,w[complete])
ps=expit(A@sel_b)
raw_ipw=1/np.clip(ps,0.01,1)
cap=np.quantile(raw_ipw[sel==1],.99)
ipw=np.ones(len(d))
ipw[complete]=np.minimum(raw_ipw,cap)
w0=w.copy()
selection={'target_complete_questionnaire_n':int(complete.sum()),'valid_complete_n':int(base_mask.sum()),'selection_rate':float(np.average(sel,weights=w[complete])),'propensity_percentiles':np.quantile(ps,[0,.01,.05,.5,.95,1]).tolist(),'ipw_cap':float(cap),'kish_n_unadjusted':float(w[base_mask].sum()**2/np.sum(w[base_mask]**2)),'kish_n_ipw':float((w[base_mask]*ipw[base_mask]).sum()**2/np.sum((w[base_mask]*ipw[base_mask])**2))}
selection['balance']=[]
for col in ['rec','RIDAGEYR','RIAGENDR','workhome','transport']:
    target=float(np.average(d.loc[complete,col],weights=w0[complete]))
    pre=float(np.average(d.loc[base_mask,col],weights=w0[base_mask]))
    post=float(np.average(d.loc[base_mask,col],weights=w0[base_mask]*ipw[base_mask]))
    selection['balance'].append({'variable':col,'target':target,'before':pre,'after':post})
for col in ['educ','pirgrp']:
    for level in levels[col]:
        x=(d[col]==level).astype(float)
        selection['balance'].append({'variable':col+'_'+level,'target':float(np.average(x[complete],weights=w0[complete])),'before':float(np.average(x[base_mask],weights=w0[base_mask])),'after':float(np.average(x[base_mask],weights=w0[base_mask]*ipw[base_mask]))})
center=float(np.average(np.log1p(d.loc[base_mask,metric]),weights=w[base_mask]))
scale=float(np.sqrt(np.average((np.log1p(d.loc[base_mask,metric])-center)**2,weights=w[base_mask])))
points=wquant(d[metric],base_mask,[.1,.3,.5,.7,.9])
# Standardization over a shared observed covariate distribution; evaluate at
# the same activity values and vary one socioeconomic category at a time.
results=[]
for weighting,wwall in [('MEC',w0),('MEC_IPW',w0*ipw)]:
    for cycle,cm in [('pooled',np.ones(len(d),bool)),('2011_2012',d.cycle==2011),('2013_2014',d.cycle==2013)]:
        mask=base_mask&cm; D=frame(mask); ww=wwall[mask]; y=D.rec.to_numpy()
        for exposure in ['educ','pirgrp']:
            for interaction in [False,True]:
                inter=exposure if interaction else None
                A,names=matrix(D,center,scale,inter)
                b=logistic(A,y,ww); C=covariance(A,y,b,ww,mask,True)
                entry={'weighting':weighting,'cycle':cycle,'exposure':exposure,'interaction':interaction,'n':len(D),'points':points.tolist(),'contrasts':[]}
                if interaction:
                    idx=[i for i,k in enumerate(names) if ':' in k]
                    vv=C[np.ix_(idx,idx)]
                    W=float(b[idx]@pinvh(vv)@b[idx]); rk=int(np.linalg.matrix_rank(vv))
                    denominator_df=sum(len(p)-1 for (c,s),p in clusters if cycle=='pooled' or c==int(cycle[:4]))
                    entry['interaction_wald']={'F':W/rk,'df1':rk,'df2':denominator_df,'p':float(f_dist.sf(W/rk,rk,denominator_df))}
                gradients={};mus={}
                for x in points:
                    D0=D.copy();D0[metric]=x
                    for level in levels[exposure]:
                        D1=D0.copy();D1[exposure]=level
                        mu,g=pred(D1,b,ww,center,scale,inter)
                        mus[(float(x),level)]=mu;gradients[(float(x),level)]=g
                    rr=refs[exposure];rmu=mus[(float(x),rr)];rg=gradients[(float(x),rr)]
                    for level in levels[exposure]:
                        mu=mus[(float(x),level)];g=gradients[(float(x),level)]
                        entry['contrasts'].append({'activity':float(x),'level':level,'predicted':ci(mu,g,C),'difference_vs_ref':ci(mu-rmu,g-rg,C)})
                entry['gap_change_q90_minus_q10']=[]
                for level in levels[exposure]:
                    if level==refs[exposure]:continue
                    x0,x1=float(points[0]),float(points[-1]); rr=refs[exposure]
                    k=[(x1,level),(x1,rr),(x0,level),(x0,rr)]
                    mu=mus[k[0]]-mus[k[1]]-mus[k[2]]+mus[k[3]]
                    g=gradients[k[0]]-gradients[k[1]]-gradients[k[2]]+gradients[k[3]]
                    entry['gap_change_q90_minus_q10'].append({'level':level,**ci(mu,g,C)})
                results.append(entry)
        # Compare actual participation inequalities with and without conditioning
        # on total activity; additive standardized differences, not mediation.
        for activity in [False,True]:
            A,names=matrix(D,center,scale,activity=activity)
            b=logistic(A,y,ww);C=covariance(A,y,b,ww,mask,True)
            row={'weighting':weighting,'cycle':cycle,'activity_adjusted':activity,'n':len(D),'contrasts':[]}
            for exposure in ['educ','pirgrp']:
                ref=D.copy();ref[exposure]=refs[exposure]
                mr,gr=pred(ref,b,ww,center,scale,None,activity)
                for level in levels[exposure]:
                    if level==refs[exposure]:continue
                    dd=D.copy();dd[exposure]=level
                    mu,g=pred(dd,b,ww,center,scale,None,activity)
                    row['contrasts'].append({'exposure':exposure,'level':level,'difference':ci(mu-mr,g-gr,C)})
            results.append(row)
# Adjusted activity-structure differences: survey-weighted linear model,
# rec as grouping variable, same continuous MIMS and measured covariates.
structure=[]
outcomes=['p95_balanced','top30_share_balanced','weekend_minus_weekday_mims','morning_balanced','evening_balanced','wake_balanced']
for weighting,wwall in [('MEC',w0),('MEC_IPW',w0*ipw)]:
    for cycle,cm in [('pooled',np.ones(len(d),bool)),('2011_2012',d.cycle==2011),('2013_2014',d.cycle==2013)]:
        for outcome in outcomes:
            mask=base_mask&cm&d[outcome].notna()
            D=frame(mask);ww=wwall[mask];y=D[outcome].to_numpy()
            A,names=matrix(D,center,scale)
            A=np.column_stack([A,D.rec.to_numpy()])
            b=pinvh(A.T@(ww[:,None]*A))@(A.T@(ww*y))
            C=covariance(A,y,b,ww,mask,False)
            mu=float(b[-1]);se=float(np.sqrt(max(C[-1,-1],0)))
            p=float(2*student_t.sf(abs(mu/se),df)) if se>0 else 1.
            structure.append({'weighting':weighting,'cycle':cycle,'outcome':outcome,'n':len(D),'difference':mu,'ci95':[mu-crit*se,mu+crit*se],'p':p})
# Holm correction within the prespecified six structure outcomes for each model.
for weighting in ['MEC','MEC_IPW']:
    for cycle in ['pooled','2011_2012','2013_2014']:
        rows=sorted([r for r in structure if r['weighting']==weighting and r['cycle']==cycle],key=lambda r:r['p'])
        prev=0.
        for i,r in enumerate(rows):
            prev=max(prev,min(1.,(len(rows)-i)*r['p']))
            r['p_holm']=prev
# Descriptive high activity proportion under selection weighting with cutpoints fixed.
shares=[]
for weightname,wwall in [('MEC',w0),('MEC_IPW',w0*ipw)]:
    w=wwall
    cut=float(wquant(d[metric],base_mask,[.6])[0])
    high=base_mask&(d[metric]>=cut)
    shares.append({'weighting':weightname,'cut':cut,'no_rec_high':est(1-d.rec,high),'no_rec_high_all':est((d[metric]>=cut)&(d.rec==0),base_mask)})
w=w0
out={'n':int(base_mask.sum()),'selection':selection,'activity_points':points.tolist(),'models':results,'structure':structure,'shares':shares,'limitations':'Cross-sectional conditional associations only. Conditioning on total activity can induce collider bias. MIMS wrist movement is not energy expenditure or guideline attainment. PAQ typical-week reports are not aligned to monitored dates. IPW uses observed covariates and participation, restricted to complete questionnaire records; residual nonresponse and missing covariates remain. Variance treats selection weights, activity quantiles and empirical standardization distribution as fixed. Cycle-specific CIs use pooled design df for descriptive comparability; interaction Wald uses cycle-specific design df. No causal mediation. Interaction tests exploratory.'}
pathlib.Path('results/summary.json').write_text(json.dumps(out,indent=2))
print('RESULT_JSON_BEGIN')
print(json.dumps(out))
print('RESULT_JSON_END')
