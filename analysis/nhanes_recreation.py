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
metrics=['mims_rate_balanced','mims_sum_balanced','step1_960_balanced','step2_960_balanced']
group_results=[]; profiles=[]; models=[]
def regression(mask,metric,include_workhome):
    # Weighted linear probability model: conditional descriptive association, not causal.
    cov=['pirgrp','educ','RIDRETH3','employment']
    if include_workhome:cov+=['workhome','transport']
    m=mask & d[cov+['rec',metric,'RIDAGEYR','RIAGENDR','cycle']].notna().all(axis=1)
    y=d.rec.to_numpy()[m]; ww=w[m]
    x=d.loc[m,metric].to_numpy(); x=(np.log1p(x)-np.log1p(x).mean())/np.log1p(x).std()
    age=(d.loc[m,'RIDAGEYR'].to_numpy()-50)/10
    X=pd.DataFrame({'intercept':1.,'activity_z':x,'activity_z2':x*x,'age10':age,'age10_sq':age**2,'female':(d.loc[m,'RIAGENDR'].to_numpy()==2).astype(float),'cycle2013':(d.loc[m,'cycle'].to_numpy()==2013).astype(float)})
    refs={'pirgrp':'high','educ':'college','RIDRETH3':3,'employment':'employed','workhome':0,'transport':0}
    for key in cov:
        vals=d.loc[m,key].to_numpy()
        ref=refs[key]
        for c in sorted(set(vals)):
            if c!=ref:X[key+'_'+str(c)]=(vals==c).astype(float)
    A=X.to_numpy(dtype=float)
    if not np.isfinite(A).all():raise ValueError('Non-finite model matrix')
    assert np.linalg.matrix_rank(A)==A.shape[1],str(X.columns)
    bread=np.linalg.inv(A.T@(ww[:,None]*A))
    beta=bread@(A.T@(ww*y)); res=y-A@beta
    infl=np.zeros((len(d),A.shape[1]))
    infl[m]=(ww[:,None]*A*res[:,None])@bread.T
    se=np.sqrt(var(infl))
    return {'metric':metric,'workhome_adjusted':include_workhome,'n':int(m.sum()),'coefficients':{k:{'coef':float(b),'ci95':[float(b-crit*s),float(b+crit*s)]} for k,b,s in zip(X.columns,beta,se)}}
for definition,mask in [('primary',valid),('six_days',valid&(d.days>=6)),('three_days', (d.days>=3)&(d.weekdays>=1)&(d.weekends>=1)&d.rec.notna())]:
    for metric in (metrics if definition=='primary' else metrics[:1]):
        m=mask&d[metric].notna()
        cuts=wquant(d[metric],m,[.2,.4,.6,.8])
        q=np.digitize(d[metric].fillna(-1),cuts)+1
        high=q>=4
        for cyc,cm in [('pooled',np.ones(len(d),bool)),('2011_2012',d.cycle==2011),('2013_2014',d.cycle==2013)]:
            domain=m&cm
            entry={'definition':definition,'metric':metric,'cycle':cyc,'cuts':cuts.tolist(),'rec_participation':est(d.rec,domain),'high_activity_no_rec_among_high':est(1-d.rec,domain&high),'high_activity_no_rec_population_share':est(high&(d.rec==0),domain),'quintiles':[]}
            for j in range(1,6):
                sel=domain&(q==j)
                entry['quintiles'].append({'q':j,'activity':est(d[metric],sel),'rec':est(d.rec,sel),'workhome':est(d.workhome,sel),'transport':est(d.transport,sel)})
            group_results.append(entry)
        if definition=='primary' and metric=='mims_rate_balanced':
            for j in range(1,6):
                for rec in [0,1]:
                    sel=m&(q==j)&(d.rec==rec)
                    profiles.append({'q':j,'rec':rec,'n':int(sel.sum()),'metrics':{key:est(d[key],sel) for key in ['mims_rate_balanced','mims_sum_balanced','wake_balanced','p95_balanced','top30_share_balanced','weekend_minus_weekday_mims','morning_balanced','evening_balanced','workhome','transport','rec_minutes_equiv','workhome_minutes_equiv']}})
            for key in ['pirgrp','educ','agegrp','RIAGENDR','employment','workhome','transport']:
                for value in d[key].dropna().unique():
                    for j in range(1,6):
                        sel=m&(q==j)&(d[key]==value)
                        profiles.append({'group':key,'value':str(value),'q':j,'rec':est(d.rec,sel),'workhome':est(d.workhome,sel)})
            for a in [False,True]:models.append(regression(m,metric,a))
output={'flow':{'subjects_read':len(seen),'person_days_read':total_days,'adult_examined':len(d),'primary_n':int(valid.sum()),'design_df':df},'group_results':group_results,'profiles':profiles,'models':models,'limitations':'Exploratory cross-sectional associations. PAQ asks typical week leisure sports fitness recreational moderate/vigorous activity lasting at least 10 minutes, not exact monitored week nor organized sport. Work domain includes household and unpaid tasks, not occupation alone. Objective MIMS is wrist movement, not validated energy expenditure or MVPA. High activity means top 40 percent of eligible weighted sample, not guideline attainment. Minutes-equivalent from self-report, not measured dose. Weekday/weekend standardized waking mean; steps scaled to 960 minutes for sensitivity, not actual daily steps. MEC weights not corrected for device participation and valid-day selection. Taylor variance with t critical, conditional on fixed estimated cutpoints. Complete-case linear probability model descriptive, conditioning on total activity may induce collider bias, not effects. No adjustment for multiple comparisons.'}
pathlib.Path('results/summary.json').write_text(json.dumps(output,indent=2))
print('RESULT_JSON_BEGIN')
print(json.dumps(output))
print('RESULT_JSON_END')
