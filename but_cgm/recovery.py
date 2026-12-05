"""Exploratory BUT CGM recovery analysis; DOI 10.13026/hv8f-3w60, CC BY 4.0.
Participant-level bootstrap; no clinical recovery criteria implied."""
import pandas as pd, numpy as np, json, sys
from pathlib import Path
root=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(exist_ok=True,parents=True)
def read(p):
 with p.open('r',encoding='utf-8-sig',errors='replace') as f: header=f.readline()
 sep=max([';',',','\t'],key=header.count)
 d=pd.read_csv(p,sep=sep,encoding='utf-8-sig',low_memory=False)
 d.columns=[str(x).strip().strip('"').strip() for x in d.columns]
 aliases={'timestamp':'Timestamp','datetime':'Timestamp','date/time':'Timestamp','glycemia':'Glycemia','glycaemia':'Glycemia','glucose':'Glycemia','time':'Time','date':'Date','duration':'Duration','carbs':'Carbs','qrs':'QRS','rr':'RR','hr':'HR','note':'Note','data':'Data'}
 d=d.rename(columns={x:aliases.get(x.casefold(),x) for x in d.columns})
 if p.name.endswith('_CGM.csv'):
  if 'Timestamp' not in d and 'Date' in d: d=d.rename(columns={'Date':'Timestamp'})
  if 'Timestamp' not in d and 'Time' in d: d=d.rename(columns={'Time':'Timestamp'})
  if 'Glycemia' not in d:
   hits=[x for x in d.columns if any(k in x.casefold() for k in ('glucose','glycemia','glycaemia'))]
   if len(hits)==1: d=d.rename(columns={hits[0]:'Glycemia'})
  required=['Timestamp','Glycemia']
 elif p.name.endswith('_meals.csv'):
  if 'Time' not in d and 'Timestamp' in d: d=d.rename(columns={'Timestamp':'Time'})
  if 'Time' not in d and 'Date' in d: d=d.rename(columns={'Date':'Time'})
  required=['Time','Carbs']
 elif p.name.endswith('_HR.csv'): required=['QRS','RR','HR']
 elif p.name.endswith('_activities.csv'): required=['Date','Duration']
 else: required=[]
 if any(x not in d for x in required): raise ValueError(f'{p.name.split("_")[-1]} schema: {list(d.columns)}; requires {required}')
 return d
def time(s): return pd.to_datetime(s,errors='coerce',format='mixed')
def num(s): return pd.to_numeric(s,errors='coerce')
M=pd.Timedelta(minutes=1)
rows=[]; audit=[]
for f in sorted(root.glob('[0-9][0-9][0-9][0-9][0-9][0-9]')):
 s=f.name; person=s[:3]
 try:
  a=read(f/(s+'_activities.csv')); a['st']=time(a.Date); a['en']=a.st+pd.to_timedelta(a.Duration,errors='coerce'); a=a.dropna(subset=['st','en']).sort_values('st')
  g=read(f/(s+'_CGM.csv')); g['t']=time(g.Timestamp); g['v']=num(g.Glycemia); g=g.dropna(subset=['t','v']); g=g[g.v.between(2,25)].groupby('t').v.median().sort_index()
  meal=read(f/(s+'_meals.csv')); meal['t']=time(meal.Time); meal['c']=num(meal.Carbs)
  if not meal.t.notna().any(): raise ValueError('no meal timestamps')
  parts=[]
  for p in f.glob('*_HR.csv'):
   h=read(p); q=num(h.QRS); rr=num(h.RR); hr=num(h.HR); med=rr.rolling(21,center=True,min_periods=5).median()
   ok=q.between(0,86399999)&rr.between(273,2000)&hr.between(30,220)&((rr-med).abs()<=.3*med)&((hr-60000/rr).abs()<=1)
   t=pd.Timestamp(p.name.split('_')[-2])+pd.to_timedelta(q.where(ok),unit='ms')
   parts.append(pd.DataFrame({'t':t,'hr':hr.where(ok),'rr':rr.where(ok)}).dropna())
  if not parts: raise ValueError('no HR files')
  h=pd.concat(parts).drop_duplicates('t').set_index('t').sort_index()
  vt1=np.nan
  p=f/(s+'_CPET_summary.csv')
  if p.exists():
   cp=read(p); r=cp[cp.Data.astype(str).str.strip()=='HR']
   if len(r):
    v1,v2,peak=[num(r[c]).iloc[0] for c in ['VT1','VT2','VO2peak']]
    if 30<v1<v2<peak<=220: vt1=v1
  def bins(anchor,edges):
   vals=[]
   for l,u in zip(edges[:-1],edges[1:]):
    lo=anchor+l*M; hi=anchor+u*M; x=h.iloc[h.index.searchsorted(lo):h.index.searchsorted(hi)]; y=g.iloc[g.index.searchsorted(lo):g.index.searchsorted(hi)]
    vals.append((x.hr.median() if x.rr.sum()>=.7*(u-l)*60000 else np.nan,y.median() if len(y) else np.nan))
   return np.array(vals)
  for i,r in a.iterrows():
   st,en=r.st,r.en; dur=(en-st)/M
   key={'person':person,'session':s,'event':int(i)}
   reason=None
   if not 10<=dur<=240 or 'CPET' in str(r.get('Note','')).upper(): reason='duration/CPET'
   other=a.drop(index=i)
   if reason is None and ((other.st<en+60*M)&(other.en>st-30*M)).any(): reason='overlapping activity'
   if reason is None and ((meal.t>=st)&(meal.t<en+60*M)).any(): reason='meal during exercise/recovery'
   if reason: audit.append(dict(key,reason=reason)); continue
   b=bins(st,np.arange(-30,1,5)); z=bins(en,np.arange(0,61,5)); ok=np.isfinite(z[6:]).all(axis=1)
   if (np.isfinite(b).sum(axis=0)<5).any() or ok.sum()<5: audit.append(dict(key,reason='paired coverage')); continue
   bh,bg=np.nanmedian(b,axis=0); x=h.iloc[h.index.searchsorted(st):h.index.searchsorted(en)]; coverage=x.rr.sum()/(dur*60000)
   carbs=meal.loc[(meal.t>=st-180*M)&(meal.t<st),'c']
   rec=dict(key,duration=dur,base_hr=bh,base_g=bg,carbs=carbs.sum(min_count=1) if len(carbs) else 0.,vt1=vt1,dose=x.loc[x.hr>vt1,'rr'].sum()/x.rr.sum() if np.isfinite(vt1) and coverage>=.7 else np.nan)
   for hb in (5,10,15):
    for gb in (.3,.5,.8):
     ho=np.abs(z[6:,0]-bh)>hb; go=np.abs(z[6:,1]-bg)>gb
     rec[f'diff_h{hb}_g{gb}']=np.mean(go[ok].astype(float)-ho[ok].astype(float))
   ho=np.abs(z[6:,0]-bh)>10; go=np.abs(z[6:,1]-bg)>.5
   rec['g_only']=np.mean((go&~ho)[ok]); rec['hr_only']=np.mean((ho&~go)[ok])
   for k in range(4):
    pp=z[6:9,0]; gg=z[6+k:9+k,1]; good=np.isfinite(pp)&np.isfinite(gg)
    rec[f'lag{k*5}']=np.mean((np.abs(gg[good]-bg)>.5).astype(float)-(np.abs(pp[good]-bh)>10).astype(float)) if good.sum()==3 else np.nan
   rows.append(rec); audit.append(dict(key,reason='included'))
 except Exception as e: audit.append({'session':s,'reason':'session error: '+str(e)})
d=pd.DataFrame(rows); au=pd.DataFrame(audit)
counts={'sessions':len(list(root.glob('[0-9][0-9][0-9][0-9][0-9][0-9]'))),'events':len(d),'people':int(d.person.nunique()) if len(d) else 0,'audit':au.reason.value_counts().to_dict() if len(au) else {}}
(out/'counts.json').write_text(json.dumps(counts,indent=2)); print(json.dumps(counts,indent=2))
# Public repository: aggregate results only; no individual event exports.
if d.empty: sys.exit('No eligible events; inspect audit counts')
rng=np.random.default_rng(20261206); res=[]
for c in [c for c in d if c.startswith(('diff_','lag')) or c in ('g_only','hr_only')]:
 v=d.groupby('person')[c].mean().dropna().to_numpy(); n=len(v)
 if n<2: continue
 boot=rng.choice(v,(4000,n),replace=True).mean(axis=1)
 res.append(dict(metric=c,n=n,events=int(d[c].notna().sum()),mean=v.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
pd.DataFrame(res).to_csv(out/'sensitivity.csv',index=False); print(pd.DataFrame(res).to_string(index=False))
import statsmodels.formula.api as smf
q=d.rename(columns={'diff_h10_g0.5':'mismatch'}).dropna(subset=['dose','carbs']); q=q[q.groupby('person').person.transform('size')>=2]
if q.person.nunique()>=15 and len(q)>q.person.nunique()+8:
 m=smf.ols('mismatch ~ dose + duration + carbs + base_hr + base_g + C(person)',q).fit(cov_type='cluster',cov_kwds={'groups':q.person})
 names=['dose','duration','carbs','base_hr','base_g']; ci=m.conf_int(); result=pd.DataFrame({'coef':m.params,'se':m.bse,'p':m.pvalues,'lo':ci[0],'hi':ci[1]}).loc[names]
 result.to_csv(out/'model.csv'); print(result.to_string())
