"""Post-discovery compound weather audit; all four sports, no raw records exported."""
import sys,itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
import temperature_all_sports_audit as t
import heterogeneity_robustness_audit as a
import staged_analysis as st

OUT=Path("compound_weather_audit");OUT.mkdir(exist_ok=True);t.OUT=OUT
S=a.SPORTS;V=a.V;SCALE=np.asarray(a.SCALE)
CENTER=None

def design(q,js,quadratic=False,extra=None):
    z=(q[V].to_numpy()-CENTER)/SCALE
    m=np.column_stack([z]+[z[:,0]*z[:,j] for j in js])
    if quadratic:m=np.column_stack([m,z*z])
    if extra is not None:m=np.column_stack([m,extra])
    return m

def contrasts(k,js,pairs=True):
    I=np.eye(4*k);C=[]
    for n,j in enumerate(js):
        label="tmean_x_"+V[j];idx=[i*k+5+n for i in range(4)]
        C.extend(("individual",label+"__"+s,I[idx[i]:idx[i]+1]) for i,s in enumerate(S))
        C.append(("omnibus",label+"__all_sports",I[idx[1:]]-I[idx[0]]))
        for i,s in enumerate(S):
            C.append(("specificity",label+"__"+s+"_minus_other_three",(I[idx[i]]-I[[idx[h] for h in range(4) if h!=i]].mean(axis=0))[None,:]))
        if pairs:
            for i,h in itertools.combinations(range(4),2):
                C.append(("pairwise",label+"__"+S[h]+"_minus_"+S[i],(I[idx[h]]-I[idx[i]])[None,:]))
    return C

def linear(q,name,cl,fe=t.FE,w=None,temp="tmean",extra=None,B=1999,allpairs=True,js=(1,2,3,4),quadratic=False):
    m=design(q,js,quadratic,extra);X=t.block(q,m)
    C=contrasts(m.shape[1],js,allpairs)
    for y in t.Y:t.tests(name,q,y,np.log(q[y]),X,fe,cl,C,w,B)

def run():
    global CENTER
    q=pd.read_pickle(st.PRIVATE/"base.pkl");q=q[q.year.between(2016,2024)].copy()
    eligible=len(q)
    for v in V:q[v]=pd.read_pickle(st.PRIVATE/(v+".pkl"))[v]
    q=q.dropna(subset=V).copy();q.sport=q.sport.replace({"mountain_biking":"cycling","road_cycling":"cycling"})
    if eligible!=65725 or q.sport.value_counts().to_dict()!=a.EXPECTED or q.city.nunique()!=30:raise RuntimeError("Reference sample mismatch")
    CENTER=q[V].mean().to_numpy();q["geo1"]=a.geographic(q,1);q["geo2"]=a.geographic(q,2)
    (OUT/"coverage.json").write_text(json.dumps(dict(eligible=eligible,complete=len(q),sports=q.sport.value_counts().to_dict(),center=dict(zip(V,CENTER)),scale=dict(zip(V,SCALE.tolist()))),indent=2))
    # Two original interaction types versus expanded joint four-interaction model.
    linear(q,"two_interactions",q.city,js=(1,2),B=9999)
    linear(q,"four_interactions",q.city,B=9999)
    linear(q,"quadratic_main_effects",q.city,quadratic=True)
    linear(q,"geographic_FE",q.geo2,fe=t.GFE)
    linear(q,"geographic_cluster",q.geo2)
    linear(q,"strict_city_year_month",q.city,fe=[("sport","city","year","month"),("sport","weekday")])
    linear(q,"equal_archive_weights",q.city,w=1/q.groupby("city").city.transform("size").to_numpy())
    linear(q[~q.city.isin(["Chengdu","Beijing","Ningbo"])],"exclude_low_retention",q.loc[~q.city.isin(["Chengdu","Beijing","Ningbo"]),"city"])
    p=q[~q.year.between(2020,2022)].copy();linear(p,"exclude_pandemic",p.city)
    t.linear=linear;t.overlap(q)
    e=q[q.elev_fraction.ge(.8)&q.start_elev.notna()&q.median_elev.notna()].copy()
    u=e.start_elev.to_numpy()/1000;v=e.median_elev.to_numpy()/1000
    linear(e,"elevation_adjusted",e.city,extra=np.column_stack([u,u*u,v,v*v]))
    for lo,hi in [(2016,2019),(2020,2022),(2023,2024)]:
        p=q[q.year.between(lo,hi)].copy();linear(p,f"period_{lo}_{hi}",p.city)
    for c in sorted(q.city.unique()):
        p=q[q.city.ne(c)].copy();linear(p,"leave_archive_"+c,p.city,B=0,allpairs=False)
    t.save()
    (OUT/"README.txt").write_text("Post-discovery compound weather audit. All four sports and both outcomes; 4 temperature interactions with rain, humidity, sunshine and wind; original two interaction types fitted jointly separately. All five scaled centered weather main effects included. Exponentiated interaction coefficient is a ratio of multiplicative response ratios: joint +5C and +10mm rainfall changes compared with product of separate effects, not the combined absolute outcome change. Other weather scales as prior models. Quadratic main effects probe confounding by nonlinear marginal responses. BH within specification/family across interaction terms, sports and both outcomes. 9999 restricted wild bootstrap draws in reference models, 1999 in sensitivity, conventional cluster CI for LOCO. Support trimming and weighting descriptive, elevation selected-route proxy, no causal claim, no independent external validation. No exact locations or dates exported.")

def test():
    a.selftest()
    C=contrasts(9,(1,2,3,4))
    assert len(C)==60
    for f,l,r in C:
        assert r.shape[1]==36
        j=V.index(l.split("__")[0].replace("tmean_x_",""))
        assert np.all(r[:,[i for i in range(36) if i%9!=4+j]]==0)
        if f!="individual":assert np.allclose(r.sum(axis=1),0)
    print("Compound contrast tests passed",flush=True)

if __name__=="__main__":{"run":run,"test":test}[sys.argv[1]]()
