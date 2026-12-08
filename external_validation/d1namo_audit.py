"""D1NAMO v1.2.0 source/rights/schema audit. No participant rows or IDs exported.
The original paper describes a research-use declaration; current Zenodo rights
metadata and any archive license must be reconciled before statistical analysis.
"""
import json, hashlib, pathlib, sys, zipfile, collections, re, requests, io, csv
out=pathlib.Path('results/d1namo');out.mkdir(parents=True,exist_ok=True)
session=requests.Session()
session.headers['User-Agent']='Academic dataset provenance audit (D1NAMO)'
url='https://zenodo.org/api/records/5651217'
meta=session.get(url,timeout=60);meta.raise_for_status();m=meta.json()
license=m.get('metadata',{}).get('license')
rights=m.get('metadata',{}).get('rights')
files=m.get('files',[])
name='healthy_subset_sensor_data.zip'
entries=[f for f in files if f.get('key')==name]
audit={'record':5651217,'doi':m.get('doi'),'license':license,'rights':rights,
       'files':[{'name':f.get('key'),'size':f.get('size'),'checksum':f.get('checksum')} for f in files],
       'analysis_authorized':False,'reason':'Original article describes signed research-use declaration; verify current terms before processing participant observations.'}
(out/'source_audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2),flush=True)
assert len(entries)==1,'Expected exact official archive'
entry=entries[0]
assert entry.get('checksum')=='md5:13fa03609b597be114fb62f61d8cbaba','Unexpected version/checksum'
# Read public metadata only. The actual archive must not be processed until
# the original study declaration and current repository license are reconciled.
print('SOURCE METADATA VERIFIED; raw data analysis gated on rights verification.',flush=True)
