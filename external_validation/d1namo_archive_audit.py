"""Audit current public D1NAMO archive, no effect estimates or individual records exported."""
import collections,csv,hashlib,io,json,pathlib,re,requests,tempfile,zipfile
out=pathlib.Path('results/d1namo');out.mkdir(parents=True,exist_ok=True)
s=requests.Session()
m=s.get('https://zenodo.org/api/records/5651217',timeout=60);m.raise_for_status();m=m.json()
f=next(x for x in m['files'] if x['key']=='healthy_subset_sensor_data.zip')
assert f['checksum']=='md5:13fa03609b597be114fb62f61d8cbaba'
a={'doi':m.get('doi'),'license':m['metadata'].get('license'),'expected_size':f['size'],'expected_md5':f['checksum'],
'analysis_authorized':False,'reason':'2018 paper describes additional signed research use terms; review archive terms before any participant-level modeling.'}
def save():
 (out/'archive_audit.json').write_text(json.dumps(a,indent=2))
 print(json.dumps(a,indent=2),flush=True)
save()
with tempfile.TemporaryDirectory() as tmp:
 p=pathlib.Path(tmp)/'healthy.zip'
 u=f.get('links',{}).get('self') or 'https://zenodo.org/records/5651217/files/healthy_subset_sensor_data.zip?download=1'
 h=hashlib.md5()
 with s.get(u,stream=True,timeout=(30,180)) as r:
  r.raise_for_status()
  with p.open('wb') as w:
   for chunk in r.iter_content(1024*1024):
    if chunk:w.write(chunk);h.update(chunk)
 a['download_size']=p.stat().st_size;a['actual_md5']=h.hexdigest()
 a['checksum_pass']=p.stat().st_size==f['size'] and 'md5:'+h.hexdigest()==f['checksum']
 save()
 assert a['checksum_pass']
 with zipfile.ZipFile(p) as z:
  members=[x for x in z.infolist() if not x.is_dir()]
  a['extension_counts']=dict(collections.Counter(pathlib.PurePosixPath(x.filename).suffix.lower() for x in members))
  terms=[x for x in members if re.search(r'license|licence|terms|agreement|readme|consent',pathlib.PurePosixPath(x.filename).name,re.I)]
  a['terms_file_count']=len(terms)
  a['terms_file_types']=dict(collections.Counter(pathlib.PurePosixPath(x.filename).suffix.lower() for x in terms))
  a['terms_indicators']={}
  for x in terms:
   if x.file_size>1000000 or pathlib.PurePosixPath(x.filename).suffix.lower() not in ('.txt','.md','.html','.rst',''):continue
   v=z.read(x).decode('utf-8',errors='replace').lower()
   for term in ['non-commercial','noncommercial','signed','signature','scientific research','cc by-sa','attribution-sharealike','deletion']:
    a['terms_indicators'][term]=a['terms_indicators'].get(term,0)+int(term in v)
  # Only variable names, no sample values, participant names, identifiers or dates.
  schemas=collections.Counter()
  for x in members:
   if not x.filename.lower().endswith('.csv'):continue
   with z.open(x) as r:
    line=r.readline(32768).decode('utf-8-sig',errors='replace').strip()
   sep=max([',',';','\t'],key=line.count)
   fields=next(csv.reader([line],delimiter=sep))
   if len(fields)>100 or len(line)>4096 or not any(re.search(r'[a-zA-Z]',k) for k in fields):continue
   if any(re.search(r'\d{4}[-/]\d{1,2}[-/]\d{1,2}',k) for k in fields):continue
   schemas[tuple(fields)]+=1
  a['schema_counts']=[{'fields':list(k),'files':v} for k,v in schemas.most_common(30)]
 save()
