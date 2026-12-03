"""Public codebook audit, no participant data downloads."""
import csv, hashlib, io, json, re
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode

ROOT = "https://dataverse.rsu.lv"
DOI = "doi:10.48510/FK2/QWX8UM"
IDS = {2002:"mvc_rom",1997:"physiology",2000:"psychology",1998:"eurofit",1988:"readme"}
EXPECTED = {"mvc_rom":111,"physiology":255,"psychology":47,"eurofit":19}
def fetch(url):
    with urlopen(Request(url,headers={"User-Agent":"Academic metadata audit/2.0"}),timeout=40) as r:
        raw=r.read(2_000_001)
        if not raw or len(raw)>2_000_000 or "html" in r.headers.get("Content-Type","").lower():
            raise ValueError("Unexpected response")
        return raw
def decode(raw):
    for enc in ("utf-8-sig","cp1252","cp1257"):
        try: return raw.decode(enc),enc
        except UnicodeDecodeError: pass
    raise ValueError("Unknown encoding")
def main():
    out=Path("rsu_public_audit");out.mkdir(exist_ok=True)
    report={"doi":DOI,"participant_data_analyzed":False,"documents":[]}
    meta=json.loads(fetch(ROOT+"/api/datasets/:persistentId/?"+urlencode({"persistentId":DOI})))["data"]["latestVersion"]
    files={f["dataFile"]["id"]:f for f in meta["files"]}
    report["inventory"]=[{"id":i,"label":f.get("label"),"restricted":f.get("restricted"),"variables":f["dataFile"].get("varCount"),"cases":f["dataFile"].get("caseCount")} for i,f in files.items()]
    for fid,name in IDS.items():
        item={"id":fid,"name":name}
        try:
            f=files[fid]
            if f.get("restricted") is not False or not re.search(r"codebook|dictionary|readme|description",f.get("label",""),re.I):
                raise ValueError("Public documentation status not confirmed: "+str(f.get("label")))
            raw=fetch(ROOT+"/api/access/datafile/"+str(fid))
            txt,enc=decode(raw)
            item.update(status="downloaded",filename=f.get("label"),bytes=len(raw),encoding=enc,sha256=hashlib.sha256(raw).hexdigest())
            (out/(name+".txt")).write_text(txt,encoding="utf-8")
            if name=="readme":
                item["lines"]=len(txt.splitlines())
                item["ethics_access_lines"]=[s.strip() for s in txt.splitlines() if re.search(r"ethic|consent|embargo|access|approval|longitudinal|cross.section|identifier",s,re.I)][:30]
            else:
                rows=list(csv.reader(io.StringIO(txt),delimiter="\t"))
                if rows and len(rows[0])>1:
                    idx=next((i for i,v in enumerate(rows[0]) if re.sub(r"[^a-z]","",v.lower()) in ("variablename","variable","name")),0)
                    names=[r[idx].strip() for r in rows[1:] if len(r)>idx and r[idx].strip()]
                    item.update(header=rows[0],parsed_rows=len(rows)-1,unique_names=len(set(names)),duplicate_names=sorted({n for n in names if names.count(n)>1}),ragged_rows=sum(len(r)!=len(rows[0]) for r in rows[1:]),variable_names=list(dict.fromkeys(names)),expected_source_columns=EXPECTED[name])
                    item["count_mismatch"]=len(set(names))!=EXPECTED[name]
                else:
                    item["format"]="unstructured text"
                    item["preview"]=txt[:5000]
        except Exception as exc:
            item.update(status="failed",error=str(exc))
        report["documents"].append(item)
    (out/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if any(i["status"]!="downloaded" for i in report["documents"]): raise SystemExit(1)
if __name__=="__main__": main()
