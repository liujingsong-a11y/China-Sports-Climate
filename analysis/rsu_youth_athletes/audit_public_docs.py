"""Audit the public documentation only; never request restricted records."""
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "https://dataverse.rsu.lv/api/access/datafile/"
PUBLIC_DOCS = {
    2002: ("mvc_rom_codebook", "tab"),
    1997: ("physiology_codebook", "tab"),
    2000: ("psychology_codebook", "txt"),
    1998: ("eurofit_codebook", "tab"),
    1988: ("readme", "txt"),
}
MAX_BYTES = 2_000_000

def main():
    out = Path("rsu_public_audit")
    out.mkdir(exist_ok=True)
    report = {"doi": "10.48510/FK2/QWX8UM", "scope": "public documentation only", "participant_data_analyzed": False, "documents": []}
    for fid, (name, ext) in PUBLIC_DOCS.items():
        item = {"id": fid, "name": name}
        try:
            with urlopen(Request(BASE + str(fid), headers={"User-Agent": "Academic metadata audit/1.0"}), timeout=45) as r:
                raw = r.read(MAX_BYTES + 1)
                if r.status != 200 or len(raw) > MAX_BYTES or not raw:
                    raise ValueError("Unexpected response size/status")
                if "html" in r.headers.get("Content-Type", "").lower() or raw.lstrip().lower().startswith((b"<!doctype html", b"<html")):
                    raise ValueError("HTML response rather than public document")
            text = raw.decode("utf-8-sig")
            item.update(status="downloaded", bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            if ext == "tab":
                rows = list(csv.reader(io.StringIO(text), delimiter="\t"))
                if not rows or len(rows[0]) < 2:
                    raise ValueError("Not a valid tabular codebook")
                item.update(header=rows[0], rows=len(rows)-1, ragged_rows=sum(len(row)!=len(rows[0]) for row in rows[1:]))
            else:
                item["lines"] = len(text.splitlines())
            (out / (name + "." + ext)).write_bytes(raw)
        except Exception as exc:
            item.update(status="failed", error=str(exc))
        report["documents"].append(item)
    (out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if any(x["status"] != "downloaded" for x in report["documents"]):
        raise SystemExit(1)

if __name__ == "__main__":
    main()
