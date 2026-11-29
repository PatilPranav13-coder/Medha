#!/usr/bin/env python3
"""Rights-aware starter downloader for the Medha deep-tech book corpus.

Defaults to a dry-run. Downloads only explicit CC BY 4.0 / CC0 entries by default.
It rechecks the source page before download, records provenance, hashes PDFs, and
creates a ZIP. Uses Python standard library only.
"""
from __future__ import annotations
import argparse, csv, hashlib, html, json, re, sys, time, urllib.parse, urllib.request, zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "downloads"
DIST = ROOT / "dist"
USER_AGENT = "Medha-DeepTech-Corpus/0.1"
MAX_PAGE_BYTES = 20 * 1024 * 1024
MAX_FILE_BYTES = 250 * 1024 * 1024
ALLOWED_HOSTS = {"assets.openstax.org", "openstax.org", "commons.libretexts.org"}

class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.links=[]; self.href=None; self.label=[]
    def handle_starttag(self, tag, attrs):
        if tag.lower()=="a": self.href=dict(attrs).get("href"); self.label=[]
    def handle_data(self, data):
        if self.href is not None: self.label.append(data)
    def handle_endtag(self, tag):
        if tag.lower()=="a" and self.href is not None:
            self.links.append((self.href, " ".join(self.label))); self.href=None; self.label=[]

def fetch(url, limit):
    req=urllib.request.Request(url, headers={"User-Agent":USER_AGENT})
    with urllib.request.urlopen(req, timeout=45) as r:
        data=r.read(limit+1)
        if len(data)>limit: raise ValueError(f"Response exceeds {limit} bytes")
        return data, r.headers.get("Content-Type",""), r.geturl()

def host_allowed(url):
    host=(urllib.parse.urlparse(url).hostname or "").lower()
    return host in ALLOWED_HOSTS or host.endswith(".libretexts.org")

def resolve_pdf(record, page_html, final_page_url):
    expected=record["license"].lower()
    page_text=html.unescape(re.sub(r"<[^>]+>", " ", page_html)).lower()
    if expected not in page_text:
        raise PermissionError("Live source page did not confirm declared licence")
    direct=(record.get("download_url") or "").strip()
    if direct:
        return direct
    parser=LinkParser(); parser.feed(page_html)
    for href,label in parser.links:
        if "download pdf" in re.sub(r"\s+"," ",label.lower()):
            candidate=urllib.parse.urljoin(final_page_url,html.unescape(href))
            if host_allowed(candidate): return candidate
    raise FileNotFoundError("No allow-listed Download PDF link found")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog",type=Path,default=ROOT/"catalog.csv")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--download",action="store_true")
    p.add_argument("--include-sharealike",action="store_true",help="Only after separate licence review")
    p.add_argument("--max-books",type=int,default=10)
    p.add_argument("--max-total-mb",type=int,default=1500)
    p.add_argument("--max-file-mb",type=int,default=250)
    p.add_argument("--delay-seconds",type=float,default=2)
    a=p.parse_args()
    if not a.download: print("DRY RUN: pass --download to fetch any files")
    if not 1<=a.max_books<=1000: p.error("--max-books must be 1..1000 per batch")
    if not 1<=a.max_total_mb<=100000: p.error("--max-total-mb must be 1..100000")
    with a.catalog.open(encoding="utf-8-sig",newline="") as f: records=list(csv.DictReader(f))
    chosen=[]
    for r in records:
        ok=(r["rights_status"]=="approved" and r["license"].upper() in {"CC BY 4.0","CC0","CC0 1.0"})
        if a.include_sharealike and r["rights_status"]=="conditional_sharealike" and r["license"].upper()=="CC BY-SA 4.0": ok=True
        if ok: chosen.append(r)
    chosen=chosen[:a.max_books]
    print(f"Catalogue rows: {len(records)} | selected this batch: {len(chosen)}")
    for r in chosen: print(f'{r["record_id"]}: {r["title"]} [{r["license"]}]')
    if not a.download: return 0
    OUT.mkdir(parents=True,exist_ok=True); total=0; success=[]; errors=[]
    total_cap=a.max_total_mb*1024*1024; file_cap=min(a.max_file_mb*1024*1024,MAX_FILE_BYTES)
    for i,r in enumerate(chosen):
        try:
            page,_,page_url=fetch(r["source_url"],MAX_PAGE_BYTES)
            page_html=page.decode("utf-8",errors="replace")
            pdf_url=resolve_pdf(r,page_html,page_url)
            if not host_allowed(pdf_url): raise PermissionError("Download host is not allow-listed")
            body,ctype,final_url=fetch(pdf_url,file_cap)
            if not body.startswith(b"%PDF-"): raise ValueError(f"Not a PDF (content-type={ctype})")
            if total+len(body)>total_cap: raise ValueError("Batch size cap reached")
            name=re.sub(r"[^A-Za-z0-9._-]+","_",r["title"]).strip("._")[:90]
            filename=f'{r["record_id"]}_{name}.pdf'; (OUT/filename).write_bytes(body)
            success.append({**r,"download_url_final":final_url,"file":f"downloads/{filename}",
                "file_size_bytes":len(body),"sha256":hashlib.sha256(body).hexdigest(),
                "retrieved_at_utc":datetime.now(timezone.utc).isoformat(),"content_type":ctype})
            total+=len(body); print("DOWNLOADED",filename,len(body))
        except Exception as e:
            errors.append({"record_id":r["record_id"],"title":r["title"],"error":str(e)})
            print("SKIPPED",r["record_id"],str(e),file=sys.stderr)
        if i+1<len(chosen): time.sleep(max(0,a.delay_seconds))
    manifest={"corpus":"Medha Deep-Tech Book Corpus","version":"0.1.0","books_downloaded":len(success),
        "total_bytes":total,"retrieved_at_utc":datetime.now(timezone.utc).isoformat(),
        "rights_policy":"CC BY 4.0 / CC0 by default; CC BY-SA only after separate review",
        "books":success,"errors":errors}
    mp=OUT/"manifest.json"; mp.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    DIST.mkdir(parents=True,exist_ok=True); stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    zp=DIST/f"medha_deeptech_books_{stamp}.zip"
    with zipfile.ZipFile(zp,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.write(a.catalog,"catalog.csv"); z.write(mp,"manifest.json")
        for item in success: z.write(ROOT/item["file"],item["file"])
        z.write(ROOT/"LICENSE_POLICY.md","LICENSE_POLICY.md")
    print(f"Downloaded {len(success)} books; errors {len(errors)}; {total:,} bytes; ZIP={zp}")
    return 0 if success else 2

if __name__=="__main__": raise SystemExit(main())
