"""T-012 prep: static audit of the generated public pages. Usage: python3 -m cps.public_pages build /tmp/site && python3 cps/tools/audit_public_pages.py /tmp/site
Checks: lang, title/description, one canonical, hreflang reciprocity, h1, alt, JSON-LD, og:title, duplicate titles, broken canonical/hreflang targets."""
import re,sys,json,html
from pathlib import Path
from html.parser import HTMLParser
root=Path(sys.argv[1]); pages={}
class P(HTMLParser):
    def __init__(s): super().__init__(); s._t=None; s._ld=False; s.d={"links":[],"imgs":[],"h":[],"ld":[],"meta":{},"alts":[],"title":"","lang":None,"buf":""}
    def handle_starttag(s,t,a):
        a=dict(a)
        if t=="html": s.d["lang"]=a.get("lang")
        if t=="link": s.d["links"].append(a)
        if t=="meta": s.d["meta"][a.get("name") or a.get("property") or ""]=a.get("content")
        if t=="img": s.d["imgs"].append(a)
        if t in("h1","h2","h3"): s._t=t; s.d["buf"]=""
        if t=="title": s._t="title"; s.d["buf"]=""
        if t=="script" and a.get("type")=="application/ld+json": s._ld=True; s.d["buf"]=""
    def handle_data(s,x):
        if s._t or s._ld: s.d["buf"]+=x
    def handle_endtag(s,t):
        if t=="script" and s._ld: s.d["ld"].append(s.d["buf"]); s._ld=False
        if s._t==t or (t in("h1","h2","h3") and s._t in("h1","h2","h3")):
            if s._t=="title": s.d["title"]=s.d["buf"].strip()
            else: s.d["h"].append((s._t,s.d["buf"].strip()))
            s._t=None
issues=[]; allp=sorted(root.rglob("*.html"))
for f in allp:
    rel=str(f.relative_to(root)); p=P(); p.feed(f.read_text(encoding="utf-8")); d=p.d; pages[rel]=d
    def bad(m): issues.append((rel,m))
    if not d["lang"]: bad("no <html lang>")
    if not d["title"] or len(d["title"])>70: bad(f"title len {len(d['title'])}")
    if not d["meta"].get("description"): bad("no meta description")
    elif len(d["meta"]["description"])>170: bad(f"description long {len(d['meta']['description'])}")
    can=[l for l in d["links"] if l.get("rel")=="canonical"]
    if len(can)!=1: bad(f"canonical count {len(can)}")
    alts={l.get("hreflang") for l in d["links"] if l.get("rel")=="alternate"}
    if not {"az","en","ru","x-default"}<=alts and "index" not in rel: bad(f"hreflang {sorted(a for a in alts if a)}")
    h1=[h for h in d["h"] if h[0]=="h1"]
    if len(h1)!=1: bad(f"h1 count {len(h1)}")
    for im in d["imgs"]:
        if not im.get("alt"): bad(f"img no alt {im.get('src','')[:50]}")
    for j in d["ld"]:
        try: json.loads(j)
        except Exception as e: bad("bad JSON-LD")
    if "og:title" not in d["meta"]: bad("no og:title")
    rb=d["meta"].get("robots","")
    d["robots"]=rb
print("pages",len(allp)); 
from collections import Counter
c=Counter(m.split(" ")[0]+" "+m.split(" ")[1] if " " in m else m for _,m in issues); print(c.most_common(12))
for r,m in issues[:25]: print(r,"|",m)
# canonical/hreflang target existence + reciprocity

from urllib.parse import urlparse
def tgt(u):
    pth=urlparse(u).path.strip("/")
    return (pth+"/index.html") if pth else "index.html"
exist={str(f.relative_to(root)) for f in allp} | {"index.html"}  # "/" is the landing page, deployed separately
miss=[];nonrecip=[]
for rel,d in pages.items():
    for l in d["links"]:
        if l.get("rel") in("canonical","alternate") and l.get("href","").startswith("http"):
            t=tgt(l["href"])
            if t not in exist: miss.append((rel,l.get("rel"),l.get("hreflang"),t))
            elif l.get("rel")=="alternate" and t in pages:
                back=[x.get("href") for x in pages[t]["links"] if x.get("rel")=="alternate" and x.get("hreflang") in (pages[rel]["lang"],)]
                if not any(tgt(b or "")==rel for b in back): nonrecip.append((rel,t))
print("missing targets",len(miss),miss[:6]); print("non-reciprocal hreflang",len(nonrecip),nonrecip[:4])
rob=Counter(d["robots"] for d in pages.values()); print("robots",dict(rob))
tit=Counter(d["title"] for d in pages.values()); print("dup titles",[(t,n) for t,n in tit.items() if n>1][:5])
desc=Counter(d["meta"].get("description") for d in pages.values()); print("dup desc",sum(1 for n in desc.values() if n>1))
print("canonical host",Counter(urlparse(next((l["href"] for l in d["links"] if l.get("rel")=="canonical"),"")).netloc for d in pages.values()))

