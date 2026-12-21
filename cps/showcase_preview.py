"""Read-only editorial preview. A media match is never a school attribution."""
import json
import re
from collections import Counter
from pathlib import Path

from cps.provenance_check import OPEN_LICENSES

LANGS = ("az", "en", "ru")


def candidates(bundle, rows, selected):
    """Explicit shortlist only, unique exact photo URL in both datasets."""
    cards = bundle["carpets"]
    counts = Counter(m.get("url") for c in cards for m in c["physical"]["media"])
    targets = Counter(r["url"] for r in rows)
    by_url = {r["url"]: r for r in rows}
    result = {}
    for c in cards:
        if c["rid"] not in selected or c["status"] != "review" or c["publish_mode"] != "open_photo":
            continue
        media = c["physical"]["media"]
        if len(media) != 1 or media[0].get("kind") != "photo":
            continue
        m = media[0]
        url = m.get("url")
        if not url or counts[url] != 1 or targets[url] != 1 or m.get("publishable") is not True:
            continue
        r = by_url[url]
        lic = (r["license"] or "").strip().lower()
        if r["status"] != "review" or lic not in OPEN_LICENSES or lic != m.get("license"):
            continue
        desc = c.get("description") or {}
        if not all(isinstance(desc.get(k), str) and desc[k].strip() for k in LANGS):
            continue
        if re.search("[Ѐ-ӿ]", desc["az"] + desc["en"]):
            continue
        result[r["id"]] = (url, dict(desc))
    return result


def load_preview(db, selection):
    if not selection:
        return {}
    path = Path(__file__).resolve().parents[1] / "data/showcase_public_v2.json"
    with db.connect() as conn:
        rows = conn.execute("SELECT id,url,status,license FROM carpets").fetchall()
    return candidates(json.loads(path.read_text(encoding="utf8")), rows,
                      {s.strip() for s in selection.split(",")})
