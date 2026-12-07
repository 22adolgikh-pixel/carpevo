#!/usr/bin/env python3
"""Catalog Gap Enricher for CARPETS.WIKI.

Inspects existing catalog entries (`site/model/sources/museum_photos/catalog_photos.json`),
finds missing metadata (`dims`, `place`, `date`, `century`, `type`/school, `concept`/composition),
and enriches them via:
  1. Zero-cost Museum / Wikimedia API lookups (AIC, V&A, Cleveland, Wikimedia Commons).
  2. Optional open-web search (DuckDuckGo HTML) for provenance/dimensions by title & museum ID.
  3. Staging a visual-QA queue (`staging/enrichment/needs_visual_qa.json`) so images of
     unclassified rugs can be enriched by Colab Qwen2.5-VL or Gemini Flash.

Strictly read-only on `site/model/` and never writes to production API endpoints.
Outputs proposals to `staging/enrichment/enriched_catalog.json`.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from cps.tools.crawler.common import (
    REPO_ROOT,
    STAGING_DIR,
    atomic_write_json,
    polite_sleep,
    strip_html,
    utc_now_iso,
)
from cps.tools.crawler.harvester import OpenWebSearchHarvester, make_session, request_with_retry

LOGGER = logging.getLogger("carpets.enricher")

DEFAULT_CATALOG_PATH = REPO_ROOT / "site" / "model" / "sources" / "museum_photos" / "catalog_photos.json"


def _enrich_aic(session, raw_id: str, delay: float) -> Dict[str, Any]:
    oid = raw_id.split(":", 1)[-1]
    resp = request_with_retry(
        session,
        f"https://api.artic.edu/api/v1/artworks/{oid}",
        params={"fields": "id,title,date_display,place_of_origin,dimensions,medium_display,provenance_text"},
        timeout=20,
    )
    polite_sleep(delay)
    if resp is None:
        return {}
    try:
        d = resp.json().get("data") or {}
    except ValueError:
        return {}
    out: Dict[str, Any] = {}
    if d.get("dimensions"):
        out["dims"] = strip_html(d["dimensions"])
    if d.get("place_of_origin"):
        out["place"] = strip_html(d["place_of_origin"])
    if d.get("date_display"):
        out["date"] = strip_html(d["date_display"])
    if d.get("medium_display"):
        out["technique_raw"] = strip_html(d["medium_display"])
    if d.get("provenance_text"):
        out["provenance"] = strip_html(d["provenance_text"])[:500]
    return out


def _enrich_vam(session, raw_id: str, delay: float) -> Dict[str, Any]:
    sys_num = raw_id.split(":", 1)[-1]
    resp = request_with_retry(session, f"https://api.vam.ac.uk/v2/object/{sys_num}", timeout=20)
    polite_sleep(delay)
    if resp is None:
        return {}
    try:
        rec = resp.json().get("record") or {}
    except ValueError:
        return {}
    out: Dict[str, Any] = {}
    if rec.get("dimensionsNote"):
        out["dims"] = strip_html(rec["dimensionsNote"])
    places = [p.get("text") for p in (rec.get("placesOfOrigin") or []) if isinstance(p, dict) and p.get("text")]
    if places:
        out["place"] = ", ".join(places)
    if rec.get("materialsAndTechniques"):
        out["technique_raw"] = strip_html(rec["materialsAndTechniques"])
    if rec.get("summaryDescription"):
        out["description"] = strip_html(rec["summaryDescription"])[:500]
    return out


def _enrich_wikimedia(session, url: str, delay: float) -> Dict[str, Any]:
    m = re.search(r"(File:[^#?]+)", urllib.parse.unquote(url or ""))
    if not m:
        return {}
    title = m.group(1).replace("_", " ")
    resp = request_with_retry(
        session,
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "titles": title,
            "prop": "imageinfo|categories",
            "iiprop": "extmetadata",
            "cllimit": "30",
        },
        timeout=20,
    )
    polite_sleep(delay)
    if resp is None:
        return {}
    try:
        pages = (resp.json().get("query") or {}).get("pages") or []
    except ValueError:
        return {}
    if not pages:
        return {}
    page = pages[0]
    ext = ((page.get("imageinfo") or [{}])[0]).get("extmetadata") or {}

    def _m(k: str) -> str:
        return strip_html((ext.get(k) or {}).get("value") or "")

    out: Dict[str, Any] = {}
    desc = _m("ImageDescription")
    if _m("Dimensions"):
        out["dims"] = _m("Dimensions")
    elif desc:
        dm = re.search(r"\b\d+(?:[.,]\d+)?\s*[x×]\s*\d+(?:[.,]\d+)?\s*(?:cm|mm|m|in|ft)\b", desc, flags=re.IGNORECASE)
        if dm:
            out["dims"] = dm.group(0)
    if _m("DateTimeOriginal"):
        out["date"] = _m("DateTimeOriginal")
    if desc:
        out["description"] = desc[:500]
    cats = [(c.get("title") or "").replace("Category:", "") for c in (page.get("categories") or []) if c.get("title")]
    if cats:
        out["wiki_categories"] = cats
    return out


def run_enricher(
    *,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    staging_dir: Path = STAGING_DIR,
    limit: int = 25,
    use_web_search: bool = False,
    delay: float = 0.6,
) -> Dict[str, Any]:
    items = json.loads(catalog_path.read_text(encoding="utf-8")).get("items") or []
    out_dir = Path(staging_dir) / "enrichment"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prioritize Azerbaijani / school-tagged items with missing dims/place/concept/type
    def _gap_score(it: Dict[str, Any]) -> Tuple[int, int]:
        is_az = 0 if (it.get("type") in ("guba", "shirvan", "baku", "ganja", "gazakh", "karabakh", "tabriz", "nakhchivan")) else 1
        gaps = sum(1 for f in ("dims", "place", "concept", "type", "date") if not it.get(f))
        return (is_az, -gaps)

    candidates = [
        it for it in items if any(not it.get(f) for f in ("dims", "place", "concept", "type", "century"))
    ]
    candidates.sort(key=_gap_score)
    batch = candidates[:limit]

    session = make_session()
    web_harv = OpenWebSearchHarvester(session, delay=max(delay, 1.5)) if use_web_search else None

    enriched: List[Dict[str, Any]] = []
    needs_visual_qa: List[Dict[str, Any]] = []
    fields_filled_total = 0

    for idx, it in enumerate(batch, start=1):
        rid = it.get("id") or ""
        src = (it.get("src") or "").lower()
        LOGGER.info("[%d/%d] Enriching %s (%s)", idx, len(batch), rid, (it.get("title") or "")[:50])

        found: Dict[str, Any] = {}
        if src == "aic" or rid.startswith("aic:"):
            found = _enrich_aic(session, rid, delay)
        elif src == "vam" or rid.startswith("vam:"):
            found = _enrich_vam(session, rid, delay)
        elif src == "wikimedia" or "wikimedia.org" in (it.get("url") or ""):
            found = _enrich_wikimedia(session, it.get("url") or "", delay)

        proposed: Dict[str, Any] = {}
        for k in ("dims", "place", "date"):
            if not it.get(k) and found.get(k):
                proposed[k] = found[k]
                fields_filled_total += 1
        for extra_k in ("technique_raw", "provenance", "description", "wiki_categories"):
            if found.get(extra_k):
                proposed[extra_k] = found[extra_k]

        if web_harv and (not it.get("place") or not it.get("dims")) and it.get("title"):
            q = f'"{it["title"]}" {it.get("src", "")} carpet dimensions'
            urls = web_harv._ddg_search(q)[:3]
            if urls:
                proposed["web_references"] = urls

        missing_after = [f for f in ("type", "concept", "century", "place", "dims") if not (it.get(f) or proposed.get(f))]
        entry = {
            "id": rid,
            "title": it.get("title") or "",
            "url": it.get("url") or "",
            "img": it.get("img") or "",
            "existing": {f: it.get(f) for f in ("date", "century", "place", "dims", "type", "group", "concept")},
            "proposed": proposed,
            "still_missing": missing_after,
            "enriched_at": utc_now_iso(),
        }
        enriched.append(entry)
        if any(f in missing_after for f in ("type", "concept", "century")) and it.get("img"):
            needs_visual_qa.append(entry)

    out_path = out_dir / "enriched_catalog.json"
    qa_path = out_dir / "needs_visual_qa.json"
    atomic_write_json(out_path, {"updated_at": utc_now_iso(), "count": len(enriched), "items": enriched})
    atomic_write_json(qa_path, {"updated_at": utc_now_iso(), "count": len(needs_visual_qa), "items": needs_visual_qa})

    return {
        "catalog_total": len(items),
        "processed": len(batch),
        "fields_filled_from_apis": fields_filled_total,
        "needs_visual_qa_count": len(needs_visual_qa),
        "enriched_path": str(out_path),
        "visual_qa_path": str(qa_path),
        "sample": enriched[:5],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="CARPETS.WIKI Catalog Gap Enricher")
    p.add_argument("--limit", type=int, default=25, help="Max catalog items to enrich.")
    p.add_argument("--web-search", action="store_true", help="Also run DuckDuckGo open-web search for missing facts.")
    p.add_argument("--delay", type=float, default=0.6, help="Delay between API requests (sec).")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    summary = run_enricher(limit=args.limit, use_web_search=args.web_search, delay=args.delay)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
