"""Provenance / anti-fabrication checks for `carpets.wiki/v2` bundles (`T-013`).

Rules (see `ops/VISION.md` §6 and `AGENTS.md`):
  1. Every attribution to a `book` / `paper` / `archive` source cites a page,
     table, plate or inventory (`page_or_inv`). No page -> not a citation.
  2. Every attribution to a `museum_catalog` / `website` / `auction` source carries
     the record URL or inventory number in `page_or_inv`.
  3. A `published` carpet needs at least one attribution with status `verified`.
     Scripts never set `verified`; only an editor does (enforced by review, see `/do`).
  4. Publishable media must have an explicit open license (no defaults).
  5. One physical object = one card: no duplicate (institution, inventory) or media URL.
  6. Motifs whose primary source is `publishable: false` must be listed in
     `bundle["publication_blocked"]["motifs"]`, unless the source is
     `derived_publishable: true` (own redrawn vector with citation, decision 2026-12-02):
     then the motif must have its own `svg_path` and a page/table reference.
  7. `en` text never contains Cyrillic.
"""
from __future__ import annotations

import re
from urllib.parse import urlsplit
from typing import Any, Dict, Iterable, List

_CYR = re.compile(r"[Ѐ-ӿ]")
OPEN_LICENSES = {
    "cc0", "public domain", "cc by 4.0", "cc by-sa 4.0", "cc by 3.0", "cc by-sa 3.0",
    "cc by 2.5", "cc by 2.5 nl", "cc by-sa 2.5", "cc by-sa 2.0", "cc by 2.0", "fal",
}
_PAGE_REQUIRED = {"book", "paper", "archive"}
_RECORD_REQUIRED = {"museum_catalog", "website", "auction"}


def _en_fields(ent: Dict[str, Any]) -> Iterable[tuple]:
    for key in ("title", "names", "description"):
        v = ent.get(key)
        if isinstance(v, dict):
            yield key, v.get("en") or ""
    for i, a in enumerate(ent.get("attributions") or []):
        for key in ("interpretation", "region_label"):
            v = a.get(key)
            if isinstance(v, dict):
                yield f"attributions[{i}].{key}", v.get("en") or ""


def media_license(raw: str) -> str:
    """Studio stores a license optionally followed by a middle dot and credit."""
    text = str(raw or "").strip().lower()
    if re.search(r"не публиковать|только анализ|closed|restricted|all rights reserved|noncommercial|cc by-nc", text):
        return ""
    license_id = text.partition(" · ")[0].strip()
    return license_id if license_id in OPEN_LICENSES else ""


def catalog_source(url: str) -> str:
    try:
        u = urlsplit(url or "")
    except ValueError:
        return ""
    if u.scheme not in ("http", "https") or not u.path.strip("/"):
        return ""
    if u.hostname == "commons.wikimedia.org":
        return "src:crawler_wikimedia" if re.match(r"^/wiki/File:.+", u.path) else ""
    return {"www.metmuseum.org": "src:met_open_access",
            "www.artic.edu": "src:aic_open_access",
            "clevelandart.org": "src:cleveland_open_access",
            "www.clevelandart.org": "src:cleveland_open_access"}.get(u.hostname, "")


def check_bundle(bundle: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    sources = {s["id"]: s for s in bundle.get("sources") or [] if isinstance(s, dict) and s.get("id")}
    blocked = set((bundle.get("publication_blocked") or {}).get("motifs") or [])

    def check_attrs(ent: Dict[str, Any]) -> None:
        for i, a in enumerate(ent.get("attributions") or []):
            src = sources.get(a.get("source_id"))
            if not src:
                errors.append(f"{ent['id']}: attributions[{i}] unknown source {a.get('source_id')}")
                continue
            stype = src.get("source_type")
            ref = (a.get("page_or_inv") or "").strip()
            if stype in _PAGE_REQUIRED and not ref:
                errors.append(f"{ent['id']}: attributions[{i}] cites {src['id']} without page/table/plate")
            if stype in _RECORD_REQUIRED and not ref:
                errors.append(f"{ent['id']}: attributions[{i}] cites {src['id']} without record URL/inventory")

    seen_inv: Dict[tuple, str] = {}
    seen_url: Dict[str, str] = {}
    for c in bundle.get("carpets") or []:
        check_attrs(c)
        if bundle.get("entity_type") == "showcase_export":
            if _CYR.search((c.get("title") or {}).get("az") or ""):
                errors.append(f"{c['id']}: Cyrillic in title.az")
            for attr in c.get("attributions", []):
                expected = catalog_source(attr.get("page_or_inv"))
                if expected and attr.get("source_id") != expected:
                    errors.append(f"{c['id']}: catalog reference mismatches source")
            if c.get("status") == "published":
                if not (c.get("title") or {}).get("az"):
                    errors.append(f"{c['id']}: missing AZ title")
                if c["id"] in (bundle.get("publication_blocked") or {}).get("carpets", []):
                    errors.append(f"{c['id']}: unresolved editorial review")
        if c.get("status") == "published" and not any(
            a.get("status") == "verified" for a in c.get("attributions") or []
        ):
            errors.append(f"{c['id']}: published without an editor-verified attribution")
        phys = c.get("physical") or {}
        inv = ((phys.get("holding_institution") or "").strip().lower(), (phys.get("inventory_number") or "").strip().lower())
        if all(inv):
            if inv in seen_inv:
                errors.append(f"{c['id']}: duplicate of {seen_inv[inv]} (same institution + inventory)")
            seen_inv[inv] = c["id"]
        for m in phys.get("media") or []:
            url = (m.get("url") or "").strip()
            is_derived_rec = bool(m.get("derived_reconstruction"))
            if is_derived_rec:
                if not (m.get("svg_path") or m.get("asset_path")):
                    errors.append(f"{c['id']}: derived_reconstruction media requires own svg_path or asset_path")
                if url and m.get("publishable"):
                    errors.append(f"{c['id']}: derived_reconstruction media must not republish external photo url")
                continue
            if url:
                if url in seen_url:
                    errors.append(f"{c['id']}: duplicate media URL with {seen_url[url]}")
                seen_url[url] = c["id"]
            if m.get("publishable") and (m.get("license") or "").strip().lower() not in OPEN_LICENSES:
                errors.append(f"{c['id']}: publishable media without explicit open license ({m.get('license')!r})")
        for field, text in _en_fields(c):
            if _CYR.search(text):
                errors.append(f"{c['id']}: Cyrillic in {field}.en")

    for m in bundle.get("motifs") or []:
        check_attrs(m)
        attrs = m.get("attributions") or []
        primary = next((a for a in attrs if a.get("is_primary")), attrs[0] if attrs else None)
        if primary:
            src = sources.get(primary.get("source_id")) or {}
            if src.get("publishable") is False and m["id"] not in blocked:
                if src.get("derived_publishable") is True:
                    if not m.get("svg_path"):
                        errors.append(f"{m['id']}: derived-only source {src.get('id')} needs own redrawn svg_path")
                else:
                    errors.append(f"{m['id']}: primary source {src.get('id')} is not publishable; list it in publication_blocked")
        for field, text in _en_fields(m):
            if _CYR.search(text):
                errors.append(f"{m['id']}: Cyrillic in {field}.en")
    return errors
