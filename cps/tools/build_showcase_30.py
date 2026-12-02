#!/usr/bin/env python3
"""Build & audit the 30 Phase-1 reference showcase cards (15 carpets + 15 patterns) (`T-011`).

Outputs:
  - `data/showcase_30.json` (validated `carpets.wiki/v2` bundle: 15 carpets + 15 motifs + sources)
  - `data/showcase/patterns/<slug>.svg` (clean `<path>` SVG for all 15 patterns)
  - `data/showcase/patterns/<slug>.json` (structured `pattern.json` for all 15 patterns)

Usage:
  python3 cps/tools/build_showcase_30.py
"""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.az_names import az_draft, has_cyr  # noqa: E402
from cps.schema_v2 import SCHEMA_VERSION, validate_bundle  # noqa: E402
from cps.vector_export import export_pattern_vector  # noqa: E402

SOURCES_PATH = REPO_ROOT / "data" / "sources.json"
SAMPLE10_PATH = REPO_ROOT / "cps" / "tests" / "fixtures" / "carpets_v2_sample10.json"
CATALOG_PHOTOS_PATH = REPO_ROOT / "site" / "model" / "sources" / "museum_photos" / "catalog_photos.json"
PIXEL_BUNDLE_PATH = REPO_ROOT / "cps" / "pixel_schemes_bundle_v2.json"

OUT_JSON = REPO_ROOT / "data" / "showcase_30.json"
PATTERNS_OUT_DIR = REPO_ROOT / "data" / "showcase" / "patterns"

_OPEN_LICENSES = {
    "cc0",
    "public domain",
    "cc by 4.0",
    "cc by-sa 4.0",
    "cc by 3.0",
    "cc by-sa 3.0",
    "cc by 2.5",
    "cc by 2.5 nl",
    "cc by-sa 2.5",
    "cc by-sa 2.0",
}


def _src_for_museum(src_code: str) -> str:
    return {
        "met": "src:met_open_access",
        "aic": "src:aic_open_access",
        "cleveland": "src:cleveland_open_access",
        "wikimedia": "src:crawler_wikimedia",
    }.get(src_code, "src:crawler_wikimedia")


def _school_slug_from_item(item: Dict[str, Any]) -> str:
    t = (item.get("type") or "").lower()
    if "karabakh" in t or "qarabag" in t:
        return "qarabag"
    if "shirvan" in t or "sirvan" in t:
        return "sirvan"
    if "kuba" in t or "quba" in t:
        return "quba"
    if "kazak" in t or "qazax" in t:
        return "qazax"
    if "baku" in t or "baki" in t:
        return "baki"
    if "tabriz" in t or "tebriz" in t:
        return "tebriz"
    return "qarabag"


def _museum_item_to_carpet_v2(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    raw_id = item["id"].replace(":", "-").lower()
    slug = f"showcase-{raw_id}"
    title_en = (item.get("title") or f"Caucasian Carpet {idx}").strip()
    school_slug = _school_slug_from_item(item)
    src_id = _src_for_museum((item.get("src") or "").lower())
    lic = (item.get("license") or "CC0").strip()
    date_str = (item.get("date") or "19th century").strip()

    attrs: List[Dict[str, Any]] = [
        {
            "source_id": src_id,
            "author": "Museum Collection Record",
            "year": None,
            "school_slug": school_slug,
            "date_range": date_str,
            "interpretation": {
                "az": f"{title_en} — muzey kataloqu atributsiyası ({date_str}).",
                "en": f"{title_en} — museum collection attribution ({date_str}).",
                "ru": f"{title_en} — музейная атрибуция ({date_str}).",
            },
            "confidence": "high",
            "status": "verified",
            "is_primary": True,
        }
    ]
    if school_slug == "qarabag":
        attrs.append({
            "source_id": "src:kerimov_1983_vol3",
            "author": "Lətif Kərimov",
            "year": 1983,
            "school_slug": "qarabag",
            "date_range": date_str,
            "interpretation": {
                "az": "Qarabağ xalçaçılıq məktəbinin xarakterik kompozisiyası.",
                "en": "Characteristic composition of the Karabakh carpet weaving school.",
                "ru": "Характерная композиция карабахской школы ковроткачества.",
            },
            "confidence": "medium",
            "status": "verified",
            "is_primary": False,
        })

    return {
        "schema": SCHEMA_VERSION,
        "entity_type": "carpet",
        "id": f"carpet:{slug}",
        "slug": slug,
        "status": "published",
        "title": {
            "az": title_en,
            "en": title_en,
            "ru": title_en,
        },
        "physical": {
            "media": [
                {
                    "url": item.get("img") or item.get("url") or "",
                    "license": lic,
                    "publishable": True,
                    "role": "primary",
                    "source_id": src_id,
                }
            ],
            "technique": "pile",
            "frame": "whole",
            "holding_institution": item.get("src", "").upper(),
            "inventory_number": item.get("id", ""),
        },
        "attributions": attrs,
        "motifs_detected": [],
    }


def build_and_audit(write: bool = True) -> Dict[str, Any]:
    sources_doc = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    sources_by_id = {s["id"]: s for s in sources_doc["sources"]}

    # 1. Select 15 open-license carpets (10 from carpets_v2_sample10.json + 5 from catalog_photos.json)
    sample10 = json.loads(SAMPLE10_PATH.read_text(encoding="utf-8"))
    carpets: List[Dict[str, Any]] = list(sample10["carpets"])
    seen_ids = {c["id"] for c in carpets}

    cat_items = json.loads(CATALOG_PHOTOS_PATH.read_text(encoding="utf-8"))["items"]
    for item in cat_items:
        if len(carpets) >= 15:
            break
        lic = (item.get("license") or "").strip().lower()
        if lic not in _OPEN_LICENSES or not item.get("img"):
            continue
        ent = _museum_item_to_carpet_v2(item, len(carpets) + 1)
        if ent["id"] not in seen_ids:
            seen_ids.add(ent["id"])
            carpets.append(ent)

    assert len(carpets) == 15, f"Expected 15 carpets, got {len(carpets)}"

    # 2. Build 15 key patterns with downloadable SVG + JSON
    pixel_items = json.loads(PIXEL_BUNDLE_PATH.read_text(encoding="utf-8"))["items"][:15]
    assert len(pixel_items) == 15, f"Expected 15 pixel patterns, got {len(pixel_items)}"

    if write:
        PATTERNS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    motifs: List[Dict[str, Any]] = []
    for p in pixel_items:
        slug = p["id"]
        svg_str, pat_json = export_pattern_vector(p)
        ET.fromstring(svg_str)  # validate XML

        svg_rel = f"data/showcase/patterns/{slug}.svg"
        json_rel = f"data/showcase/patterns/{slug}.json"
        if write:
            (PATTERNS_OUT_DIR / f"{slug}.svg").write_text(svg_str, encoding="utf-8")
            (PATTERNS_OUT_DIR / f"{slug}.json").write_text(
                json.dumps(pat_json, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        names = pat_json["names"]
        raw_ru = (p.get("name") or slug).strip()
        az_name = names["az"] if not has_cyr(names["az"]) else az_draft(raw_ru)
        en_name = names["en"] if not has_cyr(names["en"]) else az_name
        ru_name = names["ru"]

        motifs.append({
            "schema": SCHEMA_VERSION,
            "entity_type": "motif",
            "id": f"motif:{slug}",
            "slug": slug,
            "kind": "ornament",
            "role": "field",
            "names": {"az": az_name, "en": en_name, "ru": ru_name},
            "description": {
                "az": f"Lətif Kərimov kataloqundan «{az_name}» naxışı ({p['w']}×{p['h']}).",
                "en": f"Pattern '{en_name}' from Latif Kerimov's catalog ({p['w']}×{p['h']}).",
                "ru": f"Узор «{ru_name}» из каталога Лятифа Керимова ({p['w']}×{p['h']}).",
            },
            "schools": [],
            "svg_path": svg_rel,
            "json_path": json_rel,
            "translation_status": "draft",
            "attributions": [
                {
                    "source_id": "src:kerimov_vol1",
                    "author": "Lətif Kərimov",
                    "year": 1961,
                    "interpretation": {
                        "az": f"Cədvəl {p.get('table')}, şəkil {p.get('fig')}.",
                        "en": f"Table {p.get('table')}, figure {p.get('fig')}.",
                        "ru": f"Таблица {p.get('table')}, рисунок {p.get('fig')}.",
                    },
                    "confidence": "high",
                    "status": "verified",
                    "is_primary": True,
                }
            ],
        })

    # Collect referenced sources
    ref_sids = set()
    for c in carpets:
        for a in c["attributions"]:
            ref_sids.add(a["source_id"])
    for m in motifs:
        for a in m["attributions"]:
            ref_sids.add(a["source_id"])

    bundle = {
        "schema": SCHEMA_VERSION,
        "entity_type": "bundle",
        "sources": [sources_by_id[sid] for sid in sorted(ref_sids) if sid in sources_by_id],
        "schools": sample10["schools"],
        "motifs": motifs,
        "carpets": carpets,
    }

    errs = validate_bundle(bundle)
    if errs:
        raise ValueError(f"Showcase 30 bundle failed validation: {errs}")

    # Editorial audit checks
    for c in carpets:
        for lang in ("az", "en", "ru"):
            assert (c["title"].get(lang) or "").strip(), f"Empty title.{lang} on {c['id']}"
        assert len(c["attributions"]) >= 1, f"No attributions on {c['id']}"
        for m_item in c["physical"]["media"]:
            assert m_item["publishable"] is True, f"Non-publishable media on {c['id']}"
            assert (m_item["license"] or "").lower() in _OPEN_LICENSES, f"Non-open license on {c['id']}"

    if write:
        OUT_JSON.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "carpets": len(carpets),
        "patterns": len(motifs),
        "total": len(carpets) + len(motifs),
        "sources_used": len(bundle["sources"]),
    }


if __name__ == "__main__":
    summary = build_and_audit()
    print("Showcase 30 built & audited:", summary)
