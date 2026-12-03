#!/usr/bin/env python3
"""Build the Phase-1 reference showcase (15 carpets + 15 patterns) (`T-011`, rebuilt under `T-013`).

Honesty rules (ops/VISION.md §6):
  * Carpets come only from museum open-access records (Met / AIC / Cleveland) in
    `catalog_photos.json`. Every field is copied from the record: no default dates,
    no default licenses, no default school.
  * The only attribution added is the museum's own record (with its URL in
    `page_or_inv`). Book attributions (Kerimov etc.) are added only by an editor
    with a page/table number, never by this script.
  * The script never sets status `verified`. Carpets are `review`, attributions
    `hypothesis`, until an editor checks them against the source.
  * Kerimov's book is `publishable: false` (no rights; decision 2026-12-02, `T-015`):
    scans and photos are never published. Our own redrawn vector SVGs of his
    schemes are published with a citation (volume, table, figure) embedded in
    the SVG `<desc>`/metadata, because the source is `derived_publishable: true`.

Outputs:
  - `data/showcase_30.json`
  - `data/showcase/patterns/<slug>.svg|.json`

Usage:
  python3 cps/tools/build_showcase_30.py
"""
from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.provenance_check import OPEN_LICENSES, check_bundle  # noqa: E402
from cps.schema_v2 import SCHEMA_VERSION, validate_bundle  # noqa: E402
from cps.vector_export import export_pattern_vector, resolve_names_with_status  # noqa: E402

SOURCES_PATH = REPO_ROOT / "data" / "sources.json"
SAMPLE10_PATH = REPO_ROOT / "cps" / "tests" / "fixtures" / "carpets_v2_sample10.json"
CATALOG_PHOTOS_PATH = REPO_ROOT / "site" / "model" / "sources" / "museum_photos" / "catalog_photos.json"
PIXEL_BUNDLE_PATH = REPO_ROOT / "cps" / "pixel_schemes_bundle_v2.json"

OUT_JSON = REPO_ROOT / "data" / "showcase_30.json"
PATTERNS_OUT_DIR = REPO_ROOT / "data" / "showcase" / "patterns"

N_CARPETS = 15
N_PATTERNS = 15
# T-029: pinned showcase patterns (stable URLs). The 14 survivors of the 2026-12-02 showcase after the
# Kerimov recheck + t14_f02 replacing t09_f04 (dropped from the studio export). Only Kerimov `tNN_fNN`
# schemes may carry the Kerimov credit — other bundle items (magazine crops etc.) are never picked.
SHOWCASE_PATTERN_IDS = [
    "t09_f01", "t09_f02", "t09_f03", "t09_f05", "t09_f06",
    "t10_f01", "t10_f02", "t10_f03", "t10_f05", "t10_f06", "t10_f07", "t10_f08", "t10_f09",
    "t14_f01", "t14_f02",
]
_KERIMOV_ID_RE = re.compile(r"^t\d+_f\d+$")

MUSEUMS = {
    "met": ("src:met_open_access", "The Metropolitan Museum of Art"),
    "aic": ("src:aic_open_access", "Art Institute of Chicago"),
    "cleveland": ("src:cleveland_open_access", "Cleveland Museum of Art"),
}

# Maps the catalog `type` (derived from the museum's own wording, see `name_seen`)
# to our school slug. Unknown -> None (never a default).
_SCHOOL_BY_TYPE = {
    "karabakh": "qarabag",
    "qarabag": "qarabag",
    "guba-shirvan": "quba_sirvan",
    "ganja-gazakh": "gence_qazax",
    "shirvan": "quba_sirvan",
    "kuba": "quba_sirvan",
    "quba": "quba_sirvan",
    "kazak": "gence_qazax",
    "qazax": "gence_qazax",
    "ganja": "gence_qazax",
    "gence": "gence_qazax",
}
_TECHNIQUES = {"pile", "kilim", "sumax", "palaz", "zili", "verni", "sedde", "cecim", "flatweave"}


def _school_slug(item: Dict[str, Any]) -> Optional[str]:
    return _SCHOOL_BY_TYPE.get((item.get("type") or "").strip().lower())


# T-027: draft az/ru titles composed from ops/GLOSSARY.md terms (item type + place).
# The museum's English title stays in `title.en` and, verbatim, in the attribution quote.
# Status `draft` until an az-native editor checks it (T-016). Order matters: first match wins.
_PLACE_RULES = [  # (token in museum title/place, az, ru adjective m., ru adjective f./n. stem)
    ("karabagh", "Qarabağ", "Карабахский"), ("karabakh", "Qarabağ", "Карабахский"),
    ("qarabagh", "Qarabağ", "Карабахский"),
    ("kuba", "Quba", "Кубинский"), ("shirvan", "Şirvan", "Ширванский"),
    ("kazak", "Qazax", "Казахский"), ("qazakh", "Qazax", "Казахский"),
]
_SCHOOL_FALLBACK = {"qarabag": ("Qarabağ", "Карабахский"), "quba_sirvan": ("Quba-Şirvan", "Губа-Ширванский"),
                    "gence_qazax": ("Gəncə-Qazax", "Гянджа-Газахский")}


def _ru_fem(adj: str) -> str:
    return adj[:-2] + "ая" if adj.endswith("ий") else adj


def _ru_neut(adj: str) -> str:
    return adj[:-2] + "ое" if adj.endswith("ий") else adj


def _draft_title(item: Dict[str, Any], school: Optional[str]) -> Optional[Dict[str, str]]:
    title = (item.get("title") or "").strip()
    hay = f"{title} {item.get('place') or ''}".lower()
    az_place, ru_adj = None, None
    for tok, az_p, ru_a in _PLACE_RULES:
        if tok in hay:
            az_place, ru_adj = az_p, ru_a
            break
    if az_place is None and school in _SCHOOL_FALLBACK:
        az_place, ru_adj = _SCHOOL_FALLBACK[school]
    if az_place is None and "caucas" in hay:
        az_place, ru_adj = "Qafqaz", "Кавказский"
    if az_place is None:
        return None
    t = title.lower()
    kind = (item.get("kind") or "").lower()
    if "prayer" in t:
        return {"az": f"{az_place} namazlığı", "ru": f"{ru_adj} намазлык"}
    if "kilim" in t:
        return {"az": f"{az_place} kilimi", "ru": f"{ru_adj} килим"}
    if "saddle" in t:
        return {"az": f"{az_place} yəhər örtüyü", "ru": f"{_ru_neut(ru_adj)} покрывало для седла"}
    if "bag" in t:
        return {"az": f"Kiçik {az_place} çantası", "ru": f"Малая {_ru_fem(ru_adj).lower()} сумка"}
    flat = kind == "flatweave"
    if "dragon" in t:
        return {"az": f"{az_place} əjdahalı {'xovsuz ' if flat else ''}xalçası",
                "ru": f"{ru_adj} {'безворсовый ' if flat else ''}ковёр с драконами"}
    if "star" in t:
        return {"az": f"Ulduzlu {az_place} xalçası", "ru": f"{ru_adj} ковёр со звёздами"}
    if "sewan" in t:
        return {"az": f"{az_place} xalçası «Sevan»", "ru": f"{ru_adj} ковёр «Севан»"}
    if "knotted" in t:
        return {"az": f"{az_place} xovlu xalçası", "ru": f"{ru_adj} ворсовый ковёр"}
    if "rug" in t or "carpet" in t:
        return {"az": f"{az_place} {'xovsuz ' if flat else ''}xalçası",
                "ru": f"{ru_adj} {'безворсовый ' if flat else ''}ковёр"}
    return None


def _museum_item_to_carpet_v2(item: Dict[str, Any]) -> Dict[str, Any]:
    src_code = item["src"]
    src_id, museum = MUSEUMS[src_code]
    inv = item["id"].split(":", 1)[-1]
    slug = f"{src_code}-{inv}".lower()
    title = item["title"].strip()
    date_str = item["date"].strip()
    place = (item.get("place") or "").strip()
    record = f"{title}, {date_str}" + (f", {place}" if place else "")

    attribution = {
        "source_id": src_id,
        "author": museum,
        "year": None,
        "page_or_inv": item["url"],
        "school_slug": _school_slug(item),
        "date_range": date_str,
        "interpretation": {
            "az": f"Muzey qeydi (orijinal mətn): «{record}».",
            "en": f"Museum record (original wording): “{record}”.",
            "ru": f"Музейная запись (исходный текст): «{record}».",
        },
        "confidence": item.get("conf") if item.get("conf") in ("high", "medium", "low") else "medium",
        "status": "hypothesis",
        "is_primary": True,
    }
    kind = (item.get("kind") or "").strip().lower()
    _dt = _draft_title(item, attribution["school_slug"])
    return {
        "schema": SCHEMA_VERSION,
        "entity_type": "carpet",
        "id": f"carpet:{slug}",
        "slug": slug.replace(".", "-"),
        "status": "review",
        "title": {"az": (_dt or {}).get("az", title), "en": title, "ru": (_dt or {}).get("ru", title)},
        "translation_status": "draft",
        "physical": {
            "media": [
                {
                    "url": item["img"],
                    "license": item["license"].strip(),
                    "credit": museum,
                    "publishable": True,
                    "role": "primary",
                    "source_id": src_id,
                }
            ],
            "technique": kind if kind in _TECHNIQUES else "unknown",
            "frame": "whole",
            "holding_institution": museum,
            "inventory_number": inv,
        },
        "attributions": [attribution],
        "motifs_detected": [],
    }


def _eligible(item: Dict[str, Any]) -> bool:
    return (
        item.get("src") in MUSEUMS
        and bool(item.get("img"))
        and bool(item.get("url"))
        and bool((item.get("title") or "").strip())
        and bool((item.get("date") or "").strip())
        and (item.get("license") or "").strip().lower() in OPEN_LICENSES
        and item.get("whole") is True
    )


def _select_carpets(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deterministic, de-duplicated pick, round-robin across museum groups for variety."""
    seen_ids, seen_imgs = set(), set()
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        if not _eligible(it) or it["id"] in seen_ids or it["img"] in seen_imgs:
            continue
        seen_ids.add(it["id"])
        seen_imgs.add(it["img"])
        by_group.setdefault((it.get("type") or "other").lower(), []).append(it)
    groups = sorted(by_group, key=lambda g: (g == "other", g))
    picked: List[Dict[str, Any]] = []
    while len(picked) < N_CARPETS and any(by_group.values()):
        for g in groups:
            if by_group[g] and len(picked) < N_CARPETS:
                picked.append(by_group[g].pop(0))
    return picked


def build_and_audit(write: bool = True) -> Dict[str, Any]:
    sources_by_id = {s["id"]: s for s in json.loads(SOURCES_PATH.read_text(encoding="utf-8"))["sources"]}
    schools = json.loads(SAMPLE10_PATH.read_text(encoding="utf-8"))["schools"]

    cat_items = json.loads(CATALOG_PHOTOS_PATH.read_text(encoding="utf-8"))["items"]
    carpets = [_museum_item_to_carpet_v2(it) for it in _select_carpets(cat_items)]
    assert len(carpets) == N_CARPETS, f"Expected {N_CARPETS} carpets, got {len(carpets)}"

    if write:
        PATTERNS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    motifs: List[Dict[str, Any]] = []
    blocked: List[str] = []
    by_id = {str(x["id"]): x for x in json.loads(PIXEL_BUNDLE_PATH.read_text(encoding="utf-8"))["items"]}
    missing = [i for i in SHOWCASE_PATTERN_IDS if i not in by_id]
    assert not missing, f"Pinned showcase patterns missing from bundle: {missing}"
    for pid in SHOWCASE_PATTERN_IDS:
        p = by_id[pid]
        assert _KERIMOV_ID_RE.match(pid), f"Not a Kerimov scheme id: {pid}"
        names, tr_status = resolve_names_with_status(p)
        if not names["az"].strip("? ") or not p.get("table") or not p.get("fig"):
            raise ValueError(f"Pinned pattern {pid} has no name or no table/figure reference")
        slug = p["id"]
        src_id = "src:kerimov_vol1"
        credit = {
            "source_id": src_id,
            "ref": {"volume": 1, "table": p["table"], "fig": p["fig"]},
            "text": {
                "az": f"Carpets.wiki tərəfindən yenidən çəkilmiş vektor. Mənbə: L. Kərimov, «Azərbaycan xalçası», I cild (1961), cədvəl {p['table']}, şəkil {p['fig']}.",
                "en": f"Vector redrawn by Carpets.wiki. Source: L. Kerimov, Azerbaijani Carpet, Vol. I (1961), table {p['table']}, fig. {p['fig']}.",
                "ru": f"Вектор перерисован Carpets.wiki. Источник: Л. Керимов, «Азербайджанский ковёр», т. I (1961), табл. {p['table']}, рис. {p['fig']}.",
            },
        }
        svg_str, pat_json = export_pattern_vector(p, credit=credit)
        ET.fromstring(svg_str)
        if write:
            (PATTERNS_OUT_DIR / f"{slug}.svg").write_text(svg_str, encoding="utf-8")
            (PATTERNS_OUT_DIR / f"{slug}.json").write_text(
                json.dumps(pat_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        ref = f"Cədvəl {p['table']}, şəkil {p['fig']} / Table {p['table']}, fig. {p['fig']}"
        motifs.append({
            "schema": SCHEMA_VERSION,
            "entity_type": "motif",
            "id": f"motif:{slug}",
            "slug": slug,
            "kind": "ornament",
            "role": "unknown",
            "names": names,
            "description": {
                "az": f"L. Kərimov, I cild (1961), cədvəl {p['table']}, şəkil {p['fig']}; sxem {p['w']}×{p['h']}.",
                "en": f"L. Kerimov, Vol. I (1961), table {p['table']}, fig. {p['fig']}; scheme {p['w']}×{p['h']}.",
                "ru": f"Л. Керимов, т. I (1961), табл. {p['table']}, рис. {p['fig']}; схема {p['w']}×{p['h']}.",
            },
            "schools": [],
            "svg_path": f"data/showcase/patterns/{slug}.svg",
            "json_path": f"data/showcase/patterns/{slug}.json",
            "translation_status": tr_status,
            "attributions": [{
                "source_id": src_id,
                "author": "Lətif Kərimov",
                "year": 1961,
                "page_or_inv": ref,
                "confidence": "medium",
                "status": "hypothesis",
                "is_primary": True,
            }],
        })
        src = sources_by_id.get(src_id, {})
        if src.get("publishable") is False and src.get("derived_publishable") is not True:
            blocked.append(f"motif:{slug}")
    assert len(motifs) == N_PATTERNS, f"Expected {N_PATTERNS} patterns, got {len(motifs)}"

    ref_sids = {a["source_id"] for e in carpets + motifs for a in e["attributions"]}
    bundle = {
        "schema": SCHEMA_VERSION,
        "entity_type": "bundle",
        "editorial_note": (
            "Built by cps/tools/build_showcase_30.py. Nothing here is editor-verified yet: "
            "carpets are 'review', attributions 'hypothesis'. Book attributions are added "
            "by an editor with page numbers only."
        ),
        "publication_blocked": {
            "motifs": blocked,
            "reason": "Primary source is publishable:false and not derived_publishable.",
        },
        "sources": [sources_by_id[s] for s in sorted(ref_sids) if s in sources_by_id],
        "schools": schools,
        "motifs": motifs,
        "carpets": carpets,
    }

    errs = validate_bundle(bundle) + check_bundle(bundle)
    if errs:
        raise ValueError("Showcase bundle failed checks:\n" + "\n".join(errs))

    if write:
        OUT_JSON.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "carpets": len(carpets),
        "patterns": len(motifs),
        "publication_blocked": len(blocked),
        "karabakh_records": sum(1 for c in carpets if c["attributions"][0]["school_slug"] == "qarabag"),
        "sources_used": len(bundle["sources"]),
    }


if __name__ == "__main__":
    print("Showcase built & audited:", build_and_audit())
