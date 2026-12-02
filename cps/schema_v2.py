"""Carpevo Data Schema v2 — Validator, SQLite Storage & v1 Compatibility (`T-001`).

Strictly isolated from `cps/rugs.py` per AGENTS.md rules.
Zero external dependencies (Python stdlib + sqlite3 + `cps/az_names.py`).
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from cps.az_names import az_draft, az_key

SCHEMA_VERSION = "carpets.wiki/v2"
SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "entity_v2.schema.json"

_CYR_RE = re.compile(r"[\u0400-\u04FF]")
_SLUG_RE = re.compile(r"^[a-z0-9_-]+$")
_ID_PATTERNS = {
    "source": re.compile(r"^src:[a-z0-9_.-]+$"),
    "school": re.compile(r"^school:[a-z0-9_-]+$"),
    "motif": re.compile(r"^motif:[a-z0-9_-]+$"),
    "carpet": re.compile(r"^carpet:[a-z0-9_.:-]+$"),
}
_SOURCE_TYPES = {"book", "museum_catalog", "archive", "paper", "fieldwork", "auction", "website"}
_MOTIF_KINDS = {"ornament", "composition", "object", "border"}
_MOTIF_ROLES = {"field", "border", "medallion", "corner", "filler", "whole", "unknown"}
_TECHNIQUES = {"pile", "kilim", "sumax", "palaz", "zili", "verni", "sedde", "cecim", "flatweave", "unknown"}
_FRAMES = {"whole", "cropped", "fragment", "detail", "unknown"}
_MEDIA_ROLES = {"primary", "rectified", "detail", "scheme", "wool_render", "back"}
_CONFIDENCES = {"high", "medium", "low"}
_ATTR_STATUSES = {"verified", "hypothesis", "disputed"}
_CARPET_STATUSES = {"draft", "review", "published", "archived"}
_FORBIDDEN_PUBLISH_LICENSES = {"", "restricted", "copyrighted", "all rights reserved", "unknown"}


def _check_localized(obj: Any, path: str, errors: List[str], require_all: bool = False) -> None:
    if not isinstance(obj, dict):
        errors.append(f"{path}: must be a LocalizedText object {{az, en?, ru?}}")
        return
    extra = set(obj.keys()) - {"az", "en", "ru"}
    if extra:
        errors.append(f"{path}: unexpected language keys {sorted(extra)}")
    az = obj.get("az")
    if not isinstance(az, str) or not az.strip():
        errors.append(f"{path}.az: required non-empty Azerbaijani Latin string")
    elif _CYR_RE.search(az):
        errors.append(f"{path}.az: must be Latin script only (Cyrillic found in {az!r})")
    for lang in ("en", "ru"):
        val = obj.get(lang)
        if val is not None and not isinstance(val, str):
            errors.append(f"{path}.{lang}: must be a string")
        if require_all and (not isinstance(val, str) or not val.strip()):
            errors.append(f"{path}.{lang}: required for published entity")


def _check_attribution(
    attr: Any,
    path: str,
    errors: List[str],
    known_sources: Optional[Set[str]] = None,
) -> None:
    if not isinstance(attr, dict):
        errors.append(f"{path}: must be an object")
        return
    sid = attr.get("source_id")
    if not isinstance(sid, str) or not _ID_PATTERNS["source"].match(sid):
        errors.append(f"{path}.source_id: must match ^src:[a-z0-9_.-]+$")
    elif known_sources is not None and sid not in known_sources:
        errors.append(f"{path}.source_id: unknown source {sid!r}")
    author = attr.get("author")
    if not isinstance(author, str) or not author.strip():
        errors.append(f"{path}.author: required non-empty string")
    if attr.get("confidence") not in _CONFIDENCES:
        errors.append(f"{path}.confidence: must be one of {sorted(_CONFIDENCES)}")
    if attr.get("status") not in _ATTR_STATUSES:
        errors.append(f"{path}.status: must be one of {sorted(_ATTR_STATUSES)}")
    if "region_label" in attr and attr["region_label"] is not None:
        _check_localized(attr["region_label"], f"{path}.region_label", errors)
    if "interpretation" in attr and attr["interpretation"] is not None:
        _check_localized(attr["interpretation"], f"{path}.interpretation", errors)


def validate_entity(obj: Any, known_sources: Optional[Set[str]] = None) -> List[str]:
    """Validate a single v2 entity (`source`, `school`, `motif`, `carpet`). Returns list of errors."""
    errors: List[str] = []
    if not isinstance(obj, dict):
        return ["root: entity must be a JSON object"]
    if obj.get("schema") != SCHEMA_VERSION:
        errors.append(f"schema: expected {SCHEMA_VERSION!r}, got {obj.get('schema')!r}")
    etype = obj.get("entity_type")
    if etype not in _ID_PATTERNS:
        errors.append(f"entity_type: invalid {etype!r}")
        return errors

    eid = obj.get("id")
    if not isinstance(eid, str) or not _ID_PATTERNS[etype].match(eid):
        errors.append(f"id: invalid {eid!r} for {etype}")

    if etype == "source":
        if obj.get("source_type") not in _SOURCE_TYPES:
            errors.append(f"source_type: must be one of {sorted(_SOURCE_TYPES)}")
        tier = obj.get("tier")
        if not isinstance(tier, int) or tier not in (1, 2, 3):
            errors.append("tier: must be integer 1..3")
        _check_localized(obj.get("title"), "title", errors)
        if not isinstance(obj.get("language"), str) or not obj["language"].strip():
            errors.append("language: required non-empty string")
        if not isinstance(obj.get("publishable"), bool):
            errors.append("publishable: required boolean")

    elif etype == "school":
        slug = obj.get("slug")
        if not isinstance(slug, str) or not _SLUG_RE.match(slug):
            errors.append(f"slug: invalid {slug!r}")
        _check_localized(obj.get("names"), "names", errors)
        if "description" in obj and obj["description"] is not None:
            _check_localized(obj["description"], "description", errors)
        for i, a in enumerate(obj.get("attributions") or []):
            _check_attribution(a, f"attributions[{i}]", errors, known_sources)

    elif etype == "motif":
        slug = obj.get("slug")
        if not isinstance(slug, str) or not _SLUG_RE.match(slug):
            errors.append(f"slug: invalid {slug!r}")
        if obj.get("kind") not in _MOTIF_KINDS:
            errors.append(f"kind: must be one of {sorted(_MOTIF_KINDS)}")
        if "role" in obj and obj["role"] not in _MOTIF_ROLES:
            errors.append(f"role: must be one of {sorted(_MOTIF_ROLES)}")
        _check_localized(obj.get("names"), "names", errors)
        if "description" in obj and obj["description"] is not None:
            _check_localized(obj["description"], "description", errors)
        for i, a in enumerate(obj.get("attributions") or []):
            _check_attribution(a, f"attributions[{i}]", errors, known_sources)

    elif etype == "carpet":
        slug = obj.get("slug")
        if not isinstance(slug, str) or not _SLUG_RE.match(slug):
            errors.append(f"slug: invalid {slug!r}")
        status = obj.get("status")
        if status not in _CARPET_STATUSES:
            errors.append(f"status: must be one of {sorted(_CARPET_STATUSES)}")
        _check_localized(obj.get("title"), "title", errors, require_all=(status == "published"))

        phys = obj.get("physical")
        if not isinstance(phys, dict):
            errors.append("physical: required object")
        else:
            if phys.get("technique") not in _TECHNIQUES:
                errors.append(f"physical.technique: must be one of {sorted(_TECHNIQUES)}")
            if "frame" in phys and phys["frame"] not in _FRAMES:
                errors.append(f"physical.frame: must be one of {sorted(_FRAMES)}")
            media = phys.get("media")
            if not isinstance(media, list) or not media:
                errors.append("physical.media: required non-empty array")
            else:
                for i, m in enumerate(media):
                    if not isinstance(m, dict):
                        errors.append(f"physical.media[{i}]: must be an object")
                        continue
                    if not isinstance(m.get("url"), str) or not m["url"].strip():
                        errors.append(f"physical.media[{i}].url: required")
                    if m.get("role") not in _MEDIA_ROLES:
                        errors.append(f"physical.media[{i}].role: invalid")
                    pub = m.get("publishable")
                    lic = (m.get("license") or "").strip()
                    if not isinstance(pub, bool):
                        errors.append(f"physical.media[{i}].publishable: required boolean")
                    if not lic:
                        errors.append(f"physical.media[{i}].license: required")
                    if pub is True and lic.lower() in _FORBIDDEN_PUBLISH_LICENSES:
                        errors.append(f"physical.media[{i}]: publishable=true incompatible with license={lic!r}")

        attrs = obj.get("attributions")
        if not isinstance(attrs, list) or not attrs:
            errors.append("attributions: required non-empty array (every carpet needs >=1 source attribution)")
        else:
            for i, a in enumerate(attrs):
                _check_attribution(a, f"attributions[{i}]", errors, known_sources)

        for i, md in enumerate(obj.get("motifs_detected") or []):
            if not isinstance(md, dict) or not _ID_PATTERNS["motif"].match(str(md.get("motif_id", ""))):
                errors.append(f"motifs_detected[{i}].motif_id: must match ^motif:[a-z0-9_-]+$")

    return errors


def validate_bundle(bundle: Dict[str, Any]) -> List[str]:
    """Validate a full v2 bundle (sources + schools + motifs + carpets) including referential integrity."""
    errors: List[str] = []
    if not isinstance(bundle, dict) or bundle.get("schema") != SCHEMA_VERSION or bundle.get("entity_type") != "bundle":
        return ["bundle: must have schema='carpets.wiki/v2' and entity_type='bundle'"]

    sources = bundle.get("sources") or []
    known_sources: Set[str] = set()
    for i, s in enumerate(sources):
        errs = validate_entity(s)
        errors.extend([f"sources[{i}].{e}" for e in errs])
        if isinstance(s, dict) and isinstance(s.get("id"), str):
            known_sources.add(s["id"])

    for section in ("schools", "motifs", "carpets"):
        for i, item in enumerate(bundle.get(section) or []):
            errs = validate_entity(item, known_sources=known_sources)
            errors.extend([f"{section}[{i}].{e}" for e in errs])
    return errors


# ---------------------------------------------------------------------------
# SQLite DDL & Storage Layer
# ---------------------------------------------------------------------------

DDL_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    tier INTEGER NOT NULL,
    publishable INTEGER NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS schools (
    id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    parent_id TEXT,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS motifs (
    id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    kind TEXT NOT NULL,
    role TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS carpets (
    id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    status TEXT NOT NULL,
    publishable INTEGER NOT NULL,
    legacy_studio_id TEXT,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS carpet_attributions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    carpet_id TEXT NOT NULL REFERENCES carpets(id) ON DELETE CASCADE,
    source_id TEXT NOT NULL REFERENCES sources(id),
    author TEXT NOT NULL,
    year INTEGER,
    school_slug TEXT,
    confidence TEXT NOT NULL,
    status TEXT NOT NULL,
    is_primary INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS carpet_motifs (
    carpet_id TEXT NOT NULL REFERENCES carpets(id) ON DELETE CASCADE,
    motif_id TEXT NOT NULL,
    region TEXT NOT NULL DEFAULT 'unknown',
    bbox_json TEXT,
    verified INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS search_index (
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    lang TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    folded_key TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_search_folded ON search_index(folded_key);
CREATE INDEX IF NOT EXISTS idx_attr_carpet ON carpet_attributions(carpet_id);
CREATE INDEX IF NOT EXISTS idx_attr_school ON carpet_attributions(school_slug);
"""


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(DDL_SQL)
    conn.commit()


def _index_localized(conn: sqlite3.Connection, etype: str, eid: str, loc: Optional[Dict[str, str]], aliases: Iterable[str] = ()) -> None:
    conn.execute("DELETE FROM search_index WHERE entity_type=? AND entity_id=?", (etype, eid))
    rows: List[Tuple[str, str, str, str, str]] = []
    if isinstance(loc, dict):
        for lang, txt in loc.items():
            if txt and txt.strip():
                rows.append((etype, eid, lang, txt.strip(), az_key(txt)))
    for al in aliases:
        if al and al.strip():
            rows.append((etype, eid, "alias", al.strip(), az_key(al)))
    if rows:
        conn.executemany(
            "INSERT INTO search_index(entity_type, entity_id, lang, raw_text, folded_key) VALUES (?,?,?,?,?)",
            rows,
        )


def upsert_bundle(conn: sqlite3.Connection, bundle: Dict[str, Any]) -> None:
    errs = validate_bundle(bundle)
    if errs:
        raise ValueError(f"Invalid v2 bundle ({len(errs)} errors): " + "; ".join(errs[:5]))

    for s in bundle.get("sources") or []:
        conn.execute(
            "INSERT OR REPLACE INTO sources(id, source_type, tier, publishable, payload_json) VALUES (?,?,?,?,?)",
            (s["id"], s["source_type"], s["tier"], int(bool(s["publishable"])), json.dumps(s, ensure_ascii=False)),
        )
        _index_localized(conn, "source", s["id"], s.get("title"))

    for sc in bundle.get("schools") or []:
        conn.execute(
            "INSERT OR REPLACE INTO schools(id, slug, parent_id, payload_json) VALUES (?,?,?,?)",
            (sc["id"], sc["slug"], sc.get("parent_id"), json.dumps(sc, ensure_ascii=False)),
        )
        _index_localized(conn, "school", sc["id"], sc.get("names"), sc.get("aliases") or ())

    for m in bundle.get("motifs") or []:
        conn.execute(
            "INSERT OR REPLACE INTO motifs(id, slug, kind, role, payload_json) VALUES (?,?,?,?,?)",
            (m["id"], m["slug"], m["kind"], m.get("role", "unknown"), json.dumps(m, ensure_ascii=False)),
        )
        _index_localized(conn, "motif", m["id"], m.get("names"), m.get("aliases") or ())

    for c in bundle.get("carpets") or []:
        any_pub = any(bool(m.get("publishable")) for m in c["physical"]["media"])
        conn.execute(
            "INSERT OR REPLACE INTO carpets(id, slug, status, publishable, legacy_studio_id, payload_json) VALUES (?,?,?,?,?,?)",
            (c["id"], c["slug"], c["status"], int(any_pub), c.get("legacy_studio_id"), json.dumps(c, ensure_ascii=False)),
        )
        conn.execute("DELETE FROM carpet_attributions WHERE carpet_id=?", (c["id"],))
        for a in c["attributions"]:
            conn.execute(
                """INSERT INTO carpet_attributions
                   (carpet_id, source_id, author, year, school_slug, confidence, status, is_primary, payload_json)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    c["id"],
                    a["source_id"],
                    a["author"],
                    a.get("year"),
                    a.get("school_slug"),
                    a["confidence"],
                    a["status"],
                    int(bool(a.get("is_primary"))),
                    json.dumps(a, ensure_ascii=False),
                ),
            )
        conn.execute("DELETE FROM carpet_motifs WHERE carpet_id=?", (c["id"],))
        for md in c.get("motifs_detected") or []:
            conn.execute(
                "INSERT INTO carpet_motifs(carpet_id, motif_id, region, bbox_json, verified) VALUES (?,?,?,?,?)",
                (c["id"], md["motif_id"], md.get("region", "unknown"), json.dumps(md.get("bbox")), int(bool(md.get("verified")))),
            )
        _index_localized(conn, "carpet", c["id"], c.get("title"))

    conn.commit()


def export_bundle(conn: sqlite3.Connection) -> Dict[str, Any]:
    return {
        "schema": SCHEMA_VERSION,
        "entity_type": "bundle",
        "sources": [json.loads(r[0]) for r in conn.execute("SELECT payload_json FROM sources ORDER BY id")],
        "schools": [json.loads(r[0]) for r in conn.execute("SELECT payload_json FROM schools ORDER BY id")],
        "motifs": [json.loads(r[0]) for r in conn.execute("SELECT payload_json FROM motifs ORDER BY id")],
        "carpets": [json.loads(r[0]) for r in conn.execute("SELECT payload_json FROM carpets ORDER BY id")],
    }


def search_entities(conn: sqlite3.Connection, query: str) -> List[Tuple[str, str]]:
    """Diacritic-insensitive cross-lingual search using `az_key`."""
    key = az_key(query)
    if not key:
        return []
    rows = conn.execute(
        "SELECT DISTINCT entity_type, entity_id FROM search_index WHERE folded_key LIKE ? ORDER BY entity_type, entity_id",
        (f"%{key}%",),
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


# ---------------------------------------------------------------------------
# Backward Compatibility Adapters (`dictionary.json` & `/api/open/card/ID.json`)
# ---------------------------------------------------------------------------

def dictionary_v1_to_motif(item: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a legacy `cps/models/dictionary.json` item into a valid `motif` v2 entity."""
    raw_id = re.sub(r"[^a-z0-9_-]+", "_", str(item.get("id", "unknown")).lower()).strip("_") or "unknown"
    az_raw = (item.get("az") or item.get("id") or "unknown").strip()
    az_clean = az_draft(az_raw) if _CYR_RE.search(az_raw) else az_raw
    names: Dict[str, str] = {"az": az_clean}
    if item.get("en"):
        names["en"] = str(item["en"]).strip()
    if item.get("ru"):
        names["ru"] = str(item["ru"]).strip()
    kind = item.get("type") if item.get("type") in _MOTIF_KINDS else "ornament"
    role = item.get("role") if item.get("role") in _MOTIF_ROLES else "unknown"
    return {
        "schema": SCHEMA_VERSION,
        "entity_type": "motif",
        "id": f"motif:{raw_id}",
        "slug": raw_id,
        "kind": kind,
        "role": role,
        "names": names,
        "aliases": list(item.get("names") or []),
        "schools": list(item.get("schools") or []),
        "translation_status": item.get("translation_status") if item.get("translation_status") in ("verified", "auto", "draft") else ("auto" if names.get("en") else "draft"),
        "attributions": [],
    }


def motif_to_dictionary_v1(motif: Dict[str, Any]) -> Dict[str, Any]:
    """Export a `motif` v2 entity back to legacy `cps/models/dictionary.json` item shape."""
    names_loc = motif.get("names") or {}
    all_names = list(dict.fromkeys([v for v in (names_loc.get("az"), names_loc.get("en"), names_loc.get("ru")) if v] + list(motif.get("aliases") or [])))
    return {
        "id": motif["slug"],
        "type": motif["kind"],
        "az": names_loc.get("az", ""),
        "en": names_loc.get("en", ""),
        "ru": names_loc.get("ru", ""),
        "tr": names_loc.get("ru", ""),
        "role": motif.get("role", "unknown"),
        "schools": list(motif.get("schools") or []),
        "names": all_names,
    }


def carpet_to_open_card_v1(carpet: Dict[str, Any]) -> Dict[str, Any]:
    """Export a `carpet` v2 entity to backward-compatible `/api/open/card/ID.json` (`carpets.wiki/card/v1`)."""
    attrs = carpet.get("attributions") or []
    primary = next((a for a in attrs if a.get("is_primary")), attrs[0] if attrs else {})
    media = carpet["physical"]["media"][0]
    dims = carpet["physical"].get("dimensions_cm") or {}
    size_str = f"{dims['width']}x{dims['height']} cm" if dims.get("width") and dims.get("height") else ""
    title = carpet.get("title") or {}
    return {
        "schema": "carpets.wiki/card/v1",
        "id": carpet.get("legacy_studio_id") or carpet["slug"],
        "title": title.get("az") or title.get("en") or title.get("ru") or "",
        "source": primary.get("source_id", ""),
        "museum": carpet["physical"].get("holding_institution", ""),
        "inv": carpet["physical"].get("inventory_number", ""),
        "url": media.get("url", ""),
        "license": media.get("license", ""),
        "date": primary.get("date_range", ""),
        "school": primary.get("school_slug") or "",
        "technique": carpet["physical"].get("technique", "unknown"),
        "size": size_str,
        "frame": carpet["physical"].get("frame", "whole"),
        "w": media.get("width", 0),
        "h": media.get("height", 0),
        "marks": [],
        "v2": {
            "id": carpet["id"],
            "title": title,
            "publishable": bool(media.get("publishable")),
            "attributions_count": len(attrs),
            "attributions": attrs,
        },
    }
