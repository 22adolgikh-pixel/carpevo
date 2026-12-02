#!/usr/bin/env python3
"""Build normalized `data/sources.json` and `data/public_showcase_index.json` (`T-003`).

Reads:
  - `sources/sources_registry.csv` (49 curated source entries)
  - `staging/ready_cards/*/card.json` (51 crawler cards)
  - `site/model/sources/museum_photos/catalog_photos.json` (684 museum photos)
  - `site/model/sources/gans_ruedin_1986/plates.json` (copyrighted plates -> publishable: false)

Outputs:
  - `data/sources.json`: validated `carpets.wiki/v2` `source` entities
  - `data/public_showcase_index.json`: linked public-showcase items (all with valid `source_id`
    and `publishable: true`; restricted/non-publishable items physically excluded)

Usage:
  python3 cps/tools/build_sources_registry.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.schema_v2 import SCHEMA_VERSION, validate_entity  # noqa: E402

REGISTRY_CSV = REPO_ROOT / "sources" / "sources_registry.csv"
READY_CARDS_DIR = REPO_ROOT / "staging" / "ready_cards"
MUSEUM_CATALOG_JSON = REPO_ROOT / "site" / "model" / "sources" / "museum_photos" / "catalog_photos.json"
GANS_RUEDIN_JSON = REPO_ROOT / "site" / "model" / "sources" / "gans_ruedin_1986" / "plates.json"

DATA_DIR = REPO_ROOT / "data"
SOURCES_OUT = DATA_DIR / "sources.json"
SHOWCASE_OUT = DATA_DIR / "public_showcase_index.json"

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
    "fal",
}

# Rich bibliographic metadata for known books & institutions
_BIBLIO_META: Dict[str, Dict[str, Any]] = {
    "kerimov_vol1": {
        "source_type": "book",
        "title": {
            "az": "Azərbaycan xalçası, I cild",
            "en": "Azerbaijani Carpet, Vol. I",
            "ru": "Азербайджанский ковёр, т. I",
        },
        "authors": ["Lətif Kərimov"],
        "year": 1961,
        "license": "restricted",
        "publishable": False,
    },
    "kerimov_vol2": {
        "source_type": "book",
        "title": {
            "az": "Azərbaycan xalçası, II cild",
            "en": "Azerbaijani Carpet, Vol. II",
            "ru": "Азербайджанский ковёр, т. II",
        },
        "authors": ["Lətif Kərimov"],
        "year": 1983,
        "license": "restricted",
        "publishable": False,
    },
    "kerimov_vol3": {
        "source_type": "book",
        "title": {
            "az": "Azərbaycan xalçası, III cild",
            "en": "Azerbaijani Carpet, Vol. III",
            "ru": "Азербайджанский ковёр, т. III",
        },
        "authors": ["Lətif Kərimov"],
        "year": 1983,
        "license": "restricted",
        "publishable": False,
    },
    "tagiyeva_enc_2015_v2": {
        "source_type": "book",
        "title": {
            "az": "Azərbaycan xalçası ensiklopediyası, II cild",
            "en": "Encyclopedia of Azerbaijani Carpet, Vol. II",
            "ru": "Энциклопедия азербайджанского ковра, т. II",
        },
        "authors": ["Röya Tağıyeva"],
        "year": 2015,
        "license": "restricted",
        "publishable": False,
    },
    "muradov_2010_qarabag": {
        "source_type": "book",
        "title": {
            "az": "Azərbaycan xalçaları: Qarabağ qrupu",
            "en": "Azerbaijani Carpets: Karabakh Group",
            "ru": "Азербайджанские ковры: Карабахская группа",
        },
        "authors": ["Vidadi Muradov"],
        "year": 2010,
        "license": "restricted",
        "publishable": False,
    },
    "muradov_2008": {
        "source_type": "book",
        "title": {
            "az": "Azərbaycan xalçaları (2008)",
            "en": "Azerbaijani Carpets (2008)",
            "ru": "Азербайджанские ковры (2008)",
        },
        "authors": ["Vidadi Muradov"],
        "year": 2008,
        "license": "restricted",
        "publishable": False,
    },
    "muradov_2013": {
        "source_type": "book",
        "title": {
            "az": "Azərbaycan xalça sənəti (2013)",
            "en": "Azerbaijani Carpet Art (2013)",
            "ru": "Азербайджанское ковровое искусство (2013)",
        },
        "authors": ["Vidadi Muradov"],
        "year": 2013,
        "license": "restricted",
        "publishable": False,
    },
    "irevan_qrupu": {
        "source_type": "book",
        "title": {
            "az": "İrəvan qrupu xalçaları",
            "en": "Iravan Group Carpets",
            "ru": "Ковры Иреванской группы",
        },
        "authors": [],
        "year": 2015,
        "license": "restricted",
        "publishable": False,
    },
    "symposium_2007_paris": {
        "source_type": "paper",
        "title": {
            "az": "IV Beynəlxalq Simpozium (Paris, 2007)",
            "en": "4th International Symposium on Azerbaijani Carpets (Paris, 2007)",
            "ru": "IV Международный симпозиум по азербайджанским коврам (Париж, 2007)",
        },
        "authors": [],
        "year": 2007,
        "license": "restricted",
        "publishable": False,
    },
    "ahm_kovry": {
        "source_type": "museum_catalog",
        "title": {
            "az": "Azərbaycan Tarixi Muzeyinin xalçaları",
            "en": "Carpets of the Museum of History of Azerbaijan",
            "ru": "Ковры и ковровые изделия Музея истории Азербайджана",
        },
        "authors": [],
        "year": None,
        "license": "restricted",
        "publishable": False,
    },
    "arcache_auction_2026_02": {
        "source_type": "auction",
        "title": {
            "az": "Arcache hərrac kataloqu (2026-02)",
            "en": "Arcache Auction Catalog (2026-02)",
            "ru": "Аукционный каталог Arcache (2026-02)",
        },
        "authors": ["Arcache"],
        "year": 2026,
        "license": "restricted",
        "publishable": False,
    },
    "sahib_mansurov": {
        "source_type": "book",
        "title": {
            "az": "Sahib Mənsurov (xalçaçılıq mətni)",
            "en": "Sahib Mansurov (carpet weaving text)",
            "ru": "Сахиб Мансуров (текст о ковроделии)",
        },
        "authors": ["Sahib Mansurov"],
        "year": None,
        "license": "restricted",
        "publishable": False,
    },
    "azerbaijanrugs_com": {
        "source_type": "website",
        "title": {
            "az": "AzerbaijanRugs.com",
            "en": "AzerbaijanRugs.com",
            "ru": "AzerbaijanRugs.com",
        },
        "authors": [],
        "year": None,
        "license": "restricted",
        "publishable": False,
    },
}

# Additional canonical sources not in CSV (or used by crawler / sample10 / copyright exclusions)
_EXTRA_SOURCES: List[Dict[str, Any]] = [
    {
        "id": "src:crawler_wikimedia",
        "source_type": "archive",
        "tier": 2,
        "title": {
            "az": "Wikimedia Commons (açıq lisenziyalı fotolar)",
            "en": "Wikimedia Commons Open-License Archive",
            "ru": "Wikimedia Commons (открытые лицензии)",
        },
        "authors": ["Wikimedia Commons Contributors"],
        "year": None,
        "language": "mul",
        "url": "https://commons.wikimedia.org/",
        "license": "CC BY-SA 4.0",
        "publishable": True,
        "notes": "Open-license photography collected by crawler.",
    },
    {
        "id": "src:met_open_access",
        "source_type": "museum_catalog",
        "tier": 1,
        "title": {
            "az": "Metropoliten İncəsənət Muzeyi (Nyu-York) — Açıq Giriş",
            "en": "The Metropolitan Museum of Art — Open Access",
            "ru": "Метрополитен-музей (Нью-Йорк) — Open Access",
        },
        "authors": ["The Metropolitan Museum of Art"],
        "year": None,
        "language": "en",
        "url": "https://www.metmuseum.org/art/collection",
        "license": "CC0",
        "publishable": True,
        "notes": "Public domain / CC0 museum collection records.",
    },
    {
        "id": "src:aic_open_access",
        "source_type": "museum_catalog",
        "tier": 1,
        "title": {
            "az": "Çikaqo İncəsənət İnstitutu — Açıq Giriş",
            "en": "Art Institute of Chicago — Open Access",
            "ru": "Чикагский институт искусств — Open Access",
        },
        "authors": ["Art Institute of Chicago"],
        "year": None,
        "language": "en",
        "url": "https://www.artic.edu/collection",
        "license": "CC0",
        "publishable": True,
        "notes": "CC0 museum collection records.",
    },
    {
        "id": "src:cleveland_open_access",
        "source_type": "museum_catalog",
        "tier": 1,
        "title": {
            "az": "Klivlend İncəsənət Muzeyi — Açıq Giriş",
            "en": "Cleveland Museum of Art — Open Access",
            "ru": "Кливлендский музей искусств — Open Access",
        },
        "authors": ["Cleveland Museum of Art"],
        "year": None,
        "language": "en",
        "url": "https://www.clevelandart.org/art/collection/search",
        "license": "CC0",
        "publishable": True,
        "notes": "CC0 museum collection records.",
    },
    {
        "id": "src:gans_ruedin_1986",
        "source_type": "book",
        "tier": 2,
        "title": {
            "az": "E. Qans-Ryudin — Qafqaz xalçaları (1986)",
            "en": "E. Gans-Ruedin — Caucasian Carpets (1986)",
            "ru": "Э. Ганс-Рюдин — Кавказские ковры (1986)",
        },
        "authors": ["Erwin Gans-Ruedin"],
        "year": 1986,
        "language": "en",
        "url": "",
        "isbn_or_doi": "978-0847807369",
        "license": "restricted",
        "publishable": False,
        "notes": "Copyrighted plates; strictly excluded from public image redistribution.",
    },
    {
        "id": "src:kerimov_1983_vol3",
        "source_type": "book",
        "tier": 1,
        "title": {
            "az": "Lətif Kərimov — Azərbaycan xalçası, III cild (1983)",
            "en": "Latif Kerimov — Azerbaijani Carpet, Vol. III (1983)",
            "ru": "Лятиф Керимов — Азербайджанский ковёр, т. III (1983)",
        },
        "authors": ["Lətif Kərimov"],
        "year": 1983,
        "language": "ru",
        "url": "",
        "license": "restricted",
        "publishable": False,
        "notes": "Canonical alias for kerimov_vol3 used in schema_v2.",
    },
    {
        "id": "src:yetkin_caucasian_1974",
        "source_type": "book",
        "tier": 2,
        "title": {
            "az": "Şerare Yetkin — Qafqaz türk xalçaları (1974)",
            "en": "Şerare Yetkin — Early Caucasian Carpets in Turkey (1974)",
            "ru": "Шераре Еткин — Ранние кавказские ковры в Турции (1974)",
        },
        "authors": ["Şerare Yetkin"],
        "year": 1974,
        "language": "en",
        "url": "",
        "license": "restricted",
        "publishable": False,
        "notes": "Academic reference for comparative attributions.",
    },
]


def _infer_source_type(raw_type: str) -> str:
    t = (raw_type or "").lower()
    if "музей" in t:
        return "museum_catalog"
    if "аукцион" in t:
        return "auction"
    if "сайт" in t:
        return "website"
    if "доклад" in t or "журнал" in t:
        return "paper"
    return "book"


def _is_open_license(lic: str) -> bool:
    return (lic or "").strip().lower() in _OPEN_LICENSES


def _normalize_csv_row(row: Dict[str, str]) -> Dict[str, Any]:
    raw_id = (row.get("source_id") or "").strip()
    slug = re.sub(r"[^a-z0-9_.-]+", "_", raw_id.lower()).strip("_")
    sid = f"src:{slug}"
    tier_raw = (row.get("tier") or "2").strip()
    tier = int(tier_raw) if tier_raw.isdigit() and int(tier_raw) in (1, 2, 3) else 2
    lang = (row.get("language") or "en").strip()
    url = (row.get("url") or "").strip()
    notes = (row.get("status") or "").strip()

    meta = _BIBLIO_META.get(raw_id)
    if meta:
        title = meta["title"]
        stype = meta["source_type"]
        authors = meta["authors"]
        year = meta["year"]
        lic = meta["license"]
        publishable = meta["publishable"]
    else:
        stype = _infer_source_type(row.get("type") or "")
        # Museum records (met_*, vam_*)
        if raw_id.startswith("met_"):
            obj_id = raw_id.split("_", 1)[1]
            title = {
                "az": f"Metropoliten Muzeyi — № {obj_id}",
                "en": f"The Met Collection — Object {obj_id}",
                "ru": f"Метрополитен-музей — № {obj_id}",
            }
            authors = ["The Metropolitan Museum of Art"]
            lic = "CC0"
            publishable = True
        elif raw_id.startswith("vam_"):
            obj_id = raw_id.split("_", 1)[1]
            title = {
                "az": f"Viktoriya və Albert Muzeyi — {obj_id}",
                "en": f"Victoria and Albert Museum — {obj_id}",
                "ru": f"Музей Виктории и Альберта — {obj_id}",
            }
            authors = ["Victoria and Albert Museum"]
            lic = "restricted"
            publishable = False
        else:
            title = {"az": raw_id, "en": raw_id, "ru": raw_id}
            authors = []
            lic = "restricted"
            publishable = False
        year = None

    return {
        "schema": SCHEMA_VERSION,
        "entity_type": "source",
        "id": sid,
        "source_type": stype,
        "tier": tier,
        "title": title,
        "authors": authors,
        "year": year,
        "language": lang,
        "url": url,
        "isbn_or_doi": "",
        "license": lic,
        "publishable": publishable,
        "notes": notes,
    }


def _map_ready_card_source(card: Dict[str, Any]) -> str:
    raw = (card.get("source") or "").strip().lower()
    if raw == "crawler:wikimedia" or "wikimedia" in (card.get("url") or "").lower():
        return "src:crawler_wikimedia"
    if "metmuseum" in (card.get("url") or "").lower():
        return "src:met_open_access"
    if "artic.edu" in (card.get("url") or "").lower():
        return "src:aic_open_access"
    if "clevelandart" in (card.get("url") or "").lower():
        return "src:cleveland_open_access"
    return "src:crawler_wikimedia"


def _map_museum_photo_source(item: Dict[str, Any]) -> str:
    src = (item.get("src") or "").strip().lower()
    if src == "met":
        return "src:met_open_access"
    if src == "aic":
        return "src:aic_open_access"
    if src == "cleveland":
        return "src:cleveland_open_access"
    if src == "wikimedia":
        return "src:crawler_wikimedia"
    return "src:crawler_wikimedia"


def build_registry(write: bool = True) -> Dict[str, Any]:
    """Build `data/sources.json` and `data/public_showcase_index.json`."""
    sources_by_id: Dict[str, Dict[str, Any]] = {}

    # 1. Load sources_registry.csv
    with REGISTRY_CSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ent = _normalize_csv_row(row)
            errs = validate_entity(ent)
            if errs:
                raise ValueError(f"Invalid source entity {ent['id']}: {errs}")
            sources_by_id[ent["id"]] = ent

    # 2. Add canonical extra sources
    for extra in _EXTRA_SOURCES:
        ent = {
            "schema": SCHEMA_VERSION,
            "entity_type": "source",
            "isbn_or_doi": "",
            **extra,
        }
        errs = validate_entity(ent)
        if errs:
            raise ValueError(f"Invalid extra source {ent['id']}: {errs}")
        sources_by_id.setdefault(ent["id"], ent)

    known_source_ids: Set[str] = set(sources_by_id.keys())

    # 3. Link staging/ready_cards + museum_photos + gans_ruedin_1986
    public_items: List[Dict[str, Any]] = []
    excluded_items: List[Dict[str, Any]] = []

    ready_files = sorted(READY_CARDS_DIR.glob("*/card.json"))
    for cf in ready_files:
        card = json.loads(cf.read_text(encoding="utf-8"))
        sid = _map_ready_card_source(card)
        if sid not in known_source_ids:
            raise ValueError(f"Broken source_id {sid!r} for ready_card {cf}")
        lic = (card.get("license") or "").strip()
        is_pub = _is_open_license(lic) and bool(sources_by_id[sid]["publishable"])
        entry = {
            "origin": "ready_cards",
            "id": card["id"],
            "source_id": sid,
            "license": lic,
            "publishable": is_pub,
            "url": card.get("url") or "",
        }
        if is_pub:
            public_items.append(entry)
        else:
            excluded_items.append({**entry, "reason": "non_open_license_or_source"})

    if MUSEUM_CATALOG_JSON.exists():
        cat = json.loads(MUSEUM_CATALOG_JSON.read_text(encoding="utf-8"))
        for item in cat.get("items") or []:
            sid = _map_museum_photo_source(item)
            if sid not in known_source_ids:
                raise ValueError(f"Broken source_id {sid!r} for museum photo {item.get('id')}")
            lic = (item.get("license") or "").strip()
            is_pub = _is_open_license(lic) and bool(sources_by_id[sid]["publishable"])
            entry = {
                "origin": "museum_photos",
                "id": item["id"],
                "source_id": sid,
                "license": lic,
                "publishable": is_pub,
                "url": item.get("url") or "",
            }
            if is_pub:
                public_items.append(entry)
            else:
                excluded_items.append({**entry, "reason": "non_open_license_or_source"})

    # Copyrighted Gans-Ruedin plates must be explicitly marked publishable: false and excluded
    if GANS_RUEDIN_JSON.exists():
        gans = json.loads(GANS_RUEDIN_JSON.read_text(encoding="utf-8"))
        for idx, plate in enumerate(gans.get("plates") or []):
            pid = plate.get("plate") or plate.get("id") or f"plate_{idx + 1}"
            excluded_items.append({
                "origin": "gans_ruedin_1986",
                "id": f"gans_ruedin:{pid}",
                "source_id": "src:gans_ruedin_1986",
                "license": "restricted",
                "publishable": False,
                "reason": "copyright_restricted",
            })

    sources_payload = {
        "schema": SCHEMA_VERSION,
        "count": len(sources_by_id),
        "sources": [sources_by_id[k] for k in sorted(sources_by_id.keys())],
    }
    showcase_payload = {
        "schema": SCHEMA_VERSION,
        "ready_cards_total": len(ready_files),
        "public_count": len(public_items),
        "excluded_count": len(excluded_items),
        "public_items": public_items,
        "excluded_items": excluded_items,
    }

    if write:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        SOURCES_OUT.write_text(
            json.dumps(sources_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        SHOWCASE_OUT.write_text(
            json.dumps(showcase_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return {
        "sources_count": len(sources_by_id),
        "ready_cards_total": len(ready_files),
        "public_count": len(public_items),
        "excluded_count": len(excluded_items),
    }


if __name__ == "__main__":
    summary = build_registry()
    print("Sources registry built:", summary)
