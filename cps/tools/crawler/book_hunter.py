#!/usr/bin/env python3
"""Priority PDF Book Hunter for CARPETS.WIKI.

Maintains a curated priority wishlist of Azerbaijani & Caucasian carpet monographs,
compares against what is already in `sources/sources_registry.csv`, `site/model/`,
and `staging/books/`, and regularly searches open-access repositories (Internet
Archive API & Wikimedia Commons PDFs) for downloadable PDFs.

Outputs:
  - staging/books/books_catalog.json   (full status: owned, wishlist, found PDFs)
  - staging/books/pdfs/<slug>.pdf      (open-access PDFs downloaded within daily cap)
  - staging/books/state/seen_books.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from cps.tools.crawler.common import (
    REPO_ROOT,
    STAGING_DIR,
    atomic_write_json,
    normalize_term,
    polite_sleep,
    utc_now_iso,
)
from cps.tools.crawler.harvester import make_session, request_with_retry

LOGGER = logging.getLogger("carpets.books")

ARCHIVE_SEARCH_URL = "https://archive.org/advancedsearch.php"
ARCHIVE_META_URL = "https://archive.org/metadata/{identifier}"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"

# Curated priority book wishlist (1 = highest priority Azerbaijani/Caucasian classics)
PRIORITY_BOOKS: List[Dict[str, Any]] = [
    # --- Priority 1: Core Azerbaijani monographs & missing volumes ---
    {
        "id": "tagiyeva_enc_vol1",
        "priority": 1,
        "author": "Roya Tagiyeva (Роя Тагиева)",
        "title": "Azərbaycan xalçası ensiklopediyası — Cild 1 (Энциклопедия азербайджанского ковра, т. 1)",
        "year": "2015",
        "lang": "az/ru/en",
        "queries": ['"Roya Tagiyeva" carpet', '"Энциклопедия азербайджанского ковра"', '"Azərbaycan xalçası" Tagiyeva'],
        "match_keywords": ["tagiyeva_enc_vol1", "роя тагиева т.1"],
        "notes": "В sources_registry.csv есть только том 2 (tagiyeva_enc_2015_v2); том 1 нужен для полноты.",
    },
    {
        "id": "abdullayeva_1971",
        "priority": 1,
        "author": "Н. А. Абдуллаева",
        "title": "Ковровое искусство Азербайджана",
        "year": "1971",
        "lang": "ru",
        "queries": ['"Ковровое искусство Азербайджана" Абдуллаева', 'Abdullayeva "Azerbaijan" carpet'],
        "match_keywords": ["abdullayeva", "ковровое искусство азербайджана"],
        "notes": "Классическая бакинская монография по композициям и технике.",
    },
    {
        "id": "isaev_1932",
        "priority": 1,
        "author": "М. Д. Исаев",
        "title": "Ковровое производство Закавказья",
        "year": "1932",
        "lang": "ru",
        "queries": ['"Ковровое производство Закавказья"', 'Isaev carpet Caucasus 1932'],
        "match_keywords": ["isaev", "ковровое производство закавказья"],
        "notes": "Раннее советское полевое исследование с редкими схемами и таблицами центров ткачества.",
    },
    {
        "id": "muradov_shirvan_guba_ganja",
        "priority": 1,
        "author": "Vidadi Muradov (Видади Мурадов)",
        "title": "Azərbaycan xalçaları: Şirvan, Quba, Gəncə-Qazax, Naxçıvan qrupları (отдельные тома)",
        "year": "2011-2016",
        "lang": "az/en/ru",
        "queries": ['"Vidadi Muradov" carpet', '"Azer-Ilme" Muradov carpet'],
        "match_keywords": ["muradov_shirvan", "muradov_quba", "muradov_naxcivan"],
        "notes": "В реестре есть muradov_2008, muradov_2010_qarabag, muradov_2013; отдельные тома по другим школам отсутствуют.",
    },
    {
        "id": "efendiyev_folk_art",
        "priority": 1,
        "author": "Расим Эфендиев",
        "title": "Декоративно-прикладное искусство Азербайджана (средние века) / Azərbaycan xalq sənəti",
        "year": "1976-2002",
        "lang": "ru/az",
        "queries": ['"Расим Эфендиев" ковр', '"Rasim Efendiyev" Azerbaijan carpet'],
        "match_keywords": ["efendiyev", "эфендиев"],
        "notes": "Анализ семантики мотивов и ранних азербайджанских ковров.",
    },
    # --- Priority 2: Seminal Caucasian & museum monographs ---
    {
        "id": "schurmann_caucasian_rugs",
        "priority": 2,
        "author": "Ulrich Schürmann",
        "title": "Caucasian Rugs (Kaukasische Teppiche)",
        "year": "1965 / 1974",
        "lang": "en/de",
        "queries": ['"Ulrich Schurmann" "Caucasian Rugs"', '"Schürmann" "Kaukasische Teppiche"'],
        "match_keywords": ["schurmann", "schürmann", "caucasian rugs"],
        "notes": "Базовый западный атлас кавказских ковров XIX века с цветными таблицами.",
    },
    {
        "id": "bennett_caucasian_1981",
        "priority": 2,
        "author": "Ian Bennett",
        "title": "Oriental Rugs, Vol. 1: Caucasian",
        "year": "1981",
        "lang": "en",
        "queries": ['"Ian Bennett" "Caucasian" rug', '"Oriental Rugs" "Caucasian" Bennett'],
        "match_keywords": ["ian bennett", "oriental rugs caucasian"],
        "notes": "Более 500 атрибутированных примеров с подробным разбором кайм и медальонов.",
    },
    {
        "id": "tschebull_kazak_1971",
        "priority": 2,
        "author": "Raoul Tschebull",
        "title": "Kazak: Carpets of the Caucasus",
        "year": "1971",
        "lang": "en",
        "queries": ['"Raoul Tschebull" Kazak', '"Carpets of the Caucasus" Tschebull'],
        "match_keywords": ["tschebull", "kazak carpets of the caucasus"],
        "notes": "Ключевой каталог по школе Газах (Lori Pambak, Karachoph, Borchaly, Fachralo).",
    },
    {
        "id": "wright_wertime_1995",
        "priority": 2,
        "author": "Richard E. Wright & John T. Wertime",
        "title": "Caucasian Carpets and Covers: The Weaving Culture",
        "year": "1995",
        "lang": "en",
        "queries": ['"Wright" "Wertime" "Caucasian Carpets"'],
        "match_keywords": ["wright wertime", "caucasian carpets and covers"],
        "notes": "Технический анализ структуры узлов, утков и безворсовых изделий Кавказа.",
    },
    {
        "id": "gans_ruedin_caucasian",
        "priority": 2,
        "author": "Erwin Gans-Ruedin",
        "title": "Caucasian Carpets",
        "year": "1986",
        "lang": "en/fr",
        "queries": ['"Gans-Ruedin" "Caucasian Carpets"'],
        "match_keywords": ["gans-ruedin", "gans ruedin"],
        "notes": "Часть изображений упоминается в PROJECT_CONTEXT, но полной книги с текстом в реестре нет.",
    },
    {
        "id": "dimand_mailey_met",
        "priority": 2,
        "author": "Maurice S. Dimand & Jean Mailey",
        "title": "Oriental Rugs in the Metropolitan Museum of Art",
        "year": "1973",
        "lang": "en",
        "queries": ['"Oriental Rugs in the Metropolitan Museum of Art" Dimand'],
        "match_keywords": ["dimand", "metropolitan museum"],
        "notes": "Публикация MetPublications (часто доступна в открытом PDF!).",
    },
    {
        "id": "martin_1908",
        "priority": 2,
        "author": "F. R. Martin",
        "title": "A History of Oriental Carpets before 1800",
        "year": "1908",
        "lang": "en",
        "queries": ['"History of Oriental Carpets before 1800" Martin'],
        "match_keywords": ["f. r. martin", "before 1800"],
        "notes": "Public domain — классика по драконовым и ранним кавказским/тебризским коврам.",
    },
    {
        "id": "bode_kuhnel_antique",
        "priority": 2,
        "author": "Wilhelm von Bode & Ernst Kühnel",
        "title": "Antique Rugs from the Near East",
        "year": "1922 / 1958",
        "lang": "en/de",
        "queries": ['"Antique Rugs from the Near East" Bode', '"Vorderasiatische Knüpfteppiche"'],
        "match_keywords": ["bode", "kuhnel", "kühnel"],
        "notes": "Public domain — классификация ранних кавказских и тебризских композиций.",
    },
    # --- Priority 3: Flatweaves & specialized catalogs ---
    {
        "id": "wertime_sumak_1998",
        "priority": 3,
        "author": "John T. Wertime",
        "title": "Sumak Bags of Northwest Iran and Transcaucasia",
        "year": "1998",
        "lang": "en",
        "queries": ['"Sumak Bags" Wertime'],
        "match_keywords": ["sumak bags", "wertime"],
        "notes": "Главный справочник по безворсовой технике сумах (Губа-Ширван, Карабах, Тебриз).",
    },
    {
        "id": "yetkin_caucasian_1978",
        "priority": 3,
        "author": "Şerare Yetkin",
        "title": "Early Caucasian Carpets in Turkey (Vols. 1–2)",
        "year": "1978",
        "lang": "en",
        "queries": ['"Early Caucasian Carpets in Turkey" Yetkin'],
        "match_keywords": ["yetkin", "early caucasian carpets"],
        "notes": "Ранние кавказские и драконовые ковры в турецких музеях.",
    },
    {
        "id": "bogolyubov_carpets",
        "priority": 3,
        "author": "А. А. Боголюбов",
        "title": "Carpets of Central Asia (Ковровые изделия Средней Азии)",
        "year": "1908 / 1973",
        "lang": "ru/en",
        "queries": ['"Bogolyubov" carpets', '"Боголюбов" ковровые изделия'],
        "match_keywords": ["bogolyubov", "боголюбов"],
        "notes": "Public domain — сравнительный материал по орнаментике.",
    },
]

GENERAL_BOOK_QUERIES: List[str] = [
    '("Azerbaijan" OR "Azerbaijani") AND ("carpet" OR "carpets" OR "rug" OR "rugs")',
    '("Caucasian rugs" OR "Caucasian carpets" OR "Shirvan" OR "Karabakh" OR "Kazak") AND ("carpet" OR "rug")',
    '"Азербайджанский ковер" OR "Азербайджанские ковры" OR "Ковры Азербайджана"',
]


def load_owned_books() -> Dict[str, Any]:
    """Collect already-owned book/source identifiers from sources_registry.csv & site/model/descriptions."""
    owned: Dict[str, Dict[str, str]] = {}

    reg_path = REPO_ROOT / "sources" / "sources_registry.csv"
    if reg_path.exists():
        with reg_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for row in csv.DictReader(fh):
                sid = (row.get("source_id") or "").strip()
                stype = (row.get("type") or "").lower()
                if not sid:
                    continue
                if any(k in stype for k in ("книг", "pdf", "альбом", "энциклопед", "каталог", "пособие", "сборник")) or sid.startswith(
                    ("kerimov", "muradov", "tagiyeva", "irevan", "symposium", "ahm_", "sahib_")
                ):
                    owned[sid] = {
                        "source_id": sid,
                        "type": row.get("type") or "",
                        "language": row.get("language") or "",
                        "status": row.get("status") or "",
                        "where": "sources/sources_registry.csv",
                    }

    desc_dir = REPO_ROOT / "site" / "model" / "descriptions"
    if desc_dir.exists():
        for p in desc_dir.glob("*.json"):
            owned.setdefault(
                p.stem,
                {
                    "source_id": p.stem,
                    "type": "parsed_book_json",
                    "language": "",
                    "status": "parsed",
                    "where": f"site/model/descriptions/{p.name}",
                },
            )

    return owned


def _matches_owned(title: str, author: str, owned: Dict[str, Dict[str, str]]) -> Optional[str]:
    hay = normalize_term(f"{title} {author}")
    if not hay:
        return None
    # Explicit mappings for books in sources_registry.csv
    known_patterns = {
        "kerimov_vol1": ("kerimov", "керимов"),
        "tagiyeva_enc_2015_v2": ("tagiyeva", "тагиева"),
        "muradov_2010_qarabag": ("muradov", "qarabag", "карабах"),
        "muradov_2008": ("muradov", "мурадов", "2008"),
        "irevan_qrupu": ("irevan", "иреван"),
        "ahm_kovry": ("музей истории азербайджана", "ahm"),
    }
    for sid in owned:
        nsid = normalize_term(sid)
        if nsid and len(nsid) >= 5 and nsid in hay:
            return sid
    for sid, pats in known_patterns.items():
        if sid in owned and all(p in hay for p in pats[:1]) and any(p in hay for p in pats[1:]):
            # Only treat Tagiyeva vol 2 as owned if "vol 2" / "cild 2" / "том 2"
            if sid == "tagiyeva_enc_2015_v2" and not any(v in hay for v in ("2", "ii", "том 2", "cild 2", "vol 2")):
                continue
            return sid
    return None


def search_archive_org(
    session: requests.Session,
    query: str,
    *,
    rows: int = 10,
    delay: float = 1.0,
) -> List[Dict[str, Any]]:
    params = {
        "q": f"({query}) AND mediatype:texts",
        "fl[]": ["identifier", "title", "creator", "year", "language", "downloads", "format"],
        "sort[]": "downloads desc",
        "rows": str(rows),
        "page": "1",
        "output": "json",
    }
    resp = request_with_retry(session, ARCHIVE_SEARCH_URL, params=params, timeout=25)
    polite_sleep(delay)
    if resp is None:
        return []
    try:
        docs = (resp.json().get("response") or {}).get("docs") or []
    except ValueError:
        return []
    return docs


def resolve_archive_pdf(session: requests.Session, identifier: str, delay: float = 0.8) -> Dict[str, Any]:
    """Check Archive.org item metadata for a publicly downloadable PDF (no DRM bypass)."""
    resp = request_with_retry(session, ARCHIVE_META_URL.format(identifier=identifier), timeout=25)
    polite_sleep(delay)
    if resp is None:
        return {"pdf_url": "", "access": "unknown", "size_bytes": 0}
    try:
        meta = resp.json()
    except ValueError:
        return {"pdf_url": "", "access": "unknown", "size_bytes": 0}

    metadata = meta.get("metadata") or {}
    access_restricted = bool(metadata.get("access-restricted-item")) or (
        "inlibrary" in (metadata.get("collection") or [])
    )
    files = meta.get("files") or []

    # Prefer Text PDF / Standard PDF over _bw.pdf or encrypted lcpdf
    best_pdf = None
    for f in files:
        name = str(f.get("name") or "")
        fmt = str(f.get("format") or "").lower()
        if not name.lower().endswith(".pdf") and "pdf" not in fmt:
            continue
        if name.lower().endswith(("_bw.pdf", ".lcpdf")) or f.get("private"):
            continue
        size = int(f.get("size") or 0)
        if best_pdf is None or size > int(best_pdf.get("size") or 0):
            best_pdf = f

    if not best_pdf:
        return {
            "pdf_url": "",
            "access": "borrow_or_no_pdf" if access_restricted else "no_public_pdf",
            "size_bytes": 0,
        }

    fname = urllib.parse.quote(str(best_pdf["name"]))
    return {
        "pdf_url": f"https://archive.org/download/{identifier}/{fname}",
        "access": "borrow_only" if access_restricted else "open_pdf",
        "size_bytes": int(best_pdf.get("size") or 0),
    }


def search_wikimedia_pdfs(session: requests.Session, query: str, limit: int = 8, delay: float = 1.0) -> List[Dict[str, Any]]:
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": f"{query} filetype:pdf",
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
    }
    resp = request_with_retry(session, WIKIMEDIA_API_URL, params=params, timeout=25)
    polite_sleep(delay)
    if resp is None:
        return []
    try:
        pages = (resp.json().get("query") or {}).get("pages") or []
    except ValueError:
        return []
    out: List[Dict[str, Any]] = []
    for p in pages:
        iilist = p.get("imageinfo") or []
        if not iilist:
            continue
        ii = iilist[0]
        if (ii.get("mime") or "").lower() != "application/pdf":
            continue
        title = (p.get("title") or "").replace("File:", "", 1)
        if not any(
            k in title.lower()
            for k in ("carpet", "rug", "textile", "kilim", "sumak", "xalça", "ковр", "ковер", "орнамент", "ткач")
        ):
            continue
        out.append(
            {
                "id": f"wikimedia:{p.get('pageid')}",
                "source": "wikimedia_pdf",
                "title": title,
                "author": "",
                "year": "",
                "page_url": ii.get("descriptionurl") or "",
                "pdf_url": ii.get("url") or "",
                "access": "open_pdf",
                "size_bytes": int(ii.get("size") or 0),
            }
        )
    return out


def download_open_pdf(session: requests.Session, url: str, dest_path: Path, max_mb: int = 120) -> Optional[Dict[str, Any]]:
    try:
        with session.get(url, stream=True, timeout=60) as resp:
            if resp.status_code != 200:
                LOGGER.info("PDF download skipped (HTTP %d): %s", resp.status_code, url)
                return None
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "html" in ctype:
                LOGGER.info("PDF URL returned HTML (likely login/borrow gate): %s", url)
                return None
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest_path.with_suffix(".pdf.tmp")
            h = hashlib.sha256()
            total = 0
            limit_bytes = max_mb * 1024 * 1024
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > limit_bytes:
                        tmp.unlink(missing_ok=True)
                        LOGGER.warning("PDF exceeds %d MB cap, skipping: %s", max_mb, url)
                        return None
                    fh.write(chunk)
                    h.update(chunk)
            with tmp.open("rb") as fh:
                magic = fh.read(5)
            if magic != b"%PDF-":
                tmp.unlink(missing_ok=True)
                LOGGER.info("Downloaded file is not a valid PDF (%r): %s", magic, url)
                return None
            tmp.replace(dest_path)
            return {"local_path": str(dest_path), "size_bytes": total, "sha256": h.hexdigest()}
    except Exception as exc:
        LOGGER.warning("Error downloading PDF %s: %s", url, exc)
        return None


def run_book_hunter(
    *,
    staging_dir: Optional[Path] = None,
    max_queries: int = 8,
    max_downloads: int = 2,
    delay: float = 1.0,
) -> Dict[str, Any]:
    base = Path(staging_dir) if staging_dir else STAGING_DIR
    books_dir = base / "books"
    pdfs_dir = books_dir / "pdfs"
    state_path = books_dir / "state" / "seen_books.json"
    books_dir.mkdir(parents=True, exist_ok=True)
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)

    seen_books: Dict[str, Any] = {}
    if state_path.exists():
        try:
            seen_books = json.loads(state_path.read_text(encoding="utf-8"))
        except ValueError:
            seen_books = {}

    owned = load_owned_books()
    session = make_session()

    found_items: Dict[str, Dict[str, Any]] = {}
    queries_run = 0

    # 1. Search Archive.org for priority wishlist items
    for wb in PRIORITY_BOOKS:
        if queries_run >= max_queries:
            break
        q = wb["queries"][0]
        queries_run += 1
        LOGGER.info("[BookHunter] Searching Archive.org for priority %d: %s", wb["priority"], wb["title"][:60])
        docs = search_archive_org(session, q, rows=5, delay=delay)
        for doc in docs:
            ident = doc.get("identifier") or ""
            if not ident:
                continue
            key = f"archive:{ident}"
            if key in found_items:
                continue
            title = str(doc.get("title") or ident)
            creator = doc.get("creator")
            author = ", ".join(creator) if isinstance(creator, list) else str(creator or "")
            owned_match = _matches_owned(title, author, owned)
            pdf_info = resolve_archive_pdf(session, ident, delay=delay * 0.7)
            found_items[key] = {
                "id": key,
                "source": "archive_org",
                "wishlist_id": wb["id"],
                "priority": wb["priority"],
                "title": title,
                "author": author,
                "year": str(doc.get("year") or ""),
                "page_url": f"https://archive.org/details/{ident}",
                "pdf_url": pdf_info["pdf_url"],
                "access": pdf_info["access"],
                "size_bytes": pdf_info["size_bytes"],
                "already_owned_as": owned_match or "",
                "status": "already_owned" if owned_match else ("open_pdf_found" if pdf_info["access"] == "open_pdf" else pdf_info["access"]),
                "discovered_at": utc_now_iso(),
            }

    # 2. General Azerbaijani/Caucasian carpet PDF search (Archive.org + Wikimedia)
    for gq in GENERAL_BOOK_QUERIES:
        if queries_run >= max_queries:
            break
        queries_run += 1
        for doc in search_archive_org(session, gq, rows=6, delay=delay):
            ident = doc.get("identifier") or ""
            if not ident or f"archive:{ident}" in found_items:
                continue
            title = str(doc.get("title") or ident)
            creator = doc.get("creator")
            author = ", ".join(creator) if isinstance(creator, list) else str(creator or "")
            owned_match = _matches_owned(title, author, owned)
            pdf_info = resolve_archive_pdf(session, ident, delay=delay * 0.7)
            found_items[f"archive:{ident}"] = {
                "id": f"archive:{ident}",
                "source": "archive_org",
                "wishlist_id": "",
                "priority": 2,
                "title": title,
                "author": author,
                "year": str(doc.get("year") or ""),
                "page_url": f"https://archive.org/details/{ident}",
                "pdf_url": pdf_info["pdf_url"],
                "access": pdf_info["access"],
                "size_bytes": pdf_info["size_bytes"],
                "already_owned_as": owned_match or "",
                "status": "already_owned" if owned_match else ("open_pdf_found" if pdf_info["access"] == "open_pdf" else pdf_info["access"]),
                "discovered_at": utc_now_iso(),
            }

    for wq in ("Azerbaijan carpet", "Caucasian rug"):
        for item in search_wikimedia_pdfs(session, wq, limit=6, delay=delay):
            if item["id"] not in found_items:
                owned_match = _matches_owned(item["title"], item.get("author", ""), owned)
                item["wishlist_id"] = ""
                item["priority"] = 2
                item["already_owned_as"] = owned_match or ""
                item["status"] = "already_owned" if owned_match else "open_pdf_found"
                item["discovered_at"] = utc_now_iso()
                found_items[item["id"]] = item

    # 3. Download up to max_downloads new open-access PDFs
    downloaded: List[Dict[str, Any]] = []
    for key, item in sorted(found_items.items(), key=lambda kv: (kv[1]["priority"], kv[0])):
        if len(downloaded) >= max_downloads:
            break
        if item["already_owned_as"] or item["access"] != "open_pdf" or not item["pdf_url"]:
            continue
        if key in seen_books and Path(seen_books[key].get("local_path", "")).exists():
            item["local_path"] = seen_books[key]["local_path"]
            continue
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", item["title"])[:60].strip("_") or "book"
        dest = pdfs_dir / f"{slug}_{hashlib.sha1(key.encode()).hexdigest()[:8]}.pdf"
        res = download_open_pdf(session, item["pdf_url"], dest)
        if res:
            item["local_path"] = res["local_path"]
            item["sha256"] = res["sha256"]
            item["size_bytes"] = res["size_bytes"]
            item["status"] = "downloaded"
            seen_books[key] = item
            downloaded.append(item)
            LOGGER.info("[BookHunter] Downloaded PDF -> %s (%.2f MB)", dest.name, res["size_bytes"] / (1024 * 1024))

    # Merge into persistent catalog
    catalog_path = books_dir / "books_catalog.json"
    prev_found: Dict[str, Any] = {}
    if catalog_path.exists():
        try:
            prev_found = {x["id"]: x for x in (json.loads(catalog_path.read_text(encoding="utf-8")).get("found_books") or []) if x.get("id")}
        except Exception:
            prev_found = {}
    prev_found.update(found_items)

    wishlist_status = []
    for wb in PRIORITY_BOOKS:
        matched_found = [v for v in prev_found.values() if v.get("wishlist_id") == wb["id"]]
        wishlist_status.append(
            {
                "id": wb["id"],
                "priority": wb["priority"],
                "author": wb["author"],
                "title": wb["title"],
                "year": wb["year"],
                "notes": wb["notes"],
                "found_candidates_count": len(matched_found),
                "open_pdf_urls": [v["pdf_url"] for v in matched_found if v.get("access") == "open_pdf" and v.get("pdf_url")],
            }
        )

    catalog_payload = {
        "updated_at": utc_now_iso(),
        "owned_sources_count": len(owned),
        "owned_sources": list(owned.values()),
        "priority_wishlist": wishlist_status,
        "found_books_count": len(prev_found),
        "found_books": sorted(prev_found.values(), key=lambda x: (x.get("priority", 9), x.get("id", ""))),
    }
    atomic_write_json(catalog_path, catalog_payload)
    atomic_write_json(state_path, seen_books)

    return {
        "queries_run": queries_run,
        "owned_sources_count": len(owned),
        "found_this_run": len(found_items),
        "open_pdfs_found": sum(1 for v in found_items.values() if v.get("access") == "open_pdf" and not v.get("already_owned_as")),
        "downloaded_count": len(downloaded),
        "downloaded": downloaded,
        "catalog_path": str(catalog_path),
        "found_preview": list(found_items.values())[:15],
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CARPETS.WIKI Priority PDF Book Hunter")
    p.add_argument("--staging-dir", default=str(STAGING_DIR), help="Staging root directory.")
    p.add_argument("--max-queries", type=int, default=8, help="Max Archive.org queries per run.")
    p.add_argument("--max-downloads", type=int, default=2, help="Max open-access PDFs to download per run.")
    p.add_argument("--delay", type=float, default=1.0, help="Polite delay between requests (sec).")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    summary = run_book_hunter(
        staging_dir=Path(args.staging_dir),
        max_queries=args.max_queries,
        max_downloads=args.max_downloads,
        delay=args.delay,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
