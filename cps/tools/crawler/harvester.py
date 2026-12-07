#!/usr/bin/env python3
"""Link 1 (Harvester / Агент-проныра) for CARPETS.WIKI.

Discovers and downloads carpet photographs and metadata from open sources:
  1. Wikimedia Commons API (priority 1: Azerbaijani carpets; priority 2: Caucasian carpets)
  2. Victoria and Albert Museum (V&A) Open API v2
  3. Auction house adapters (Rippon Boswell, Sotheby's, Christie's) — open HTML/JSON-LD pages
     with strict rate-limiting and zero anti-bot bypass.

Outputs each unique finding into:
  staging/incoming/<hash_id>/
    ├── image_raw.jpg   (highest available resolution, RGB JPEG)
    └── meta_raw.json   (source URL, description, tags, provenance, timestamp)

Strictly isolated from cps/rugs.py and never writes to production API endpoints.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests
from bs4 import BeautifulSoup

# Allow running both as module (`python3 -m cps.tools.crawler.harvester`) and directly as script
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from cps.tools.crawler.common import (
    DEFAULT_DAILY_LIMIT,
    MAX_DAILY_LIMIT,
    STAGING_DIR,
    atomic_write_json,
    compute_bytes_sha1,
    compute_hash_id,
    ensure_staging_dirs,
    load_catalog_urls,
    load_dotenv_file,
    load_seen,
    normalize_and_save_jpg,
    polite_sleep,
    prefilter_non_rug,
    save_seen,
    strip_html,
    utc_now_iso,
)

LOGGER = logging.getLogger("carpets.harvester")

USER_AGENT = (
    "CarpetsWikiHarvester/1.0 "
    "(https://carpets.wiki; research digital encyclopedia of Azerbaijani carpets) "
    "python-requests"
)

# Priority 1: Azerbaijani carpets (real Wikimedia Commons category names + school subcategories)
# Priority 2 (optional via --include-caucasus): broader Caucasian carpets
WIKIMEDIA_AZ_CATEGORIES: List[Tuple[int, str]] = [
    (1, "Rugs and carpets of Azerbaijan"),
    (1, "Şirvan carpet school"),
    (1, "Karabakh carpet school"),
    (1, "Quba carpet school"),
    (1, "Gəncə carpet school"),
    (1, "Ganja carpet school"),
    (1, "Absheron carpet school"),
    (1, "Tabriz carpet school"),
    (1, "Rugs and carpets of Tabriz"),
    (1, "Azerbaijani carpets in the Victoria and Albert Museum"),
    (1, "Museum of Azerbaijan Carpet and Applied Art"),
    (1, "Kazak rugs"),
    (1, "Carpets from Azerbaijan"),
    (1, "Shirvan rugs"),
    (1, "Karabakh rugs"),
    (1, "Guba rugs"),
]

WIKIMEDIA_CAUCASUS_CATEGORIES: List[Tuple[int, str]] = [
    (2, "Caucasian carpets and rugs"),
    (2, "Dragon carpets"),
    (2, "Derbent rugs and carpets"),
]

# Skip unrelated regional subcategories when focusing on Azerbaijani carpets
WIKIMEDIA_EXCLUDE_SUBCAT_TOKENS = (
    "armenia",
    "armenian",
    "chechen",
    "istang",
    "sharoy",
    "georgia (country)",
    "ossetia",
    "dagestan",
    "turkmen",
    "baluch",
    "anatolian",
)

VAM_QUERIES: List[Tuple[int, str]] = [
    (1, "Azerbaijan carpet"),
    (1, "Shirvan"),
    (1, "Karabakh"),
    (1, "Kuba rug"),
    (1, "Quba carpet"),
    (1, "Kazak rug"),
    (1, "Ganja carpet"),
    (1, "Baku carpet"),
    (1, "Tabriz carpet"),
    (1, "Sumak"),
]

AIC_QUERIES: List[Tuple[int, str]] = [
    (1, "Shirvan"),
    (1, "Karabakh"),
    (1, "Kazak"),
    (1, "Kuba"),
    (1, "Azerbaijan"),
    (1, "Tabriz"),
    (1, "Sumak"),
]

AUCTION_SEARCH_QUERIES: List[Tuple[int, str]] = [
    (1, "Shirvan"),
    (1, "Karabakh"),
    (1, "Kuba"),
    (1, "Kazak"),
    (1, "Azerbaijan carpet"),
    (1, "Tabriz"),
]

WIKIMEDIA_CATEGORIES = WIKIMEDIA_AZ_CATEGORIES

# Eurasian Carpet DNA regional discovery packs (Persia -> Caucasus -> Anatolia -> Central Asia -> Xinjiang -> China)
REGION_PACKS: Dict[str, Dict[str, List[Tuple[int, str]]]] = {
    "caucasus": {
        "wikimedia": WIKIMEDIA_CATEGORIES,
        "vam": VAM_QUERIES,
        "cleveland": [
            (1, "Shirvan"),
            (1, "Karabakh"),
            (1, "Kazak"),
            (1, "Kuba"),
            (1, "Azerbaijan carpet"),
            (2, "Caucasian carpet"),
        ],
        "web": [
            (1, "antique Shirvan rug museum collection high resolution"),
            (1, "antique Karabakh carpet museum archive"),
            (1, "Azerbaijani sumak kilim zili antique flatweave"),
        ],
        "auction": AUCTION_SEARCH_QUERIES,
    },
    "persia": {
        "wikimedia": [
            (1, "Persian rugs and carpets"),
            (1, "Carpets of Isfahan"),
            (1, "Carpets of Kashan"),
            (1, "Carpets of Kerman"),
            (1, "Safavid carpets"),
            (2, "Kurdish rugs and carpets"),
        ],
        "vam": [
            (1, "Persian carpet"),
            (1, "Isfahan carpet"),
            (1, "Kashan rug"),
            (1, "Kerman carpet"),
            (1, "Herat carpet"),
        ],
        "cleveland": [
            (1, "Persian carpet"),
            (1, "Isfahan rug"),
            (1, "Kashan carpet"),
            (1, "Herat rug"),
        ],
        "web": [
            (1, "Safavid Persian medallion carpet museum high resolution"),
            (1, "antique Northwest Persian Kurdish rug museum"),
        ],
        "auction": [(1, "Isfahan carpet"), (1, "Herat rug"), (1, "Northwest Persian rug")],
    },
    "anatolia": {
        "wikimedia": [
            (1, "Rugs and carpets of Turkey"),
            (1, "Anatolian rugs and carpets"),
            (1, "Ushak carpets"),
            (1, "Lotto carpets"),
            (1, "Holbein carpets"),
            (2, "Bergama rugs"),
        ],
        "vam": [
            (1, "Anatolian carpet"),
            (1, "Ushak carpet"),
            (1, "Konya rug"),
            (1, "Bergama rug"),
            (2, "Turkish kilim"),
        ],
        "cleveland": [(1, "Anatolian rug"), (1, "Ushak carpet"), (1, "Turkish carpet")],
        "web": [(1, "antique Anatolian Ushak Konya rug museum collection")],
        "auction": [(1, "Ushak"), (1, "Anatolian rug"), (1, "Bergama")],
    },
    "central_asia": {
        "wikimedia": [
            (1, "Turkmen rugs and carpets"),
            (1, "Tekke rugs"),
            (1, "Yomut rugs"),
            (2, "Bukhara rugs"),
            (2, "Central Asian rugs and carpets"),
        ],
        "vam": [
            (1, "Turkmen carpet"),
            (1, "Tekke rug"),
            (1, "Yomud carpet"),
            (2, "Bukhara carpet"),
        ],
        "cleveland": [(1, "Turkmen rug"), (1, "Tekke"), (2, "Central Asian carpet")],
        "web": [(1, "antique Turkmen Tekke Yomud main carpet museum")],
        "auction": [(1, "Turkmen main carpet"), (1, "Tekke"), (1, "Yomud")],
    },
    "east_turkestan": {
        "wikimedia": [
            (1, "Khotan rugs"),
            (1, "East Turkestan rugs and carpets"),
            (2, "Xinjiang carpets"),
        ],
        "vam": [(1, "Khotan carpet"), (1, "Yarkand carpet"), (1, "East Turkestan rug")],
        "cleveland": [(1, "Khotan rug"), (1, "East Turkestan carpet")],
        "web": [(1, "antique Khotan Yarkand Silk Road carpet museum")],
        "auction": [(1, "Khotan"), (1, "Yarkand"), (1, "East Turkestan")],
    },
    "china": {
        "wikimedia": [
            (1, "Chinese rugs and carpets"),
            (1, "Ningxia rugs"),
            (2, "Tibetan rugs"),
        ],
        "vam": [(1, "Chinese carpet"), (1, "Ningxia rug"), (1, "Baotou rug"), (2, "Beijing carpet")],
        "cleveland": [(1, "Chinese rug"), (1, "Ningxia carpet")],
        "web": [(1, "antique Ningxia Qing dynasty dragon cloud carpet museum")],
        "auction": [(1, "Ningxia"), (1, "Chinese antique rug"), (2, "Baotou")],
    },
}


def build_region_queries(regions: Optional[Sequence[str]] = None) -> Dict[str, List[Tuple[int, str]]]:
    """Merge discovery queries across requested Eurasian regions (or 'all')."""
    req = [r.strip().lower() for r in (regions or ["caucasus"]) if r and r.strip()]
    if not req or "all" in req or "eurasia_all" in req:
        active = list(REGION_PACKS.keys())
    else:
        active = [r for r in req if r in REGION_PACKS] or ["caucasus"]

    merged: Dict[str, List[Tuple[int, str]]] = {
        "wikimedia": [],
        "vam": [],
        "cleveland": [],
        "web": [],
        "auction": [],
    }
    for reg in active:
        pack = REGION_PACKS[reg]
        for k in merged:
            for item in pack.get(k, []):
                if item not in merged[k]:
                    merged[k].append(item)
    return merged

SUPPORTED_IMAGE_MIMES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/tiff",
}

MAX_DIRECT_DOWNLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety cap before falling back to thumb
MIN_IMAGE_DIMENSION = 250


@dataclass
class RawCandidate:
    source: str
    priority: int
    source_url: str
    image_url: str
    title: str
    description: str = ""
    raw_tags: List[str] = field(default_factory=list)
    museum: str = ""
    inv: str = ""
    place_raw: str = ""
    date_raw: str = ""
    size_raw: str = ""
    technique_raw: str = ""
    license: str = ""
    author: str = ""
    remote_sha1: str = ""
    fallback_image_url: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


def make_session(timeout: int = 30) -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9,ru;q=0.7",
        }
    )
    s.timeout = timeout  # type: ignore[attr-defined]
    return s


def request_with_retry(
    session: requests.Session,
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = 30,
    max_retries: int = 3,
    base_delay: float = 2.0,
) -> Optional[requests.Response]:
    """Polite GET with exponential backoff on 429/5xx. Never bypasses 403/CAPTCHA."""
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            LOGGER.warning("Network error for %s (attempt %d/%d): %s", url, attempt + 1, max_retries, exc)
            polite_sleep(base_delay * (2**attempt))
            continue

        if resp.status_code == 200:
            return resp
        if resp.status_code in (429, 500, 502, 503, 504):
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else base_delay * (2**attempt)
            LOGGER.warning("HTTP %d from %s — backing off %.1fs", resp.status_code, url, wait_s)
            polite_sleep(min(wait_s, 30.0))
            continue
        if resp.status_code in (401, 403):
            LOGGER.info("HTTP %d (access/anti-bot restricted) for %s — skipping cleanly.", resp.status_code, url)
            return None
        LOGGER.warning("HTTP %d for %s — skipping.", resp.status_code, url)
        return None
    return None


def looks_like_antibot_html(html: str) -> bool:
    low = html[:15000].lower()
    markers = (
        "captcha",
        "cf-turnstile",
        "verify you are human",
        "access denied",
        "please enable js and disable any ad blocker",
        "datadome",
        "perimeterx",
    )
    return any(m in low for m in markers)


# ---------------------------------------------------------------------------
# Source 1: Wikimedia Commons API
# ---------------------------------------------------------------------------
class WikimediaHarvester:
    API_URL = "https://commons.wikimedia.org/w/api.php"

    def __init__(
        self,
        session: requests.Session,
        categories: Optional[Sequence[Tuple[int, str]]] = None,
        delay: float = 1.5,
        include_subcats: bool = True,
        include_caucasus: bool = False,
    ) -> None:
        self.session = session
        default_cats = list(WIKIMEDIA_AZ_CATEGORIES)
        if include_caucasus:
            default_cats.extend(WIKIMEDIA_CAUCASUS_CATEGORIES)
        self.categories = list(categories or default_cats)
        self.delay = delay
        self.include_subcats = include_subcats
        self.include_caucasus = include_caucasus

    def _query_category(
        self,
        category_name: str,
        priority: int,
        max_items: int,
        gcmcontinue: Optional[str] = None,
    ) -> Tuple[List[RawCandidate], List[str], Optional[str]]:
        params: Dict[str, Any] = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "generator": "categorymembers",
            "gcmtitle": f"Category:{category_name}",
            "gcmtype": "file|subcat" if self.include_subcats else "file",
            "gcmlimit": str(min(max_items, 50)),
            "prop": "imageinfo|categories",
            "iiprop": "url|size|mime|extmetadata|sha1",
            "iiurlwidth": "2400",
            "cllimit": "30",
        }
        if gcmcontinue:
            params["gcmcontinue"] = gcmcontinue

        resp = request_with_retry(self.session, self.API_URL, params=params)
        if resp is None:
            return [], [], None

        try:
            data = resp.json()
        except ValueError:
            LOGGER.warning("Non-JSON response from Wikimedia for Category:%s", category_name)
            return [], [], None

        pages = (data.get("query") or {}).get("pages") or []
        candidates: List[RawCandidate] = []
        subcats: List[str] = []

        for page in pages:
            ns = page.get("ns")
            title = page.get("title") or ""
            if ns == 14 and title.startswith("Category:"):
                subcats.append(title[len("Category:") :])
                continue
            if ns != 6:  # File namespace
                continue
            cand = self._page_to_candidate(page, priority=priority, seed_category=category_name)
            if cand is not None:
                candidates.append(cand)

        next_cont = (data.get("continue") or {}).get("gcmcontinue")
        return candidates, subcats, next_cont

    def fetch_by_urls(self, urls: Sequence[str], priority: int = 1) -> List[RawCandidate]:
        """Fetch metadata & full image URLs for explicit Wikimedia Commons File URLs."""
        titles: List[str] = []
        for raw_url in urls:
            parsed = urllib.parse.urlparse(raw_url.strip())
            if "wikimedia.org" not in parsed.netloc and "wikipedia.org" not in parsed.netloc:
                continue
            m = re.search(r"(File:[^#?]+)", urllib.parse.unquote(parsed.path))
            if m:
                titles.append(m.group(1).replace("_", " "))
        if not titles:
            return []

        candidates: List[RawCandidate] = []
        for idx in range(0, len(titles), 20):
            batch = titles[idx : idx + 20]
            params = {
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "titles": "|".join(batch),
                "prop": "imageinfo|categories",
                "iiprop": "url|size|mime|extmetadata|sha1",
                "iiurlwidth": "2400",
                "cllimit": "30",
            }
            resp = request_with_retry(self.session, self.API_URL, params=params)
            polite_sleep(self.delay)
            if resp is None:
                continue
            pages = (resp.json().get("query") or {}).get("pages") or []
            for page in pages:
                if page.get("missing"):
                    continue
                cand = self._page_to_candidate(page, priority=priority, seed_category="explicit_url")
                if cand is not None:
                    candidates.append(cand)
        return candidates

    def _page_to_candidate(
        self, page: Dict[str, Any], *, priority: int, seed_category: str
    ) -> Optional[RawCandidate]:
        iilist = page.get("imageinfo") or []
        if not iilist:
            return None
        ii = iilist[0]
        mime = (ii.get("mime") or "").lower()
        if mime not in SUPPORTED_IMAGE_MIMES:
            return None

        width = int(ii.get("width") or 0)
        height = int(ii.get("height") or 0)
        if min(width, height) and min(width, height) < MIN_IMAGE_DIMENSION:
            return None

        size_bytes = int(ii.get("size") or 0)
        orig_url = ii.get("url") or ""
        thumb_url = ii.get("thumburl") or ""
        if not orig_url and not thumb_url:
            return None

        # Prefer full original for standard JPEG/PNG under cap; otherwise high-res 2400px thumb
        if mime in ("image/jpeg", "image/jpg", "image/png") and (size_bytes == 0 or size_bytes <= MAX_DIRECT_DOWNLOAD_BYTES):
            image_url = orig_url or thumb_url
            fallback_url = thumb_url if thumb_url != image_url else ""
        else:
            image_url = thumb_url or orig_url
            fallback_url = orig_url if orig_url != image_url else ""

        ext = ii.get("extmetadata") or {}

        def _meta(key: str) -> str:
            return strip_html((ext.get(key) or {}).get("value") or "")

        title = (page.get("title") or "").replace("File:", "", 1).strip()
        page_url = ii.get("descriptionurl") or (
            "https://commons.wikimedia.org/wiki/"
            + urllib.parse.quote((page.get("title") or "").replace(" ", "_"))
        )
        categories = [
            (c.get("title") or "").replace("Category:", "", 1)
            for c in (page.get("categories") or [])
            if c.get("title")
        ]
        if seed_category and seed_category not in categories:
            categories.insert(0, seed_category)

        desc_parts = [
            _meta("ImageDescription"),
            _meta("ObjectName"),
            _meta("Credit"),
            _meta("Institution"),
        ]
        description = " | ".join(p for p in desc_parts if p)

        return RawCandidate(
            source="wikimedia",
            priority=priority,
            source_url=page_url,
            image_url=image_url,
            fallback_image_url=fallback_url,
            title=_meta("ObjectName") or title,
            description=description,
            raw_tags=categories,
            museum=_meta("Institution") or _meta("Credit"),
            inv=_meta("Accession number"),
            date_raw=_meta("DateTimeOriginal") or _meta("DateTime"),
            size_raw=_meta("Dimensions"),
            license=_meta("LicenseShortName") or _meta("License"),
            author=_meta("Artist"),
            remote_sha1=ii.get("sha1") or "",
            extra={
                "wiki_title": page.get("title") or "",
                "seed_category": seed_category,
                "orig_width": width,
                "orig_height": height,
                "mime": mime,
                "size_bytes": size_bytes,
            },
        )

    def discover(self, limit: int) -> Iterable[RawCandidate]:
        visited_cats = set()
        queue: List[Tuple[int, str, int]] = [(prio, cat, 0) for prio, cat in self.categories]
        yielded = 0

        while queue and yielded < limit:
            prio, cat, depth = queue.pop(0)
            norm_cat = cat.strip().lower()
            if norm_cat in visited_cats:
                continue
            visited_cats.add(norm_cat)

            cont: Optional[str] = None
            pages_fetched = 0
            while yielded < limit and pages_fetched < 8:
                cands, subcats, cont = self._query_category(cat, prio, max_items=min(50, limit * 2), gcmcontinue=cont)
                pages_fetched += 1
                polite_sleep(self.delay)

                if depth < 2 and self.include_subcats:
                    for sc in subcats[:15]:
                        sc_low = sc.lower()
                        if not self.include_caucasus and any(tok in sc_low for tok in WIKIMEDIA_EXCLUDE_SUBCAT_TOKENS):
                            continue
                        if sc_low not in visited_cats:
                            queue.append((prio, sc, depth + 1))

                for cand in cands:
                    yield cand
                    yielded += 1
                    if yielded >= limit:
                        return

                if not cont:
                    break


# ---------------------------------------------------------------------------
# Source 2: Victoria and Albert Museum (V&A) Open API v2
# ---------------------------------------------------------------------------
class VAMHarvester:
    SEARCH_URL = "https://api.vam.ac.uk/v2/objects/search"
    OBJECT_URL = "https://api.vam.ac.uk/v2/object/{system_number}"

    def __init__(
        self,
        session: requests.Session,
        queries: Optional[Sequence[Tuple[int, str]]] = None,
        delay: float = 1.5,
        fetch_details: bool = True,
    ) -> None:
        self.session = session
        self.queries = list(queries or VAM_QUERIES)
        self.delay = delay
        self.fetch_details = fetch_details

    def _fetch_object_detail(self, system_number: str) -> Dict[str, Any]:
        resp = request_with_retry(self.session, self.OBJECT_URL.format(system_number=system_number))
        polite_sleep(self.delay * 0.6)
        if resp is None:
            return {}
        try:
            return resp.json().get("record") or {}
        except ValueError:
            return {}

    def discover(self, limit: int) -> Iterable[RawCandidate]:
        seen_sys = set()
        yielded = 0

        for prio, query in self.queries:
            if yielded >= limit:
                return
            for page_num in range(1, 6):
                if yielded >= limit:
                    return
                params = {
                    "q": query,
                    "images_exist": "1",
                    "page_size": "25",
                    "page": str(page_num),
                }
                resp = request_with_retry(self.session, self.SEARCH_URL, params=params)
                polite_sleep(self.delay)
                if resp is None:
                    break
                try:
                    records = resp.json().get("records") or []
                except ValueError:
                    break
                if not records:
                    break

                for rec in records:
                    sys_num = rec.get("systemNumber") or ""
                    img_id = rec.get("_primaryImageId") or ""
                    if not sys_num or not img_id or sys_num in seen_sys:
                        continue
                    seen_sys.add(sys_num)
                    obj_type = (rec.get("objectType") or "").lower()
                    if obj_type and not any(w in obj_type for w in ("carpet", "rug", "kilim", "flatweave", "textile", "hanging", "cover")):
                        continue

                    detail = self._fetch_object_detail(sys_num) if self.fetch_details else {}
                    title = rec.get("_primaryTitle") or detail.get("objectType") or f"V&A {sys_num}"
                    desc_parts = [
                        detail.get("summaryDescription") or "",
                        detail.get("physicalDescription") or "",
                        detail.get("historicalContext") or "",
                    ]
                    description = strip_html(" | ".join(p for p in desc_parts if p))

                    tags = [query, rec.get("objectType") or ""]
                    for cat in detail.get("categories") or []:
                        if isinstance(cat, dict) and cat.get("text"):
                            tags.append(cat["text"])
                    for mat in detail.get("materials") or []:
                        if isinstance(mat, dict) and mat.get("text"):
                            tags.append(mat["text"])

                    image_url = f"https://framemark.vam.ac.uk/collections/{img_id}/full/!2500,2500/0/default.jpg"
                    fallback_url = f"https://framemark.vam.ac.uk/collections/{img_id}/full/full/0/default.jpg"
                    source_url = f"https://collections.vam.ac.uk/item/{sys_num}/"

                    yield RawCandidate(
                        source="vam",
                        priority=prio,
                        source_url=source_url,
                        image_url=image_url,
                        fallback_image_url=fallback_url,
                        title=strip_html(title),
                        description=description,
                        raw_tags=[t for t in dict.fromkeys(tags) if t],
                        museum="Victoria and Albert Museum",
                        inv=detail.get("accessionNumber") or sys_num,
                        place_raw=rec.get("_primaryPlace") or "",
                        date_raw=rec.get("_primaryDate") or "",
                        size_raw=strip_html(detail.get("dimensionsNote") or ""),
                        technique_raw=strip_html(detail.get("materialsAndTechniques") or ""),
                        license="V&A Open Access / Research",
                        extra={"system_number": sys_num, "primary_image_id": img_id, "query": query},
                    )
                    yielded += 1
                    if yielded >= limit:
                        return


CLEVELAND_QUERIES: List[Tuple[int, str]] = [
    (1, "Shirvan"),
    (1, "Karabakh"),
    (1, "Kazak"),
    (1, "Kuba"),
    (1, "Azerbaijan carpet"),
    (1, "Tabriz"),
]

WEB_DISCOVERY_QUERIES: List[Tuple[int, str]] = [
    (1, "antique Shirvan rug museum collection high resolution"),
    (1, "antique Karabakh carpet museum archive"),
    (1, "antique Kuba Quba carpet collection"),
    (1, "antique Kazak Gazakh rug provenance"),
    (1, "Azerbaijani sumak kilim zili antique flatweave"),
    (2, "Caucasian dragon carpet antique museum"),
]


# ---------------------------------------------------------------------------
# Source 3b: Cleveland Museum of Art Open Access API
# ---------------------------------------------------------------------------
class ClevelandHarvester:
    SEARCH_URL = "https://openaccess-api.clevelandart.org/api/artworks/"

    def __init__(
        self,
        session: requests.Session,
        queries: Optional[Sequence[Tuple[int, str]]] = None,
        delay: float = 1.0,
    ) -> None:
        self.session = session
        self.queries = list(queries or CLEVELAND_QUERIES)
        self.delay = delay

    def discover(self, limit: int) -> Iterable[RawCandidate]:
        seen_ids = set()
        yielded = 0

        for prio, query in self.queries:
            if yielded >= limit:
                return
            for skip in (0, 30, 60):
                if yielded >= limit:
                    return
                resp = request_with_retry(
                    self.session,
                    self.SEARCH_URL,
                    params={"q": query, "has_image": "1", "cc0": "1", "limit": "30", "skip": str(skip)},
                    timeout=25,
                )
                polite_sleep(self.delay)
                if resp is None:
                    break
                try:
                    items = resp.json().get("data") or []
                except ValueError:
                    break
                if not items:
                    break

                for obj in items:
                    oid = obj.get("id")
                    if not oid or oid in seen_ids:
                        continue
                    seen_ids.add(oid)
                    images = obj.get("images") or {}
                    img_url = ((images.get("print") or {}).get("url")) or ((images.get("web") or {}).get("url")) or ""
                    if not img_url:
                        continue
                    fallback_url = ((images.get("web") or {}).get("url")) or ""
                    if fallback_url == img_url:
                        fallback_url = ""

                    title = obj.get("title") or f"Cleveland {oid}"
                    cls_low = (obj.get("type") or "").lower()
                    if not any(w in title.lower() for w in ("rug", "carpet", "kilim", "sumak", "cover", "prayer")):
                        if not any(w in cls_low for w in ("rug", "carpet")):
                            continue

                    tags = [query, obj.get("type") or "", obj.get("culture") and ", ".join(obj.get("culture") or []) or ""]
                    desc = " | ".join(
                        p
                        for p in (
                            obj.get("tombstone") or "",
                            obj.get("technique") or "",
                            obj.get("description") or "",
                        )
                        if p
                    )
                    yield RawCandidate(
                        source="cleveland",
                        priority=prio,
                        source_url=obj.get("url") or f"https://www.clevelandart.org/art/{obj.get('accession_number') or oid}",
                        image_url=img_url,
                        fallback_image_url=fallback_url,
                        title=strip_html(title),
                        description=strip_html(desc),
                        raw_tags=[t for t in dict.fromkeys(tags) if t],
                        museum="Cleveland Museum of Art",
                        inv=str(obj.get("accession_number") or oid),
                        date_raw=obj.get("creation_date") or "",
                        size_raw=obj.get("measurements") or "",
                        technique_raw=obj.get("technique") or "",
                        license="CC0 1.0 (Cleveland Open Access)",
                        extra={"object_id": oid, "query": query},
                    )
                    yielded += 1
                    if yielded >= limit:
                        return


# ---------------------------------------------------------------------------
# Source 3c: Art Institute of Chicago (AIC) Open API v1
# ---------------------------------------------------------------------------
class AICHarvester:
    SEARCH_URL = "https://api.artic.edu/api/v1/artworks/search"
    FIELDS = "id,title,image_id,date_display,place_of_origin,dimensions,medium_display,main_reference_number,classification_title"

    def __init__(
        self,
        session: requests.Session,
        queries: Optional[Sequence[Tuple[int, str]]] = None,
        delay: float = 0.8,
    ) -> None:
        self.session = session
        self.queries = list(queries or AIC_QUERIES)
        self.delay = delay

    def discover(self, limit: int) -> Iterable[RawCandidate]:
        seen_ids = set()
        yielded = 0

        for prio, query in self.queries:
            if yielded >= limit:
                return
            for page_num in range(1, 5):
                if yielded >= limit:
                    return
                resp = request_with_retry(
                    self.session,
                    self.SEARCH_URL,
                    params={"q": query, "limit": "25", "page": str(page_num), "fields": self.FIELDS},
                    timeout=25,
                )
                polite_sleep(self.delay)
                if resp is None:
                    break
                try:
                    data = resp.json().get("data") or []
                except ValueError:
                    break
                if not data:
                    break

                for obj in data:
                    oid = obj.get("id")
                    img_id = obj.get("image_id") or ""
                    if not oid or not img_id or oid in seen_ids:
                        continue
                    seen_ids.add(oid)
                    title = obj.get("title") or f"AIC {oid}"
                    cls_low = (obj.get("classification_title") or "").lower()
                    if not any(w in title.lower() for w in ("rug", "carpet", "kilim", "sumak", "saddle", "cover")):
                        if "textile" not in cls_low:
                            continue

                    image_url = f"https://www.artic.edu/iiif/2/{img_id}/full/1600,/0/default.jpg"
                    fallback_url = f"https://www.artic.edu/iiif/2/{img_id}/full/843,/0/default.jpg"
                    yield RawCandidate(
                        source="aic",
                        priority=prio,
                        source_url=f"https://www.artic.edu/artworks/{oid}",
                        image_url=image_url,
                        fallback_image_url=fallback_url,
                        title=strip_html(title),
                        description=strip_html(f"{title} | {obj.get('place_of_origin') or ''} | {obj.get('medium_display') or ''}"),
                        raw_tags=[t for t in (query, obj.get("classification_title") or "", obj.get("place_of_origin") or "") if t],
                        museum="Art Institute of Chicago",
                        inv=str(obj.get("main_reference_number") or oid),
                        place_raw=obj.get("place_of_origin") or "",
                        date_raw=obj.get("date_display") or "",
                        size_raw=obj.get("dimensions") or "",
                        technique_raw=obj.get("medium_display") or "",
                        license="CC0 / AIC Open Access",
                        extra={"artwork_id": oid, "image_id": img_id, "query": query},
                    )
                    yielded += 1
                    if yielded >= limit:
                        return


# ---------------------------------------------------------------------------
# Source 3d: Zero-Cost Open Web Search (DuckDuckGo HTML -> og:image / JSON-LD)
# ---------------------------------------------------------------------------
class OpenWebSearchHarvester:
    """Zero-cost open web search for Azerbaijani carpets without paid search APIs."""

    DDG_HTML_URL = "https://html.duckduckgo.com/html/"
    OPEN_WEB_QUERIES: List[Tuple[int, str]] = [
        (1, '"Shirvan" antique rug carpet museum OR gallery'),
        (1, '"Karabakh" antique carpet rug museum OR gallery'),
        (1, '"Kuba" OR "Quba" antique carpet rug museum'),
        (1, '"Kazak" antique rug Lori Pambak OR Karachoph OR Fachralo'),
        (1, '"Baku" OR "Chila" OR "Surakhani" antique carpet rug'),
        (1, '"Azerbaijan" antique sumak OR shadda OR zili carpet'),
    ]

    def __init__(self, session: requests.Session, delay: float = 2.0) -> None:
        self.session = session
        self.delay = delay
        self._page_extractor = WebDiscoveryHarvester(session, delay=delay)

    def _ddg_search(self, query: str) -> List[str]:
        try:
            resp = self.session.post(
                self.DDG_HTML_URL,
                data={"q": query},
                headers={"Referer": "https://html.duckduckgo.com/"},
                timeout=20,
            )
            polite_sleep(self.delay)
        except requests.RequestException:
            return []
        if resp.status_code != 200 or looks_like_antibot_html(resp.text):
            LOGGER.info("DuckDuckGo HTML search unavailable (status=%d) — skipping.", resp.status_code)
            return []

        soup = BeautifulSoup(resp.text, "html.parser")
        urls: List[str] = []
        for a in soup.select("a.result__a, a[href*='uddg=']"):
            href = a.get("href") or ""
            if "uddg=" in href:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
                target = (qs.get("uddg") or [""])[0]
                if target.startswith("http"):
                    urls.append(target)
            elif href.startswith("http"):
                urls.append(href)
        return list(dict.fromkeys(urls))

    def discover(self, limit: int) -> Iterable[RawCandidate]:
        seen_urls = set()
        yielded = 0
        for prio, query in self.OPEN_WEB_QUERIES:
            if yielded >= limit:
                return
            for url in self._ddg_search(query):
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                cand = self._page_extractor._extract_page_candidate(url, prio, query)
                if cand is not None:
                    cand.source = "open_web"
                    yield cand
                    yielded += 1
                    if yielded >= limit:
                        return


# ---------------------------------------------------------------------------
# Source 4: Open-Web Discovery Fallback (via Gemini Google Search Grounding)
# ---------------------------------------------------------------------------
class WebDiscoveryHarvester:
    """Discovers open web pages with carpet photos after structured APIs are exhausted.

    Uses Gemini Google Search grounding (`google-genai`) when GEMINI_API_KEY is present,
    then parses open HTML/JSON-LD/og:image cleanly with per-host caps and no anti-bot bypass.
    """

    MAX_PER_HOST = 20

    def __init__(
        self,
        session: requests.Session,
        queries: Optional[Sequence[Tuple[int, str]]] = None,
        delay: float = 2.0,
    ) -> None:
        self.session = session
        self.queries = list(queries or WEB_DISCOVERY_QUERIES)
        self.delay = delay
        self._host_counts: Dict[str, int] = {}

    def _search_urls_with_gemini(self, query: str) -> List[str]:
        import os

        load_dotenv_file()
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            return []
        try:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore
        except ImportError:
            return []

        client = genai.Client(api_key=key)
        model = os.environ.get("GEMINI_MODEL") or "gemini-3.8-flash"
        prompt = (
            f"Find 8 direct public web pages (museums, textile archives, reputable carpet galleries) "
            f"featuring photographs and descriptions of: {query}. Return a plain list of URLs."
        )
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.1,
                ),
            )
        except Exception as exc:
            LOGGER.info("WebDiscovery Gemini search unavailable (%s) — skipping.", str(exc)[:140])
            return []

        urls: List[str] = []
        # Extract grounded URLs from grounding_metadata if present, plus URLs in text
        for cand in getattr(resp, "candidates", None) or []:
            gm = getattr(cand, "grounding_metadata", None)
            for ch in getattr(gm, "grounding_chunks", None) or []:
                web = getattr(ch, "web", None)
                uri = getattr(web, "uri", None) if web else None
                if uri and uri.startswith("http"):
                    urls.append(uri)
        for m in re.findall(r"https?://[^\s<>\"'\)\]]+", resp.text or ""):
            urls.append(m.rstrip(".,;"))
        return list(dict.fromkeys(urls))

    def _extract_page_candidate(self, url: str, prio: int, query: str) -> Optional[RawCandidate]:
        host = urllib.parse.urlparse(url).netloc.lower()
        if not host or "vertexaisearch.cloud.google.com" in host:
            return None
        if self._host_counts.get(host, 0) >= self.MAX_PER_HOST:
            return None
        self._host_counts[host] = self._host_counts.get(host, 0) + 1

        resp = request_with_retry(self.session, url, max_retries=1, base_delay=self.delay, timeout=20)
        polite_sleep(self.delay)
        if resp is None or looks_like_antibot_html(resp.text):
            return None

        soup = BeautifulSoup(resp.text, "html.parser")
        def _og(prop: str) -> str:
            tag = soup.find("meta", property=prop) or soup.find("meta", attrs={"name": prop})
            return (tag.get("content") or "").strip() if tag else ""

        img_url = _og("og:image")
        if not img_url:
            for img in soup.find_all("img", src=True):
                src = urllib.parse.urljoin(url, img["src"])
                if any(bad in src.lower() for bad in ("logo", "icon", "avatar", "banner", "sprite", ".svg")):
                    continue
                img_url = src
                break
        if not img_url:
            return None
        img_url = urllib.parse.urljoin(url, img_url)

        title = strip_html(_og("og:title") or (soup.title.string if soup.title else "") or url)
        desc = strip_html(_og("og:description") or _og("description"))
        return RawCandidate(
            source="web_discovery",
            priority=prio,
            source_url=url,
            image_url=img_url,
            title=title,
            description=desc,
            raw_tags=["web_discovery", query, host],
            museum=host,
            license="Open web reference",
            extra={"query": query, "host": host},
        )

    def discover(self, limit: int) -> Iterable[RawCandidate]:
        yielded = 0
        seen_urls = set()
        for prio, query in self.queries:
            if yielded >= limit:
                return
            urls = self._search_urls_with_gemini(query)
            for u in urls:
                if u in seen_urls:
                    continue
                seen_urls.add(u)
                cand = self._extract_page_candidate(u, prio, query)
                if cand is not None:
                    yield cand
                    yielded += 1
                    if yielded >= limit:
                        return


# ---------------------------------------------------------------------------
# Source 3: Auction House Adapters (Rippon Boswell, Sotheby's, Christie's)
# ---------------------------------------------------------------------------
class AuctionPageHarvester:
    """Polite open-page HTML/JSON-LD parser for auction lot pages.

    Supports:
      - Rippon Boswell (rippon-boswell-wiesbaden.de)
      - Sotheby's (sothebys.com)
      - Christie's (christies.com)

    Strictly obeys HTTP 403 / anti-bot responses (never bypasses CAPTCHA or bot gates).
    """

    PUBLIC_SEARCH_TEMPLATES: Dict[str, str] = {
        "rippon_boswell": "https://www.rippon-boswell-wiesbaden.de/en/search/?q={q}",
        "sothebys": "https://www.sothebys.com/en/search?query={q}",
        "christies": "https://www.christies.com/en/search?entry={q}",
    }

    def __init__(self, session: requests.Session, delay: float = 2.5) -> None:
        self.session = session
        self.delay = delay

    @staticmethod
    def detect_house(url: str) -> str:
        host = urllib.parse.urlparse(url).netloc.lower()
        if "rippon-boswell" in host:
            return "rippon_boswell"
        if "sothebys" in host:
            return "sothebys"
        if "christies" in host:
            return "christies"
        return "auction"

    def parse_lot_url(self, url: str, priority: int = 1, seed_tag: str = "") -> Optional[RawCandidate]:
        resp = request_with_retry(self.session, url, max_retries=2, base_delay=self.delay)
        polite_sleep(self.delay)
        if resp is None:
            return None
        html = resp.text
        if looks_like_antibot_html(html):
            LOGGER.info("Auction page %s is gated by anti-bot protection — skipping.", url)
            return None

        soup = BeautifulSoup(html, "html.parser")
        house = self.detect_house(url)

        # Extract JSON-LD structured data when present
        ld_title = ""
        ld_desc = ""
        ld_img = ""
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                blob = json.loads(script.string or "{}")
            except ValueError:
                continue
            nodes = blob if isinstance(blob, list) else [blob]
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                ld_title = ld_title or str(node.get("name") or "")
                ld_desc = ld_desc or str(node.get("description") or "")
                img_field = node.get("image")
                if not ld_img and img_field:
                    if isinstance(img_field, str):
                        ld_img = img_field
                    elif isinstance(img_field, list) and img_field:
                        first = img_field[0]
                        ld_img = first if isinstance(first, str) else str((first or {}).get("url") or "")
                    elif isinstance(img_field, dict):
                        ld_img = str(img_field.get("url") or "")

        def _og(prop: str) -> str:
            tag = soup.find("meta", property=prop) or soup.find("meta", attrs={"name": prop})
            return (tag.get("content") or "").strip() if tag else ""

        title = strip_html(ld_title or _og("og:title") or (soup.title.string if soup.title else "") or url)
        description = strip_html(ld_desc or _og("og:description") or _og("description"))
        image_url = ld_img or _og("og:image")
        if image_url:
            image_url = urllib.parse.urljoin(url, image_url)
        if not image_url:
            LOGGER.info("No public image found on auction page %s", url)
            return None

        tags = [house]
        if seed_tag:
            tags.append(seed_tag)

        return RawCandidate(
            source=house,
            priority=priority,
            source_url=url,
            image_url=image_url,
            title=title,
            description=description,
            raw_tags=tags,
            museum=house.replace("_", " ").title(),
            license="Auction catalog reference (research only)",
            extra={"parser": "jsonld_og"},
        )

    def discover_house(self, house: str, limit: int) -> Iterable[RawCandidate]:
        template = self.PUBLIC_SEARCH_TEMPLATES.get(house)
        if not template:
            return
        seen_links = set()
        yielded = 0

        for prio, query in AUCTION_SEARCH_QUERIES:
            if yielded >= limit:
                return
            search_url = template.format(q=urllib.parse.quote_plus(query))
            resp = request_with_retry(self.session, search_url, max_retries=1, base_delay=self.delay)
            polite_sleep(self.delay)
            if resp is None or looks_like_antibot_html(resp.text):
                LOGGER.info("Skipping %s search for '%s' (restricted or unavailable).", house, query)
                return  # Avoid hammering an anti-bot protected auction host

            soup = BeautifulSoup(resp.text, "html.parser")
            lot_links: List[str] = []
            for a in soup.find_all("a", href=True):
                href = urllib.parse.urljoin(search_url, a["href"])
                if href in seen_links:
                    continue
                if re.search(r"/(lot|item|object|auction|catalogue)/", href, flags=re.IGNORECASE):
                    seen_links.add(href)
                    lot_links.append(href)

            for lot_url in lot_links[: max(3, limit - yielded)]:
                cand = self.parse_lot_url(lot_url, priority=prio, seed_tag=query)
                if cand is not None:
                    yield cand
                    yielded += 1
                    if yielded >= limit:
                        return


# ---------------------------------------------------------------------------
# Harvester Orchestrator
# ---------------------------------------------------------------------------
def is_already_seen(
    cand: RawCandidate,
    seen: Dict[str, Any],
    dirs: Dict[str, Path],
    catalog_urls: Optional[set[str]] = None,
) -> bool:
    if cand.source_url in seen["urls"]:
        return True
    if catalog_urls:
        norm_src = urllib.parse.unquote(cand.source_url).strip().rstrip("/").lower()
        norm_img = urllib.parse.unquote(cand.image_url).strip().rstrip("/").lower()
        if norm_src in catalog_urls or norm_img in catalog_urls:
            return True
    if cand.remote_sha1 and cand.remote_sha1 in seen["sha1s"]:
        return True
    hid = compute_hash_id(cand.source, cand.source_url, cand.remote_sha1)
    if hid in seen["hash_ids"]:
        return True
    for bucket in (dirs["incoming"], dirs["ready"], dirs["rejected"]):
        if (bucket / hid).exists():
            return True
    return False


def download_image_bytes(session: requests.Session, cand: RawCandidate) -> Optional[Tuple[bytes, str]]:
    for url in [cand.image_url, cand.fallback_image_url]:
        if not url:
            continue
        resp = request_with_retry(session, url, timeout=45, max_retries=3, base_delay=2.0)
        if resp is not None and resp.content and len(resp.content) > 1024:
            return resp.content, url
    return None


def save_candidate_to_incoming(
    session: requests.Session,
    cand: RawCandidate,
    seen: Dict[str, Any],
    dirs: Dict[str, Path],
    delay: float = 1.5,
) -> Optional[Dict[str, Any]]:
    if is_already_seen(cand, seen, dirs):
        LOGGER.debug("Skipping duplicate: %s", cand.source_url)
        return None

    dl = download_image_bytes(session, cand)
    polite_sleep(delay)
    if dl is None:
        LOGGER.warning("Failed to download image for %s", cand.source_url)
        return None

    raw_bytes, actual_image_url = dl
    sha1 = cand.remote_sha1 or compute_bytes_sha1(raw_bytes)
    if sha1 in seen["sha1s"]:
        LOGGER.info("Skipping duplicate image SHA-1 (%s): %s", sha1[:10], cand.source_url)
        seen["urls"][cand.source_url] = seen["sha1s"][sha1]
        return None

    hash_id = compute_hash_id(cand.source, cand.source_url, sha1)
    out_dir = dirs["incoming"] / hash_id
    img_path = out_dir / "image_raw.jpg"

    try:
        w, h = normalize_and_save_jpg(raw_bytes, img_path)
    except Exception as exc:
        LOGGER.warning("Corrupt/unreadable image from %s: %s", actual_image_url, exc)
        return None

    if min(w, h) < MIN_IMAGE_DIMENSION:
        LOGGER.info("Skipping tiny image (%dx%d) from %s", w, h, cand.source_url)
        img_path.unlink(missing_ok=True)
        try:
            out_dir.rmdir()
        except OSError:
            pass
        return None

    meta_raw: Dict[str, Any] = {
        "hash_id": hash_id,
        "source": cand.source,
        "priority": cand.priority,
        "source_url": cand.source_url,
        "image_url": actual_image_url,
        "title": cand.title,
        "description": cand.description,
        "raw_tags": cand.raw_tags,
        "museum": cand.museum,
        "inv": cand.inv,
        "place_raw": cand.place_raw,
        "date_raw": cand.date_raw,
        "size_raw": cand.size_raw,
        "technique_raw": cand.technique_raw,
        "license": cand.license,
        "author": cand.author,
        "image_sha1": sha1,
        "width": w,
        "height": h,
        "fetched_at": utc_now_iso(),
        "extra": cand.extra,
    }
    atomic_write_json(out_dir / "meta_raw.json", meta_raw)

    seen["urls"][cand.source_url] = hash_id
    seen["sha1s"][sha1] = hash_id
    seen["hash_ids"][hash_id] = {
        "source": cand.source,
        "source_url": cand.source_url,
        "fetched_at": meta_raw["fetched_at"],
    }
    LOGGER.info("Harvested [%s] %s (%dx%d) -> %s", cand.source, hash_id, w, h, cand.title[:70])
    return meta_raw


def run_harvester(
    *,
    sources: Sequence[str] = ("wikimedia", "vam"),
    regions: Optional[Sequence[str]] = None,
    limit: int = 10,
    delay: float = 1.5,
    staging_dir: Optional[Path] = None,
    explicit_urls: Optional[Sequence[str]] = None,
    categories: Optional[Sequence[str]] = None,
    ignore_seen: bool = False,
) -> Dict[str, Any]:
    """Run Link 1 harvesting up to `limit` items (capped at MAX_DAILY_LIMIT=50)."""
    effective_limit = max(1, min(int(limit), MAX_DAILY_LIMIT))
    dirs = ensure_staging_dirs(staging_dir)
    state_path = dirs["state"] / "seen.json"
    seen = {"urls": {}, "sha1s": {}, "hash_ids": {}} if ignore_seen else load_seen(state_path)
    catalog_urls = set() if ignore_seen else load_catalog_urls()
    session = make_session()

    harvested: List[Dict[str, Any]] = []
    skipped_dups = 0
    skipped_prefilter = 0
    errors = 0

    # 1. Explicit URLs take top priority when provided
    if explicit_urls:
        wm_urls = [u for u in explicit_urls if "wikimedia.org" in u or "wikipedia.org" in u]
        other_urls = [u for u in explicit_urls if u not in wm_urls]

        if wm_urls:
            wm = WikimediaHarvester(session, delay=delay)
            for cand in wm.fetch_by_urls(wm_urls):
                if len(harvested) >= effective_limit:
                    break
                if is_already_seen(cand, seen, dirs):
                    skipped_dups += 1
                    continue
                res = save_candidate_to_incoming(session, cand, seen, dirs, delay=delay)
                if res:
                    harvested.append(res)
                else:
                    errors += 1

        if other_urls and len(harvested) < effective_limit:
            auc = AuctionPageHarvester(session, delay=max(delay, 2.0))
            for url in other_urls:
                if len(harvested) >= effective_limit:
                    break
                cand = auc.parse_lot_url(url)
                if cand is None:
                    errors += 1
                    continue
                if is_already_seen(cand, seen, dirs):
                    skipped_dups += 1
                    continue
                res = save_candidate_to_incoming(session, cand, seen, dirs, delay=delay)
                if res:
                    harvested.append(res)
                else:
                    errors += 1

    # 2. Automated source discovery if quota remains
    if not explicit_urls:
        reg_pack = build_region_queries(regions)
        custom_cats = [(1, c.strip()) for c in categories] if categories else reg_pack["wikimedia"]
        for src in sources:
            if len(harvested) >= effective_limit:
                break
            remaining = effective_limit - len(harvested)
            src_key = src.strip().lower()
            LOGGER.info("Starting source '%s' (remaining quota: %d)", src_key, remaining)

            if src_key == "wikimedia":
                harv = WikimediaHarvester(session, categories=custom_cats, delay=delay)
                stream = harv.discover(limit=remaining * 3)
            elif src_key == "vam":
                harv = VAMHarvester(session, queries=reg_pack["vam"], delay=delay)
                stream = harv.discover(limit=remaining * 2)
            elif src_key == "cleveland":
                harv = ClevelandHarvester(session, queries=reg_pack["cleveland"], delay=delay)
                stream = harv.discover(limit=remaining * 2)
            elif src_key == "aic":
                harv = AICHarvester(session, delay=min(delay, 0.8))
                stream = harv.discover(limit=remaining * 2)
            elif src_key == "open_web":
                harv = OpenWebSearchHarvester(session, delay=max(delay, 2.0))
                stream = harv.discover(limit=remaining)
            elif src_key == "web_discovery":
                harv = WebDiscoveryHarvester(session, queries=reg_pack["web"], delay=max(delay, 2.0))
                stream = harv.discover(limit=remaining)
            elif src_key in ("rippon_boswell", "sothebys", "christies"):
                harv = AuctionPageHarvester(session, delay=max(delay, 2.5))
                stream = harv.discover_house(src_key, limit=remaining)
            else:
                LOGGER.warning("Unknown source '%s' — skipping.", src_key)
                continue

            for cand in stream:
                if len(harvested) >= effective_limit:
                    break
                if is_already_seen(cand, seen, dirs, catalog_urls=catalog_urls):
                    skipped_dups += 1
                    continue
                pf_reason = prefilter_non_rug(cand.title, cand.description, cand.raw_tags)
                if pf_reason:
                    skipped_prefilter += 1
                    LOGGER.debug("Pre-filtered non-rug (%s): %s", pf_reason, cand.title[:60])
                    continue
                res = save_candidate_to_incoming(session, cand, seen, dirs, delay=delay)
                if res:
                    harvested.append(res)
                    save_seen(seen, state_path)
                else:
                    errors += 1

    save_seen(seen, state_path)
    return {
        "requested_limit": limit,
        "effective_limit": effective_limit,
        "harvested_count": len(harvested),
        "skipped_duplicates": skipped_dups,
        "skipped_prefilter": skipped_prefilter,
        "errors": errors,
        "items": harvested,
        "incoming_dir": str(dirs["incoming"]),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CARPETS.WIKI Link 1: Carpet Harvester")
    p.add_argument(
        "--sources",
        default="wikimedia,vam",
        help="Comma-separated sources: wikimedia,vam,rippon_boswell,sothebys,christies",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=10,
        help=f"Maximum new items to harvest in this run (hard cap: {MAX_DAILY_LIMIT}).",
    )
    p.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Base polite delay in seconds between HTTP requests.",
    )
    p.add_argument(
        "--regions",
        default="caucasus",
        help="Comma-separated Eurasian regions: caucasus,persia,anatolia,central_asia,east_turkestan,china or 'all'.",
    )
    p.add_argument(
        "--categories",
        default="",
        help="Optional comma-separated Wikimedia categories override.",
    )
    p.add_argument(
        "--urls",
        nargs="*",
        default=None,
        help="Explicit Wikimedia File URLs or auction lot URLs to harvest directly.",
    )
    p.add_argument(
        "--urls-file",
        default="",
        help="Path to text file with one URL per line.",
    )
    p.add_argument(
        "--staging-dir",
        default=str(STAGING_DIR),
        help="Base staging directory (default: staging/).",
    )
    p.add_argument(
        "--ignore-seen",
        action="store_true",
        help="Ignore staging/state/seen.json deduplication state (testing only).",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    urls: List[str] = list(args.urls or [])
    if args.urls_file:
        p = Path(args.urls_file)
        if p.exists():
            urls.extend(
                line.strip()
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("#")
            )

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    categories = [c.strip() for c in args.categories.split(",") if c.strip()] or None

    summary = run_harvester(
        sources=sources,
        regions=regions,
        limit=args.limit,
        delay=args.delay,
        staging_dir=Path(args.staging_dir),
        explicit_urls=urls or None,
        categories=categories,
        ignore_seen=args.ignore_seen,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
