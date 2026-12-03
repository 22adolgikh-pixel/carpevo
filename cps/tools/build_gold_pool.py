#!/usr/bin/env python3
"""Build the Studio 'Gold Pool' with traffic-light license classification (`T-036`).

Scans local carpet pools (`site/model/sources/museum_photos/catalog_photos.json`,
`staging/ready_cards/*/card.json`, `carriers/*.json`, `data/sources.json`), deduplicates
physical carpets, filters out low-res/non-whole frames, and tags every item with:
  - `🟢` (`green`):  open license (CC0 / CC BY / CC BY-SA / Public domain / FAL) — ready for public site
  - `🟡` (`yellow`): downloaded from books/auctions/websites without open license — internal Studio & ML only
  - `🔴` (`red`):    strictly restricted (Gans-Ruedin, Yetkin, explicit copyright, or non-carpet reject) — do not publish

Outputs:
  - `data/gold_pool.json`
  - `eval_out/gold_pool_report.md`
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CATALOG_PHOTOS_PATH = REPO_ROOT / "site" / "model" / "sources" / "museum_photos" / "catalog_photos.json"
READY_CARDS_DIR = REPO_ROOT / "staging" / "ready_cards"
CARRIERS_DIR = REPO_ROOT / "carriers"
SOURCES_PATH = REPO_ROOT / "data" / "sources.json"
OUT_JSON = REPO_ROOT / "data" / "gold_pool.json"
OUT_REPORT = REPO_ROOT / "eval_out" / "gold_pool_report.md"

_OPEN_LICENSE_RE = re.compile(
    r"^(cc0|public\s*domain|cc[\s_-]*by(?:[\s_-]*sa)?(?:\s*[0-9.]+)?(?:\s*nl)?|fal)$",
    re.IGNORECASE,
)
_RED_KEYWORDS = ("gans-ruedin", "gans_ruedin", "yetkin", "all rights reserved", "forbidden", "copyrighted")


def classify_traffic_light(
    license_str: str,
    source_str: str,
    publishable_hint: Optional[bool] = None,
    frame: str = "whole",
    min_dim: Optional[int] = None,
) -> Tuple[str, str, str]:
    """Return `(emoji, level, reason)` where level is `green | yellow | red`."""
    lic = (license_str or "").strip()
    src = (source_str or "").strip().lower()
    low_lic = lic.lower()

    if any(k in src or k in low_lic for k in _RED_KEYWORDS) or publishable_hint is False and "gans" in src:
        return "🔴", "red", "strictly_restricted_source"
    if frame in ("not_rug", "detail", "multi"):
        return "🔴", "red", f"bad_frame:{frame}"
    if min_dim is not None and min_dim > 0 and min_dim < 800:
        return "🔴", "red", f"low_resolution:{min_dim}px"

    if _OPEN_LICENSE_RE.match(lic) and publishable_hint is not False:
        return "🟢", "green", f"open_license:{lic}"

    if any(k in low_lic for k in ("restricted", "copyright", "fair use", "unknown", "")):
        if any(k in src for k in ("kerimov", "muradov", "tagiyeva", "book", "auction", "rippon", "sotheby", "christie", "azcarpetmuseum", "azerbaijanrugs", "carrier")):
            return "🟡", "yellow", "book_or_site_internal_only"
        if lic:
            return "🟡", "yellow", f"unverified_license:{lic}"
        return "🟡", "yellow", "missing_license_internal_only"

    return "🟡", "yellow", f"non_open_license:{lic}"


def _norm_dedup_key(url: str, inv: str, title: str, inst: str) -> str:
    if url:
        u = re.sub(r"^https?://(www\.)?", "", url.strip().lower()).rstrip("/")
        return f"url:{u}"
    if inv and inst:
        return f"inv:{inst.strip().lower()}::{inv.strip().lower()}"
    return f"title:{re.sub(r'[^a-z0-9а-яёəğışöüç]+', '', title.lower())}"


def build_gold_pool(write: bool = True) -> Dict[str, Any]:
    sources_by_id: Dict[str, Dict[str, Any]] = {}
    if SOURCES_PATH.exists():
        for s in json.loads(SOURCES_PATH.read_text(encoding="utf-8")).get("sources") or []:
            sources_by_id[s["id"]] = s

    records: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    dup_skipped = 0

    def add_record(rec: Dict[str, Any]) -> None:
        nonlocal dup_skipped
        dkey = _norm_dedup_key(rec.get("url", ""), rec.get("inv", ""), rec.get("title", ""), rec.get("institution", ""))
        if dkey in seen_keys:
            dup_skipped += 1
            return
        seen_keys.add(dkey)
        records.append(rec)

    # 1. Museum photos (Wikimedia, Met, AIC, Cleveland)
    if CATALOG_PHOTOS_PATH.exists():
        mp = json.loads(CATALOG_PHOTOS_PATH.read_text(encoding="utf-8"))
        for x in mp.get("photos") or mp.get("items") or []:
            frame = "whole" if x.get("whole") else "detail"
            emoji, level, reason = classify_traffic_light(
                license_str=x.get("license") or "",
                source_str=x.get("src") or "",
                frame=frame,
            )
            has_passport = bool(x.get("url") and x.get("title") and (x.get("date") or x.get("type")))
            add_record(
                {
                    "id": x["id"],
                    "origin": f"museum_photos:{x.get('src', '')}",
                    "title": x.get("title") or "",
                    "school": x.get("type") or "",
                    "date": x.get("date") or "",
                    "dims": x.get("dims") or "",
                    "institution": x.get("src") or "",
                    "inv": "",
                    "url": x.get("url") or "",
                    "img": x.get("img") or "",
                    "license": x.get("license") or "",
                    "frame": frame,
                    "min_dim": None,
                    "has_passport": has_passport,
                    "traffic_light": emoji,
                    "tier": level,
                    "reason": reason,
                    "gold_eligible": (level in ("green", "yellow")) and has_passport and frame == "whole",
                }
            )

    # 2. Staging ready_cards (crawler + curator)
    if READY_CARDS_DIR.exists():
        for card_path in sorted(READY_CARDS_DIR.glob("*/card.json")):
            c = json.loads(card_path.read_text(encoding="utf-8"))
            w, h = int(c.get("w") or 0), int(c.get("h") or 0)
            min_dim = min(w, h) if (w and h) else None
            frame = c.get("frame") or "whole"
            emoji, level, reason = classify_traffic_light(
                license_str=c.get("license") or "",
                source_str=c.get("source") or c.get("url") or "",
                frame=frame,
                min_dim=min_dim,
            )
            has_passport = bool(c.get("url") and c.get("title") and (c.get("date") or c.get("school")))
            add_record(
                {
                    "id": c["id"],
                    "origin": "staging:ready_cards",
                    "title": c.get("title") or "",
                    "school": c.get("school") or "",
                    "date": c.get("date") or "",
                    "dims": c.get("size") or "",
                    "institution": c.get("museum") or "",
                    "inv": c.get("inv") or "",
                    "url": c.get("url") or "",
                    "img": "",
                    "license": c.get("license") or "",
                    "frame": frame,
                    "min_dim": min_dim,
                    "has_passport": has_passport,
                    "traffic_light": emoji,
                    "tier": level,
                    "reason": reason,
                    "gold_eligible": (level in ("green", "yellow")) and has_passport and frame in ("whole", "cropped"),
                }
            )

    # 3. Carriers (book/museum carrier JSONs)
    if CARRIERS_DIR.exists():
        for cp in sorted(CARRIERS_DIR.glob("*.json")):
            c = json.loads(cp.read_text(encoding="utf-8"))
            prov = c.get("provenance") or ""
            surl = c.get("source_url") or ""
            emoji, level, reason = classify_traffic_light(
                license_str="",
                source_str=f"carrier {prov} {surl}",
                publishable_hint=False if "gans" in prov.lower() else None,
                frame="whole",
            )
            add_record(
                {
                    "id": c.get("carrier_id") or cp.stem,
                    "origin": "carriers",
                    "title": f"{c.get('motif_id', '')} ({prov})".strip(),
                    "school": (c.get("location") or {}).get("region") or "",
                    "date": c.get("date") or "",
                    "dims": str(c.get("size_cm") or ""),
                    "institution": prov,
                    "inv": c.get("inv_number") or "",
                    "url": surl,
                    "img": "",
                    "license": "internal_carrier",
                    "frame": "whole",
                    "min_dim": None,
                    "has_passport": bool(prov and c.get("date")),
                    "traffic_light": emoji,
                    "tier": level,
                    "reason": reason,
                    "gold_eligible": (level in ("green", "yellow")) and bool(prov),
                }
            )

    # 4. Excluded Gans-Ruedin sources summary from sources.json (counted in red)
    if "src:gans_ruedin_1986" in sources_by_id:
        add_record(
            {
                "id": "src:gans_ruedin_1986",
                "origin": "data/sources.json",
                "title": "Gans-Ruedin 1986 (160 plates — strictly non-publishable)",
                "school": "",
                "date": "1986",
                "dims": "",
                "institution": "Gans-Ruedin",
                "inv": "",
                "url": "",
                "img": "",
                "license": "restricted",
                "frame": "whole",
                "min_dim": None,
                "has_passport": False,
                "traffic_light": "🔴",
                "tier": "red",
                "reason": "strictly_restricted_source",
                "gold_eligible": False,
            }
        )

    counts = {
        "total_unique": len(records),
        "duplicates_skipped": dup_skipped,
        "green": sum(1 for r in records if r["tier"] == "green"),
        "yellow": sum(1 for r in records if r["tier"] == "yellow"),
        "red": sum(1 for r in records if r["tier"] == "red"),
        "gold_eligible_total": sum(1 for r in records if r["gold_eligible"]),
        "gold_eligible_green": sum(1 for r in records if r["gold_eligible"] and r["tier"] == "green"),
        "gold_eligible_yellow": sum(1 for r in records if r["gold_eligible"] and r["tier"] == "yellow"),
    }

    payload = {
        "schema": "carpets.wiki/gold-pool/v1",
        "counts": counts,
        "items": records,
    }

    if write:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Gold Pool Audit & Traffic-Light License Report (`T-036`)",
            "",
            f"- **Всего уникальных объектов:** {counts['total_unique']} (отсеяно дублей: {counts['duplicates_skipped']})",
            f"- 🟢 **Зелёный (открытые лицензии, готовы к публикации):** {counts['green']} (с полным паспортом и whole: **{counts['gold_eligible_green']}**)",
            f"- 🟡 **Жёлтый (книги/сайты, только внутри Студии и для ML):** {counts['yellow']} (с паспортом: **{counts['gold_eligible_yellow']}**)",
            f"- 🔴 **Красный (запрещено по лицензии или брак кадра/разрешения):** {counts['red']}",
            f"- **Итого в Золотой пул (🟢 + 🟡 с паспортом):** **{counts['gold_eligible_total']}**",
        ]
        OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return payload


if __name__ == "__main__":
    res = build_gold_pool(write=True)
    print("Gold Pool counts:", res["counts"])
