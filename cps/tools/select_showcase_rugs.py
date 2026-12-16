#!/usr/bin/env python3
"""T-140: Select balanced Top-20 Showcase Rug candidates across all 7 carpet schools.

Scans local `cps/data/rugs/` (or remote Studio API `/api/open/rugs` + `/api/open/card/{id}.json`
when `--api` is passed), filters for clean, whole, high-resolution (`min_side >= 1000`),
rectified carpets with field/border markup and maximum confirmed motifs / Kerimov schemes,
selects 14-20 balanced candidates across all 7 schools (guba, karabakh, shirvan, gazakh,
baku, ganja, tabriz), highlights Top-4 pilots of distinct schools, and saves:
  - `data/showcase_pool.json`
  - `eval_out/t140_showcase_candidates.md`
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import ssl
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps import knot_scale as KS
from cps.scheme_fit import _rgb_to_lab

TARGET_SCHOOLS: Tuple[str, ...] = (
    "guba",
    "karabakh",
    "shirvan",
    "gazakh",
    "baku",
    "ganja",
    "tabriz",
)

SCHOOL_NAMES_RU: Dict[str, str] = {
    "guba": "Губа",
    "karabakh": "Карабах",
    "shirvan": "Ширван",
    "gazakh": "Газах",
    "baku": "Баку",
    "ganja": "Гянджа",
    "tabriz": "Тебриз",
}

RECT_OK = {"confirmed", "accepted", "edited"}
BAD_FRAMES = {"detail", "not_rug", "notrug", "fragment", "multi", "part"}
OPEN_LICENSE_RE = re.compile(
    r"(cc0|public\s*domain|cc[\s_-]*by(?:[\s_-]*sa)?(?:\s*[0-9.]+)?(?:\s*nl)?|fal)",
    re.IGNORECASE,
)

# Mirrors `OBJ_KEYS` in `cps/rugs.py` to reject bags, horse covers, tools, and interior scenes.
_NON_CARPET_KEYWORDS: Tuple[str, ...] = (
    "carpet tools", "kirkid", "həvə", "hava (", "qayçı", "qaycisi", "scissors",
    "loom", "dəzgah", "hanası", "hanasi", " hana ", "skein", "kələf", "iplik",
    "weaver", "toxucu", "sərgi", "yarmarka", "exhibition", "festival", "store",
    "shop", "mağaza", "bazaar", "içərişəhər", "icherisheher", "old city",
    "faig ahmed", "street", "interior", "hall of", "craft room",
    "məfrəş", "mefres", "mafrash", "мафраш", "xurcun", "khurjun", "khorjin",
    "хурджун", "heybə", "heybe", "хейбе", "çuval", "chuval", "чувал",
    "torba", "torbası", "çanta", "canta", "qaşıqdan", "qasiqdan",
    "saddle bag", "saddlebag", " bag", "сумк", "мешок",
    "çul ", "çul,", "çul)", "(çul", " cul ", "попона", "horse cover",
    "yəhərüstü", "yeherustu", "ləməqabağı", "lemeqabagi", "örkən", "orken",
    "qaşlıq", "qasliq", "balışüzü", "balisuzu", "dəstərxan", "desterxan",
    "corab", "носки", "socks", "pillow",
)


def _load_env_key(var_name: str = "CPS_KEY") -> str:
    val = os.environ.get(var_name, "").strip()
    if val:
        return val
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s.startswith(f"{var_name}="):
                return s.split("=", 1)[1].strip().strip("\"'")
    return ""


def _is_carpet_object(rug: Dict[str, Any]) -> bool:
    obj = str(rug.get("obj") or "").strip().lower()
    if obj and obj != "carpet":
        return False
    if obj == "carpet":
        return True
    cat = rug.get("cat") or {}
    if "сумка" in str(cat.get("object") or "").lower():
        return False
    blob = " " + " ".join(
        str(x)
        for x in (
            rug.get("title"),
            " ".join(str(y) for y in (cat.get("names") or []) if y),
            cat.get("object"),
            cat.get("folder"),
        )
        if x
    ).lower() + " "
    return not any(kw in blob for kw in _NON_CARPET_KEYWORDS)


def resolve_target_school(rug: Dict[str, Any]) -> Tuple[str, str]:
    """Return `(school, source)` mapped onto `TARGET_SCHOOLS`, or `("", "")` if outside 7 schools."""
    raw = str(rug.get("school") or "").strip().lower()
    if raw in TARGET_SCHOOLS:
        return raw, "card"

    cat = rug.get("cat") or {}
    why = str(cat.get("school_why") or "").lower()
    title = str(rug.get("title") or "").lower()
    place = str(rug.get("place") or "").lower()
    folder = str(cat.get("folder") or "").lower()
    comp = str(rug.get("composition") or "").lower()
    blob = " ".join([why, title, place, folder])

    if raw == "ganja-gazakh":
        has_ganja = any(k in blob for k in ("gəncə", "ganja", "gence", "gendje")) or comp in (
            "samux", "qedim-gence", "chayli", "shadli"
        )
        has_gazakh = any(k in blob for k in ("qazax", "gazakh", "kazak", "borçalı", "borchali"))
        if has_ganja and not has_gazakh:
            return "ganja", "refined_ganja_gazakh"
        if has_gazakh and not has_ganja:
            return "gazakh", "refined_ganja_gazakh"
    elif raw == "guba-shirvan":
        has_guba = any(k in blob for k in ("quba", "guba", "kuba"))
        has_shirvan = any(k in blob for k in ("şirvan", "shirvan", "sirvan"))
        has_baku = any(k in blob for k in ("bakı", "baku", "abşeron", "absheron"))
        hits = [s for s, flag in (("guba", has_guba), ("shirvan", has_shirvan), ("baku", has_baku)) if flag]
        if len(hits) == 1:
            return hits[0], "refined_guba_shirvan"

    return "", ""


def _local_image_is_bw(img_path: Optional[Path], thr: float = 2.0) -> bool:
    if not img_path or not img_path.exists():
        return False
    try:
        with Image.open(img_path) as raw:
            im = raw.convert("RGB")
            im.thumbnail((256, 256), Image.Resampling.BILINEAR)
            lab = _rgb_to_lab(np.asarray(im, dtype=np.float32)).reshape(-1, 3)
        mask = (lab[:, 0] > 8.0) & (lab[:, 0] < 94.0)
        if int(mask.sum()) < 200:
            return False
        eig0 = float(np.linalg.eigvalsh(np.cov(lab[mask, 1:].T))[0])
        return float(np.sqrt(max(eig0, 0.0))) < thr
    except Exception:
        return False


def _load_skip_ids(models_dir: Path) -> set[str]:
    out: set[str] = set()
    p = models_dir / "frame_triage_skip.json"
    if not p.exists():
        return out
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        for rid, info in (raw.get("items") or {}).items():
            if isinstance(info, dict) and info.get("label") in ("not_rug", "detail", "multi"):
                out.add(str(rid))
    except Exception:
        pass
    return out


def _load_tone_bw_ids(data_dir: Path) -> set[str]:
    p = data_dir / "tone.json"
    if not p.exists():
        return set()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return {str(k) for k, v in raw.items() if isinstance(v, (int, float)) and 0 <= float(v) < 2.0}
    except Exception:
        return set()


def _load_recolor_rids(data_dir: Path, repo_root: Path) -> set[str]:
    rids: set[str] = set()
    for p in (data_dir / "recolor_etalons.jsonl", repo_root / "data" / "recolor_etalons.jsonl"):
        if not p.exists():
            continue
        try:
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if obj.get("rid"):
                    rids.add(str(obj["rid"]))
        except Exception:
            pass
    return rids


def evaluate_rug_candidate(
    rug: Dict[str, Any],
    *,
    skip_ids: Optional[set[str]] = None,
    bw_ids: Optional[set[str]] = None,
    recolor_rids: Optional[set[str]] = None,
    img_dir: Optional[Path] = None,
    rect_dir: Optional[Path] = None,
    min_side_req: int = 1000,
    allow_blank_frame: bool = False,
    require_field_or_bands: bool = True,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Validate and score one rug card. Returns `(eligible, reject_reason, candidate_dict)`."""
    rid = str(rug.get("id") or "").strip()
    if not rid:
        return False, "missing_id", None

    if rug.get("hidden") or rug.get("dup_of") or rug.get("split_into") or rug.get("multi") or rug.get("skip"):
        return False, "hidden_or_duplicate", None
    if skip_ids and rid in skip_ids:
        return False, "frame_triage_skip", None

    frag = rug["fragment"] if rug.get("fragment") is not None else bool((rug.get("cat") or {}).get("fragment"))
    if frag:
        return False, "fragment", None
    if (rug.get("people") or {}).get("n"):
        return False, "people_in_photo", None
    if not _is_carpet_object(rug):
        return False, "non_carpet_object", None

    frame = str(rug.get("frame") or "").strip().lower()
    if frame in BAD_FRAMES or frame == "cropped":
        return False, f"bad_frame:{frame}", None
    if frame != "whole" and not (allow_blank_frame and frame == ""):
        return False, f"unconfirmed_frame:{frame or 'empty'}", None

    w = int(rug.get("w") or 0)
    h = int(rug.get("h") or 0)
    min_side = min(w, h) if (w > 0 and h > 0) else 0
    if min_side < min_side_req:
        return False, "low_res", None

    lay = rug.get("layout") or {}
    if lay.get("mesh_bad"):
        return False, "mesh_bad", None
    quad = lay.get("quad")
    qs = str(lay.get("quad_status") or "").strip().lower()
    if not (isinstance(quad, list) and len(quad) == 4 and qs in RECT_OK):
        return False, "not_rectified", None

    fld = lay.get("field") or {}
    if isinstance(fld, dict) and fld.get("none") == "none":
        return False, "no_field_marked", None

    school, school_src = resolve_target_school(rug)
    if school not in TARGET_SCHOOLS:
        return False, "outside_7_schools", None

    rect_p = (rect_dir / f"{rid}.jpg") if rect_dir and (rect_dir / f"{rid}.jpg").exists() else None
    img_p = (img_dir / f"{rid}.jpg") if img_dir and (img_dir / f"{rid}.jpg").exists() else None
    if bw_ids and rid in bw_ids:
        return False, "bw_tone", None
    if _local_image_is_bw(rect_p or img_p):
        return False, "bw_image", None

    has_field_curves = bool(isinstance(fld, dict) and fld.get("curves") and fld.get("none") != "none")
    rings = lay.get("rings") or []
    bounds = lay.get("bounds") or []
    has_bands = bool(lay.get("bands")) or len(rings) > 1 or len(bounds) > 0
    has_field_or_bands = has_field_curves or has_bands

    if require_field_or_bands and not has_field_or_bands:
        return False, "missing_field_and_bands", None

    marks = [m for m in (rug.get("marks") or []) if isinstance(m, dict) and m.get("status") != "rejected"]
    conf_marks = [m for m in marks if m.get("status") == "confirmed"]
    prop_marks = [m for m in marks if m.get("status") == "proposed"]
    conf_schemes = [m for m in conf_marks if str(m.get("scheme") or "").strip()]
    conf_names = [m for m in conf_marks if str(m.get("motif") or m.get("motif_text") or "").strip()]
    unique_schemes = sorted({str(m.get("scheme")).strip() for m in conf_schemes})
    unique_motifs = sorted({str(m.get("motif") or m.get("motif_text")).strip() for m in conf_names})

    scale_info = KS.compute_rug_px_per_knot(rug, w, h)
    has_scale = bool(scale_info.get("has_scale"))
    px_per_knot = scale_info.get("px_per_knot")

    has_recolor = bool((recolor_rids and rid in recolor_rids) or any(m.get("recolor") for m in marks))
    desc = rug.get("showcase_desc") or {}
    has_desc = bool(
        isinstance(desc, dict)
        and desc.get("az")
        and desc.get("en")
        and desc.get("ru")
    )

    comp = str(rug.get("composition") or "").strip()
    date = str(rug.get("date") or "").strip()
    size = str(rug.get("size") or "").strip()
    museum = str(rug.get("museum") or "").strip()
    title = str(rug.get("title") or "").strip()
    lic = str(rug.get("license") or "").strip()
    open_lic = bool(OPEN_LICENSE_RE.search(lic))

    # Composite quality score prioritizing confirmed motifs/schemes + field/borders + resolution + scale
    tech = str(rug.get("technique") or "").lower()
    is_pile = ("ворсов" in tech and "безворс" not in tech) or "pile" in tech
    score = 0.0
    score += min(len(conf_schemes), 80) * 3.0
    score += len(unique_schemes) * 6.0
    score += min(len(conf_names), 80) * 2.5
    score += len(unique_motifs) * 4.5
    score += min(len(conf_marks), 50) * 0.8
    score += min(len(prop_marks), 40) * 0.25
    if has_field_curves:
        score += 44.0
    if has_bands:
        score += 32.0
        if str(lay.get("status") or "").lower() in ("confirmed", "edited"):
            score += 8.0
    if has_field_curves and has_bands:
        score += 28.0
    if has_scale:
        score += 15.0
    if is_pile:
        score += 8.0
    score += min(max(0, min_side - min_side_req), 1200) / 100.0 * 2.5
    if qs in ("confirmed", "edited"):
        score += 6.0
    if comp:
        score += 10.0
    if date:
        score += 4.0
    if size:
        score += 4.0
    if museum:
        score += 3.0
    if open_lic:
        score += 8.0
    if rect_p:
        score += 5.0
    elif img_p:
        score += 3.0
    if school_src != "card":
        score -= 4.0  # slight preference for cards already explicitly tagged to target school

    checklist = {
        "rectified_hires": True,
        "field_and_borders": has_field_or_bands,
        "knot_scale": has_scale,
        "confirmed_motifs_schemes": len(conf_schemes) > 0 and len(conf_names) > 0,
        "recolor_and_pbr": has_recolor,
        "text_description": has_desc,
        "public_ready": False,
    }
    readiness_pct = round(100.0 * sum(1 for v in checklist.values() if v) / len(checklist), 1)

    same_ok_ids = sorted(
        {
            str(k)
            for k, v in (rug.get("same_ok") or {}).items()
            if isinstance(v, dict) and v.get("ok") and str(k) != rid
        }
    )

    cand = {
        "id": rid,
        "rid": rid,
        "school": school,
        "raw_school": str(rug.get("school") or ""),
        "school_source": school_src,
        "school_ru": SCHOOL_NAMES_RU[school],
        "title": title,
        "composition": comp,
        "date": date,
        "size": size,
        "museum": museum,
        "url": str(rug.get("url") or ""),
        "license": lic,
        "open_license": open_lic,
        "frame": frame or "whole",
        "w": w,
        "h": h,
        "min_side": min_side,
        "score": round(score, 2),
        "same_ok": same_ok_ids,
        "metrics": {
            "quad_status": qs,
            "has_field_curves": has_field_curves,
            "has_bands": has_bands,
            "rings": list(rings),
            "bounds_count": len(bounds),
            "has_scale": has_scale,
            "px_per_knot": round(float(px_per_knot), 3) if px_per_knot else None,
            "confirmed_marks": len(conf_marks),
            "confirmed_schemes": len(conf_schemes),
            "unique_schemes": len(unique_schemes),
            "confirmed_names": len(conf_names),
            "unique_motifs": len(unique_motifs),
            "proposed_marks": len(prop_marks),
            "has_recolor": has_recolor,
            "has_showcase_desc": has_desc,
            "local_img": img_p is not None,
            "local_rect": rect_p is not None,
        },
        "checklist": checklist,
        "readiness_pct": readiness_pct,
    }
    return True, "ok", cand


def _ssl_context() -> Optional[ssl.SSLContext]:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return None


def _fetch_api_json(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_cards_from_local(rugs_dir: Path) -> List[Dict[str, Any]]:
    cards: List[Dict[str, Any]] = []
    if not rugs_dir.is_dir():
        return cards
    for p in sorted(rugs_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                d.setdefault("id", p.stem)
                cards.append(d)
        except Exception:
            continue
    return cards


def _load_cards_from_api(
    base_url: str,
    api_key: str,
    *,
    local_rugs_dir: Optional[Path] = None,
    fetch_fn: Optional[Callable[[str], Any]] = None,
    max_cards: int = 400,
) -> List[Dict[str, Any]]:
    fetcher = fetch_fn or _fetch_api_json
    base = base_url.rstrip("/")
    q = urllib.parse.urlencode({"quad": "1", "limit": "5000", **({"key": api_key} if api_key else {})})
    listing = fetcher(f"{base}/api/open/rugs?{q}")
    rows = listing.get("rugs") if isinstance(listing, dict) else []
    cards: List[Dict[str, Any]] = []
    fetched = 0
    for row in rows or []:
        rid = str(row.get("id") or "").strip()
        if not rid:
            continue
        card: Optional[Dict[str, Any]] = None
        if local_rugs_dir and (local_rugs_dir / f"{rid}.json").exists():
            try:
                card = json.loads((local_rugs_dir / f"{rid}.json").read_text(encoding="utf-8"))
            except Exception:
                card = None
        if card is None and fetched < max_cards:
            key_q = f"?key={urllib.parse.quote(api_key)}" if api_key else ""
            try:
                card = fetcher(f"{base}/api/open/card/{urllib.parse.quote(rid)}.json{key_q}")
                fetched += 1
            except Exception:
                card = None
        if isinstance(card, dict) and card.get("id"):
            cards.append(card)
    return cards


def select_balanced_showcase(
    cards: Iterable[Dict[str, Any]],
    *,
    data_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    target_total: int = 20,
    min_per_school: int = 2,
    max_per_school: int = 3,
    min_side: int = 1000,
    source_label: str = "cps/data/rugs",
) -> Dict[str, Any]:
    """Select 14-20 balanced showcase carpets across 7 schools and pick Top-4 pilots."""
    d_dir = data_dir or (REPO_ROOT / "cps" / "data")
    m_dir = models_dir or (REPO_ROOT / "cps" / "models")
    img_dir = d_dir / "rug_img"
    rect_dir = d_dir / "rug_rect"

    skip_ids = _load_skip_ids(m_dir)
    bw_ids = _load_tone_bw_ids(d_dir)
    recolor_rids = _load_recolor_rids(d_dir, REPO_ROOT)

    card_list = list(cards)
    reject_counts: Dict[str, int] = {}
    by_school: Dict[str, List[Dict[str, Any]]] = {s: [] for s in TARGET_SCHOOLS}
    near_miss_high_marks: List[Dict[str, Any]] = []

    for rug in card_list:
        ok, reason, cand = evaluate_rug_candidate(
            rug,
            skip_ids=skip_ids,
            bw_ids=bw_ids,
            recolor_rids=recolor_rids,
            img_dir=img_dir,
            rect_dir=rect_dir,
            min_side_req=min_side,
            allow_blank_frame=False,
            require_field_or_bands=True,
        )
        if ok and cand is not None:
            by_school[cand["school"]].append(cand)
        else:
            reject_counts[reason] = reject_counts.get(reason, 0) + 1
            if reason in ("missing_field_and_bands", "unconfirmed_frame:empty"):
                ok2, _, cand2 = evaluate_rug_candidate(
                    rug,
                    skip_ids=skip_ids,
                    bw_ids=bw_ids,
                    recolor_rids=recolor_rids,
                    img_dir=img_dir,
                    rect_dir=rect_dir,
                    min_side_req=min_side,
                    allow_blank_frame=True,
                    require_field_or_bands=False,
                )
                if ok2 and cand2 is not None and cand2["metrics"]["confirmed_schemes"] >= 15:
                    cand2["near_miss_reason"] = reason
                    near_miss_high_marks.append(cand2)

    for s in TARGET_SCHOOLS:
        by_school[s].sort(key=lambda c: (-c["score"], -c["min_side"], c["id"]))

    near_miss_high_marks.sort(key=lambda c: (-c["metrics"]["confirmed_schemes"], -c["score"], c["id"]))

    selected: List[Dict[str, Any]] = []
    selected_ids: set[str] = set()
    excluded_twins: set[str] = set()
    school_counts: Dict[str, int] = {s: 0 for s in TARGET_SCHOOLS}

    def _can_pick(cand: Dict[str, Any]) -> bool:
        rid = cand["id"]
        if rid in selected_ids or rid in excluded_twins:
            return False
        if any(tw in selected_ids for tw in cand.get("same_ok") or []):
            return False
        return True

    def _pick(cand: Dict[str, Any]) -> None:
        selected.append(cand)
        selected_ids.add(cand["id"])
        for tw in cand.get("same_ok") or []:
            excluded_twins.add(tw)
        school_counts[cand["school"]] += 1

    # Pass 1: Ensure minimum quota per school (balanced coverage of all 7 schools)
    for _slot in range(min_per_school):
        for s in TARGET_SCHOOLS:
            if school_counts[s] >= min_per_school:
                continue
            for cand in by_school[s]:
                if _can_pick(cand):
                    _pick(cand)
                    break

    # Pass 2: Fill up to target_total (capped at max_per_school), choosing highest-scoring candidates
    while len(selected) < target_total:
        best_cand: Optional[Dict[str, Any]] = None
        for s in TARGET_SCHOOLS:
            if school_counts[s] >= max_per_school:
                continue
            for cand in by_school[s]:
                if _can_pick(cand):
                    if best_cand is None or (cand["score"], cand["min_side"]) > (best_cand["score"], best_cand["min_side"]):
                        best_cand = cand
                    break
        if best_cand is None:
            break
        _pick(best_cand)

    # Order final pool by score descending, and pick Top-4 pilots from 4 distinct schools
    selected.sort(key=lambda c: (-c["score"], -c["min_side"], c["id"]))
    pilots: List[Dict[str, Any]] = []
    pilot_schools: set[str] = set()
    for cand in selected:
        if cand["school"] in pilot_schools:
            continue
        pilot_schools.add(cand["school"])
        pilots.append(cand)
        if len(pilots) == 4:
            break

    pilot_rank_map = {p["id"]: idx + 1 for idx, p in enumerate(pilots)}
    for idx, cand in enumerate(selected, start=1):
        cand["rank"] = idx
        pr = pilot_rank_map.get(cand["id"])
        cand["pilot"] = pr is not None
        cand["pilot_rank"] = pr

    eligible_total = sum(len(v) for v in by_school.values())
    return {
        "schema": "carpets.wiki/showcase-pool/v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "source": source_label,
        "target_schools": list(TARGET_SCHOOLS),
        "pilot_ids": [p["id"] for p in pilots],
        "ids": [c["id"] for c in selected],
        "summary": {
            "scanned_rugs": len(card_list),
            "eligible_rugs": eligible_total,
            "total_rugs": len(selected),
            "pilot_count": len(pilots),
            "by_school": school_counts,
            "eligible_by_school": {s: len(by_school[s]) for s in TARGET_SCHOOLS},
            "reject_counts": reject_counts,
        },
        "near_miss_high_marks": [
            {
                "id": c["id"],
                "school": c["school"],
                "min_side": c["min_side"],
                "confirmed_schemes": c["metrics"]["confirmed_schemes"],
                "confirmed_names": c["metrics"]["confirmed_names"],
                "reason": c.get("near_miss_reason", ""),
            }
            for c in near_miss_high_marks[:10]
        ],
        "items": selected,
    }


def render_candidates_report(pool: Dict[str, Any]) -> str:
    """Render concise Markdown report `eval_out/t140_showcase_candidates.md`."""
    summ = pool.get("summary") or {}
    items = pool.get("items") or []
    pilots = [it for it in items if it.get("pilot")]
    pilots.sort(key=lambda c: int(c.get("pilot_rank") or 99))

    lines: List[str] = [
        "# T-140 — Отбор витринного эталона (Топ-20 по 7 школам)",
        "",
        f"- **Дата:** {pool.get('generated_at', '')}",
        f"- **Источник:** `{pool.get('source', '')}` (просмотрено карточек: **{summ.get('scanned_rugs', 0)}**, прошли все фильтры `whole + rect + min_side>=1000 + поле/каймы`: **{summ.get('eligible_rugs', 0)}**)",
        f"- **Отобрано в пул:** **{summ.get('total_rugs', 0)}** ковров (`Топ-4 пилотных` разных школ + баланс 2–3 ковра на школу)",
        "",
        "## Топ-4 пилотных ковра (4 разные школы)",
        "",
        "| # | ID | Школа | Размер (px) | Тип (composition) | Поле / Каймы | `px/knot` | Подтв. рамки (схема / имя) | Score |",
        "|---:|---|---|---:|---|---|---|---|---:|",
    ]
    for p in pilots:
        m = p.get("metrics") or {}
        fb = ("Поле " if m.get("has_field_curves") else "") + ("Каймы" if m.get("has_bands") else "")
        pk = f"{m['px_per_knot']}" if m.get("px_per_knot") else "—"
        lines.append(
            f"| {p['pilot_rank']} | `{p['id']}` | {p['school_ru']} (`{p['school']}`) | {p['w']}×{p['h']} | "
            f"`{p['composition'] or '—'}` | {fb.strip() or '—'} | {pk} | "
            f"{m['confirmed_marks']} ({m['confirmed_schemes']} / {m['confirmed_names']}) | {p['score']:.1f} |"
        )

    lines.extend([
        "",
        "## Баланс по 7 школам",
        "",
        "| Школа | В пуле | Доступно кандидатов (Hi-Res + выпрямл. + поле/каймы) | ID отобранных ковров |",
        "|---|---:|---:|---|",
    ])
    by_sch_items: Dict[str, List[Dict[str, Any]]] = {s: [] for s in TARGET_SCHOOLS}
    for it in items:
        by_sch_items.setdefault(it["school"], []).append(it)
    elig_sch = summ.get("eligible_by_school") or {}
    for s in TARGET_SCHOOLS:
        sc_items = by_sch_items.get(s) or []
        ids_str = ", ".join(f"`{x['id']}`{' ⭐' if x.get('pilot') else ''}" for x in sc_items)
        lines.append(f"| {SCHOOL_NAMES_RU[s]} (`{s}`) | {len(sc_items)} | {elig_sch.get(s, 0)} | {ids_str or '—'} |")

    lines.extend([
        "",
        "## Полный список отобранных ковров по школам",
        "",
    ])
    for s in TARGET_SCHOOLS:
        sc_items = by_sch_items.get(s) or []
        lines.append(f"### {SCHOOL_NAMES_RU[s]} (`{s}`, {len(sc_items)})")
        lines.append("")
        lines.append("| ID | Заголовок | Размер px | Поле/Каймы | `px/knot` | Подтв. / Схем / Имён | Готовность | Score |")
        lines.append("|---|---|---:|---|---|---|---|---:|")
        for it in sc_items:
            m = it.get("metrics") or {}
            fb = []
            if m.get("has_field_curves"):
                fb.append("поле")
            if m.get("has_bands"):
                fb.append(f"каймы({len(m.get('rings') or [])})")
            pilot_tag = f" ⭐P{it['pilot_rank']}" if it.get("pilot") else ""
            title_short = (it.get("title") or "").replace("|", "/")[:48]
            lines.append(
                f"| `{it['id']}`{pilot_tag} | {title_short} | {it['w']}×{it['h']} | "
                f"{'+'.join(fb) or '—'} | {'✓' if m.get('has_scale') else '—'} | "
                f"{m['confirmed_marks']} / {m['confirmed_schemes']} / {m['confirmed_names']} | "
                f"{it['readiness_pct']:.0f}% | {it['score']:.1f} |"
            )
        lines.append("")

    nm = pool.get("near_miss_high_marks") or []
    if nm:
        lines.extend([
            "## Ближайший резерв (много подтверждённых схем, но нет линии поля/кайм)",
            "",
            "| ID | Школа | min_side | Подтв. схем | Подтв. имён | Причина пропуска |",
            "|---|---|---:|---:|---:|---|",
        ])
        for x in nm:
            lines.append(
                f"| `{x['id']}` | `{x['school']}` | {x['min_side']} | {x['confirmed_schemes']} | {x['confirmed_names']} | `{x['reason']}` |"
            )
        lines.append("")

    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-140: Select Top-20 balanced Showcase Rugs across 7 schools")
    ap.add_argument("--rugs-dir", default=str(REPO_ROOT / "cps" / "data" / "rugs"))
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "cps" / "data"))
    ap.add_argument("--models-dir", default=str(REPO_ROOT / "cps" / "models"))
    ap.add_argument("--api", action="store_true", help="Fetch carpet list/cards from Studio /api/open/rugs")
    ap.add_argument("--url", default=os.environ.get("CPS_URL", "https://studio.carpets.wiki"))
    ap.add_argument("--key", default="", help="Observer/API key (defaults to CPS_KEY env or .env)")
    ap.add_argument("--target", type=int, default=20)
    ap.add_argument("--min-per-school", type=int, default=2)
    ap.add_argument("--max-per-school", type=int, default=3)
    ap.add_argument("--min-side", type=int, default=1000)
    ap.add_argument("--out-json", default=str(REPO_ROOT / "data" / "showcase_pool.json"))
    ap.add_argument("--out-report", default=str(REPO_ROOT / "eval_out" / "t140_showcase_candidates.md"))
    args = ap.parse_args(argv)

    rugs_dir = Path(args.rugs_dir)
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)

    if args.api:
        api_key = args.key.strip() or _load_env_key("CPS_KEY")
        cards = _load_cards_from_api(args.url, api_key, local_rugs_dir=rugs_dir)
        source_label = f"api:{args.url.rstrip('/')}"
    else:
        cards = _load_cards_from_local(rugs_dir)
        source_label = str(rugs_dir.relative_to(REPO_ROOT)) if rugs_dir.is_relative_to(REPO_ROOT) else str(rugs_dir)

    pool = select_balanced_showcase(
        cards,
        data_dir=data_dir,
        models_dir=models_dir,
        target_total=args.target,
        min_per_school=args.min_per_school,
        max_per_school=args.max_per_school,
        min_side=args.min_side,
        source_label=source_label,
    )

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(pool, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    out_rep = Path(args.out_report)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(render_candidates_report(pool), encoding="utf-8")

    print(
        json.dumps(
            {
                "out_json": str(out_json),
                "out_report": str(out_rep),
                "total_rugs": pool["summary"]["total_rugs"],
                "pilot_ids": pool["pilot_ids"],
                "by_school": pool["summary"]["by_school"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
