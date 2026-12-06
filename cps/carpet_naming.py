"""T-050: Единая маска внятных названий и кодов ковров (`cps/carpet_naming.py`, `{az, en, ru}`).

Генерирует для каждого ковра человекочитаемое название по маске:
  `[Школа] · [Сюжет / Тип] · #[Код]` (на `az`, `en`, `ru`),
сохраняя исходное имя файла (`original_filename`) и источник (`source_id`) в паспорте.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

CPS_DIR = Path(__file__).resolve().parent
DICTIONARY_PATH = CPS_DIR / "models" / "dictionary.json"

SCHOOL_I18N: Dict[str, Dict[str, str]] = {
    "guba": {"code": "QUB", "az": "Quba", "en": "Guba", "ru": "Куба"},
    "shirvan": {"code": "SIR", "az": "Şirvan", "en": "Shirvan", "ru": "Ширван"},
    "guba-shirvan": {"code": "QSR", "az": "Quba-Şirvan", "en": "Guba-Shirvan", "ru": "Куба-Ширван"},
    "baku": {"code": "BAK", "az": "Bakı", "en": "Baku", "ru": "Баку"},
    "ganja": {"code": "GAN", "az": "Gəncə", "en": "Ganja", "ru": "Гянджа"},
    "gazakh": {"code": "QAZ", "az": "Qazax", "en": "Gazakh", "ru": "Казах"},
    "ganja-gazakh": {"code": "GQZ", "az": "Gəncə-Qazax", "en": "Ganja-Gazakh", "ru": "Гянджа-Казах"},
    "karabakh": {"code": "QAR", "az": "Qarabağ", "en": "Karabakh", "ru": "Карабах"},
    "tabriz": {"code": "TEB", "az": "Təbriz", "en": "Tabriz", "ru": "Тебриз"},
    "nakhchivan": {"code": "NAX", "az": "Naxçıvan", "en": "Nakhchivan", "ru": "Нахчыван"},
    "unknown": {"code": "XAL", "az": "Azərbaycan", "en": "Azerbaijani", "ru": "Азербайджанский"},
}

TYPE_I18N: Dict[str, Dict[str, str]] = {
    "pile": {"az": "Xovlu xalça", "en": "Pile carpet", "ru": "Ворсовый ковёр"},
    "kilim": {"az": "Kilim", "en": "Kilim", "ru": "Килим"},
    "sumakh": {"az": "Sumax", "en": "Sumakh", "ru": "Сумах"},
    "zili": {"az": "Zili", "en": "Zili", "ru": "Зили"},
    "verni": {"az": "Vərni", "en": "Verni", "ru": "Верни"},
    "palas": {"az": "Palaz", "en": "Palas", "ru": "Палас"},
    "prayer": {"az": "Namazlıq", "en": "Prayer rug", "ru": "Намазлык"},
    "carpet": {"az": "Xalça", "en": "Carpet", "ru": "Ковёр"},
}


def _load_comp_dict() -> Dict[str, Dict[str, str]]:
    if not DICTIONARY_PATH.exists():
        return {}
    try:
        items = json.loads(DICTIONARY_PATH.read_text(encoding="utf-8")).get("items") or []
    except Exception:
        return {}
    out: Dict[str, Dict[str, str]] = {}
    for it in items:
        cid = str(it.get("id") or "").strip().lower()
        ni = it.get("names_i18n") or {}
        if cid and ni:
            out[cid] = {
                "az": str(ni.get("az") or cid),
                "en": str(ni.get("en") or ni.get("az") or cid),
                "ru": str(ni.get("ru") or ni.get("az") or cid),
            }
    return out


def _short_hash_code(rid: str, prefix: str, used: set[str]) -> str:
    h = hashlib.sha1(rid.encode("utf-8")).hexdigest().upper()
    # Start with 4 hex chars for compactness & uniqueness across thousands of carpets
    for length in (4, 5, 6, 8):
        cand = f"{prefix}-{h[:length]}"
        if cand not in used:
            used.add(cand)
            return cand
    cand = f"{prefix}-{h[:10]}"
    used.add(cand)
    return cand


def build_carpet_display_names(
    cards: Iterable[Dict[str, Any]],
    comp_dict: Optional[Dict[str, Dict[str, str]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Generate `{display_code, display_title: {az, en, ru}, original_filename, source_id}` per rug ID."""
    cdict = comp_dict if comp_dict is not None else _load_comp_dict()
    used_codes: set[str] = set()
    result: Dict[str, Dict[str, Any]] = {}

    for r in sorted(cards, key=lambda x: str(x.get("id") or "")):
        rid = str(r.get("id") or "").strip()
        if not rid:
            continue
        sch_key = str(r.get("school") or r.get("group") or "unknown").strip().lower()
        sch_info = SCHOOL_I18N.get(sch_key, SCHOOL_I18N["unknown"])
        code = _short_hash_code(rid, sch_info["code"], used_codes)

        comp_raw = str(r.get("composition") or r.get("comp") or "").strip().lower()
        if comp_raw and comp_raw in cdict:
            subj = cdict[comp_raw]
        elif comp_raw:
            t_cap = comp_raw.replace("_", " ").replace("-", " ").title()
            subj = {"az": t_cap, "en": t_cap, "ru": t_cap}
        else:
            tech = str(r.get("type") or r.get("technique") or "carpet").strip().lower()
            subj = TYPE_I18N.get(tech, TYPE_I18N["carpet"])

        titles = {
            lang: f"{sch_info[lang]} · {subj[lang]} · #{code}"
            for lang in ("az", "en", "ru")
        }

        result[rid] = {
            "id": rid,
            "display_code": code,
            "display_title": titles,
            "original_filename": str(r.get("img") or r.get("file") or rid),
            "source_id": str(r.get("source_id") or r.get("source") or ""),
        }
    return result
