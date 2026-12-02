#!/usr/bin/env python3
"""Migrate `cps/models/dictionary.json` to full `{az, en, ru}` i18n coverage (`T-002`).

Sources:
  1. `ops/GLOSSARY.md` (verified canonical terms)
  2. `site/model/out/concepts.json` (`names[lang="en"]`, `meaning.en`, `meaning.ru`)
  3. Curated English carpet terminology & school/composition map
  4. Deterministic Azerbaijani-Latin -> English transliteration fallback (marked `draft`)

Preserves `names: list[str]` for backward compatibility with `cps/rugs.py` and
`cps/schema_v2.py`, while adding `en`, `names_i18n: {az, en, ru}`, and
`translation_status: "verified" | "draft"`.

Usage:
  python3 cps/tools/migrate_dictionary_i18n.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.az_names import az_draft, has_cyr  # noqa: E402

DICT_PATH = REPO_ROOT / "cps" / "models" / "dictionary.json"
CONCEPTS_PATH = REPO_ROOT / "site" / "model" / "out" / "concepts.json"
GLOSSARY_PATH = REPO_ROOT / "ops" / "GLOSSARY.md"

_CYR_RE = re.compile(r"[\u0400-\u04FF]")
_TURKISH_STOP_RE = re.compile(r"\b(hal[ıi]|d[üu][ğg][üu]m)\b", re.IGNORECASE)

# Curated English names for frequent compositions, objects, and motifs missing `en` in concepts.json
EN_CURATED: Dict[str, str] = {
    "afurca": "Afurja",
    "alpan": "Alpan",
    "baki": "Baku",
    "baxshayish": "Bakhshayish",
    "berde": "Barda",
    "beshir": "Bashir",
    "bicer": "Bijar",
    "bico": "Bijov",
    "bilici": "Biliji",
    "borchali": "Borchaly",
    "buraya": "Buriya (ornamented reed mat)",
    "cediyelyan": "Jadiyelan (complex central border)",
    "cici": "Chichi",
    "cuxur": "Chukhur",
    "dagkesemen": "Daghkesemen",
    "engsi": "Engsi (yurt door rug)",
    "eshik-qas": "Eshik-qash (small yurt door rug)",
    "faxrali": "Fakhraly",
    "gence": "Ganja",
    "heris": "Heris",
    "hile": "Hila",
    "karvud": "Karvud (palas-kilim flatweave)",
    "mereze-carpet": "Maraza",
    "mexfur": "Makhfur (relief-patterned carpet)",
    "naxcivan": "Nakhchivan",
    "pirabedil": "Pirabadil",
    "qarabag": "Karabakh",
    "qasim-usagi": "Gasimushaghi",
    "qazax": "Gazakh",
    "qedim-zeyve": "Gadim Zeyva (Old Zeyva)",
    "qonaqkend": "Gonagkend",
    "quba": "Guba",
    "shabalidbuta-carpet": "Shabalydbuta (chestnut buta)",
    "sirvan": "Shirvan",
    "sirt-chichi": "Syrt Chichi (upper Chichi)",
    "suraxani": "Surakhani",
    "susa": "Shusha",
    "tebriz": "Tabriz",
    "verni": "Verni (flatweave / soumak)",
    "xeli-kebe": "Khali-gaba (dowry carpet set)",
    "xorasan-cheshni": "Khorasan cheshni (Khorasan pattern)",
    "yaxaruzu": "Yaharuzu (pompom saddle rug)",
    "yeherustu": "Yaharustu (saddle cover)",
    "saxsida-guller": "Flowers in faience vessel",
    "yukuzu": "Yukuzu (bedding cover rug)",
    "ayaqliq": "Ayaglyg (bottom panel)",
    "basliq": "Bashlyg (top panel)",
    "dest-xali-qebe": "Dast-khali-gaba (carpet ensemble)",
    "orta-sahe-elementleri": "Central field elements",
    "azerbaycan-ssr-dovlet-gerbi": "State emblem of the Azerbaijan SSR",
    "achma-yumma": "Achma-yumma",
    "achma-yuma-bendi-rumi": "Achma-yumma bandi-rumi",
    "bendi-rumi-carpet": "Bandi-rumi",
    "behmenli": "Bahmanly",
}

# Azerbaijani Latin -> English transliteration map (for draft fallback)
_AZ_TO_EN = {
    "ə": "a", "Ə": "A",
    "ş": "sh", "Ş": "Sh",
    "ç": "ch", "Ç": "Ch",
    "ğ": "gh", "Ğ": "Gh",
    "ö": "o", "Ö": "O",
    "ü": "u", "Ü": "U",
    "ı": "i", "I": "I",
    "İ": "I",
    "x": "kh", "X": "Kh",
    "c": "j", "C": "J",
    "q": "g", "Q": "G",
}

# Latin -> Cyrillic draft transliteration for rare missing `ru` entries
_LAT_TO_RU = {
    "a": "а", "b": "б", "c": "дж", "ç": "ч", "d": "д", "e": "е", "ə": "а",
    "f": "ф", "g": "г", "ğ": "г", "h": "х", "x": "х", "ı": "ы", "i": "и",
    "j": "ж", "k": "к", "q": "г", "l": "л", "m": "м", "n": "н", "o": "о",
    "ö": "ё", "p": "п", "r": "р", "s": "с", "ş": "ш", "t": "т", "u": "у",
    "ü": "ю", "v": "в", "y": "й", "z": "з", "w": "в",
}


def load_glossary_map(path: Path = GLOSSARY_PATH) -> Dict[str, Tuple[str, str, str, str]]:
    """Parse `ops/GLOSSARY.md` markdown tables -> `{slug: (az, en, ru, status)}`."""
    out: Dict[str, Tuple[str, str, str, str]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|") or line.startswith("|---") or line.startswith("| Slug") or line.startswith("| Key"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) < 5:
            continue
        slug = parts[0].strip("`").strip()
        az_v, en_v, ru_v, status = parts[1], parts[2], parts[3], parts[4]
        if slug and az_v and en_v:
            out[slug] = (az_v, en_v, ru_v, status if status in ("verified", "draft") else "draft")
    return out


def az_to_en_translit(text: str) -> str:
    """Deterministic Azerbaijani-Latin -> English transliteration for draft names."""
    res = "".join(_AZ_TO_EN.get(ch, ch) for ch in text.strip())
    if not res:
        return ""
    return res[0].upper() + res[1:]


def lat_to_ru_translit(text: str) -> str:
    """Fallback Azerbaijani-Latin -> Russian Cyrillic transliteration for missing `ru`."""
    out: List[str] = []
    for ch in text.strip().lower():
        out.append(_LAT_TO_RU.get(ch, ch))
    res = "".join(out)
    return (res[0].upper() + res[1:]) if res else ""


def migrate_dictionary(
    dict_path: Path = DICT_PATH,
    concepts_path: Path = CONCEPTS_PATH,
    glossary_path: Path = GLOSSARY_PATH,
    write: bool = True,
) -> Dict[str, Any]:
    """Enrich `dictionary.json` with `en`, `ru` fallback, `names_i18n`, and `translation_status`."""
    data = json.loads(dict_path.read_text(encoding="utf-8"))
    items: List[Dict[str, Any]] = data.get("items") or []

    concepts_by_id: Dict[str, Dict[str, Any]] = {}
    if concepts_path.exists():
        for c in json.loads(concepts_path.read_text(encoding="utf-8")):
            concepts_by_id[c["id"]] = c

    glossary = load_glossary_map(glossary_path)

    stats = {"total": len(items), "verified": 0, "auto": 0, "draft": 0, "filled_en": 0, "filled_ru": 0}

    for item in items:
        cid = item["id"]
        c_raw = concepts_by_id.get(cid) or {}
        c_names = c_raw.get("names") or []

        # 1. Ensure clean `az` (Latin)
        az_val = (item.get("az") or cid).strip()
        if has_cyr(az_val):
            az_val = az_draft(az_val)
        item["az"] = az_val

        # 2. Ensure non-empty `ru`
        ru_val = (item.get("ru") or "").strip()
        ru_was_missing = not ru_val
        if not ru_val:
            tr_val = (item.get("tr") or "").strip()
            if tr_val and _CYR_RE.search(tr_val):
                ru_val = tr_val
            else:
                ru_val = (c_raw.get("meaning") or {}).get("ru") or ""
            if not ru_val:
                for n in item.get("names") or []:
                    if _CYR_RE.search(n) and not n.startswith(("elem_", "motif_")):
                        ru_val = n.strip()
                        break
            if not ru_val and cid in glossary:
                ru_val = glossary[cid][2]
            if not ru_val:
                ru_val = lat_to_ru_translit(az_val)
            if ru_was_missing and ru_val:
                stats["filled_ru"] += 1
        item["ru"] = ru_val

        # 3. Ensure non-empty `en` + honest verification status:
        #    - `verified`: ONLY from editor-verified entries in `ops/GLOSSARY.md`
        #    - `auto`: from `concepts.json` or `EN_CURATED` (not yet human-verified)
        #    - `draft`: deterministic transliteration fallback
        prev_en = (item.get("en") or "").strip()
        en_val = ""
        status = "draft"

        if cid in glossary and glossary[cid][1]:
            en_val = glossary[cid][1]
            status = glossary[cid][3]
        elif cid in EN_CURATED:
            en_val = EN_CURATED[cid]
            status = "auto"
        else:
            # Check concepts.json `en` names & meaning.en
            en_from_concepts = next(
                (
                    n["v"].strip()
                    for n in c_names
                    if n.get("lang") == "en"
                    and n.get("v")
                    and n.get("kind") not in ("meaning_rejected", "misreading")
                ),
                "",
            ) or ((c_raw.get("meaning") or {}).get("en") or "").strip()

            if en_from_concepts and not _CYR_RE.search(en_from_concepts):
                en_val = en_from_concepts
                status = "auto"
            else:
                en_val = az_to_en_translit(az_val)
                status = "draft"

        if not prev_en and en_val:
            stats["filled_en"] += 1

        # If `ru` had to be auto-transliterated, keep overall item as draft for editor review
        if ru_was_missing and not _CYR_RE.search(item.get("tr") or ""):
            status = "draft"

        if _CYR_RE.search(en_val):
            raise ValueError(f"Cyrillic character detected in en field for {cid}: {en_val!r}")

        item["en"] = en_val
        item["translation_status"] = status
        item["names_i18n"] = {
            "az": az_val,
            "en": en_val,
            "ru": ru_val,
        }

        # Preserve `names` as a list[str] for backward compatibility with cps/rugs.py
        # Remove any stale Cyrillic-contaminated English value from previous runs
        existing_names = [n for n in (item.get("names") or []) if n not in ("Нaharustu", "flowers in faience посуде")]
        for v in (az_val, en_val, ru_val):
            if v and v not in existing_names:
                existing_names.append(v)
        item["names"] = sorted(set(existing_names))

        stats[status] += 1

        if _TURKISH_STOP_RE.search(az_val):
            raise ValueError(f"Turkish stop-word detected in az field for {cid}: {az_val!r}")

    data["_about"] = (
        "из site/model/out/concepts.json + migrate_dictionary_i18n.py (T-002); "
        "пересобрать: python3 cps/tools/export_dict.py && python3 cps/tools/migrate_dictionary_i18n.py"
    )
    data["items"] = items

    if write:
        dict_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=0) + "\n",
            encoding="utf-8",
        )
    return stats


if __name__ == "__main__":
    res = migrate_dictionary()
    print("Migration complete:", res)
