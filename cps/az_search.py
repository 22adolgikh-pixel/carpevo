"""Cross-lingual search with Azerbaijani-Latin, Cyrillic, and English normalization (`T-005`).

Provides:
  - `az_search_key(text)`: diacritic-, case-, Cyrillic-, and digraph-insensitive key
    (handles `İ`/`I`/`ı`/`i` case-folding properly without `\u0307` artifacts).
  - `expand_search_keys(query)`: returns primary key + canonical cross-lingual equivalents
    (e.g. `karabakh` <-> `qarabag`, `ganja` <-> `gence`, `xalca` <-> `carpet`).
  - `matches_query(record, query)` & `search_records(records, query)`: reusable search API
    for `dictionary.json`, `schema_v2`, and Studio/carpets.wiki.

Must stay 100% behaviorally identical to `cps/az_search.js`.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, List, Sequence, Set

_CYR_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "o",
    "ж": "c", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "s", "ч": "c", "ш": "s", "щ": "s", "ъ": "",
    "ы": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    # Azerbaijani Cyrillic extensions
    "ә": "e", "ғ": "g", "ҝ": "g", "һ": "h", "ө": "o", "ү": "u", "ҹ": "c",
    "ј": "y", "і": "i",
}

_FOLD_CHARS = str.maketrans({
    "ə": "e", "ä": "e", "ğ": "g", "q": "g", "x": "h", "ı": "i", "ö": "o",
    "ü": "u", "ç": "c", "ş": "s", "w": "v", "j": "c",
})

# Canonical cross-lingual equivalence groups (stored as raw terms; folded on init)
_EQUIV_GROUPS_RAW: Sequence[Sequence[str]] = (
    ("qarabag", "karabakh", "karabah", "карабах", "qarabağ"),
    ("gence", "ganja", "gəncə", "гянджа"),
    ("qazax", "gazakh", "kazak", "газах", "казах"),
    ("quba", "kuba", "губа", "куба"),
    ("sirvan", "shirvan", "şirvan", "ширван"),
    ("baki", "baku", "bakı", "баку"),
    ("tebriz", "tabriz", "təbriz", "тебриз"),
    ("erdebil", "ardabil", "ərdəbil", "ардебиль"),
    ("naxcivan", "nakhchivan", "nakhichevan", "нахчыван", "нахичевань"),
    ("irevan", "iravan", "irəvan", "иреван"),
    ("susa", "shusha", "şuşa", "шуша"),
    ("xalca", "xalça", "carpet", "rug", "ковёр", "ковер"),
    ("ilme", "ilmə", "knot", "узел"),
    ("gol", "göl", "medallion", "gul", "медальон", "гёль"),
    ("buta", "boteh", "бута"),
    ("ejdaha", "əjdaha", "dragon", "дракон", "аждаха"),
    ("agac", "ağac", "tree", "дерево", "агадж"),
    ("qus", "quş", "bird", "птица", "гуш"),
    ("ulduz", "star", "звезда", "улдуз"),
    ("cicek", "çiçək", "flower", "цветок", "чичек"),
    ("hasiye", "haşiyə", "border", "кайма", "бордюр"),
    ("xovsuz", "flatweave", "безворсовый"),
    ("xovlu", "pile", "ворсовый"),
)


def _fold_case_az(text: str) -> str:
    """Case-fold with explicit Azerbaijani İ/I/ı/i handling (no combining dot artifacts)."""
    out: List[str] = []
    for ch in text:
        if ch in ("İ", "I", "ı"):
            out.append("i")
        elif ch == "Ə":
            out.append("ə")
        elif ch == "Ğ":
            out.append("ğ")
        elif ch == "Ö":
            out.append("ö")
        elif ch == "Ş":
            out.append("ş")
        elif ch == "Ü":
            out.append("ü")
        elif ch == "Ç":
            out.append("ç")
        else:
            out.append(ch.lower())
    # Strip combining diacritics (e.g. U+0307 after decomposed İ)
    decomposed = unicodedata.normalize("NFD", "".join(out))
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def az_search_key(text: str) -> str:
    """Return normalized search key across Azerbaijani Latin, Cyrillic, and English."""
    if not text:
        return ""
    s = _fold_case_az(str(text))
    # Transliterate Cyrillic chars
    s = "".join(_CYR_TO_LAT.get(ch, ch) for ch in s)
    # Normalize English / Latin digraphs before single-char folding
    s = re.sub(r"sh|ch|kh|gh|zh|dj", lambda m: {
        "sh": "s", "ch": "c", "kh": "h", "gh": "g", "zh": "c", "dj": "c",
    }[m.group(0)], s)
    # Fold Azerbaijani & diacritic chars
    s = s.translate(_FOLD_CHARS)
    # Keep alphanumeric tokens separated by single space
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    # Collapse consecutive duplicate characters (e.g. qosaquss -> gosaqus)
    return re.sub(r"(.)\1+", r"\1", s)


# Build lookup table: folded_token -> set of equivalent folded tokens
_EQUIV_MAP: Dict[str, Set[str]] = {}
for _grp in _EQUIV_GROUPS_RAW:
    _folded = {az_search_key(w) for w in _grp if az_search_key(w)}
    for _k in _folded:
        _EQUIV_MAP.setdefault(_k, set()).update(_folded)


def expand_search_keys(query: str) -> List[str]:
    """Return primary folded key plus cross-lingual equivalent keys."""
    primary = az_search_key(query)
    if not primary:
        return []
    variants: Set[str] = {primary}
    tokens = primary.split()
    if len(tokens) == 1 and primary in _EQUIV_MAP:
        variants.update(_EQUIV_MAP[primary])
    elif len(tokens) > 1:
        # Expand each token if it has equivalents
        for idx, tok in enumerate(tokens):
            if tok in _EQUIV_MAP:
                for eq in _EQUIV_MAP[tok]:
                    new_tokens = list(tokens)
                    new_tokens[idx] = eq
                    variants.add(" ".join(new_tokens))
    return sorted(variants)


def record_search_blob(record: Dict[str, Any]) -> str:
    """Collect searchable text fields from a dictionary/entity record into a single folded blob."""
    parts: List[str] = []
    for key in ("id", "slug", "az", "en", "ru", "tr"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val)
    names_i18n = record.get("names_i18n")
    if isinstance(names_i18n, dict):
        for v in names_i18n.values():
            if isinstance(v, str) and v.strip():
                parts.append(v)
    names = record.get("names")
    if isinstance(names, dict):
        for v in names.values():
            if isinstance(v, str) and v.strip():
                parts.append(v)
    elif isinstance(names, list):
        for v in names:
            if isinstance(v, str) and v.strip():
                parts.append(v)
    aliases = record.get("aliases")
    if isinstance(aliases, list):
        for v in aliases:
            if isinstance(v, str) and v.strip():
                parts.append(v)
    return " | ".join(az_search_key(p) for p in parts if az_search_key(p))


def matches_query(record: Dict[str, Any], query: str) -> bool:
    """Return True if any cross-lingual variant of `query` matches `record`."""
    variants = expand_search_keys(query)
    if not variants:
        return False
    blob = record_search_blob(record)
    return any(v in blob for v in variants)


def search_records(records: Iterable[Dict[str, Any]], query: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Filter and rank records by cross-lingual query match."""
    variants = expand_search_keys(query)
    if not variants:
        return []
    exact_hits: List[Dict[str, Any]] = []
    partial_hits: List[Dict[str, Any]] = []
    for rec in records:
        blob = record_search_blob(rec)
        tokens = set(blob.replace(" | ", " ").split())
        if any(v in tokens for v in variants):
            exact_hits.append(rec)
        elif any(v in blob for v in variants):
            partial_hits.append(rec)
    return (exact_hits + partial_hits)[:limit]
