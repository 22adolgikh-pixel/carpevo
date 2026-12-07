"""Shared utilities for the CARPETS.WIKI harvester/curator crawler pipeline.

Follows AGENTS.md constraints:
- Completely isolated from cps/rugs.py.
- Never writes to production API endpoints.
- Never hardcodes secrets; reads GEMINI_API_KEY from .env or environment.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageFilter, ImageStat

# Avoid decompression bomb failures on high-resolution Wikimedia scans
Image.MAX_IMAGE_PIXELS = None

# Repo root: cps/tools/crawler/common.py -> parents[3]
REPO_ROOT = Path(__file__).resolve().parents[3]
STAGING_DIR = REPO_ROOT / "staging"
INCOMING_DIR = STAGING_DIR / "incoming"
READY_DIR = STAGING_DIR / "ready_cards"
REJECTED_DIR = STAGING_DIR / "rejected"
STATE_DIR = STAGING_DIR / "state"
RUNS_DIR = STAGING_DIR / "runs"
SEEN_PATH = STATE_DIR / "seen.json"

MAX_DAILY_LIMIT = 500
DEFAULT_DAILY_LIMIT = 250
MAX_IMAGE_SIDE = 4000  # Matches cps/rugs.py MAXSIDE

# Canonical CARPETS.WIKI school codes (matches cps/rugs.py SCHOOLS + Eurasian DNA expansion)
EURASIAN_REGIONS: Dict[str, str] = {
    "caucasus": "Кавказ и Азербайджан",
    "persia": "Иран (Персия)",
    "anatolia": "Анатолия (Турция)",
    "central_asia": "Средняя Азия (Туркмения, Узбекистан)",
    "east_turkestan": "Восточный Туркестан (Синьцзян: Хотан, Яркенд)",
    "china": "Китай и Внутренняя Монголия (Нинся, Баотоу, Пекин)",
}

SCHOOLS: Dict[str, str] = {
    "guba": "Губа",
    "shirvan": "Ширван",
    "baku": "Баку (Абшерон)",
    "ganja": "Гянджа",
    "gazakh": "Газах",
    "karabakh": "Карабах",
    "tabriz": "Тебриз",
    "nakhchivan": "Нахчыван",
    "guba-shirvan": "Губа-Ширван (не уточнено)",
    "ganja-gazakh": "Гянджа-Газах (не уточнено)",
    "caucasian": "Кавказский (вне 4 азербайджанских школ)",
    # Eurasia expansion: Persia
    "persian": "Персидский (Иран, общее)",
    "isfahan": "Исфахан",
    "kashan": "Кашан",
    "kerman": "Керман",
    "herat": "Герат / Хорасан",
    "kurdish": "Курдский / Северо-Западный Иран",
    # Anatolia
    "anatolian": "Анатолийский (Турция, общее)",
    "ushak": "Ушак",
    "konya": "Конья",
    "bergama": "Бергама",
    # Central Asia
    "turkmen": "Туркменский (общее)",
    "tekke": "Теке",
    "yomud": "Йомуд",
    "bukhara": "Бухара / Узбекский",
    # East Turkestan (Xinjiang)
    "khotan": "Хотан",
    "yarkand": "Яркенд / Кашгар",
    # China
    "chinese": "Китайский (общее)",
    "ningxia": "Нинся",
    "baotou": "Баотоу / Суйюань",
    "": "—",
}

SCHOOL_TO_GROUP: Dict[str, str] = {
    "guba": "guba-shirvan",
    "shirvan": "guba-shirvan",
    "baku": "guba-shirvan",
    "guba-shirvan": "guba-shirvan",
    "ganja": "ganja-gazakh",
    "gazakh": "ganja-gazakh",
    "ganja-gazakh": "ganja-gazakh",
    "karabakh": "karabakh",
    "tabriz": "tabriz",
    "nakhchivan": "nakhchivan",
    "caucasian": "caucasian",
    "persian": "persian",
    "isfahan": "persian",
    "kashan": "persian",
    "kerman": "persian",
    "herat": "persian",
    "kurdish": "persian",
    "anatolian": "anatolian",
    "ushak": "anatolian",
    "konya": "anatolian",
    "bergama": "anatolian",
    "turkmen": "turkmen",
    "tekke": "turkmen",
    "yomud": "turkmen",
    "bukhara": "turkmen",
    "khotan": "khotan",
    "yarkand": "khotan",
    "chinese": "chinese",
    "ningxia": "chinese",
    "baotou": "chinese",
}

SCHOOL_TO_REGION: Dict[str, str] = {
    "guba": "caucasus",
    "shirvan": "caucasus",
    "baku": "caucasus",
    "guba-shirvan": "caucasus",
    "ganja": "caucasus",
    "gazakh": "caucasus",
    "ganja-gazakh": "caucasus",
    "karabakh": "caucasus",
    "nakhchivan": "caucasus",
    "caucasian": "caucasus",
    "tabriz": "persia",
    "persian": "persia",
    "isfahan": "persia",
    "kashan": "persia",
    "kerman": "persia",
    "herat": "persia",
    "kurdish": "persia",
    "anatolian": "anatolia",
    "ushak": "anatolia",
    "konya": "anatolia",
    "bergama": "anatolia",
    "turkmen": "central_asia",
    "tekke": "central_asia",
    "yomud": "central_asia",
    "bukhara": "central_asia",
    "khotan": "east_turkestan",
    "yarkand": "east_turkestan",
    "chinese": "china",
    "ningxia": "china",
    "baotou": "china",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_staging_dirs(base_dir: Optional[Path] = None) -> Dict[str, Path]:
    base = Path(base_dir) if base_dir else STAGING_DIR
    dirs = {
        "base": base,
        "incoming": base / "incoming",
        "ready": base / "ready_cards",
        "rejected": base / "rejected",
        "state": base / "state",
        "runs": base / "runs",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def load_dotenv_file(env_path: Optional[Path] = None) -> Dict[str, str]:
    """Load KEY=VALUE pairs from .env into os.environ (without overwriting existing vars)."""
    path = Path(env_path) if env_path else (REPO_ROOT / ".env")
    loaded: Dict[str, str] = {}
    if not path.exists():
        return loaded

    try:
        from dotenv import dotenv_values  # type: ignore

        raw = dotenv_values(path)
        for k, v in raw.items():
            if k and v is not None:
                loaded[k] = v
                os.environ.setdefault(k, v)
        return loaded
    except Exception:
        pass

    # Built-in fallback parser (handles KEY=VALUE and quoted values, ignores bare lines)
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            loaded[key] = val
            os.environ.setdefault(key, val)
    return loaded


def find_dictionary_path() -> Path:
    """Resolve dictionary.json (lives in cps/models/dictionary.json in this repo)."""
    candidates = [
        REPO_ROOT / "cps" / "models" / "dictionary.json",
        REPO_ROOT / "models" / "dictionary.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not find dictionary.json in cps/models/dictionary.json or models/dictionary.json"
    )


def load_dictionary(path: Optional[Path] = None) -> Dict[str, Any]:
    dict_path = Path(path) if path else find_dictionary_path()
    with dict_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    items = data.get("items") or []
    by_id: Dict[str, Dict[str, Any]] = {it["id"]: it for it in items if it.get("id")}
    compositions = [it for it in items if it.get("type") == "composition"]
    ornaments = [it for it in items if it.get("type") == "ornament"]
    objects = [it for it in items if it.get("type") == "object"]

    alias_to_comp: Dict[str, str] = {}
    for comp in compositions:
        cid = comp["id"]
        for name in [cid, comp.get("az", ""), comp.get("ru", ""), *(comp.get("names") or [])]:
            norm = normalize_term(name)
            if norm and norm not in alias_to_comp:
                alias_to_comp[norm] = cid

    return {
        "path": str(dict_path),
        "items": items,
        "by_id": by_id,
        "compositions": compositions,
        "ornaments": ornaments,
        "objects": objects,
        "alias_to_comp": alias_to_comp,
    }


def normalize_term(text: str) -> str:
    s = (text or "").strip().lower()
    s = re.sub(r"[\s_\-]+", " ", s)
    s = re.sub(r"[^\w\s]", "", s, flags=re.UNICODE)
    return s.strip()


def compute_hash_id(source: str, canonical_url: str, image_sha1: str = "") -> str:
    """Stable short hash_id for staging folder names."""
    prefix = re.sub(r"[^a-z0-9]+", "", source.lower())[:8] or "src"
    seed = f"{source.lower()}|{canonical_url.strip()}|{image_sha1.strip()}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def compute_bytes_sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def load_seen(state_path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(state_path) if state_path else SEEN_PATH
    if not p.exists():
        return {"urls": {}, "sha1s": {}, "hash_ids": {}}
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data.setdefault("urls", {})
        data.setdefault("sha1s", {})
        data.setdefault("hash_ids", {})
        return data
    except Exception:
        return {"urls": {}, "sha1s": {}, "hash_ids": {}}


def save_seen(seen: Dict[str, Any], state_path: Optional[Path] = None) -> None:
    p = Path(state_path) if state_path else SEEN_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(seen, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def normalize_and_save_jpg(raw_bytes: bytes, dest_path: Path, max_side: int = MAX_IMAGE_SIDE) -> Tuple[int, int]:
    """Decode raw image bytes, convert to RGB, cap extreme sizes, and save high-quality JPEG."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.load()
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            rgb = bg
        else:
            rgb = im.convert("RGB")

        w, h = rgb.size
        longest = max(w, h)
        if max_side and longest > max_side:
            scale = max_side / float(longest)
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            w, h = rgb.size

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_path.with_suffix(".jpg.tmp")
        rgb.save(tmp, format="JPEG", quality=92, optimize=True)
        os.replace(tmp, dest_path)
        return w, h


def strip_html(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def polite_sleep(delay: float, jitter: float = 0.35) -> None:
    if delay <= 0:
        return
    # Deterministic-ish light jitter without needing heavy imports
    frac = (time.time() * 1000.0) % 1.0
    time.sleep(max(0.0, delay + (frac - 0.5) * 2.0 * jitter * delay))


def compute_dhash_from_pil(im: Image.Image, hash_size: int = 8) -> str:
    """Compute 64-bit perceptual difference hash (dHash) as hex string."""
    gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[row_start + col] > pixels[row_start + col + 1] else 0)
    return f"{bits:0{hash_size * hash_size // 4}x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    if not h1 or not h2 or len(h1) != len(h2):
        return 999
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def compute_image_metrics(image_path: Path) -> Dict[str, Any]:
    """Compute resolution, normalized sharpness (Laplacian variance), and dHash."""
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(image_path) as im:
        im.load()
        w, h = im.size
        dhash = compute_dhash_from_pil(im)

        # Normalize to max 512px before measuring sharpness so upscaled blur doesn't win
        longest = max(w, h)
        gray = im.convert("L")
        if longest > 512:
            scale = 512.0 / float(longest)
            gray = gray.resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.LANCZOS)

        laplacian = ImageFilter.Kernel(
            size=(3, 3),
            kernel=(-1, -1, -1, -1, 8, -1, -1, -1, -1),
            scale=1,
            offset=128,
        )
        edges = gray.filter(laplacian)
        # Variance of edge response measures crispness/focus independently of brightness
        sharpness = float(ImageStat.Stat(edges).var[0])

    return {
        "width": w,
        "height": h,
        "pixels": w * h,
        "min_side": min(w, h),
        "sharpness": round(sharpness, 2),
        "dhash": dhash,
    }


def is_better_image_quality(new_m: Dict[str, Any], old_m: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
    """Return (True, reason) only if new image has higher resolution or noticeably sharper focus."""
    if not old_m or not old_m.get("pixels"):
        return False, "existing_catalog_entry_without_metrics"

    nw, nh = int(new_m.get("width") or 0), int(new_m.get("height") or 0)
    ow, oh = int(old_m.get("width") or 0), int(old_m.get("height") or 0)
    new_px = int(new_m.get("pixels") or (nw * nh))
    old_px = int(old_m.get("pixels") or (ow * oh))
    new_min = int(new_m.get("min_side") or min(nw, nh))
    old_min = int(old_m.get("min_side") or min(ow, oh))
    new_sh = float(new_m.get("sharpness") or 0.0)
    old_sh = float(old_m.get("sharpness") or 0.0)

    if new_px >= old_px * 1.15 or (new_min >= old_min + 80 and new_px >= old_px * 1.05):
        return True, f"higher_resolution ({nw}x{nh} vs {ow}x{oh})"

    if old_sh > 0 and new_px >= old_px * 0.75 and new_sh >= old_sh * 1.15:
        return True, f"sharper_image (sharpness {new_sh:.1f} vs {old_sh:.1f})"

    return False, f"not_better_than_existing ({nw}x{nh} sharp={new_sh:.1f} vs {ow}x{oh} sharp={old_sh:.1f})"


NON_RUG_TITLE_PATTERNS = (
    r"\bloom\b",
    r"\bweaver\b",
    r"\bweavers\b",
    r"\btools for carpet",
    r"\bcarpet[- ]making\b",
    r"\bmanufacturing\b",
    r"\bfestival\b",
    r"\bbazaar\b",
    r"\bstreet in\b",
    r"\binterior\b",
    r"\bmuseum of\b.*\bbuilding\b",
    r"\bmap of\b",
    r"\bstamp\b",
    r"\bnabadi\b",
    r"\bpapakha\b",
    r"\bceremony\b",
    r"\bexhibition\b.*\bopening\b",
    r"\bdiagram\b",
    r"\bscheme\b",
    r"ткацк\w*\s+стано?к",
    r"ковровщиц",
    r"инструмент\w*\s+для",
    r"базар",
    r"улица\s+в",
    r"интерьер",
)
_NON_RUG_RE = re.compile("|".join(NON_RUG_TITLE_PATTERNS), flags=re.IGNORECASE)


def prefilter_non_rug(title: str, description: str = "", tags: Sequence[str] = ()) -> Optional[str]:
    """Zero-cost local heuristic filter before downloading/VLM. Returns reason or None."""
    text = f"{title} | {' '.join(tags[:10])}"
    m = _NON_RUG_RE.search(text)
    if m:
        return f"prefilter_keyword: '{m.group(0)}'"
    return None


def load_catalog_urls() -> set[str]:
    """Load normalized URLs already present in site/model/sources/museum_photos/catalog_photos.json."""
    import urllib.parse

    cat_path = REPO_ROOT / "site" / "model" / "sources" / "museum_photos" / "catalog_photos.json"
    if not cat_path.exists():
        return set()
    try:
        items = json.loads(cat_path.read_text(encoding="utf-8")).get("items") or []
    except Exception:
        return set()
    urls: set[str] = set()
    for it in items:
        for field in ("url", "img"):
            val = (it.get(field) or "").strip()
            if val:
                urls.add(urllib.parse.unquote(val).rstrip("/").lower())
                urls.add(val.rstrip("/").lower())
    return urls
