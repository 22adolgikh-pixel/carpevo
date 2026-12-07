#!/usr/bin/env python3
"""Link 2 (Curator / Агент-Обработчик) for CARPETS.WIKI.

Processes raw carpet candidates from `staging/incoming/<hash_id>/` using Gemini Flash
via the official `google-genai` SDK (API key read from GEMINI_API_KEY in `.env`):

  1. Visual Gate 1: confirms the image is an actual carpet/rug (rejects interiors,
     diagrams/schemes, pillows/bags, book pages, people, unreadable low-res shots).
  2. Frame analysis: whole carpet (`whole`), cropped edges (`cropped`), fragment (`fragment`),
     or multiple rugs (`multi`).
  3. Fact extraction: century/dating, school (Губа-Ширван, Гянджа-Газах, Карабах, Тебриз,
     fine schools, or broader Caucasian), technique (ворсовый / безворсовый + subtype).
  4. Dictionary matching: matches carpet composition against `cps/models/dictionary.json`.
  5. Outputs CARPETS.WIKI JSON cards into `staging/ready_cards/<hash_id>/` or moves
     rejected items with structured reasons into `staging/rejected/<hash_id>/`.

Strictly isolated from cps/rugs.py and never writes to production API endpoints.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from cps.tools.crawler.common import (
    REPO_ROOT,
    SCHOOLS,
    SCHOOL_TO_GROUP,
    STAGING_DIR,
    atomic_write_json,
    compute_image_metrics,
    ensure_staging_dirs,
    hamming_distance_hex,
    is_better_image_quality,
    load_dictionary,
    load_dotenv_file,
    normalize_term,
    polite_sleep,
    utc_now_iso,
)

LOGGER = logging.getLogger("carpets.curator")

DEFAULT_MODEL = "gemini-1.5-flash"
FALLBACK_MODELS = ("gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.0-flash")
DEFAULT_OPENROUTER_MODEL = "particle-ai/particle-1:free"
OPENROUTER_FALLBACK_MODELS = (
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
)
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_IMAGE_MAX_SIDE = 1600

FRAME_RU = {
    "whole": "целый ковёр",
    "cropped": "обрезка",
    "fragment": "фрагмент",
    "multi": "несколько ковров",
    "not_rug": "не ковёр",
}

VALID_REJECT_CATEGORIES = {
    "none",
    "interior",
    "diagram_or_schema",
    "pillow_or_textile_other",
    "book_page",
    "people",
    "low_quality_or_unreadable",
    "not_rug_other",
    "duplicate",
    "superseded_by_higher_quality",
}


class DuplicateIndex:
    """In-memory index of existing cards in staging/ready_cards/ and local catalog."""

    DHASH_MAX_DIST = 6

    def __init__(self, ready_dir: Path) -> None:
        self.ready_dir = ready_dir
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.by_url: Dict[str, str] = {}
        self.by_sha1: Dict[str, str] = {}
        self.by_inv: Dict[str, str] = {}
        self.by_title: Dict[str, str] = {}
        self._load_ready_cards()
        self._load_local_catalog()

    @staticmethod
    def _norm_url(u: str) -> str:
        return (u or "").strip().rstrip("/").lower()

    @staticmethod
    def _inv_key(museum: str, inv: str) -> str:
        m = normalize_term(museum)
        i = normalize_term(inv)
        if not i:
            return ""
        return f"{m}|{i}" if m else i

    def _register(self, key: str, entry: Dict[str, Any]) -> None:
        self.entries[key] = entry
        for u in (entry.get("url") or "", entry.get("image_url") or ""):
            nu = self._norm_url(u)
            if nu:
                self.by_url.setdefault(nu, key)
        if entry.get("sha1"):
            self.by_sha1.setdefault(entry["sha1"], key)
        ik = self._inv_key(entry.get("museum", ""), entry.get("inv", ""))
        if ik:
            self.by_inv.setdefault(ik, key)
        for t in (entry.get("title") or "", entry.get("title_raw") or ""):
            nt = normalize_term(t)
            if nt and len(nt) >= 8:
                self.by_title.setdefault(nt, key)

    def _load_ready_cards(self) -> None:
        if not self.ready_dir.exists():
            return
        for cdir in sorted(self.ready_dir.iterdir()):
            cpath = cdir / "card.json"
            if not cdir.is_dir() or not cpath.exists():
                continue
            try:
                card = json.loads(cpath.read_text(encoding="utf-8"))
            except ValueError:
                continue
            cur = card.get("curator") or {}
            metrics = cur.get("image_metrics")
            img_path = cdir / "image.jpg"
            if not metrics and img_path.exists():
                try:
                    metrics = compute_image_metrics(img_path)
                except Exception:
                    metrics = None
            raw_meta = card.get("raw_meta") or {}
            self._register(
                cdir.name,
                {
                    "id": cdir.name,
                    "source": "ready_cards",
                    "dir": cdir,
                    "url": card.get("url") or raw_meta.get("source_url") or "",
                    "image_url": raw_meta.get("image_url") or "",
                    "sha1": raw_meta.get("image_sha1") or "",
                    "museum": card.get("museum") or "",
                    "inv": card.get("inv") or "",
                    "title": card.get("title") or "",
                    "title_raw": raw_meta.get("title_raw") or "",
                    "metrics": metrics,
                },
            )

    def _load_local_catalog(self) -> None:
        cat_path = REPO_ROOT / "site" / "model" / "sources" / "museum_photos" / "catalog_photos.json"
        if not cat_path.exists():
            return
        try:
            items = json.loads(cat_path.read_text(encoding="utf-8")).get("items") or []
        except Exception:
            return
        for it in items:
            cid = it.get("id") or ""
            if not cid:
                continue
            self._register(
                f"catalog:{cid}",
                {
                    "id": cid,
                    "source": "local_catalog",
                    "url": it.get("url") or "",
                    "image_url": it.get("img") or "",
                    "sha1": "",
                    "museum": it.get("museum") or it.get("src") or "",
                    "inv": it.get("inv") or "",
                    "title": it.get("title") or "",
                    "title_raw": "",
                    "metrics": None,
                },
            )

    def find_match(
        self,
        *,
        url: str = "",
        image_url: str = "",
        sha1: str = "",
        dhash: str = "",
        museum: str = "",
        inv: str = "",
        titles: Sequence[str] = (),
    ) -> Optional[Tuple[str, Dict[str, Any], str]]:
        for u in (url, image_url):
            nu = self._norm_url(u)
            if nu and nu in self.by_url:
                k = self.by_url[nu]
                return k, self.entries[k], "same_url"

        if sha1 and sha1 in self.by_sha1:
            k = self.by_sha1[sha1]
            return k, self.entries[k], "same_sha1"

        ik = self._inv_key(museum, inv)
        if ik and ik in self.by_inv:
            k = self.by_inv[ik]
            return k, self.entries[k], "same_museum_inv"

        if dhash:
            best_k = ""
            best_dist = self.DHASH_MAX_DIST + 1
            for k, entry in self.entries.items():
                em = entry.get("metrics") or {}
                ed = em.get("dhash") or ""
                if not ed:
                    continue
                dist = hamming_distance_hex(dhash, ed)
                if dist <= self.DHASH_MAX_DIST and dist < best_dist:
                    best_dist = dist
                    best_k = k
            if best_k:
                return best_k, self.entries[best_k], f"visual_dhash(dist={best_dist})"

        for t in titles:
            nt = normalize_term(t)
            if nt and len(nt) >= 8 and nt in self.by_title:
                k = self.by_title[nt]
                return k, self.entries[k], "same_title"

        return None

    def remove_ready(self, key: str) -> None:
        self.entries.pop(key, None)
        self.by_url = {u: k for u, k in self.by_url.items() if k != key}
        self.by_sha1 = {s: k for s, k in self.by_sha1.items() if k != key}
        self.by_inv = {i: k for i, k in self.by_inv.items() if k != key}
        self.by_title = {t: k for t, k in self.by_title.items() if k != key}

    def add_ready_card(self, card_dir: Path, card: Dict[str, Any], metrics: Dict[str, Any]) -> None:
        raw_meta = card.get("raw_meta") or {}
        self._register(
            card_dir.name,
            {
                "id": card_dir.name,
                "source": "ready_cards",
                "dir": card_dir,
                "url": card.get("url") or raw_meta.get("source_url") or "",
                "image_url": raw_meta.get("image_url") or "",
                "sha1": raw_meta.get("image_sha1") or "",
                "museum": card.get("museum") or "",
                "inv": card.get("inv") or "",
                "title": card.get("title") or "",
                "title_raw": raw_meta.get("title_raw") or "",
                "metrics": metrics,
            },
        )


def build_composition_catalog_text(dictionary: Dict[str, Any]) -> str:
    """Compact closed-set list of all compositions from dictionary.json (~3-4k tokens)."""
    lines: List[str] = []
    for comp in dictionary["compositions"]:
        cid = comp["id"]
        az = comp.get("az") or ""
        ru = comp.get("ru") or ""
        sc = ",".join(comp.get("schools") or [])
        parts = [cid]
        if az and az.lower() != cid.lower():
            parts.append(f"az:{az}")
        if ru:
            parts.append(f"ru:{ru}")
        if sc:
            parts.append(f"[{sc}]")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def build_curator_prompt(meta_raw: Dict[str, Any], catalog_text: str) -> str:
    meta_context = {
        "source": meta_raw.get("source", ""),
        "title": meta_raw.get("title", ""),
        "description": (meta_raw.get("description") or "")[:1200],
        "raw_tags": (meta_raw.get("raw_tags") or [])[:25],
        "museum": meta_raw.get("museum", ""),
        "place_raw": meta_raw.get("place_raw", ""),
        "date_raw": meta_raw.get("date_raw", ""),
        "size_raw": meta_raw.get("size_raw", ""),
        "technique_raw": meta_raw.get("technique_raw", ""),
    }

    return f"""Ты — ведущий эксперт-искусствовед энциклопедии CARPETS.WIKI по азербайджанским и кавказским коврам.
Проанализируй приложенное изображение и исходные метаданные источника. Верни СТРОГО валидный JSON без markdown-обёрток.

=== ИСХОДНЫЕ МЕТАДАННЫЕ ===
{json.dumps(meta_context, ensure_ascii=False, indent=2)}

=== ПРАВИЛА ОЦЕНКИ ===
1. ВИЗУАЛЬНЫЙ ФИЛЬТР (Gate 1):
   - `is_rug`: true ТОЛЬКО если главный объект на фотографии — реальный тканый ковёр (ворсовый или безворсовый), пригодный для каталога орнаментов.
   - Отсекай (`is_rug: false`) следующие случаи и указывай `reject_category`:
     * `"interior"` — интерьер комнаты/музея/выставки, где ковёр не является главным крупным планом, сильно искажён перспективой или заставлен мебелью;
     * `"diagram_or_schema"` — рисованная схема, чертёж, векторный рисунок, графика узора, страница с эскизом;
     * `"pillow_or_textile_other"` — подушка (мутакка/мафраш-наволочка/сумка/хурджин/одежда), а не ковёр;
     * `"book_page"` — разворот/страница книги с текстом, обложка, коллаж, таблица;
     * `"people"` — на фото присутствуют люди (ткачихи, посетители, портреты, руки держащие ковёр);
     * `"low_quality_or_unreadable"` — слишком мутное, засвеченное или нечитаемое фото;
     * `"not_rug_other"` — карта, фото здания, станок, предмет быта и т. п.
   - Если фото проходит Gate 1, ставь `"reject_category": "none"`.

2. АНАЛИЗ КАДРА (`frame`):
   - `"whole"` — целый ковёр (видны все 4 стороны/угла или почти полностью);
   - `"cropped"` — обрезка (ковер снят целиком, но одна или несколько сторон/углов обрезаны кадром);
   - `"fragment"` — фрагмент / крупный план части поля или каймы;
   - `"multi"` — на одном фото несколько отдельных ковров;
   - `"not_rug"` — если Gate 1 не пройден.

3. ИЗВЛЕЧЕНИЕ ФАКТОВ (опирайся на визуальные признаки + метаданные, не выдумывай):
   - `century`: век / датировка на русском (например `"XIX век"`, `"конец XIX — начало XX в."`, `"XVIII век"`, `"XX век"`, или `""` если невозможно определить).
   - `school`: канонический код школы:
     * Точные школы: `"guba"`, `"shirvan"`, `"baku"`, `"ganja"`, `"gazakh"`, `"karabakh"`, `"tabriz"`, `"nakhchivan"`
     * Укрупнённые группы (если точная школа неясна): `"guba-shirvan"`, `"ganja-gazakh"`
     * Прочий Кавказ: `"caucasian"`
     * Неизвестно: `""`
   - `school_group`: одна из 4 основных групп (`"guba-shirvan"`, `"ganja-gazakh"`, `"karabakh"`, `"tabriz"`), либо `"nakhchivan"`, `"caucasian"`, `""`.
   - `technique`: `"ворсовый"` или `"безворсовый"` (или `""` если нельзя определить).
   - `technique_subtype`: для безворсового уточни `"сумах"`, `"килим"`, `"зили"`, `"верни"`, `"шадда"`, `"палас"`, иначе `""`.

4. СОПОСТАВЛЕНИЕ СО СЛОВАРЁМ КОМПОЗИЦИЙ (`dictionary.json`):
   Выбирай `composition_id` ТОЛЬКО из списка ниже (если уверенность < 0.45 или композиция не в списке — оставь `composition_id: ""`, но перечисли до 3 ближайших кандидатов в `composition_candidates`):

{catalog_text}

=== СХЕМА JSON-ОТВЕТА ===
{{
  "is_rug": true,
  "reject_category": "none",
  "reject_reason": "",
  "has_people": false,
  "is_diagram": false,
  "is_interior": false,
  "gate_confidence": 0.95,
  "frame": "whole",
  "frame_notes": "Кратко опиши обрезку/ракурс",
  "century": "XIX век",
  "school": "shirvan",
  "school_group": "guba-shirvan",
  "school_reason": "Краткое обоснование школы по орнаменту и метаданным",
  "technique": "ворсовый",
  "technique_subtype": "",
  "composition_id": "",
  "composition_confidence": 0.0,
  "composition_candidates": [
    {{"id": "пример_id_из_словаря", "confidence": 0.72, "reason": "почему похоже"}}
  ],
  "title_ru": "Краткое русское музейное название ковра",
  "visual_summary": "2-3 предложения: цветовая палитра, структура поля и каймы, ключевые мотивы",
  "place": "Место происхождения если известно",
  "size": "Размеры если есть в метаданных"
}}"""


def prepare_image_jpeg_bytes(image_path: Path, max_side: int = GEMINI_IMAGE_MAX_SIDE) -> Tuple[bytes, int, int]:
    """Read image, return (resized_jpeg_bytes_for_api, orig_w, orig_h)."""
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(image_path) as im:
        im.load()
        orig_w, orig_h = im.size
        rgb = im.convert("RGB")
        longest = max(orig_w, orig_h)
        if longest > max_side:
            scale = max_side / float(longest)
            rgb = rgb.resize((max(1, int(orig_w * scale)), max(1, int(orig_h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        return buf.getvalue(), orig_w, orig_h


def parse_json_response(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def normalize_school(school_raw: str, group_raw: str) -> Tuple[str, str]:
    s = (school_raw or "").strip().lower().replace("_", "-")
    g = (group_raw or "").strip().lower().replace("_", "-")

    aliases = {
        "kuba": "guba",
        "quba": "guba",
        "quba-shirvan": "guba-shirvan",
        "kuba-shirvan": "guba-shirvan",
        "губа": "guba",
        "ширван": "shirvan",
        "баку": "baku",
        "губа-ширван": "guba-shirvan",
        "kazak": "gazakh",
        "kazakh": "gazakh",
        "qazax": "gazakh",
        "газах": "gazakh",
        "гянджа": "ganja",
        "гянджа-газах": "ganja-gazakh",
        "ganja-kazak": "ganja-gazakh",
        "карабах": "karabakh",
        "qarabag": "karabakh",
        "тебриз": "tabriz",
        "нахчыван": "nakhchivan",
        "кавказ": "caucasian",
        "caucasus": "caucasian",
        "iran": "persian",
        "persia": "persian",
        "персия": "persian",
        "исфахан": "isfahan",
        "кашан": "kashan",
        "керман": "kerman",
        "анатолия": "anatolian",
        "anatolia": "anatolian",
        "turkey": "anatolian",
        "ушак": "ushak",
        "oushak": "ushak",
        "туркмен": "turkmen",
        "turkoman": "turkmen",
        "хотан": "khotan",
        "hotan": "khotan",
        "xinjiang": "khotan",
        "китай": "chinese",
        "china": "chinese",
    }
    s = aliases.get(s, s)
    g = aliases.get(g, g)

    valid_groups = set(SCHOOL_TO_GROUP.values())
    if s not in SCHOOLS:
        s = ""
    if s and not g:
        g = SCHOOL_TO_GROUP.get(s, "")
    if g and g not in valid_groups:
        g = SCHOOL_TO_GROUP.get(s, "")
    if not s and g:
        s = g
    return s, g


def normalize_technique(tech_raw: str, subtype_raw: str) -> str:
    t = (tech_raw or "").strip().lower()
    sub = (subtype_raw or "").strip().lower()
    if "безворс" in t or "flatweave" in t or "kilim" in t or "sumak" in t or "soumak" in t:
        base = "безворсовый"
    elif "ворс" in t or "pile" in t or "knotted" in t:
        base = "ворсовый"
    else:
        base = t

    if base == "безворсовый" and sub:
        sub_map = {
            "soumak": "сумах",
            "sumak": "сумах",
            "sumax": "сумах",
            "kilim": "килим",
            "zili": "зили",
            "verni": "верни",
            "shadda": "шадда",
            "shedde": "шадда",
            "palas": "палас",
        }
        sub_clean = sub_map.get(sub, sub)
        return f"безворсовый: {sub_clean}"
    return base


def match_dictionary_composition(
    raw_id: str,
    candidates: List[Dict[str, Any]],
    dictionary: Dict[str, Any],
) -> Tuple[str, List[Dict[str, Any]]]:
    by_id = dictionary["by_id"]
    alias_to_comp = dictionary["alias_to_comp"]

    def _resolve(val: str) -> str:
        v = (val or "").strip()
        if not v:
            return ""
        if v in by_id and by_id[v].get("type") == "composition":
            return v
        return alias_to_comp.get(normalize_term(v), "")

    resolved_main = _resolve(raw_id)
    cleaned_cands: List[Dict[str, Any]] = []
    seen_ids = set()
    for item in candidates or []:
        if not isinstance(item, dict):
            continue
        cid = _resolve(str(item.get("id") or ""))
        if not cid or cid in seen_ids:
            continue
        seen_ids.add(cid)
        entry = by_id[cid]
        cleaned_cands.append(
            {
                "id": cid,
                "az": entry.get("az", ""),
                "ru": entry.get("ru", ""),
                "schools": entry.get("schools", []),
                "confidence": round(float(item.get("confidence") or 0.0), 3),
                "reason": str(item.get("reason") or ""),
            }
        )
    return resolved_main, cleaned_cands[:3]


class BaseVlmCurator:
    """Shared VLM analysis and card-decision logic across Gemini and OpenRouter."""

    provider_name = "vlm"
    fallback_models: Tuple[str, ...] = ()

    def __init__(
        self,
        *,
        requested_model: str,
        dictionary: Optional[Dict[str, Any]] = None,
        delay: float = 1.0,
    ) -> None:
        self.requested_model = requested_model
        self.active_model = requested_model
        self.dictionary = dictionary or load_dictionary()
        self.catalog_text = build_composition_catalog_text(self.dictionary)
        self.delay = delay

    def _call_model_once(self, model_name: str, prompt: str, img_bytes: bytes) -> str:
        raise NotImplementedError

    def analyze_item(self, image_path: Path, meta_raw: Dict[str, Any]) -> Tuple[Dict[str, Any], int, int, str]:
        img_bytes, orig_w, orig_h = prepare_image_jpeg_bytes(image_path)
        prompt = build_curator_prompt(meta_raw, self.catalog_text)

        models_to_try = [self.active_model] + [m for m in self.fallback_models if m != self.active_model]
        last_err: Optional[Exception] = None

        for model_name in models_to_try:
            for attempt in range(3):
                try:
                    raw_text = self._call_model_once(model_name, prompt, img_bytes)
                    verdict = parse_json_response(raw_text)
                    if model_name != self.active_model:
                        LOGGER.warning(
                            "Switched active %s model from '%s' to '%s' (requested model unavailable).",
                            self.provider_name,
                            self.active_model,
                            model_name,
                        )
                        self.active_model = model_name
                    return verdict, orig_w, orig_h, model_name
                except Exception as exc:
                    last_err = exc
                    msg = str(exc)
                    # Prepayment credits depleted (HTTP 402) -> fail fast, do not retry/loop
                    if "402" in msg or "prepayment credits are depleted" in msg.lower():
                        raise RuntimeError(f"{self.provider_name} billing/credits depleted (402): {msg[:200]}")
                    # Model retired / 404 NOT_FOUND -> immediately try next fallback model
                    if "404" in msg or "NOT_FOUND" in msg or "is not found" in msg.lower():
                        LOGGER.warning("Model '%s' not found (%s); trying fallback...", model_name, msg[:160])
                        break
                    # Rate limit / transient error -> retry with backoff
                    if any(code in msg for code in ("429", "RESOURCE_EXHAUSTED", "500", "502", "503", "504", "UNAVAILABLE")):
                        wait_s = 2.0 * (2**attempt)
                        LOGGER.warning(
                            "Transient %s error on '%s' (attempt %d/3): %s",
                            self.provider_name,
                            model_name,
                            attempt + 1,
                            msg[:160],
                        )
                        polite_sleep(wait_s)
                        continue
                    raise

        raise RuntimeError(f"{self.provider_name} analysis failed across models {models_to_try}: {last_err}")


class GeminiCurator(BaseVlmCurator):
    provider_name = "Gemini"
    fallback_models = FALLBACK_MODELS

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        dictionary: Optional[Dict[str, Any]] = None,
        delay: float = 1.0,
    ) -> None:
        load_dotenv_file()
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add `GEMINI_API_KEY=<your_key>` to `.env` "
                "or export GEMINI_API_KEY in your environment."
            )

        try:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "google-genai SDK is not installed. Run: pip install google-genai"
            ) from exc

        self._genai = genai
        self._types = types
        self.client = genai.Client(api_key=key)
        super().__init__(
            requested_model=model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL,
            dictionary=dictionary,
            delay=delay,
        )

    def _call_model_once(self, model_name: str, prompt: str, img_bytes: bytes) -> str:
        types = self._types
        resp = self.client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        return resp.text or ""


class OpenRouterCurator(BaseVlmCurator):
    provider_name = "OpenRouter"
    fallback_models = OPENROUTER_FALLBACK_MODELS

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        dictionary: Optional[Dict[str, Any]] = None,
        delay: float = 1.0,
    ) -> None:
        load_dotenv_file()
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Add `OPENROUTER_API_KEY=<your_key>` to `.env` "
                "or export OPENROUTER_API_KEY in your environment."
            )
        self.api_key = key
        super().__init__(
            requested_model=model or os.environ.get("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL,
            dictionary=dictionary,
            delay=delay,
        )

    def _post_chat(self, model_name: str, prompt: str, b64_img: str, use_json_format: bool) -> str:
        payload: Dict[str, Any] = {
            "model": model_name,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    ],
                }
            ],
        }
        if use_json_format:
            payload["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            OPENROUTER_API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://studio.carpets.wiki",
                "X-Title": "CARPETS.WIKI Curator",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {err_body[:300]}") from exc

        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenRouter returned no choices: {str(body)[:250]}")
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return str(content or "")

    def _call_model_once(self, model_name: str, prompt: str, img_bytes: bytes) -> str:
        b64_img = base64.b64encode(img_bytes).decode("ascii")
        try:
            return self._post_chat(model_name, prompt, b64_img, use_json_format=True)
        except RuntimeError as exc:
            # Some free OpenRouter models reject response_format=json_object with HTTP 400
            if "HTTP 400" in str(exc):
                return self._post_chat(model_name, prompt, b64_img, use_json_format=False)
            raise

    def build_decision(
        self,
        hash_id: str,
        meta_raw: Dict[str, Any],
        verdict: Dict[str, Any],
        orig_w: int,
        orig_h: int,
        model_used: str,
    ) -> Tuple[bool, Dict[str, Any]]:
        is_rug = bool(verdict.get("is_rug"))
        reject_cat = str(verdict.get("reject_category") or "none").strip()
        if reject_cat not in VALID_REJECT_CATEGORIES:
            reject_cat = "not_rug_other" if not is_rug else "none"
        has_people = bool(verdict.get("has_people"))
        is_diagram = bool(verdict.get("is_diagram"))
        is_interior = bool(verdict.get("is_interior"))

        frame = str(verdict.get("frame") or ("not_rug" if not is_rug else "whole")).strip().lower()
        if frame not in FRAME_RU:
            frame = "not_rug" if not is_rug else "cropped"

        reject_reasons: List[str] = []
        if not is_rug:
            reject_reasons.append(str(verdict.get("reject_reason") or "Gate 1: на фото не ковёр"))
        if reject_cat != "none":
            reject_reasons.append(f"категория отсева: {reject_cat}")
        if has_people:
            reject_reasons.append("на фото присутствуют люди")
            reject_cat = "people" if reject_cat == "none" else reject_cat
        if is_diagram:
            reject_reasons.append("схема/рисунок вместо фото ковра")
            reject_cat = "diagram_or_schema" if reject_cat == "none" else reject_cat
        if is_interior:
            reject_reasons.append("интерьерное фото")
            reject_cat = "interior" if reject_cat == "none" else reject_cat
        if frame == "not_rug":
            reject_reasons.append("кадр классифицирован как not_rug")

        accepted = is_rug and not reject_reasons
        now_ts = int(time.time())
        now_iso = utc_now_iso()

        if not accepted:
            reject_payload = {
                "hash_id": hash_id,
                "status": "rejected",
                "reject_category": reject_cat if reject_cat != "none" else "not_rug_other",
                "reject_reason": "; ".join(dict.fromkeys(r for r in reject_reasons if r))
                or "Не прошёл визуальный фильтр Gate 1",
                "gate_confidence": round(float(verdict.get("gate_confidence") or 0.0), 3),
                "frame": frame,
                "model_used": model_used,
                "curated_at": now_iso,
                "verdict": verdict,
                "meta_raw": meta_raw,
            }
            return False, reject_payload

        school, school_group = normalize_school(
            str(verdict.get("school") or ""),
            str(verdict.get("school_group") or ""),
        )
        technique = normalize_technique(
            str(verdict.get("technique") or meta_raw.get("technique_raw") or ""),
            str(verdict.get("technique_subtype") or ""),
        )
        comp_id, comp_cands = match_dictionary_composition(
            str(verdict.get("composition_id") or ""),
            verdict.get("composition_candidates") or [],
            self.dictionary,
        )
        comp_conf = round(float(verdict.get("composition_confidence") or 0.0), 3)
        if comp_id and comp_conf < 0.45:
            # Keep low-confidence match only as candidate per CARPETS.WIKI precision-first policy
            comp_id = ""

        # If composition is confidently matched and implies a unique school while school is empty, infer it
        if comp_id and not school:
            entry = self.dictionary["by_id"].get(comp_id) or {}
            comp_schools = entry.get("schools") or []
            if len(comp_schools) == 1:
                school, school_group = normalize_school(comp_schools[0], "")

        comp_entry = self.dictionary["by_id"].get(comp_id) if comp_id else None

        # CARPETS.WIKI card JSON schema (compatible with cps/rugs.py `blank()`)
        card: Dict[str, Any] = {
            "schema": "carpets.wiki/card/v1",
            "id": hash_id,
            "title": str(verdict.get("title_ru") or meta_raw.get("title") or hash_id).strip(),
            "source": f"crawler:{meta_raw.get('source', 'unknown')}",
            "museum": str(meta_raw.get("museum") or "").strip(),
            "inv": str(meta_raw.get("inv") or "").strip(),
            "url": str(meta_raw.get("source_url") or "").strip(),
            "license": str(meta_raw.get("license") or "").strip(),
            "place": str(verdict.get("place") or meta_raw.get("place_raw") or "").strip(),
            "date": str(verdict.get("century") or meta_raw.get("date_raw") or "").strip(),
            "school": school,
            "school_group": school_group,
            "school_ru": SCHOOLS.get(school, ""),
            "composition": comp_id,
            "composition_az": (comp_entry or {}).get("az", ""),
            "composition_ru": (comp_entry or {}).get("ru", ""),
            "technique": technique,
            "size": str(verdict.get("size") or meta_raw.get("size_raw") or "").strip(),
            "frame": frame,
            "frame_ru": FRAME_RU.get(frame, frame),
            "notes": str(verdict.get("visual_summary") or "").strip(),
            "status": "new",
            "w": orig_w,
            "h": orig_h,
            "marks": [],
            "created": now_ts,
            "updated": now_ts,
            "curator": {
                "model_requested": self.requested_model,
                "model_used": model_used,
                "curated_at": now_iso,
                "gate_passed": True,
                "gate_confidence": round(float(verdict.get("gate_confidence") or 0.0), 3),
                "frame_notes": str(verdict.get("frame_notes") or ""),
                "school_reason": str(verdict.get("school_reason") or ""),
                "composition_confidence": comp_conf,
                "composition_candidates": comp_cands,
                "dictionary_path": self.dictionary["path"],
                "image_file": "image.jpg",
            },
            "raw_meta": {
                "source_url": meta_raw.get("source_url", ""),
                "image_url": meta_raw.get("image_url", ""),
                "title_raw": meta_raw.get("title", ""),
                "description_raw": meta_raw.get("description", ""),
                "raw_tags": meta_raw.get("raw_tags", []),
                "fetched_at": meta_raw.get("fetched_at", ""),
                "image_sha1": meta_raw.get("image_sha1", ""),
            },
        }
        return True, card


def move_to_ready(src_dir: Path, ready_root: Path, card: Dict[str, Any]) -> Path:
    dest_dir = ready_root / src_dir.name
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    shutil.move(str(src_dir / "image_raw.jpg"), str(dest_dir / "image.jpg"))
    if (src_dir / "meta_raw.json").exists():
        shutil.move(str(src_dir / "meta_raw.json"), str(dest_dir / "meta_raw.json"))
    atomic_write_json(dest_dir / "card.json", card)
    shutil.rmtree(src_dir, ignore_errors=True)
    return dest_dir


def move_to_rejected(src_dir: Path, rejected_root: Path, reject_payload: Dict[str, Any]) -> Path:
    dest_dir = rejected_root / src_dir.name
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    if (src_dir / "image_raw.jpg").exists():
        shutil.move(str(src_dir / "image_raw.jpg"), str(dest_dir / "image_raw.jpg"))
    elif (src_dir / "image.jpg").exists():
        shutil.move(str(src_dir / "image.jpg"), str(dest_dir / "image_raw.jpg"))
    if (src_dir / "meta_raw.json").exists():
        shutil.move(str(src_dir / "meta_raw.json"), str(dest_dir / "meta_raw.json"))
    if (src_dir / "card.json").exists():
        shutil.move(str(src_dir / "card.json"), str(dest_dir / "card_superseded.json"))
    atomic_write_json(dest_dir / "reject.json", reject_payload)
    shutil.rmtree(src_dir, ignore_errors=True)
    return dest_dir


def _build_duplicate_reject(
    hash_id: str,
    meta_raw: Dict[str, Any],
    dup_key: str,
    match_via: str,
    quality_reason: str,
    img_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "hash_id": hash_id,
        "status": "rejected",
        "reject_category": "duplicate",
        "reject_reason": f"Дубль записи {dup_key} ({match_via}): {quality_reason}",
        "duplicate_of": dup_key,
        "match_via": match_via,
        "quality_comparison": quality_reason,
        "image_metrics": img_metrics,
        "gate_confidence": 1.0,
        "frame": "duplicate",
        "model_used": "dedup_local",
        "curated_at": utc_now_iso(),
        "meta_raw": meta_raw,
    }


def run_curator(
    *,
    staging_dir: Optional[Path] = None,
    limit: Optional[int] = None,
    model: Optional[str] = None,
    provider: str = "gemini",
    delay: float = 1.0,
    dry_run: bool = False,
) -> Dict[str, Any]:
    dirs = ensure_staging_dirs(staging_dir)
    incoming_dirs = sorted(
        [p for p in dirs["incoming"].iterdir() if p.is_dir() and (p / "image_raw.jpg").exists()],
        key=lambda p: p.name,
    )
    if limit is not None and limit > 0:
        incoming_dirs = incoming_dirs[:limit]

    default_model = DEFAULT_OPENROUTER_MODEL if provider == "openrouter" else DEFAULT_MODEL
    if not incoming_dirs:
        LOGGER.info("No pending items in %s", dirs["incoming"])
        return {
            "processed": 0,
            "accepted": 0,
            "rejected": 0,
            "errors": 0,
            "model_used": model or default_model,
            "ready_cards": [],
            "rejected_items": [],
        }

    dup_index = DuplicateIndex(dirs["ready"])
    if provider == "openrouter":
        curator: BaseVlmCurator = OpenRouterCurator(model=model, delay=delay)
    else:
        curator = GeminiCurator(model=model, delay=delay)
    ready_summaries: List[Dict[str, Any]] = []
    rejected_summaries: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    for idx, item_dir in enumerate(incoming_dirs, start=1):
        hash_id = item_dir.name
        img_path = item_dir / "image_raw.jpg"
        meta_path = item_dir / "meta_raw.json"
        meta_raw: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
            except ValueError:
                meta_raw = {"hash_id": hash_id}

        LOGGER.info("[%d/%d] Curating %s (%s)", idx, len(incoming_dirs), hash_id, (meta_raw.get("title") or "")[:60])

        try:
            img_metrics = compute_image_metrics(img_path)
        except Exception as exc:
            LOGGER.error("Failed reading image metrics for %s: %s", hash_id, exc)
            errors.append({"hash_id": hash_id, "error": str(exc)})
            continue

        # 1. Pre-Gemini duplicate check (saves API calls when duplicate is not higher quality)
        upgrade_target: Optional[Tuple[str, Dict[str, Any], str]] = None
        pre_dup = dup_index.find_match(
            url=meta_raw.get("source_url") or "",
            image_url=meta_raw.get("image_url") or "",
            sha1=meta_raw.get("image_sha1") or "",
            dhash=img_metrics.get("dhash") or "",
            museum=meta_raw.get("museum") or "",
            inv=meta_raw.get("inv") or "",
            titles=[meta_raw.get("title") or ""],
        )
        if pre_dup is not None:
            dup_key, dup_entry, match_via = pre_dup
            better, quality_reason = is_better_image_quality(img_metrics, dup_entry.get("metrics"))
            if not better:
                reject_payload = _build_duplicate_reject(
                    hash_id, meta_raw, dup_key, match_via, quality_reason, img_metrics
                )
                dest = move_to_rejected(item_dir, dirs["rejected"], reject_payload) if not dry_run else (dirs["rejected"] / hash_id)
                LOGGER.info("  -> REJECTED (duplicate, no quality gain) | %s", reject_payload["reject_reason"])
                rejected_summaries.append(
                    {
                        "hash_id": hash_id,
                        "title": meta_raw.get("title", hash_id),
                        "source_url": meta_raw.get("source_url", ""),
                        "reject_category": "duplicate",
                        "reject_reason": reject_payload["reject_reason"],
                        "gate_confidence": 1.0,
                        "reject_path": str(dest / "reject.json"),
                    }
                )
                continue
            upgrade_target = (dup_key, dup_entry, quality_reason)
            LOGGER.info("  -> Duplicate of %s (%s), but NEW image is better: %s", dup_key, match_via, quality_reason)

        try:
            verdict, orig_w, orig_h, model_used = curator.analyze_item(img_path, meta_raw)
            accepted, payload = curator.build_decision(hash_id, meta_raw, verdict, orig_w, orig_h, model_used)
        except Exception as exc:
            LOGGER.error("Curator error on %s: %s", hash_id, exc)
            errors.append({"hash_id": hash_id, "error": str(exc)})
            if "402" in str(exc) or "credits depleted" in str(exc).lower():
                LOGGER.error("Stopping Curator early due to depleted Gemini API credits (remaining items stay in staging/incoming/).")
                break
            continue

        # 2. Post-Gemini metadata duplicate check (e.g. if museum/title matched an existing card)
        if accepted and upgrade_target is None:
            post_dup = dup_index.find_match(
                museum=payload.get("museum") or "",
                inv=payload.get("inv") or "",
                titles=[payload.get("title") or ""],
            )
            if post_dup is not None:
                dup_key, dup_entry, match_via = post_dup
                better, quality_reason = is_better_image_quality(img_metrics, dup_entry.get("metrics"))
                if not better:
                    reject_payload = _build_duplicate_reject(
                        hash_id, meta_raw, dup_key, match_via, quality_reason, img_metrics
                    )
                    dest = move_to_rejected(item_dir, dirs["rejected"], reject_payload) if not dry_run else (dirs["rejected"] / hash_id)
                    LOGGER.info("  -> REJECTED (post-Gemini duplicate) | %s", reject_payload["reject_reason"])
                    rejected_summaries.append(
                        {
                            "hash_id": hash_id,
                            "title": meta_raw.get("title", hash_id),
                            "source_url": meta_raw.get("source_url", ""),
                            "reject_category": "duplicate",
                            "reject_reason": reject_payload["reject_reason"],
                            "gate_confidence": 1.0,
                            "reject_path": str(dest / "reject.json"),
                        }
                    )
                    continue
                upgrade_target = (dup_key, dup_entry, quality_reason)

        if accepted:
            payload["curator"]["image_metrics"] = img_metrics
            if upgrade_target is not None:
                dup_key, dup_entry, quality_reason = upgrade_target
                payload["curator"]["upgraded_from"] = dup_key
                payload["curator"]["upgrade_reason"] = quality_reason
                if not dry_run and dup_entry.get("source") == "ready_cards" and dup_entry.get("dir"):
                    old_dir = Path(dup_entry["dir"])
                    if old_dir.exists():
                        move_to_rejected(
                            old_dir,
                            dirs["rejected"],
                            {
                                "hash_id": dup_key,
                                "status": "rejected",
                                "reject_category": "superseded_by_higher_quality",
                                "reject_reason": f"Заменено более качественным изображением {hash_id}: {quality_reason}",
                                "superseded_by": hash_id,
                                "curated_at": utc_now_iso(),
                            },
                        )
                    dup_index.remove_ready(dup_key)

            if not dry_run:
                dest = move_to_ready(item_dir, dirs["ready"], payload)
                dup_index.add_ready_card(dest, payload, img_metrics)
            else:
                dest = dirs["ready"] / hash_id
            LOGGER.info(
                "  -> ACCEPTED | frame=%s | school=%s | tech=%s | date=%s | comp=%s",
                payload["frame"],
                payload["school"] or "—",
                payload["technique"] or "—",
                payload["date"] or "—",
                payload["composition"] or "—",
            )
            ready_summaries.append(
                {
                    "hash_id": hash_id,
                    "title": payload["title"],
                    "source_url": payload["url"],
                    "frame": payload["frame"],
                    "school": payload["school"],
                    "school_group": payload["school_group"],
                    "date": payload["date"],
                    "technique": payload["technique"],
                    "composition": payload["composition"],
                    "composition_candidates": payload["curator"]["composition_candidates"],
                    "gate_confidence": payload["curator"]["gate_confidence"],
                    "upgraded_from": payload["curator"].get("upgraded_from", ""),
                    "card_path": str(dest / "card.json"),
                }
            )
        else:
            if not dry_run:
                dest = move_to_rejected(item_dir, dirs["rejected"], payload)
            else:
                dest = dirs["rejected"] / hash_id
            LOGGER.info(
                "  -> REJECTED | category=%s | reason=%s",
                payload["reject_category"],
                payload["reject_reason"],
            )
            rejected_summaries.append(
                {
                    "hash_id": hash_id,
                    "title": meta_raw.get("title", hash_id),
                    "source_url": meta_raw.get("source_url", ""),
                    "reject_category": payload["reject_category"],
                    "reject_reason": payload["reject_reason"],
                    "gate_confidence": payload["gate_confidence"],
                    "reject_path": str(dest / "reject.json"),
                }
            )

        if idx < len(incoming_dirs):
            polite_sleep(delay)

    return {
        "processed": len(ready_summaries) + len(rejected_summaries),
        "accepted": len(ready_summaries),
        "rejected": len(rejected_summaries),
        "errors": len(errors),
        "error_details": errors,
        "model_used": curator.active_model,
        "ready_cards": ready_summaries,
        "rejected_items": rejected_summaries,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CARPETS.WIKI Link 2: VLM Carpet Curator")
    p.add_argument("--staging-dir", default=str(STAGING_DIR), help="Base staging directory.")
    p.add_argument("--limit", type=int, default=0, help="Max items to curate from incoming (0 = all).")
    p.add_argument(
        "--provider",
        choices=["gemini", "openrouter"],
        default="gemini",
        help="VLM provider backend (default: gemini).",
    )
    p.add_argument("--model", default="", help=f"Model name (default: {DEFAULT_MODEL} / {DEFAULT_OPENROUTER_MODEL}).")
    p.add_argument("--delay", type=float, default=1.0, help="Delay in seconds between VLM calls.")
    p.add_argument("--dry-run", action="store_true", help="Run VLM analysis without moving files.")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    summary = run_curator(
        staging_dir=Path(args.staging_dir),
        limit=args.limit or None,
        model=args.model or None,
        provider=args.provider,
        delay=args.delay,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
