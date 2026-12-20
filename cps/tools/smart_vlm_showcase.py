#!/usr/bin/env python3
"""T-146: Smart VLM (`gemini-3.8-pro` / OpenRouter) deep showcase pipeline.

Processes `data/showcase_pool.json` and for each showcase carpet performs:
  1. Contested school arbitration (especially Baku/Shirvan, Gazakh/Ganja, Guba/Shirvan)
     with observable visual feature argumentation.
  2. Detection of missed complex/secondary motifs (`box_2d`) + cross-check with T-108+T-113
     and head-to-head comparison against T-141 (`gemini-3.8-flash`).
  3. Expert trilingual composition description (`az / en / ru`), strictly saved with
     `status="draft"` per `T-013` anti-fabrication rules.

Supports `--dry-run` (offline), `--provider auto|gemini|openrouter`, `--fetch-remote`,
and writes JSON + candidate pack + `eval_out/t146_smart_vlm_showcase.md`.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.tools import gemini_showcase_enrich as GSE

DEFAULT_GEMINI_PRO_MODEL = "gemini-3.1-pro-preview"
DEFAULT_OPENROUTER_MODEL = "google/gemini-3.1-pro-preview"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

SMART_MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "gemini-3.8-pro": {"input": 2.00, "output": 12.00},
    "gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "google/gemini-3.8-pro": {"input": 2.00, "output": 12.00},
    "google/gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00},
    "google/gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "anthropic/claude-sonnet-5.5": {"input": 2.00, "output": 10.00},
    "anthropic/claude-sonnet-4": {"input": 3.00, "output": 15.00},
    "openai/gpt-4o": {"input": 2.50, "output": 10.00},
}

VALID_SCHOOLS = {
    "guba",
    "shirvan",
    "baku",
    "ganja",
    "gazakh",
    "karabakh",
    "tabriz",
    "nakhchivan",
    "uncertain",
}

_DISPUTED_PAIRS = (
    {"baku", "shirvan"},
    {"gazakh", "ganja"},
    {"guba", "shirvan"},
)

_BORDERLINE_RAW_RE = re.compile(r"baku|shirvan|gazakh|ganja|guba-shirvan|ganja-gazakh", re.IGNORECASE)


def estimate_smart_cost_usd(
    input_tokens: int,
    output_tokens: int,
    thinking_tokens: int = 0,
    *,
    model_id: str = DEFAULT_GEMINI_PRO_MODEL,
    explicit_cost_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute token cost in USD for smart VLM models (or honor provider-reported cost)."""
    rates = SMART_MODEL_PRICING.get(model_id, {"input": 1.25, "output": 10.00})
    in_tok = max(0, int(input_tokens))
    out_tok = max(0, int(output_tokens))
    think_tok = max(0, int(thinking_tokens))
    billable_out = out_tok + think_tok
    calc = (in_tok * rates["input"] + billable_out * rates["output"]) / 1_000_000.0
    if explicit_cost_usd is not None and explicit_cost_usd > 0:
        calc = float(explicit_cost_usd)
    return {
        "model": model_id,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "billable_out_tokens": billable_out,
        "rates_usd_per_1m": rates,
        "cost_usd": round(calc, 4),
    }


def is_borderline_school_case(
    card: Dict[str, Any],
    pool_item: Optional[Dict[str, Any]] = None,
) -> bool:
    """Detect whether a showcase carpet belongs to a contested school pair (e.g. Baku/Shirvan, Gazakh/Ganja)."""
    school = str((pool_item or {}).get("school") or card.get("school") or "").strip().lower()
    raw_school = str((pool_item or {}).get("raw_school") or "").strip().lower()
    sug = str((card.get("school_suggest") or {}).get("school") or "").strip().lower()
    t115 = str(((card.get("auto") or {}).get("school_t115") or {}).get("school") or "").strip().lower()
    if raw_school in ("ganja-gazakh", "guba-shirvan"):
        return True
    if any(x in ("baku", "shirvan", "gazakh", "ganja") for x in (school, raw_school, sug, t115) if x):
        return True
    if school and sug and school != sug:
        return True
    if school and t115 and school != t115:
        return True
    return False


def build_smart_vlm_prompt(
    rug: Dict[str, Any],
    pool_item: Optional[Dict[str, Any]] = None,
    flash_item: Optional[Dict[str, Any]] = None,
) -> str:
    """Build expert T-146 prompt: school arbitration + missed complex box_2d + T-013 trilingual draft."""
    rid = str(rug.get("id") or (pool_item or {}).get("id") or "")
    school = str((pool_item or {}).get("school") or rug.get("school") or "").strip()
    raw_school = str((pool_item or {}).get("raw_school") or "").strip()
    school_source = str((pool_item or {}).get("school_source") or "").strip()
    sug_school = str((rug.get("school_suggest") or {}).get("school") or "").strip()
    t115 = ((rug.get("auto") or {}).get("school_t115") or {})
    t115_str = f"{t115.get('school', '')} ({t115.get('prob', '')})" if t115.get("school") else "none"
    comp = str(rug.get("composition") or (pool_item or {}).get("composition") or "").strip()
    title = str(rug.get("title") or (pool_item or {}).get("title") or "").strip()
    cat_txt = str((rug.get("cat") or {}).get("text") or "").strip()[:350]

    existing_marks = [
        m for m in (rug.get("marks") or [])
        if isinstance(m, dict) and m.get("status") != "rejected" and m.get("box")
    ]
    zone_counts: Dict[str, int] = {}
    known_motifs: set[str] = set()
    for m in existing_marks:
        z = str(m.get("zone") or "other")
        zone_counts[z] = zone_counts.get(z, 0) + 1
        mot = str(m.get("motif_text") or m.get("motif") or "").strip()
        if mot:
            known_motifs.add(mot)
    hint_marks = ", ".join(f"{k}:{v}" for k, v in sorted(zone_counts.items())) or "none"
    known_str = ", ".join(sorted(known_motifs)[:14]) or "none"

    flash_cands = list((flash_item or {}).get("candidates") or [])
    flash_hint = ", ".join(
        f"{c.get('label', 'motif')}({c.get('zone', '')})" for c in flash_cands[:8]
    ) or "none"

    contested_note = (
        "Pay special attention to contested Azerbaijani school pairs: "
        "Baku vs Shirvan (e.g. Khila-Afshan/Baku dark indigo field, dense fine floral-geometric detail, "
        "curvilinear corner spandrels vs Shirvan crisp diagonal lattice, Maraza/Salyan/Akstafa/Kufic/bird borders, denser flat-looking spacing) "
        "and Gazakh vs Ganja (e.g. Gazakh bold monumental hooked medallions, thick lustrous wool look, wide ivory/madder bands, Borchaly/Shikhli/Fachralo geometry "
        "vs Ganja narrower proportions, repeating diagonal stripes/gols, Samukh/Chayli octagonal or diamond rhythms)."
    )

    return (
        "You are a senior Azerbaijani carpet curator and structural art historian.\n"
        f"Carpet ID: {rid}\n"
        f"Title: {title or 'unknown'} | Composition hint: {comp or 'unknown'}\n"
        f"Current school: {school or 'unknown'} (raw: {raw_school or 'none'}, source: {school_source or 'none'})\n"
        f"Alternative signals: school_suggest={sug_school or 'none'}, T-115={t115_str}\n"
        f"Catalog snippet: {cat_txt or 'none'}\n"
        f"Existing marks by zone: {hint_marks} | Known motif tags: {known_str}\n"
        f"Previous Flash (T-141) candidate labels: {flash_hint}\n\n"
        f"{contested_note}\n\n"
        "Perform THREE tasks strictly from visual evidence in this image:\n"
        "1) SCHOOL ARBITRATION (`school_arbitration`):\n"
        "   - Evaluate the carpet against Azerbaijani schools (`guba`, `shirvan`, `baku`, `ganja`, `gazakh`, `karabakh`, `tabriz`, `nakhchivan`).\n"
        "   - State `vlm_school`, `alternative_school` (if borderline, e.g. Baku vs Shirvan or Gazakh vs Ganja), "
        "`verdict` (`confirmed` | `borderline_pair` | `reclassify_suggested` | `uncertain`), `confidence` (0..1), "
        "3-6 observable `diagnostic_features` (border grammar, field structure, motif execution, palette), `reasoning_ru`, and `reasoning_en` (strictly Latin!).\n"
        "2) MISSED COMPLEX MOTIFS (`missing_motifs`):\n"
        "   - Detect up to 12 prominent or intricate MISSED motifs (complex zoomorphic/anthropomorphic/medallion/corner/guard motifs, "
        "secondary fillers, or border repeats) NOT yet covered by existing marks, returning tight `box_2d: [ymin, xmin, ymax, xmax]` in 0..1000 coordinates, "
        "`zone`, `size_tier` (`large|medium|small`), `complexity` (`complex|medium|simple`), `confidence`, `note`.\n"
        "3) EXPERT COMPOSITION DESCRIPTION (`showcase_desc`) in 3 languages (`az`, `en`, `ru`):\n"
        "   - Keys per language: `field_type`, `medallions`, `borders`, `palette`, `features`, `summary`.\n"
        "   - STRICT T-013 ANTI-FABRICATION: describe ONLY visible composition, symmetry, dye palette, borders, and motifs. "
        "Do NOT invent dates, workshops, weavers, provenance, inventory numbers, or book citations.\n"
        "   - Use proper Azerbaijani diacritics (ə, ğ, ı, ö, ş, ü, ç) in `az` and strictly Latin script (NO Cyrillic) in `en`.\n\n"
        "Return ONLY valid JSON matching:\n"
        "{\n"
        '  "school_arbitration": {\n'
        '    "vlm_school": "baku",\n'
        '    "alternative_school": "shirvan",\n'
        '    "verdict": "borderline_pair",\n'
        '    "confidence": 0.84,\n'
        '    "diagnostic_features": ["feature 1", "feature 2", "feature 3"],\n'
        '    "reasoning_ru": "",\n'
        '    "reasoning_en": ""\n'
        "  },\n"
        '  "showcase_desc": {\n'
        '    "az": {"field_type": "", "medallions": "", "borders": "", "palette": "", "features": "", "summary": ""},\n'
        '    "en": {"field_type": "", "medallions": "", "borders": "", "palette": "", "features": "", "summary": ""},\n'
        '    "ru": {"field_type": "", "medallions": "", "borders": "", "palette": "", "features": "", "summary": ""}\n'
        "  },\n"
        '  "missing_motifs": [\n'
        '    {"label": "", "zone": "medallion|field|spandrel|border|minor|guard", "size_tier": "large|medium|small", '
        '"complexity": "complex|medium|simple", "box_2d": [ymin, xmin, ymax, xmax], "confidence": 0.85, "note": ""}\n'
        "  ]\n"
        "}"
    )


def _norm_school_slug(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    aliases = {
        "quba": "guba",
        "kuba": "guba",
        "bakı": "baku",
        "baki": "baku",
        "şirvan": "shirvan",
        "qazax": "gazakh",
        "kazakh": "gazakh",
        "gəncə": "ganja",
        "gendje": "ganja",
        "qarabağ": "karabakh",
        "qarabag": "karabakh",
        "təbriz": "tabriz",
        "naxçıvan": "nakhchivan",
    }
    s = aliases.get(s, s)
    return s if s in VALID_SCHOOLS else "uncertain"


def parse_smart_vlm_response(
    raw_text: str,
    *,
    model_id: str = DEFAULT_GEMINI_PRO_MODEL,
    provider: str = "gemini",
    assigned_school: str = "",
    raw_school: str = "",
    existing_marks: Optional[Sequence[Dict[str, Any]]] = None,
    img_w: int = 0,
    img_h: int = 0,
    iou_dup_thr: float = 0.40,
    nms_thr: float = 0.45,
) -> Dict[str, Any]:
    """Parse smart VLM JSON output, normalize school arbitration, enforce T-013 draft, and clean box_2d."""
    cleaned = GSE._strip_json_fences(raw_text)
    parse_error = ""
    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            parsed = {}
            parse_error = "top_level_not_object"
    except Exception as exc:
        parsed = {}
        parse_error = f"json_decode_error:{exc}"

    # 1. School Arbitration
    raw_arb = parsed.get("school_arbitration") if isinstance(parsed.get("school_arbitration"), dict) else {}
    vlm_school = _norm_school_slug(raw_arb.get("vlm_school"))
    alt_raw = str(raw_arb.get("alternative_school") or "").strip()
    alt_school = _norm_school_slug(alt_raw) if alt_raw else ""
    if alt_school in ("uncertain", vlm_school):
        alt_school = ""

    assigned_norm = _norm_school_slug(assigned_school) if assigned_school else ""
    raw_norm = str(raw_school or "").strip().lower()
    try:
        arb_conf = max(0.0, min(1.0, float(raw_arb.get("confidence", 0.75))))
    except (TypeError, ValueError):
        arb_conf = 0.75

    verdict = str(raw_arb.get("verdict") or "").strip().lower()
    if verdict not in ("confirmed", "borderline_pair", "reclassify_suggested", "uncertain"):
        if vlm_school == "uncertain":
            verdict = "uncertain"
        elif assigned_norm and vlm_school != assigned_norm:
            verdict = "reclassify_suggested"
        elif alt_school:
            verdict = "borderline_pair"
        else:
            verdict = "confirmed"

    # Flag disputed/contested pairs (Baku/Shirvan, Gazakh/Ganja, Guba/Shirvan, or disagreement)
    pair_set = {x for x in (assigned_norm, vlm_school, alt_school) if x and x != "uncertain"}
    is_contested_pair = any(len(pair_set & dp) >= 2 for dp in _DISPUTED_PAIRS) or raw_norm in ("ganja-gazakh", "guba-shirvan")
    disagrees = bool(assigned_norm and assigned_norm != "uncertain" and vlm_school != "uncertain" and vlm_school != assigned_norm)

    feats_raw = raw_arb.get("diagnostic_features")
    diag_feats = [str(f).strip() for f in (feats_raw if isinstance(feats_raw, list) else []) if str(f).strip()][:8]

    reasoning_en = str(raw_arb.get("reasoning_en") or "").strip()
    if GSE._CYR_RE.search(reasoning_en):
        reasoning_en = re.sub(r"[Ѐ-ӿ]+", "", reasoning_en).strip()

    arbitration = {
        "assigned_school": assigned_norm or assigned_school,
        "raw_school": raw_school,
        "vlm_school": vlm_school,
        "alternative_school": alt_school,
        "verdict": verdict,
        "confidence": round(arb_conf, 3),
        "disagrees": disagrees,
        "is_contested_pair": is_contested_pair,
        "diagnostic_features": diag_feats,
        "reasoning_ru": str(raw_arb.get("reasoning_ru") or "").strip(),
        "reasoning_en": reasoning_en,
    }

    # 2. T-013 Showcase Description (strictly status="draft")
    raw_desc = parsed.get("showcase_desc") if isinstance(parsed.get("showcase_desc"), dict) else {}
    structured = {
        "az": GSE._norm_locale_block(raw_desc.get("az"), "az"),
        "en": GSE._norm_locale_block(raw_desc.get("en"), "en"),
        "ru": GSE._norm_locale_block(raw_desc.get("ru"), "ru"),
    }
    desc_out: Dict[str, Any] = {
        "az": GSE._locale_prose(structured["az"]),
        "en": GSE._locale_prose(structured["en"]),
        "ru": GSE._locale_prose(structured["ru"]),
        "structured": structured,
        "status": "draft",
        "verified": False,
        "needs_human_review": True,
        "source": "smart_vlm_t146",
        "provider": provider,
        "model": model_id,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
    }

    # 3. Missed complex box_2d motifs
    existing_boxes: List[List[float]] = []
    for m in existing_marks or ():
        if isinstance(m, dict) and m.get("status") != "rejected":
            b = m.get("box")
            if isinstance(b, (list, tuple)) and len(b) >= 4:
                existing_boxes.append([float(v) for v in b[:4]])

    raw_cands = parsed.get("missing_motifs")
    if not isinstance(raw_cands, list):
        raw_cands = parsed.get("motifs") if isinstance(parsed.get("motifs"), list) else []

    converted: List[Dict[str, Any]] = []
    dropped_reasons: Dict[str, int] = {}

    for item in raw_cands:
        if not isinstance(item, dict):
            continue
        b2d = item.get("box_2d") or item.get("bbox")
        box = GSE.box_2d_to_norm(b2d)
        if box is None:
            dropped_reasons["invalid_box_2d"] = dropped_reasons.get("invalid_box_2d", 0) + 1
            continue
        if img_w > 0 and img_h > 0 and min(box[2] * img_w, box[3] * img_h) < 18:
            dropped_reasons["too_small_px"] = dropped_reasons.get("too_small_px", 0) + 1
            continue
        if any(GSE._box_iou(box, eb) >= iou_dup_thr for eb in existing_boxes):
            dropped_reasons["overlap_existing_mark"] = dropped_reasons.get("overlap_existing_mark", 0) + 1
            continue

        try:
            conf = max(0.0, min(1.0, float(item.get("confidence", 0.75))))
        except (TypeError, ValueError):
            conf = 0.75

        tier = str(item.get("size_tier") or "medium").strip().lower()
        if tier not in ("large", "medium", "small"):
            tier = "large" if (box[2] * box[3]) >= 0.04 else ("small" if (box[2] * box[3]) <= 0.008 else "medium")

        comp_lvl = str(item.get("complexity") or "complex").strip().lower()
        if comp_lvl not in ("complex", "medium", "simple"):
            comp_lvl = "complex"

        zone = GSE._normalize_zone(item.get("zone"), box)
        converted.append({
            "label": str(item.get("label") or item.get("name") or "motif").strip(),
            "zone": zone,
            "size_tier": tier,
            "complexity": comp_lvl,
            "box_2d": [int(round(box[1] * 1000)), int(round(box[0] * 1000)), int(round((box[1] + box[3]) * 1000)), int(round((box[0] + box[2]) * 1000))],
            "box": box,
            "confidence": round(conf, 3),
            "note": str(item.get("note") or "").strip(),
            "status": "proposed",
            "source": "smart_vlm_t146",
            "model": model_id,
        })

    converted.sort(key=lambda c: (-c["confidence"], -(c["box"][2] * c["box"][3])))
    kept: List[Dict[str, Any]] = []
    for cand in converted:
        if any(GSE._box_iou(cand["box"], prev["box"]) >= nms_thr for prev in kept):
            dropped_reasons["self_nms"] = dropped_reasons.get("self_nms", 0) + 1
            continue
        kept.append(cand)

    return {
        "parse_error": parse_error,
        "school_arbitration": arbitration,
        "showcase_desc": desc_out,
        "candidates": kept,
        "dropped_reasons": dropped_reasons,
    }


def compare_with_t141_flash(
    smart_cands: List[Dict[str, Any]],
    flash_item: Optional[Dict[str, Any]],
    *,
    iou_thr: float = 0.40,
) -> Dict[str, Any]:
    """Compare T-146 Smart VLM `box_2d` proposals against T-141 `gemini-3.8-flash` proposals."""
    flash_cands = list((flash_item or {}).get("candidates") or [])
    matched_flash_idx: set[int] = set()
    matched_count = 0
    new_vs_flash = 0
    complex_new = 0

    for c in smart_cands:
        best_j = -1
        best_ov = 0.0
        for j, fc in enumerate(flash_cands):
            fb = fc.get("box")
            if not isinstance(fb, (list, tuple)) or len(fb) < 4:
                continue
            ov = GSE._box_iou(c["box"], fb)
            if ov > best_ov:
                best_ov = ov
                best_j = j
        if best_j >= 0 and best_ov >= iou_thr:
            matched_flash_idx.add(best_j)
            matched_count += 1
            c["vs_t141"] = "matched_flash"
            c["t141_iou"] = round(best_ov, 3)
            c["t141_label"] = str(flash_cands[best_j].get("label") or "")
        else:
            new_vs_flash += 1
            if c.get("complexity") == "complex":
                complex_new += 1
            c["vs_t141"] = "new_vs_flash"
            c["t141_iou"] = round(best_ov, 3)

    return {
        "flash_count": len(flash_cands),
        "smart_count": len(smart_cands),
        "matched_flash": matched_count,
        "new_vs_flash": new_vs_flash,
        "complex_new": complex_new,
        "flash_only": max(0, len(flash_cands) - len(matched_flash_idx)),
    }


def call_gemini_smart_vlm(
    img_bytes: bytes,
    prompt: str,
    *,
    model_id: str = DEFAULT_GEMINI_PRO_MODEL,
    api_key: str,
    timeout: int = 120,
    retries: int = 3,
) -> Tuple[str, Dict[str, Any]]:
    """Call Gemini REST endpoint for smart VLM (e.g. `gemini-3.8-pro`)."""
    raw_text, usage = GSE.call_gemini_showcase(
        img_bytes,
        prompt,
        model_id=model_id,
        api_key=api_key,
        timeout=timeout,
        retries=retries,
    )
    return raw_text, {**usage, "provider": "gemini", "model": model_id}


def call_openrouter_smart_vlm(
    img_bytes: bytes,
    prompt: str,
    *,
    model_id: str = DEFAULT_OPENROUTER_MODEL,
    api_key: str,
    timeout: int = 120,
    retries: int = 3,
) -> Tuple[str, Dict[str, Any]]:
    """Call OpenRouter Chat Completions API with multimodal image + prompt."""
    b64 = base64.b64encode(img_bytes).decode("ascii")
    payload = {
        "model": model_id,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    }
    raw_body = json.dumps(payload).encode("utf-8")
    ctx = GSE._ssl_context()
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        req = urllib.request.Request(
            OPENROUTER_API_URL,
            data=raw_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "https://carpets.wiki",
                "X-Title": "Carpevo Smart VLM T-146",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            msg = (choices[0].get("message") if choices else {}) or {}
            content = msg.get("content")
            if isinstance(content, list):
                text = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
            else:
                text = str(content or "{}")
            usage_raw = data.get("usage") or {}
            usage = {
                "input": int(usage_raw.get("prompt_tokens") or 0),
                "output": int(usage_raw.get("completion_tokens") or 0),
                "thinking": int(((usage_raw.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0),
                "cost_usd_reported": float(usage_raw.get("cost") or 0.0),
                "provider": "openrouter",
                "model": str(data.get("model") or model_id),
            }
            return text or "{}", usage
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
    if last_err:
        raise last_err
    return "{}", {"input": 0, "output": 0, "thinking": 0, "provider": "openrouter", "model": model_id}


def _mock_smart_vlm_response(rug: Dict[str, Any], pool_item: Dict[str, Any]) -> str:
    school = _norm_school_slug(pool_item.get("school") or rug.get("school") or "baku")
    if school == "uncertain":
        school = "guba"
    alt = {"baku": "shirvan", "shirvan": "baku", "gazakh": "ganja", "ganja": "gazakh"}.get(school, "")
    verdict = "borderline_pair" if alt else "confirmed"
    comp = str(pool_item.get("composition") or rug.get("composition") or "medallion")
    return json.dumps({
        "school_arbitration": {
            "vlm_school": school,
            "alternative_school": alt,
            "verdict": verdict,
            "confidence": 0.86,
            "diagnostic_features": [
                f"Central field rhythm characteristic of {school} school",
                "Distinct guard-band framing and main border repeat cadence",
                "Geometric contour execution and natural dye contrast",
            ],
            "reasoning_ru": f"По визуальной грамматике поля и кайм ковёр соответствует школе {school}" + (f" (пограничные признаки с {alt})" if alt else "") + ".",
            "reasoning_en": f"Visual field grammar and border structure align with the {school} school" + (f" (borderline traits shared with {alt})" if alt else "") + ".",
        },
        "showcase_desc": {
            "az": {
                "field_type": f"{comp} kompozisiyalı ara sahə",
                "medallions": "Mərkəzi ox boyu düzülmüş həndəsi göllər",
                "borders": "Əsas haşiyə və köməkçi mədaxil zolaqları",
                "palette": "Tünd göy, boyaqotu qırmızısı, fil sümüyü, oxra",
                "features": f"{school} məktəbinə xas aydın xətti ornamentlər (qaralama)",
                "summary": f"{school} məktəbinin xarakterik kompozisiyasını nümayiş etdirən xalça.",
            },
            "en": {
                "field_type": f"{comp} central field composition",
                "medallions": "Axial geometric medallions anchoring the field",
                "borders": "Main guard border framed by twin minor bands",
                "palette": "Indigo, madder red, ivory, and warm ochre accents",
                "features": f"Crisp motif articulation typical of the {school} tradition (draft)",
                "summary": f"Carpet exhibiting characteristic {school} field and multi-band border balance.",
            },
            "ru": {
                "field_type": f"Композиция поля типа «{comp}»",
                "medallions": "Осевые геометрические медальоны в центре поля",
                "borders": "Главная кайма в обрамлении узких полос-медахилей",
                "palette": "Индиго, мареновый красный, слоновая кость и охра",
                "features": f"Характерная для школы {school} трактовка контура и ритма (черновик)",
                "summary": f"Ковёр с выраженными структурными чертами школы {school} и гармоничной каймой.",
            },
        },
        "missing_motifs": [
            {
                "label": "complex_zoomorphic_filler",
                "zone": "field",
                "size_tier": "small",
                "complexity": "complex",
                "box_2d": [280, 260, 355, 345],
                "confidence": 0.87,
                "note": "Complex secondary field filler motif (dry-run)",
            },
            {
                "label": "corner_spandrel_detail",
                "zone": "spandrel",
                "size_tier": "medium",
                "complexity": "complex",
                "box_2d": [160, 180, 250, 290],
                "confidence": 0.82,
                "note": "Corner spandrel ornament (dry-run)",
            },
        ],
    }, ensure_ascii=False)


def _format_markdown_report(
    payload: Dict[str, Any],
    results: List[Dict[str, Any]],
) -> str:
    cost = payload["cost"]
    comp_sum = payload["t141_comparison_summary"]
    arb_sum = payload["arbitration_summary"]
    skipped_note = ""
    if payload.get("skipped_missing_image"):
        skipped_note = f" (пропущено без локального/доступного фото: `{', '.join(payload['skipped_missing_image'])}`)"
    lines = [
        "# T-146 — Smart VLM Showcase Report (Арбитраж школ, сложные узоры `box_2d`, экспертные описания)",
        "",
        f"- **Generated at:** `{payload['generated_at']}`",
        f"- **Provider / Model:** `{payload['provider']}` · `{payload['model']}` (dry_run=`{payload['dry_run']}`)",
        f"- **Processed:** `{payload['processed_rugs']}/{payload['pool_rugs']}` ковров из `data/showcase_pool.json`{skipped_note}",
        f"- **Tokens & Cost:** input `{cost['input_tokens']}`, output `{cost['output_tokens']}`, thinking `{cost['thinking_tokens']}` → **${cost['cost_usd']:.4f}**",
        f"- **T-013 Guardrail:** `all_desc_draft={payload['all_desc_draft']}` (все `showcase_desc` сохранены строго со статусом `draft` и `verified=False`).",
        "",
        "## 1. Арбитраж спорных школ (Баку/Ширван, Газах/Гянджа и др.)",
        "",
        f"- Всего проверено: `{arb_sum['total']}` · Подтверждено: `{arb_sum['confirmed']}` · Пограничных пар (`Baku/Shirvan`, `Gazakh/Ganja`, `Guba/Shirvan`): `{arb_sum['contested_pairs']}` · Предложено уточнить/пересмотреть: `{arb_sum['disagreements']}`",
        "",
        "| Rug ID | Assigned | VLM School | Alt | Verdict | Conf | Key Diagnostic Features |",
        "|---|---|---|---|---|---:|---|",
    ]
    for r in results:
        a = r["school_arbitration"]
        feats = "; ".join(a.get("diagnostic_features") or [])[:120]
        flag = "⚠️ " if a.get("disagrees") else ("⚖️ " if a.get("is_contested_pair") else "")
        lines.append(
            f"| `{r['rid']}` | `{a['assigned_school']}` | `{a['vlm_school']}` | `{a['alternative_school'] or '—'}` | "
            f"{flag}`{a['verdict']}` | {a['confidence']:.2f} | {feats or '—'} |"
        )

    contested_rows = [r for r in results if r["school_arbitration"]["is_contested_pair"] or r["school_arbitration"]["disagrees"]]
    if contested_rows:
        lines.extend(["", "### Детальный разбор спорных и пограничных ковров", ""])
        for r in contested_rows:
            a = r["school_arbitration"]
            lines.append(f"- **`{r['rid']}`** (`{a['assigned_school']}` → VLM: **`{a['vlm_school']}`**, alt: `{a['alternative_school'] or '—'}`, conf `{a['confidence']:.2f}`, verdict `{a['verdict']}`): {a['reasoning_ru'] or a['reasoning_en']}")

    lines.extend([
        "",
        "## 2. Поиск пропущенных сложных узоров (`box_2d`) и сравнение с `T-141` (`gemini-3.8-flash`)",
        "",
        f"- **Итого T-146 (`{payload['model']}`):** `{comp_sum['smart_total']}` чистых кандидатов (после фильтра `IoU >= 0.40` с существующими рамками карточек, куда уже были применены 165 рамок `T-141`, и NMS)",
        f"- **Сравнение с T-141 (`gemini-3.8-flash`, {comp_sum['flash_total']} кандидатов):** пересечение с невошедшими в `marks` кандидатами (`IoU >= 0.40`) = `{comp_sum['matched_flash']}`, **новых пропущенных находок (`new_vs_flash`) = `{comp_sum['new_vs_flash']}`** (из них сложных `complex`: `{comp_sum['complex_new']}`), только у `T-141` = `{comp_sum['flash_only']}`",
        f"- **Сверено с банком схем `T-108+T-113`:** `{comp_sum['scheme_matched']}/{comp_sum['smart_total']}` кандидатов привязаны к схемам Керимова",
        "",
        "| Rug ID | Pilot | Existing Marks | T-141 Flash | T-146 Smart | Matched | New vs Flash | Complex New | Scheme Bank Hits |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in results:
        cmp_d = r["t141_comparison"]
        sch_hits = sum(1 for c in r["candidates"] if c.get("scheme_bank_checked"))
        c_labels = ", ".join(c["label"] for c in r["candidates"][:3] if c.get("vs_t141") == "new_vs_flash")
        suffix = f" ({c_labels})" if c_labels else ""
        lines.append(
            f"| `{r['rid']}` | {'⭐' if r['pilot'] else '—'} | {r['existing_marks_count']} | {cmp_d['flash_count']} | "
            f"{cmp_d['smart_count']} | {cmp_d['matched_flash']} | **{cmp_d['new_vs_flash']}**{suffix} | {cmp_d['complex_new']} | {sch_hits} |"
        )

    lines.extend([
        "",
        "## 3. Экспертные черновики описаний (`status=\"draft\"`, `T-013`)",
        "",
        "| Rug ID | School | Status | RU Summary (preview) | AZ Summary (preview) |",
        "|---|---|---|---|---|",
    ])
    for r in results:
        sd = r["showcase_desc"]
        ru_p = str(sd.get("ru") or "").replace("|", "/").replace("\n", " ")[:110]
        az_p = str(sd.get("az") or "").replace("|", "/").replace("\n", " ")[:110]
        lines.append(f"| `{r['rid']}` | `{r['school']}` | `{sd['status']}` | {ru_p} | {az_p} |")

    return "\n".join(lines) + "\n"


def run_smart_vlm_showcase(
    *,
    pool_path: Path,
    rugs_dir: Path,
    rect_dir: Path,
    img_dir: Path,
    bundle_path: Path,
    t141_json_path: Optional[Path] = None,
    provider: str = "auto",
    model_id: str = "",
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL,
    pilots_only: bool = False,
    contested_only: bool = False,
    limit: int = 0,
    dry_run: bool = False,
    fetch_remote: bool = False,
    base_url: str = "",
    cps_key: str = "",
    gemini_api_key: str = "",
    openrouter_api_key: str = "",
    out_json: Optional[Path] = None,
    out_candidates: Optional[Path] = None,
    out_report: Optional[Path] = None,
    infer_fn: Optional[Callable[[bytes, str], Tuple[str, Dict[str, Any]]]] = None,
    suggest_fn: Optional[Callable[..., Optional[List[Dict[str, Any]]]]] = None,
) -> Dict[str, Any]:
    """Run T-146 Smart VLM pipeline across showcase rugs."""
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    items = list(pool.get("items") or [])
    if not items and pool.get("ids"):
        items = [{"id": rid} for rid in pool["ids"]]

    t141_by_rid: Dict[str, Dict[str, Any]] = {}
    if t141_json_path and t141_json_path.exists():
        try:
            t141_raw = json.loads(t141_json_path.read_text(encoding="utf-8"))
            for x in (t141_raw.get("items") or []):
                if isinstance(x, dict) and x.get("rid"):
                    t141_by_rid[str(x["rid"])] = x
        except Exception:
            pass

    if pilots_only or contested_only:
        filtered: List[Dict[str, Any]] = []
        for it in items:
            rid = str(it.get("id") or it.get("rid") or "").strip()
            cp = rugs_dir / f"{rid}.json"
            card = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {}
            keep = (pilots_only and bool(it.get("pilot"))) or (contested_only and is_borderline_school_case(card, it))
            if keep:
                filtered.append(it)
        items = filtered
    if limit > 0:
        items = items[:limit]

    eff_gemini_model = model_id or DEFAULT_GEMINI_PRO_MODEL
    eff_or_model = model_id if (provider == "openrouter" and model_id) else openrouter_model

    smeta = GSE._load_schemes_meta(bundle_path)
    tot_in = tot_out = tot_think = 0
    reported_cost = 0.0
    results: List[Dict[str, Any]] = []
    all_candidates: List[Dict[str, Any]] = []
    skipped_missing_img: List[str] = []
    active_provider = provider
    active_model = eff_or_model if provider == "openrouter" else eff_gemini_model

    for idx_it, it in enumerate(items):
        rid = str(it.get("id") or it.get("rid") or "").strip()
        if not rid:
            continue
        card_p = rugs_dir / f"{rid}.json"
        card = json.loads(card_p.read_text(encoding="utf-8")) if card_p.exists() else {"id": rid, "school": it.get("school", "")}
        flash_item = t141_by_rid.get(rid)
        prompt = build_smart_vlm_prompt(card, it, flash_item=flash_item)

        img_p = GSE._resolve_image_for_rug(
            rid,
            rect_dir=rect_dir,
            img_dir=img_dir,
            fetch_remote=fetch_remote and not dry_run,
            base_url=base_url,
            cps_key=cps_key,
        )
        if img_p is None and fetch_remote and not dry_run and base_url and cps_key:
            import urllib.parse
            img_dir.mkdir(parents=True, exist_ok=True)
            dst_raw = img_dir / f"{rid}.jpg"
            u_raw = f"{base_url.rstrip('/')}/api/open/file/raw/{urllib.parse.quote(rid)}.jpg?key={urllib.parse.quote(cps_key)}"
            try:
                with urllib.request.urlopen(u_raw, timeout=120, context=GSE._ssl_context()) as resp:
                    dst_raw.write_bytes(resp.read())
                img_p = dst_raw
            except Exception:
                pass

        rgb: Optional[np.ndarray] = None
        img_w = int(card.get("w") or it.get("w") or 1200)
        img_h = int(card.get("h") or it.get("h") or 1600)
        used_prov = active_provider
        used_mod = active_model

        if dry_run:
            raw_text = _mock_smart_vlm_response(card, it)
            usage: Dict[str, Any] = {"input": 2200, "output": 700, "thinking": 1500, "provider": "dry_run", "model": active_model}
            used_prov = "dry_run"
            if img_p is not None:
                try:
                    _, rgb = GSE._prepare_image_jpeg_and_rgb(img_p)
                    img_h, img_w = rgb.shape[:2]
                except Exception:
                    rgb = None
        else:
            if img_p is None and infer_fn is None:
                skipped_missing_img.append(rid)
                continue
            if img_p is not None:
                img_bytes, rgb = GSE._prepare_image_jpeg_and_rgb(img_p)
                img_h, img_w = rgb.shape[:2]
            else:
                img_bytes = b""

            if infer_fn is not None:
                raw_text, usage = infer_fn(img_bytes, prompt)
                used_prov = str(usage.get("provider") or provider)
                used_mod = str(usage.get("model") or active_model)
            elif provider == "openrouter":
                raw_text, usage = call_openrouter_smart_vlm(img_bytes, prompt, model_id=eff_or_model, api_key=openrouter_api_key)
                used_prov = "openrouter"
                used_mod = str(usage.get("model") or eff_or_model)
            elif provider == "gemini":
                raw_text, usage = call_gemini_smart_vlm(img_bytes, prompt, model_id=eff_gemini_model, api_key=gemini_api_key)
                used_prov = "gemini"
                used_mod = eff_gemini_model
            else:
                # auto: try Gemini Pro first if key present, fall back cleanly to OpenRouter on failure
                raw_text = ""
                usage = {}
                if gemini_api_key:
                    try:
                        raw_text, usage = call_gemini_smart_vlm(img_bytes, prompt, model_id=eff_gemini_model, api_key=gemini_api_key)
                        used_prov = "gemini"
                        used_mod = eff_gemini_model
                    except Exception as exc_g:
                        if not openrouter_api_key:
                            raise exc_g
                        raw_text, usage = call_openrouter_smart_vlm(img_bytes, prompt, model_id=eff_or_model, api_key=openrouter_api_key)
                        used_prov = "openrouter"
                        used_mod = str(usage.get("model") or eff_or_model)
                elif openrouter_api_key:
                    raw_text, usage = call_openrouter_smart_vlm(img_bytes, prompt, model_id=eff_or_model, api_key=openrouter_api_key)
                    used_prov = "openrouter"
                    used_mod = str(usage.get("model") or eff_or_model)
                else:
                    raise RuntimeError("No GEMINI_API_KEY or OPENROUTER_API_KEY configured")

            if idx_it + 1 < len(items):
                time.sleep(0.4)

        active_model = used_mod
        tot_in += int(usage.get("input") or 0)
        tot_out += int(usage.get("output") or 0)
        tot_think += int(usage.get("thinking") or 0)
        reported_cost += float(usage.get("cost_usd_reported") or 0.0)

        assigned_sch = str(it.get("school") or card.get("school") or "")
        raw_sch = str(it.get("raw_school") or "")
        existing_marks = [m for m in (card.get("marks") or []) if isinstance(m, dict) and m.get("status") != "rejected"]
        lay = card.get("layout") or {}
        quad = lay.get("quad") if (isinstance(lay.get("quad"), list) and len(lay.get("quad")) == 4) else None
        is_rect_img = bool(img_p is not None and quad is not None and img_p.parent.resolve() == rect_dir.resolve())
        existing_for_parse = existing_marks
        if is_rect_img and quad is not None:
            from cps import rug_rect as _rr
            existing_for_parse = [
                {**m, "box": (m.get("rect_box") or _rr.raw_box_to_rect_box(m["box"], quad))}
                if (isinstance(m.get("box"), list) and len(m["box"]) == 4)
                else m
                for m in existing_marks
            ]

        parsed = parse_smart_vlm_response(
            raw_text,
            model_id=used_mod,
            provider=used_prov,
            assigned_school=assigned_sch,
            raw_school=raw_sch,
            existing_marks=existing_for_parse,
            img_w=img_w,
            img_h=img_h,
        )
        cands = GSE.cross_check_candidates_with_latif(
            rgb,
            parsed["candidates"],
            card,
            smeta=smeta,
            suggest_fn=suggest_fn,
        )
        for ci, c in enumerate(cands):
            if is_rect_img and quad is not None:
                from cps import rug_rect as _rr
                c["rect_box"] = list(c["box"])
                c["box"] = _rr.rect_box_to_raw_box(c["rect_box"], quad)
                c["quad_sig"] = _rr.quad_signature(quad)
            c["candidate_id"] = f"t146_{rid}_{ci + 1}"
            c["rid"] = rid
            c["school"] = assigned_sch
            c["source"] = "smart_vlm_t146"

        t141_cmp = compare_with_t141_flash(cands, flash_item, iou_thr=0.40)
        all_candidates.extend(cands)

        results.append({
            "rid": rid,
            "school": assigned_sch,
            "pilot": bool(it.get("pilot")),
            "image_found": img_p is not None,
            "provider": used_prov,
            "model": used_mod,
            "parse_error": parsed["parse_error"],
            "existing_marks_count": len(existing_marks),
            "school_arbitration": parsed["school_arbitration"],
            "showcase_desc": parsed["showcase_desc"],
            "candidates_count": len(cands),
            "candidates": cands,
            "t141_comparison": t141_cmp,
            "dropped_reasons": parsed["dropped_reasons"],
            "usage": usage,
        })

    cost = estimate_smart_cost_usd(
        tot_in,
        tot_out,
        tot_think,
        model_id=active_model,
        explicit_cost_usd=reported_cost if reported_cost > 0 else None,
    )
    arb_summary = {
        "total": len(results),
        "confirmed": sum(1 for r in results if r["school_arbitration"]["verdict"] == "confirmed"),
        "contested_pairs": sum(1 for r in results if r["school_arbitration"]["is_contested_pair"]),
        "disagreements": sum(1 for r in results if r["school_arbitration"]["disagrees"]),
    }
    comp_summary = {
        "smart_total": len(all_candidates),
        "flash_total": sum(r["t141_comparison"]["flash_count"] for r in results),
        "matched_flash": sum(r["t141_comparison"]["matched_flash"] for r in results),
        "new_vs_flash": sum(r["t141_comparison"]["new_vs_flash"] for r in results),
        "complex_new": sum(r["t141_comparison"]["complex_new"] for r in results),
        "flash_only": sum(r["t141_comparison"]["flash_only"] for r in results),
        "scheme_matched": sum(1 for c in all_candidates if c.get("scheme_bank_checked")),
    }
    all_draft = all((r.get("showcase_desc") or {}).get("status") == "draft" for r in results)

    payload: Dict[str, Any] = {
        "schema": "carpets.wiki/t146-smart-vlm-showcase/v1",
        "dry_run": dry_run,
        "provider": results[0]["provider"] if results else provider,
        "model": active_model,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "pool_rugs": len(items),
        "processed_rugs": len(results),
        "skipped_missing_image": skipped_missing_img,
        "all_desc_draft": all_draft,
        "total_candidates": len(all_candidates),
        "arbitration_summary": arb_summary,
        "t141_comparison_summary": comp_summary,
        "cost": cost,
        "items": results,
    }

    if out_json is not None and not dry_run:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if out_candidates is not None and not dry_run:
        cand_pack = {
            "schema": "carpets.wiki/t146-motif-candidates/v1",
            "generated_at": payload["generated_at"],
            "model": active_model,
            "status": "proposed",
            "total": len(all_candidates),
            "items": all_candidates,
        }
        out_candidates.parent.mkdir(parents=True, exist_ok=True)
        out_candidates.write_text(json.dumps(cand_pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if out_report is not None and not dry_run:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(_format_markdown_report(payload, results), encoding="utf-8")

    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-146: Smart VLM showcase run (school arbitration, box_2d, T-013 draft desc)")
    ap.add_argument("--pool", default=str(REPO_ROOT / "data" / "showcase_pool.json"))
    ap.add_argument("--rugs-dir", default=str(REPO_ROOT / "cps" / "data" / "rugs"))
    ap.add_argument("--rect-dir", default=str(REPO_ROOT / "cps" / "data" / "rug_rect"))
    ap.add_argument("--img-dir", default=str(REPO_ROOT / "cps" / "data" / "rug_img"))
    ap.add_argument("--bundle", default=str(REPO_ROOT / "cps" / "pixel_schemes_bundle_v2.json"))
    ap.add_argument("--t141-json", default=str(REPO_ROOT / "eval_out" / "t141_showcase_enrich.json"))
    ap.add_argument("--provider", choices=("auto", "gemini", "openrouter"), default="auto")
    ap.add_argument("--model", default="")
    ap.add_argument("--openrouter-model", default=DEFAULT_OPENROUTER_MODEL)
    ap.add_argument("--pilots-only", action="store_true")
    ap.add_argument("--contested-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fetch-remote", action="store_true")
    ap.add_argument("--cps-key", default="")
    ap.add_argument("--url", default=os.environ.get("CPS_URL", "https://studio.carpets.wiki"))
    ap.add_argument("--out-json", default=str(REPO_ROOT / "eval_out" / "t146_smart_vlm_showcase.json"))
    ap.add_argument("--out-candidates", default=str(REPO_ROOT / "eval_out" / "t146_motif_candidates.json"))
    ap.add_argument("--out-report", default=str(REPO_ROOT / "eval_out" / "t146_smart_vlm_showcase.md"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    g_key = "" if args.dry_run else GSE._load_env_key("GEMINI_API_KEY")
    o_key = "" if args.dry_run else GSE._load_env_key("OPENROUTER_API_KEY")
    if not args.dry_run and not (g_key or o_key):
        raise SystemExit("GEMINI_API_KEY or OPENROUTER_API_KEY is required when running without --dry-run")

    cps_key = args.cps_key.strip() or (GSE._load_env_key("CPS_KEY") if args.fetch_remote else "")
    res = run_smart_vlm_showcase(
        pool_path=Path(args.pool),
        rugs_dir=Path(args.rugs_dir),
        rect_dir=Path(args.rect_dir),
        img_dir=Path(args.img_dir),
        bundle_path=Path(args.bundle),
        t141_json_path=Path(args.t141_json) if args.t141_json else None,
        provider=args.provider,
        model_id=args.model,
        openrouter_model=args.openrouter_model,
        pilots_only=args.pilots_only,
        contested_only=args.contested_only,
        limit=args.limit,
        dry_run=args.dry_run,
        fetch_remote=args.fetch_remote,
        base_url=args.url,
        cps_key=cps_key,
        gemini_api_key=g_key,
        openrouter_api_key=o_key,
        out_json=Path(args.out_json) if args.out_json else None,
        out_candidates=Path(args.out_candidates) if args.out_candidates else None,
        out_report=Path(args.out_report) if args.out_report else None,
    )

    summary = {
        "dry_run": res["dry_run"],
        "provider": res["provider"],
        "model": res["model"],
        "pool_rugs": res["pool_rugs"],
        "processed_rugs": res["processed_rugs"],
        "all_desc_draft": res["all_desc_draft"],
        "total_candidates": res["total_candidates"],
        "arbitration_summary": res["arbitration_summary"],
        "t141_comparison_summary": res["t141_comparison_summary"],
        "cost": res["cost"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
