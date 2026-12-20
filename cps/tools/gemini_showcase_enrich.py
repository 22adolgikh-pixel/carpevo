#!/usr/bin/env python3
"""T-141: Gemini API (`gemini-3.8-flash`) enrichment pipeline for Showcase Rugs.

Reads `data/showcase_pool.json` and for each showcase carpet:
  1. Generates a structured trilingual composition description (`az / en / ru`:
     `field_type`, `medallions`, `borders`, `palette`, `features`, `summary`),
     saved strictly with `status="draft"` per `T-013` anti-fabrication rules.
  2. Proposes `box_2d` (`[ymin, xmin, ymax, xmax]`, 0..1000) for missing large/medium
     motifs on the field and border bands, converts to normalized `[x, y, w, h]`,
     deduplicates against existing marks, cross-checks against `T-108+T-113`
     (`cps/wool_scheme_search.py` + `cps/knot_scale.py`), and exports clean
     `status="proposed"` candidates for `⭐ Витрина` / «Сверку».

Supports `--dry-run` (offline cost + parsing + cross-check verification without API key)
and `--export-batch-jsonl` / `--batch` pricing.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps import knot_scale as KS
from cps import wool_scheme_search as WSS

DEFAULT_MODEL = "gemini-3.8-flash"

# Verified against `eval_out/gemini_field_borders_results.json` ($0.75/1M in, $3.75/1M out+thinking).
MODEL_PRICING_USD_PER_1M: Dict[str, Dict[str, float]] = {
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "gemini-3.7-flash": {"input": 0.75, "output": 3.75},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
}

# Conservative pre-run token averages per 1280px carpet image + structured trilingual JSON + thinking.
EST_TOKENS_PER_RUG = {
    "input": 1850,
    "output": 450,
    "thinking": 1000,
}

_CYR_RE = re.compile(r"[Ѐ-ӿ]")
_VALID_ZONES = {"field", "medallion", "spandrel", "border", "minor", "guard", "other"}
_ZONE_ALIASES = {
    "main_border": "border",
    "major_border": "border",
    "ana_hashiye": "border",
    "minor_border": "minor",
    "kicik_hashiye": "minor",
    "guard_stripe": "guard",
    "medaxil": "guard",
    "corner": "spandrel",
    "kunc": "spandrel",
    "center": "medallion",
    "gol": "medallion",
    "filler": "field",
}


def _load_env_key(var_name: str = "GEMINI_API_KEY") -> str:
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


def _ssl_context() -> Optional[ssl.SSLContext]:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return None


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    thinking_tokens: int = 0,
    *,
    model_id: str = DEFAULT_MODEL,
    batch: bool = False,
) -> Dict[str, Any]:
    """Compute Gemini API token cost in USD (standard and 50%-discounted Batch API)."""
    rates = MODEL_PRICING_USD_PER_1M.get(model_id, MODEL_PRICING_USD_PER_1M[DEFAULT_MODEL])
    billable_out = max(0, int(output_tokens)) + max(0, int(thinking_tokens))
    in_tok = max(0, int(input_tokens))
    std = (in_tok * rates["input"] + billable_out * rates["output"]) / 1_000_000.0
    bat = std * 0.5
    return {
        "model": model_id,
        "input_tokens": in_tok,
        "output_tokens": max(0, int(output_tokens)),
        "thinking_tokens": max(0, int(thinking_tokens)),
        "billable_out_tokens": billable_out,
        "rates_usd_per_1m": rates,
        "cost_usd_standard": round(std, 4),
        "cost_usd_batch": round(bat, 4),
        "selected_mode": "batch" if batch else "standard",
        "selected_cost_usd": round(bat if batch else std, 4),
    }


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, aw, ah = [float(v) for v in a[:4]]
    bx0, by0, bw, bh = [float(v) for v in b[:4]]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    return inter / max(aw * ah + bw * bh - inter, 1e-6)


def box_2d_to_norm(box_2d: Sequence[Any]) -> Optional[List[float]]:
    """Convert Gemini `box_2d` (`[ymin, xmin, ymax, xmax]` in 0..1000 or 0..1) to `[x, y, w, h]`."""
    if not isinstance(box_2d, (list, tuple)) or len(box_2d) < 4:
        return None
    try:
        vals = [float(v) for v in box_2d[:4]]
    except (TypeError, ValueError):
        return None
    if any(not np.isfinite(v) for v in vals):
        return None
    scale = 1.0 if max(abs(v) for v in vals) <= 1.05 else 1000.0
    ymin, xmin, ymax, xmax = [max(0.0, min(1.0, v / scale)) for v in vals]
    if xmax <= xmin or ymax <= ymin:
        return None
    x, y, w, h = xmin, ymin, xmax - xmin, ymax - ymin
    if w < 0.015 or h < 0.015 or (w > 0.94 and h > 0.94):
        return None
    return [round(x, 5), round(y, 5), round(w, 5), round(h, 5)]


def _strip_json_fences(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    if "```" in txt:
        parts = txt.split("```")
        for chunk in parts[1:]:
            cleaned = chunk.strip()
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
            if cleaned.startswith("{"):
                return cleaned
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        return txt[start : end + 1]
    return txt


def _norm_locale_block(raw_block: Any, lang: str) -> Dict[str, Any]:
    fields = ("field_type", "medallions", "borders", "palette", "features", "summary")
    if isinstance(raw_block, str):
        out = {k: "" for k in fields}
        out["summary"] = raw_block.strip()
    elif isinstance(raw_block, dict):
        out = {}
        for k in fields:
            v = raw_block.get(k)
            if isinstance(v, list):
                out[k] = ", ".join(str(x).strip() for x in v if str(x).strip())
            else:
                out[k] = str(v or "").strip()
    else:
        out = {k: "" for k in fields}

    if lang == "en":
        had_cyrillic = any(_CYR_RE.search(str(v)) for v in out.values())
        if had_cyrillic:
            out["t013_cyrillic_warning"] = True
            for k in fields:
                if _CYR_RE.search(out[k]):
                    out[k] = re.sub(r"[Ѐ-ӿ]+", "", out[k]).strip()
    return out


def _normalize_zone(raw_zone: Any, box: Sequence[float]) -> str:
    z = str(raw_zone or "").strip().lower()
    z = _ZONE_ALIASES.get(z, z)
    if z in _VALID_ZONES:
        return z
    cx = float(box[0]) + float(box[2]) * 0.5
    cy = float(box[1]) + float(box[3]) * 0.5
    if cx < 0.16 or cx > 0.84 or cy < 0.14 or cy > 0.86:
        return "border"
    return "field"


def build_showcase_prompt(rug: Dict[str, Any], pool_item: Optional[Dict[str, Any]] = None) -> str:
    """Build strict T-013 + box_2d Gemini Vision prompt for a showcase carpet."""
    rid = str(rug.get("id") or (pool_item or {}).get("id") or "")
    school = str((pool_item or {}).get("school") or rug.get("school") or "").strip()
    comp = str(rug.get("composition") or (pool_item or {}).get("composition") or "").strip()
    title = str(rug.get("title") or (pool_item or {}).get("title") or "").strip()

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
    known_str = ", ".join(sorted(known_motifs)[:12]) or "none"

    return (
        "You are a museum textile & Azerbaijani carpet curator.\n"
        f"Carpet ID: {rid}\n"
        f"School hint: {school or 'unknown'} | Composition hint: {comp or 'unknown'} | Title: {title or 'unknown'}\n"
        f"Already annotated marks by zone: {hint_marks} | Known motif tags: {known_str}\n\n"
        "Perform TWO tasks strictly from what is visually observable in this rectified carpet image:\n"
        "1) Structured composition description (`showcase_desc`) in 3 languages (`az`, `en`, `ru`).\n"
        "   - Each language object MUST contain keys: `field_type`, `medallions`, `borders`, `palette`, `features`, `summary`.\n"
        "   - ANTI-FABRICATION (T-013): describe ONLY visual composition, colors, geometry, and motifs visible in the photo. "
        "Do NOT invent dates, workshops, weavers, inventory numbers, or book citations.\n"
        "   - Use proper Azerbaijani diacritics (ə, ğ, ı, ö, ş, ü, ç) in `az` and strictly Latin script (NO Cyrillic) in `en`.\n"
        "2) Detect up to 12 prominent LARGE or MEDIUM motifs on the field (`medallion`, `field`, `spandrel`) and border bands (`border`, `minor`, `guard`) "
        "that should be annotated, returning tight `box_2d: [ymin, xmin, ymax, xmax]` in 0..1000 coordinates.\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "showcase_desc": {\n'
        '    "az": {"field_type": "", "medallions": "", "borders": "", "palette": "", "features": "", "summary": ""},\n'
        '    "en": {"field_type": "", "medallions": "", "borders": "", "palette": "", "features": "", "summary": ""},\n'
        '    "ru": {"field_type": "", "medallions": "", "borders": "", "palette": "", "features": "", "summary": ""}\n'
        "  },\n"
        '  "missing_motifs": [\n'
        '    {"label": "descriptive motif name", "zone": "medallion|field|spandrel|border|minor|guard", '
        '"size_tier": "large|medium", "box_2d": [ymin, xmin, ymax, xmax], "confidence": 0.0, "note": ""}\n'
        "  ]\n"
        "}"
    )


def _locale_prose(block: Dict[str, Any]) -> str:
    """Compose clean single-string prose description from structured locale dict."""
    summary = str(block.get("summary") or "").strip()
    if len(summary) >= 20:
        return summary
    parts = [
        str(block.get(k) or "").strip()
        for k in ("summary", "field_type", "medallions", "borders", "palette", "features")
        if str(block.get(k) or "").strip()
    ]
    return ". ".join(parts)


def parse_gemini_showcase_response(
    raw_text: str,
    *,
    model_id: str = DEFAULT_MODEL,
    existing_marks: Optional[Sequence[Dict[str, Any]]] = None,
    img_w: int = 0,
    img_h: int = 0,
    iou_dup_thr: float = 0.40,
    nms_thr: float = 0.45,
) -> Dict[str, Any]:
    """Parse Gemini JSON output, enforce `status='draft'` (T-013), and clean `box_2d` detections."""
    cleaned = _strip_json_fences(raw_text)
    parse_error = ""
    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            parsed = {}
            parse_error = "top_level_not_object"
    except Exception as exc:
        parsed = {}
        parse_error = f"json_decode_error:{exc}"

    raw_desc = parsed.get("showcase_desc") if isinstance(parsed.get("showcase_desc"), dict) else parsed
    structured = {
        "az": _norm_locale_block(raw_desc.get("az"), "az"),
        "en": _norm_locale_block(raw_desc.get("en"), "en"),
        "ru": _norm_locale_block(raw_desc.get("ru"), "ru"),
    }
    desc_out: Dict[str, Any] = {
        "az": _locale_prose(structured["az"]),
        "en": _locale_prose(structured["en"]),
        "ru": _locale_prose(structured["ru"]),
        "structured": structured,
        # T-013 invariant: AI-generated descriptions are ALWAYS draft and never verified/published.
        "status": "draft",
        "verified": False,
        "needs_human_review": True,
        "source": "gemini_vlm",
        "model": model_id,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
    }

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
        box = box_2d_to_norm(b2d)
        if box is None:
            dropped_reasons["invalid_box_2d"] = dropped_reasons.get("invalid_box_2d", 0) + 1
            continue
        if img_w > 0 and img_h > 0 and min(box[2] * img_w, box[3] * img_h) < 28:
            dropped_reasons["too_small_px"] = dropped_reasons.get("too_small_px", 0) + 1
            continue
        if any(_box_iou(box, eb) >= iou_dup_thr for eb in existing_boxes):
            dropped_reasons["overlap_existing_mark"] = dropped_reasons.get("overlap_existing_mark", 0) + 1
            continue

        conf_raw = item.get("confidence", 0.7)
        try:
            conf = max(0.0, min(1.0, float(conf_raw)))
        except (TypeError, ValueError):
            conf = 0.7

        tier = str(item.get("size_tier") or "medium").strip().lower()
        if tier not in ("large", "medium"):
            tier = "large" if (box[2] * box[3]) >= 0.04 else "medium"

        zone = _normalize_zone(item.get("zone"), box)
        converted.append({
            "label": str(item.get("label") or item.get("name") or "motif").strip(),
            "zone": zone,
            "size_tier": tier,
            "box_2d": [int(round(box[1] * 1000)), int(round(box[0] * 1000)), int(round((box[1] + box[3]) * 1000)), int(round((box[0] + box[2]) * 1000))],
            "box": box,
            "confidence": round(conf, 3),
            "note": str(item.get("note") or "").strip(),
            "status": "proposed",
            "source": "gemini_t141",
            "model": model_id,
        })

    # NMS across Gemini's own proposals
    converted.sort(key=lambda c: (-c["confidence"], -(c["box"][2] * c["box"][3])))
    kept: List[Dict[str, Any]] = []
    for cand in converted:
        if any(_box_iou(cand["box"], prev["box"]) >= nms_thr for prev in kept):
            dropped_reasons["self_nms"] = dropped_reasons.get("self_nms", 0) + 1
            continue
        kept.append(cand)

    return {
        "parse_error": parse_error,
        "showcase_desc": desc_out,
        "candidates": kept,
        "dropped_reasons": dropped_reasons,
    }


def _load_schemes_meta(bundle_path: Path) -> Dict[str, Dict[str, Any]]:
    meta: Dict[str, Dict[str, Any]] = {}
    if not bundle_path.exists():
        return meta
    try:
        raw = json.loads(bundle_path.read_text(encoding="utf-8"))
        items = raw.get("items") if isinstance(raw, dict) and "items" in raw else raw
        for it in (items.values() if isinstance(items, dict) else (items or [])):
            if isinstance(it, dict) and it.get("id"):
                meta[str(it["id"])] = {
                    "id": str(it["id"]),
                    "name": str(it.get("name_az") or it.get("name") or ""),
                    "motif": str(it.get("motif") or ""),
                    "done": bool(it.get("done")),
                }
    except Exception:
        pass
    return meta


def cross_check_candidates_with_latif(
    rgb: Optional[np.ndarray],
    candidates: List[Dict[str, Any]],
    card: Dict[str, Any],
    *,
    smeta: Optional[Dict[str, Dict[str, Any]]] = None,
    suggest_fn: Optional[Callable[[np.ndarray, Sequence[float], Dict[str, Dict[str, Any]], Optional[Dict[str, Any]], Optional[str]], Optional[List[Dict[str, Any]]]]] = None,
    scale_tol: float = 0.30,
) -> List[Dict[str, Any]]:
    """Cross-check Gemini `box_2d` candidates against `T-108+T-113` scheme bank & `knot_scale`."""
    W = int(rgb.shape[1]) if rgb is not None else int(card.get("w") or 1000)
    H = int(rgb.shape[0]) if rgb is not None else int(card.get("h") or 1000)
    scale_info = KS.compute_rug_px_per_knot(card, W, H) if card else {"has_scale": False}
    bgr = rgb[:, :, ::-1] if rgb is not None else None
    smeta_dict = smeta or {}

    if suggest_fn is None and bgr is not None:
        def _default_suggest(im_bgr, box, sm, est, zone):
            return WSS.suggest_for_shape_hint(im_bgr, box, sm, est=est, zone=zone, limit=5)
        suggest_fn = _default_suggest

    for idx, cand in enumerate(candidates):
        box = cand["box"]
        est = KS.selection_knots(card, box, W=W, H=H) if card else None
        if est and est.get("w") and est.get("h"):
            cand["est_knots_wh"] = [round(float(est["w"]), 1), round(float(est["h"]), 1)]
            cand["knot_scale_level"] = est.get("level")

        cands_scheme: Optional[List[Dict[str, Any]]] = None
        if suggest_fn is not None and bgr is not None:
            try:
                cands_scheme = suggest_fn(bgr, box, smeta_dict, est, cand.get("zone"))
            except Exception:
                cands_scheme = None

        if cands_scheme and (scale_info.get("has_scale") or (est and int(est.get("level", 4)) <= 1 and est.get("w") and est.get("h"))):
            bw_px, bh_px = float(box[2]) * W, float(box[3]) * H
            ew_k = float(est["w"]) if (est and est.get("w")) else 0.0
            eh_k = float(est["h"]) if (est and est.get("h")) else 0.0
            scaled = []
            lo, hi = 1.0 - scale_tol, 1.0 + scale_tol
            for s in cands_scheme:
                kw, kh = float(s.get("kw") or 0), float(s.get("kh") or 0)
                if kw > 0 and kh > 0:
                    if scale_info.get("has_scale"):
                        exp = KS.expected_box_px((kw, kh), scale_info, tol=scale_tol)
                        if exp:
                            ew, eh = exp["w_px"], exp["h_px"]
                            ok = ((ew * lo <= bw_px <= ew * hi and eh * lo <= bh_px <= eh * hi)
                                  or (eh * lo <= bw_px <= eh * hi and ew * lo <= bh_px <= ew * hi))
                            if not ok:
                                continue
                    elif ew_k > 0 and eh_k > 0:
                        ok = ((ew_k * lo <= kw <= ew_k * hi and eh_k * lo <= kh <= eh_k * hi)
                              or (eh_k * lo <= kw <= eh_k * hi and ew_k * lo <= kh <= ew_k * hi))
                        if not ok:
                            continue
                scaled.append(s)
            if scaled:
                cands_scheme = scaled

        cand["scheme_bank_checked"] = bool(cands_scheme)
        if cands_scheme:
            top = cands_scheme[0]
            cand["scheme"] = str(top.get("id") or "")
            cand["motif"] = str(top.get("motif") or "")
            cand["motif_text"] = str(top.get("name") or "")
            cand["scheme_score"] = float(top.get("score") or 0.0)
            cand["engine"] = str(top.get("engine") or "scheme_bridge_t108")
            cand["scheme_candidates"] = cands_scheme[:3]
        else:
            cand.setdefault("scheme", "")
            cand.setdefault("motif", "")
            cand.setdefault("motif_text", "")
            cand.setdefault("scheme_score", 0.0)
            cand.setdefault("engine", "")
            cand.setdefault("scheme_candidates", [])
        cand["candidate_id"] = f"t141_{card.get('id', 'rug')}_{idx + 1}"
    return candidates


def _resolve_image_for_rug(
    rid: str,
    *,
    rect_dir: Path,
    img_dir: Path,
    fetch_remote: bool = False,
    base_url: str = "",
    cps_key: str = "",
) -> Optional[Path]:
    for d in (rect_dir, img_dir):
        p = d / f"{rid}.jpg"
        if p.exists():
            return p
    if fetch_remote and base_url and cps_key:
        rect_dir.mkdir(parents=True, exist_ok=True)
        dst_rect = rect_dir / f"{rid}.jpg"
        u_rect = f"{base_url.rstrip('/')}/api/open/file/rect/{urllib.parse.quote(rid)}.jpg?key={urllib.parse.quote(cps_key)}"
        try:
            with urllib.request.urlopen(u_rect, timeout=120, context=_ssl_context()) as resp:
                dst_rect.write_bytes(resp.read())
            return dst_rect
        except Exception:
            pass
        img_dir.mkdir(parents=True, exist_ok=True)
        dst = img_dir / f"{rid}.jpg"
        u = f"{base_url.rstrip('/')}/api/open/rug/{urllib.parse.quote(rid)}.jpg?side=1280&key={urllib.parse.quote(cps_key)}"
        try:
            with urllib.request.urlopen(u, timeout=120, context=_ssl_context()) as resp:
                dst.write_bytes(resp.read())
            return dst
        except Exception:
            return None
    return None


def _prepare_image_jpeg_and_rgb(img_path: Path, max_side: int = 1280) -> Tuple[bytes, np.ndarray]:
    with Image.open(img_path) as raw:
        im = raw.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        rgb = np.asarray(im, dtype=np.uint8)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        return buf.getvalue(), rgb


def call_gemini_showcase(
    img_bytes: bytes,
    prompt: str,
    *,
    model_id: str = DEFAULT_MODEL,
    api_key: str,
    timeout: int = 90,
    retries: int = 3,
) -> Tuple[str, Dict[str, int]]:
    """Call Gemini `generateContent` REST endpoint and return `(raw_text, usage_tokens)`."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(img_bytes).decode("ascii")}},
            ]
        }],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    raw_body = json.dumps(payload).encode("utf-8")
    ctx = _ssl_context()
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            data=raw_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            usage_raw = data.get("usageMetadata") or {}
            usage = {
                "input": int(usage_raw.get("promptTokenCount") or 0),
                "output": int(usage_raw.get("candidatesTokenCount") or 0),
                "thinking": int(usage_raw.get("thoughtsTokenCount") or 0),
            }
            parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
            text = ""
            for pt in parts:
                if not pt.get("thought") and isinstance(pt.get("text"), str):
                    text = pt["text"]
                    break
            if not text and parts:
                text = str(parts[0].get("text") or "{}")
            return text or "{}", usage
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    if last_err:
        raise last_err
    return "{}", {"input": 0, "output": 0, "thinking": 0}


def _mock_gemini_response_for_dry_run(rug: Dict[str, Any], pool_item: Dict[str, Any]) -> str:
    school = pool_item.get("school") or rug.get("school") or "quba"
    comp = pool_item.get("composition") or rug.get("composition") or "ornamental"
    return json.dumps({
        "showcase_desc": {
            "az": {
                "field_type": f"{comp} kompozisiyalı ara sahə",
                "medallions": "Mərkəzi ox boyu yerləşən həndəsi göllər",
                "borders": "Əsas ana haşiyə və iki köməkçi zolaq",
                "palette": "Tünd göy, boyaqotu qırmızısı, fil sümüyü və oxra",
                "features": f"{school} məktəbinə xas aydın konturlu ornamentlər (qaralama)",
                "summary": f"Bu xalça {school} məktəbi üslubunda işlənmiş zəngin kompozisiyaya malikdir.",
            },
            "en": {
                "field_type": f"{comp} field layout",
                "medallions": "Central axial geometric medallions",
                "borders": "Main guard border flanked by twin minor bands",
                "palette": "Indigo blue, madder red, ivory, and ochre accents",
                "features": f"Crisp geometric contour detailing typical of the {school} school (draft)",
                "summary": f"Rectified carpet displaying {school} school structure with balanced field and border rhythms.",
            },
            "ru": {
                "field_type": f"Поле с композицией «{comp}»",
                "medallions": "Центральные осевые геометрические медальоны",
                "borders": "Главная кайма и сопутствующие узкие полосы",
                "palette": "Индиго, мареновый красный, слоновая кость и охра",
                "features": f"Чёткая геометризованная прорисовка, характерная для школы {school} (черновик)",
                "summary": f"Выпрямленный ковёр школы {school} с уравновешенным соотношением поля и многополосной каймы.",
            },
        },
        "missing_motifs": [
            {
                "label": "central_medallion_candidate",
                "zone": "medallion",
                "size_tier": "large",
                "box_2d": [360, 340, 620, 660],
                "confidence": 0.88,
                "note": "Primary field medallion candidate (dry-run)",
            },
            {
                "label": "border_repeat_candidate",
                "zone": "border",
                "size_tier": "medium",
                "box_2d": [35, 220, 125, 340],
                "confidence": 0.82,
                "note": "Main border repeat motif candidate (dry-run)",
            },
        ],
    }, ensure_ascii=False)


def _apply_enrichment_to_card(
    card_path: Path,
    desc: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    *,
    add_proposed_marks: bool = False,
) -> None:
    """Safely persist draft `showcase_desc` (never verified) and optional proposed candidates."""
    if not card_path.exists():
        return
    card = json.loads(card_path.read_text(encoding="utf-8"))
    safe_desc = dict(desc)
    safe_desc["status"] = "draft"
    safe_desc["verified"] = False
    safe_desc["needs_human_review"] = True
    card["showcase_desc"] = safe_desc

    if add_proposed_marks and candidates:
        marks = list(card.get("marks") or [])
        existing_boxes = [m["box"] for m in marks if isinstance(m, dict) and m.get("box") and m.get("status") != "rejected"]
        now_ts = int(time.time())
        for cand in candidates:
            if any(_box_iou(cand["box"], eb) >= 0.40 for eb in existing_boxes):
                continue
            marks.append({
                "id": cand["candidate_id"],
                "box": cand["box"],
                **({"rect_box": cand["rect_box"]} if cand.get("rect_box") else {}),
                **({"quad_sig": cand["quad_sig"]} if cand.get("quad_sig") else {}),
                "zone": cand["zone"],
                "motif": cand.get("motif") or "",
                "motif_text": cand.get("motif_text") or cand.get("label") or "",
                "scheme": cand.get("scheme") or "",
                "group": cand["candidate_id"],
                "certainty": "maybe",
                "status": "proposed",
                "note": f"T-141 Gemini box_2d ({cand.get('size_tier', 'medium')})",
                "angle": 0,
                "flip": 0,
                "machine": 1,
                "score": cand.get("confidence", 0.7),
                "by": "gemini_t141",
                "at": now_ts,
            })
            existing_boxes.append(cand["box"])
        card["marks"] = marks

    card["updated"] = int(time.time())
    tmp = card_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(card, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, card_path)


def run_enrichment(
    *,
    pool_path: Path,
    rugs_dir: Path,
    rect_dir: Path,
    img_dir: Path,
    bundle_path: Path,
    model_id: str = DEFAULT_MODEL,
    pilots_only: bool = False,
    limit: int = 0,
    batch: bool = False,
    dry_run: bool = False,
    fetch_remote: bool = False,
    base_url: str = "",
    cps_key: str = "",
    api_key: str = "",
    apply_to_rugs: bool = False,
    add_proposed_marks: bool = False,
    out_json: Optional[Path] = None,
    out_candidates: Optional[Path] = None,
    out_report: Optional[Path] = None,
    export_batch_jsonl: Optional[Path] = None,
    infer_fn: Optional[Callable[[bytes, str], Tuple[str, Dict[str, int]]]] = None,
    suggest_fn: Optional[Callable[..., Optional[List[Dict[str, Any]]]]] = None,
) -> Dict[str, Any]:
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    items = list(pool.get("items") or [])
    if not items and pool.get("ids"):
        items = [{"id": rid} for rid in pool["ids"]]
    if pilots_only:
        items = [it for it in items if it.get("pilot")]
    if limit > 0:
        items = items[:limit]

    smeta = _load_schemes_meta(bundle_path)
    tot_in = tot_out = tot_think = 0
    results: List[Dict[str, Any]] = []
    all_candidates: List[Dict[str, Any]] = []
    batch_requests: List[Dict[str, Any]] = []
    skipped_missing_img: List[str] = []

    for it in items:
        rid = str(it.get("id") or it.get("rid") or "").strip()
        if not rid:
            continue
        card_p = rugs_dir / f"{rid}.json"
        card = json.loads(card_p.read_text(encoding="utf-8")) if card_p.exists() else {"id": rid, "school": it.get("school", "")}
        prompt = build_showcase_prompt(card, it)

        img_p = _resolve_image_for_rug(
            rid,
            rect_dir=rect_dir,
            img_dir=img_dir,
            fetch_remote=fetch_remote and not dry_run,
            base_url=base_url,
            cps_key=cps_key,
        )

        rgb: Optional[np.ndarray] = None
        img_w = int(card.get("w") or it.get("w") or 1200)
        img_h = int(card.get("h") or it.get("h") or 1600)

        if export_batch_jsonl is not None and img_p is not None:
            img_b, rgb = _prepare_image_jpeg_and_rgb(img_p)
            img_h, img_w = rgb.shape[:2]
            batch_requests.append({
                "key": rid,
                "request": {
                    "contents": [{
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(img_b).decode("ascii")}},
                        ]
                    }],
                    "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
                },
            })

        if dry_run:
            raw_text = _mock_gemini_response_for_dry_run(card, it)
            usage = dict(EST_TOKENS_PER_RUG)
            if img_p is not None:
                try:
                    _, rgb = _prepare_image_jpeg_and_rgb(img_p)
                    img_h, img_w = rgb.shape[:2]
                except Exception:
                    rgb = None
        else:
            if img_p is None and infer_fn is None:
                skipped_missing_img.append(rid)
                continue
            if img_p is not None:
                img_bytes, rgb = _prepare_image_jpeg_and_rgb(img_p)
                img_h, img_w = rgb.shape[:2]
            else:
                img_bytes = b""
            if infer_fn is not None:
                raw_text, usage = infer_fn(img_bytes, prompt)
            else:
                raw_text, usage = call_gemini_showcase(img_bytes, prompt, model_id=model_id, api_key=api_key)

        tot_in += int(usage.get("input") or 0)
        tot_out += int(usage.get("output") or 0)
        tot_think += int(usage.get("thinking") or 0)

        lay = card.get("layout") or {}
        quad = lay.get("quad") if (isinstance(lay.get("quad"), list) and len(lay.get("quad")) == 4) else None
        is_rect_img = bool(img_p is not None and quad is not None and img_p.parent.resolve() == rect_dir.resolve())
        existing_for_parse = card.get("marks") or []
        if is_rect_img and quad is not None:
            from cps import rug_rect as _rr
            existing_for_parse = [
                {**m, "box": (m.get("rect_box") or _rr.raw_box_to_rect_box(m["box"], quad))}
                if (isinstance(m, dict) and isinstance(m.get("box"), list) and len(m["box"]) == 4)
                else m
                for m in existing_for_parse
            ]

        parsed = parse_gemini_showcase_response(
            raw_text,
            model_id=model_id,
            existing_marks=existing_for_parse,
            img_w=img_w,
            img_h=img_h,
        )
        cands = cross_check_candidates_with_latif(
            rgb,
            parsed["candidates"],
            card,
            smeta=smeta,
            suggest_fn=suggest_fn,
        )
        for c in cands:
            if is_rect_img and quad is not None:
                from cps import rug_rect as _rr
                c["rect_box"] = list(c["box"])
                c["box"] = _rr.rect_box_to_raw_box(c["rect_box"], quad)
                c["quad_sig"] = _rr.quad_signature(quad)
            c["rid"] = rid
            c["school"] = str(it.get("school") or card.get("school") or "")
            all_candidates.append(c)

        if apply_to_rugs and not dry_run and card_p.exists():
            _apply_enrichment_to_card(
                card_p,
                parsed["showcase_desc"],
                cands,
                add_proposed_marks=add_proposed_marks,
            )

        results.append({
            "rid": rid,
            "school": str(it.get("school") or card.get("school") or ""),
            "pilot": bool(it.get("pilot")),
            "image_found": img_p is not None,
            "parse_error": parsed["parse_error"],
            "showcase_desc": parsed["showcase_desc"],
            "candidates_count": len(cands),
            "candidates": cands,
            "dropped_reasons": parsed["dropped_reasons"],
            "usage": usage,
        })

    cost = estimate_cost_usd(tot_in, tot_out, tot_think, model_id=model_id, batch=batch)
    proj_20 = estimate_cost_usd(
        EST_TOKENS_PER_RUG["input"] * 20,
        EST_TOKENS_PER_RUG["output"] * 20,
        EST_TOKENS_PER_RUG["thinking"] * 20,
        model_id=model_id,
        batch=batch,
    )

    payload = {
        "schema": "carpets.wiki/t141-showcase-enrich/v1",
        "dry_run": dry_run,
        "model": model_id,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "pool_rugs": len(items),
        "processed_rugs": len(results),
        "skipped_missing_image": skipped_missing_img,
        "total_candidates": len(all_candidates),
        "cost": cost,
        "projected_20_rugs": proj_20,
        "items": results,
    }

    if out_json is not None and not dry_run:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if out_candidates is not None and not dry_run:
        cand_pack = {
            "schema": "carpets.wiki/t141-motif-candidates/v1",
            "generated_at": payload["generated_at"],
            "model": model_id,
            "status": "proposed",
            "total": len(all_candidates),
            "items": all_candidates,
        }
        out_candidates.parent.mkdir(parents=True, exist_ok=True)
        out_candidates.write_text(json.dumps(cand_pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if export_batch_jsonl is not None and batch_requests and not dry_run:
        export_batch_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with export_batch_jsonl.open("w", encoding="utf-8") as wf:
            for row in batch_requests:
                wf.write(json.dumps(row, ensure_ascii=False) + "\n")

    if out_report is not None and not dry_run:
        lines = [
            "# T-141 — Gemini API Showcase Enrichment Report",
            "",
            f"- **Model:** `{model_id}` | **Processed:** {len(results)}/{len(items)} rugs | **Candidates:** {len(all_candidates)}",
            f"- **Tokens:** input `{cost['input_tokens']}`, output `{cost['output_tokens']}`, thinking `{cost['thinking_tokens']}`",
            f"- **Cost:** standard `${cost['cost_usd_standard']:.4f}` · batch (50% off) `${cost['cost_usd_batch']:.4f}`",
            f"- **T-013 status:** all `showcase_desc` strictly saved as `status=\"draft\"` (`verified=False`); all motif boxes `status=\"proposed\"`.",
            "",
            "| Rug ID | School | Pilot | Local Img | Desc Status | Candidates | Dropped |",
            "|---|---|---|---|---|---:|---|",
        ]
        for r in results:
            lines.append(
                f"| `{r['rid']}` | `{r['school']}` | {'⭐' if r['pilot'] else '—'} | "
                f"{'✓' if r['image_found'] else '—'} | `{r['showcase_desc']['status']}` | "
                f"{r['candidates_count']} | {r['dropped_reasons'] or '—'} |"
            )
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-141: Enrich Showcase Rugs via Gemini API (trilingual draft desc + box_2d)")
    ap.add_argument("--pool", default=str(REPO_ROOT / "data" / "showcase_pool.json"))
    ap.add_argument("--rugs-dir", default=str(REPO_ROOT / "cps" / "data" / "rugs"))
    ap.add_argument("--rect-dir", default=str(REPO_ROOT / "cps" / "data" / "rug_rect"))
    ap.add_argument("--img-dir", default=str(REPO_ROOT / "cps" / "data" / "rug_img"))
    ap.add_argument("--bundle", default=str(REPO_ROOT / "cps" / "pixel_schemes_bundle_v2.json"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--pilots-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", action="store_true", help="Compute pricing using Gemini Batch API (50%% discount)")
    ap.add_argument("--fetch-remote", action="store_true", help="Download missing rectified JPEGs from Studio /api/open/rug/")
    ap.add_argument("--url", default=os.environ.get("CPS_URL", "https://studio.carpets.wiki"))
    ap.add_argument("--apply-to-rugs", action="store_true", help="Write draft showcase_desc to cps/data/rugs/{rid}.json")
    ap.add_argument("--add-proposed-marks", action="store_true", help="Also append proposed motif boxes when --apply-to-rugs")
    ap.add_argument("--export-batch-jsonl", default="")
    ap.add_argument("--out-json", default=str(REPO_ROOT / "eval_out" / "t141_showcase_enrich.json"))
    ap.add_argument("--out-candidates", default=str(REPO_ROOT / "eval_out" / "t141_motif_candidates.json"))
    ap.add_argument("--out-report", default=str(REPO_ROOT / "eval_out" / "t141_showcase_enrich.md"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    api_key = "" if args.dry_run else _load_env_key("GEMINI_API_KEY")
    if not args.dry_run and not api_key:
        raise SystemExit("GEMINI_API_KEY is required when running without --dry-run")

    cps_key = _load_env_key("CPS_KEY") if args.fetch_remote else ""
    res = run_enrichment(
        pool_path=Path(args.pool),
        rugs_dir=Path(args.rugs_dir),
        rect_dir=Path(args.rect_dir),
        img_dir=Path(args.img_dir),
        bundle_path=Path(args.bundle),
        model_id=args.model,
        pilots_only=args.pilots_only,
        limit=args.limit,
        batch=args.batch,
        dry_run=args.dry_run,
        fetch_remote=args.fetch_remote,
        base_url=args.url,
        cps_key=cps_key,
        api_key=api_key,
        apply_to_rugs=args.apply_to_rugs,
        add_proposed_marks=args.add_proposed_marks,
        out_json=Path(args.out_json) if args.out_json else None,
        out_candidates=Path(args.out_candidates) if args.out_candidates else None,
        out_report=Path(args.out_report) if args.out_report else None,
        export_batch_jsonl=Path(args.export_batch_jsonl) if args.export_batch_jsonl else None,
    )

    summary = {
        "dry_run": res["dry_run"],
        "model": res["model"],
        "pool_rugs": res["pool_rugs"],
        "processed_rugs": res["processed_rugs"],
        "total_candidates": res["total_candidates"],
        "all_desc_draft": all((it.get("showcase_desc") or {}).get("status") == "draft" for it in res["items"]),
        "cost": res["cost"],
        "projected_20_rugs": res["projected_20_rugs"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
