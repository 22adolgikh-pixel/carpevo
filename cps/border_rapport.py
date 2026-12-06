"""T-024: Пайплайн кайм — полосы каймы → 1D-раппорт → матчинг со схемами → 4-сторонняя сборка + углы (künc).

Работает поверх выпрямленного ковра и разметки границы поля `layout.field.curves` (cps/rug_mesh.py).
Не раздувает cps/rugs.py.
"""
from __future__ import annotations
import json
import math
import os
from typing import Any
import cv2
import numpy as np

try:
    import rug_mesh as _RM
except ImportError:
    from cps import rug_mesh as _RM


def extract_border_strips(rect_bgr: np.ndarray, field_curves: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, tuple[int, int, int, int]], dict[str, int]]:
    """Извлечь 4 выпрямленные полосы каймы (top, bot, left, right), все ориентированы горизонтально
    (внешний край ковра — сверху y=0, внутренний край к полю — снизу y=h).
    """
    parts, boxes, med = _RM.cut_parts(rect_bgr, field_curves)
    strips = {k: parts[k] for k in ("top", "right", "bot", "left") if k in parts}
    return strips, boxes, med


def segment_stripes(strip_bgr: np.ndarray) -> list[dict[str, Any]]:
    """Разделить полосу каймы по глубине (ось y) на главную кайму (ana haşiyə),
    малые каймы (kiçik haşiyə) и разделители (mədaxil).
    """
    h, w = strip_bgr.shape[:2]
    if h < 12 or w < 20:
        return [{"role": "main", "y0": 0, "y1": h, "frac": 1.0}]

    # Берём средние 60% ширины, чтобы углы (künc) не смазывали профиль
    x0, x1 = int(w * 0.2), int(w * 0.8)
    mid = strip_bgr[:, x0:max(x0 + 4, x1)]
    lab = cv2.cvtColor(cv2.GaussianBlur(mid, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    prof = lab.mean(axis=1)  # [h, 3]

    k = max(2, int(h * 0.03))
    grad = np.zeros(h, dtype=np.float32)
    for y in range(k, h - k):
        grad[y] = float(np.linalg.norm(prof[y:y + k].mean(0) - prof[y - k:y].mean(0)))

    base = float(np.median(grad[k:h - k])) + 1e-5
    cuts = [0]
    min_gap = max(4, int(h * 0.08))
    candidates = [
        (y, grad[y])
        for y in range(k + 1, h - k)
        if grad[y] >= grad[max(0, y - k):y + k + 1].max() and grad[y] > max(5.0, 2.0 * base)
    ]
    chosen = []
    for y, g in sorted(candidates, key=lambda t: -t[1]):
        if y > min_gap and (h - y) > min_gap and all(abs(y - cy) >= min_gap for cy in chosen):
            chosen.append(y)
        if len(chosen) >= 4:
            break
    cuts.extend(sorted(chosen))
    cuts.append(h)

    bands = []
    widths = [cuts[i + 1] - cuts[i] for i in range(len(cuts) - 1)]
    wmax = max(widths) if widths else h
    for i in range(len(cuts) - 1):
        y0, y1 = cuts[i], cuts[i + 1]
        bw = y1 - y0
        if bw == wmax:
            role = "main"      # ana haşiyə
        elif bw < 0.28 * wmax:
            role = "guard"     # mədaxil / разделитель
        else:
            role = "minor"     # kiçik haşiyə
        bands.append({
            "role": role,
            "y0": int(y0),
            "y1": int(y1),
            "height_px": int(bw),
            "frac": round(bw / max(1, h), 4),
        })
    return bands


def find_1d_period(band_bgr: np.ndarray) -> dict[str, Any]:
    """Найти 1D-период повтора орнамента (раппорт) вдоль горизонтальной полосы каймы
    комбинацией нормализованной автокорреляции (LAB) и сдвиг-матчинга.
    """
    h, w = band_bgr.shape[:2]
    if h < 6 or w < 24:
        return {"found": False, "period_px": 0, "offset_px": 0, "confidence": 0.0, "repeats": 0.0}

    # Обрезаем по 8% слева/справа от угловых стыков (künc)
    trim = int(w * 0.08) if w >= 80 else 0
    core = band_bgr[:, trim:w - trim] if w - 2 * trim >= 24 else band_bgr
    hc, wc = core.shape[:2]

    # Приводим высоту к 24px для устойчивого и быстрого сравнения
    target_h = min(24, max(8, hc))
    resized = cv2.resize(core, (wc, target_h), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Нормализуем каждый цветовой канал по всей полосе
    flat = lab.reshape(-1, 3)
    mu = flat.mean(axis=0)
    sd = flat.std(axis=0) + 1e-5
    norm = (lab - mu) / sd  # [target_h, wc, 3]

    t_min = max(8, int(hc * 0.35))
    t_max = min(wc // 2, max(t_min + 4, int(hc * 3.2)))
    if t_max <= t_min:
        return {"found": False, "period_px": 0, "offset_px": 0, "confidence": 0.0, "repeats": 0.0}

    scores = []
    for t in range(t_min, t_max + 1):
        a = norm[:, :wc - t, :]
        b = norm[:, t:, :]
        # Косинусо-подобное сходство + обратная L1-разница
        diff = float(np.mean(np.abs(a - b)))
        sim = 1.0 / (1.0 + diff)
        scores.append((t, sim, diff))

    # Ищем локальный пик с наибольшим сходством (предпочитаем примитивный период, если кратный близок)
    vals = np.array([s[1] for s in scores], dtype=np.float32)
    best_idx = int(np.argmax(vals))
    best_t, best_sim, best_diff = scores[best_idx]

    # Проверка половинного периода: если T/2 даёт >= 94% от пика — берём примитивный период
    half_t = best_t // 2
    if half_t >= t_min:
        for t, sim, diff in scores:
            if abs(t - half_t) <= 2 and sim >= best_sim * 0.94:
                best_t, best_sim, best_diff = t, sim, diff
                break

    # Фаза/сдвиг (выбираем окно с максимальным контрастом по краям для аккуратного кропа)
    col_energy = np.mean(np.abs(norm[:, 1:, :] - norm[:, :-1, :]), axis=(0, 2))
    best_off = 0
    best_edge = 1e9
    for o in range(min(best_t, max(1, wc - best_t))):
        e = float(col_energy[o]) if o < len(col_energy) else 0.0
        if e < best_edge:
            best_edge = e
            best_off = o

    repeats = round(wc / max(1, best_t), 2)
    # Достоверность: превышение пика над медианой всех лагов
    med_sim = float(np.median(vals)) if len(vals) else best_sim
    contrast = max(0.0, best_sim - med_sim)
    conf = round(min(1.0, max(0.0, best_sim * 0.65 + contrast * 3.5)), 3)

    return {
        "found": bool(conf >= 0.48 and repeats >= 1.8),
        "period_px": int(best_t),
        "offset_px": int(trim + best_off),
        "confidence": conf,
        "match_score": round(best_sim, 3),
        "repeats": repeats,
    }


def analyze_rug_borders(
    rect_bgr: np.ndarray,
    field_curves: dict[str, Any],
    rug_id: str = "",
    scheme_matcher: Any = None,
) -> dict[str, Any]:
    """Полный анализ кайм одного выпрямленного ковра -> border_track JSON."""
    strips, boxes, med = extract_border_strips(rect_bgr, field_curves)
    sides_out = {}
    best_side = None
    best_conf = -1.0
    best_crop = None

    for side in ("top", "right", "bot", "left"):
        strip = strips.get(side)
        if strip is None or strip.size == 0:
            continue
        stripes = segment_stripes(strip)
        main = next((s for s in stripes if s["role"] == "main"), stripes[0])
        main_band = strip[main["y0"]:main["y1"], :]
        rap = find_1d_period(main_band)
        sides_out[side] = {
            "w": int(strip.shape[1]),
            "h": int(strip.shape[0]),
            "stripes": stripes,
            "main_border": main,
            "rapport": rap,
        }
        if rap["found"] and rap["confidence"] > best_conf:
            best_conf = rap["confidence"]
            best_side = side
            off = rap["offset_px"]
            per = rap["period_px"]
            if off + per <= main_band.shape[1]:
                best_crop = main_band[:, off:off + per]
            else:
                best_crop = main_band[:, :min(main_band.shape[1], max(8, per))]

    scheme_match = None
    if scheme_matcher is not None and best_crop is not None and best_crop.size > 0:
        try:
            hits = scheme_matcher(best_crop, limit=3, zone="border")
            if hits:
                scheme_match = hits[0]
        except Exception:
            scheme_match = None

    return {
        "version": "1.0",
        "rug_id": rug_id,
        "field_med": med,
        "best_side": best_side,
        "sides": sides_out,
        "scheme": scheme_match,
        "kunc": {
            "corner_type": "miter_45",
            "rotations": {"top": 0, "right": 90, "bot": 180, "left": 270},
        },
    }


def assemble_4sided_svg(
    unit_item: dict[str, Any],
    rug_w: int = 800,
    rug_h: int = 1200,
    border_depth: int = 120,
) -> str:
    """Собрать 4-стороннюю векторную SVG-рамку ковра из 1 раппорта схемы каймы (включая угловой стык künc)."""
    uw = max(1, int(unit_item.get("w") or 16))
    uh = max(1, int(unit_item.get("h") or 16))
    rows = unit_item.get("rows") or []
    pal = unit_item.get("pal") or ["#ffffff", "#8b2635", "#1c2841", "#d4af37"]

    scale = border_depth / max(1, uh)
    tile_w = uw * scale

    # Собираем векторные rect/path внутри <symbol id="u">
    rects = []
    for y, row in enumerate(rows[:uh]):
        x = 0
        while x < min(uw, len(row)):
            ch = row[x]
            if ch in (".", "0"):
                x += 1
                continue
            x2 = x + 1
            while x2 < min(uw, len(row)) and row[x2] == ch:
                x2 += 1
            idx = int(ch, 36) if ch.isalnum() else 1
            fill = pal[idx] if idx < len(pal) else "#1a1a1a"
            rects.append(f'<rect x="{x * scale:.2f}" y="{y * scale:.2f}" width="{(x2 - x) * scale:.2f}" height="{scale:.2f}" fill="{fill}"/>')
            x = x2

    def _tile_line(length: float) -> str:
        n = max(1, int(math.ceil(length / max(1e-3, tile_w))))
        return "".join(f'<use href="#u" x="{i * tile_w:.2f}" y="0"/>' for i in range(n))

    top_tiles = _tile_line(rug_w)
    bot_tiles = _tile_line(rug_w)
    left_tiles = _tile_line(rug_h)
    right_tiles = _tile_line(rug_h)

    b = border_depth
    w, h = rug_w, rug_h
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">\n'
        f'  <defs>\n'
        f'    <g id="u">{"".join(rects)}</g>\n'
        f'    <clipPath id="clip-top"><polygon points="0,0 {w},0 {w-b},{b} {b},{b}"/></clipPath>\n'
        f'    <clipPath id="clip-right"><polygon points="{w},0 {w},{h} {w-b},{h-b} {w-b},{b}"/></clipPath>\n'
        f'    <clipPath id="clip-bot"><polygon points="{b},{h-b} {w-b},{h-b} {w},{h} 0,{h}"/></clipPath>\n'
        f'    <clipPath id="clip-left"><polygon points="0,0 {b},{b} {b},{h-b} 0,{h}"/></clipPath>\n'
        f'  </defs>\n'
        f'  <g id="border-top" clip-path="url(#clip-top)">{top_tiles}</g>\n'
        f'  <g id="border-right" clip-path="url(#clip-right)"><g transform="translate({w},0) rotate(90)">{right_tiles}</g></g>\n'
        f'  <g id="border-bot" clip-path="url(#clip-bot)"><g transform="translate({w},{h}) rotate(180)">{bot_tiles}</g></g>\n'
        f'  <g id="border-left" clip-path="url(#clip-left)"><g transform="translate(0,{h}) rotate(270)">{left_tiles}</g></g>\n'
        f'  <rect x="{b}" y="{b}" width="{max(0, w - 2*b)}" height="{max(0, h - 2*b)}" fill="none" stroke="#333" stroke-width="1" stroke-dasharray="4 4"/>\n'
        f'</svg>'
    )
