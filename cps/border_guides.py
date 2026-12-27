"""T-158: Автоматическое определение тонких разделительных линий, пунктира и границ полос каймы.

Работает поверх выпрямленного ковра (`rect`), исключает углы (künc), выводит координаты
в пространстве `rect` для каждой из 4 сторон (`top`, `bot`, `left`, `right`), ширину,
непрерывность/разрывы линии и уверенность. Использует `border_scale.estimate_band_period`
для оценки шага пунктира. Не изменяет UI и хранилище `recon` (#66).
"""
from __future__ import annotations

from typing import Any, Callable
import cv2
import numpy as np

try:
    from . import border_scale as _BS
except ImportError:
    import border_scale as _BS

CONTRACT_VERSION = "t158_guides_v1"


def extract_side_strips_rect(
    rect_bgr: np.ndarray,
    field_bounds: dict[str, Any] | list[dict[str, Any]] | None = None,
    corner_margin: float = 1.15,
) -> tuple[dict[str, dict[str, Any]], Callable[[str, int, int], list[int]]]:
    """Извлечь 4 горизонтально ориентированные полосы каймы без углов (внешний край y=0)."""
    h, w = rect_bgr.shape[:2]
    b_ix, b_iy = 0.18, 0.14
    if isinstance(field_bounds, list) and field_bounds:
        last = field_bounds[-1]
        if isinstance(last, dict) and last.get("ix") and last.get("iy"):
            b_ix = float(last["ix"])
            b_iy = float(last["iy"])
    elif isinstance(field_bounds, dict) and field_bounds.get("ix") and field_bounds.get("iy"):
        b_ix = float(field_bounds["ix"])
        b_iy = float(field_bounds["iy"])

    ix1 = max(12, min(w // 2 - 4, int(round(b_ix * w))))
    iy1 = max(12, min(h // 2 - 4, int(round(b_iy * h))))
    mx = max(ix1, min(w // 2 - 8, int(round(ix1 * corner_margin))))
    my = max(iy1, min(h // 2 - 8, int(round(iy1 * corner_margin))))
    cx0, cx1 = mx, w - mx
    cy0, cy1 = my, h - my

    strips = {
        "top": {
            "img": rect_bgr[0:iy1, cx0:cx1],
            "window_box_px": [cx0, 0, cx1, iy1],
            "corner_boxes_px": [[0, 0, mx, my], [w - mx, 0, w, my]],
        },
        "bot": {
            "img": cv2.rotate(rect_bgr[h - iy1 : h, cx0:cx1], cv2.ROTATE_180),
            "window_box_px": [cx0, h - iy1, cx1, h],
            "corner_boxes_px": [[0, h - my, mx, h], [w - mx, h - my, w, h]],
        },
        "left": {
            "img": cv2.rotate(rect_bgr[cy0:cy1, 0:ix1], cv2.ROTATE_90_CLOCKWISE),
            "window_box_px": [0, cy0, ix1, cy1],
            "corner_boxes_px": [[0, 0, mx, my], [0, h - my, mx, h]],
        },
        "right": {
            "img": cv2.rotate(rect_bgr[cy0:cy1, w - ix1 : w], cv2.ROTATE_90_COUNTERCLOCKWISE),
            "window_box_px": [w - ix1, cy0, w, cy1],
            "corner_boxes_px": [[w - mx, 0, w, my], [w - mx, h - my, w, h]],
        },
    }

    def strip_y_to_rect_box(side: str, y0: int, y1: int) -> list[int]:
        y0c = max(0, int(y0))
        y1c = max(y0c + 1, int(y1))
        if side == "top":
            return [cx0, y0c, cx1, min(h, y1c)]
        if side == "bot":
            return [cx0, max(0, h - y1c), cx1, min(h, h - y0c)]
        if side == "left":
            return [y0c, cy0, min(w, y1c), cy1]
        if side == "right":
            return [max(0, w - y1c), cy0, min(w, w - y0c), cy1]
        raise ValueError(f"Unknown side: {side}")

    return strips, strip_y_to_rect_box


def _measure_continuity(
    lab: np.ndarray,
    y0: int,
    y1: int,
    *,
    n_segments: int = 8,
    min_seg_contrast: float = 10.0,
) -> tuple[float, bool, list[int]]:
    """Оценить непрерывность линии/границы вдоль полосы по `n_segments` участкам."""
    sh, sw = lab.shape[:2]
    n_seg = max(2, min(n_segments, sw // 12))
    seg_w = sw / float(n_seg)
    y_up0, y_up1 = max(0, y0 - 4), max(1, y0)
    y_dn0, y_dn1 = min(sh - 1, y1), min(sh, y1 + 4)

    present = 0
    gaps: list[int] = []
    for i in range(n_seg):
        sx0 = int(round(i * seg_w))
        sx1 = max(sx0 + 2, int(round((i + 1) * seg_w)))
        band_seg = lab[y0:y1, sx0:sx1, :]
        if band_seg.size == 0:
            gaps.append(i)
            continue
        band_mean = band_seg.mean(axis=(0, 1))
        band_std = float(band_seg[:, :, 0].std())
        c_up = float(np.linalg.norm(band_mean - lab[y_up0:y_up1, sx0:sx1, :].mean(axis=(0, 1)))) if y_up1 > y_up0 else 0.0
        c_dn = float(np.linalg.norm(band_mean - lab[y_dn0:y_dn1, sx0:sx1, :].mean(axis=(0, 1)))) if y_dn1 > y_dn0 else 0.0
        step_c = float(np.linalg.norm(
            lab[y_up0:y_up1, sx0:sx1, :].mean(axis=(0, 1)) - lab[y_dn0:y_dn1, sx0:sx1, :].mean(axis=(0, 1))
        )) if (y_up1 > y_up0 and y_dn1 > y_dn0) else 0.0
        score = max(c_up, c_dn, step_c, band_std * 0.65)
        if score >= min_seg_contrast:
            present += 1
        else:
            gaps.append(i)

    continuity = round(present / float(n_seg), 3)
    return continuity, bool(continuity < 0.75), gaps


def detect_side_guides(
    strip_bgr: np.ndarray,
    side: str,
    rect_box_fn: Callable[[str, int, int], list[int]],
    *,
    n_segments: int = 8,
    min_vgrad: float = 22.0,
    min_std: float = 3.0,
) -> dict[str, Any]:
    """Найти тонкие линии, пунктир и границы полос на одной горизонтальной полосе каймы."""
    if strip_bgr is None or strip_bgr.ndim != 3:
        return {"side": side, "status": "no_guides_found", "guides": []}
    sh, sw = strip_bgr.shape[:2]
    if sh < 12 or sw < 24:
        return {"side": side, "status": "no_guides_found", "guides": []}

    lab = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    flat_sd = float(np.mean(lab.reshape(-1, 3).std(axis=0)))
    if flat_sd < min_std:
        return {"side": side, "status": "no_guides_found", "guides": []}

    row_l = lab[:, :, 0]
    row_mean = lab.mean(axis=1)  # (sh, 3)
    row_std = row_l.std(axis=1)  # (sh,)
    hdiff = np.abs(np.diff(row_l, axis=1)).mean(axis=1)  # (sh,)

    vgrad = np.zeros(sh, dtype=np.float32)
    for y in range(2, sh - 2):
        vgrad[y] = float(np.linalg.norm(row_mean[y + 1 : y + 3].mean(0) - row_mean[y - 2 : y].mean(0)))

    # Пики вертикального градиента (NMS с окном ±2 px)
    peaks: list[int] = []
    for y in range(2, sh - 2):
        if vgrad[y] >= min_vgrad and vgrad[y] >= vgrad[max(0, y - 2) : min(sh, y + 3)].max():
            if not peaks or y - peaks[-1] >= 3:
                peaks.append(y)
            elif vgrad[y] > vgrad[peaks[-1]]:
                peaks[-1] = y

    if not peaks:
        return {"side": side, "status": "no_guides_found", "guides": []}

    # Группировка близких парных градиентных пиков (переход в узкую линию/пунктир и выход из неё)
    guides: list[dict[str, Any]] = []
    i = 0
    while i < len(peaks):
        y_a = peaks[i]
        paired = False
        if i + 1 < len(peaks):
            y_b = peaks[i + 1]
            span = y_b - y_a
            if 2 <= span <= 12:
                # Проверяем, отличается ли середина [y_a:y_b] от внешних плеч
                seg_std = float(np.mean(row_std[y_a:y_b + 1]))
                seg_hdiff = float(np.mean(hdiff[y_a:y_b + 1]))
                seg_vgrad = float(max(vgrad[y_a], vgrad[y_b]))
                y0, y1 = max(0, y_a), min(sh, y_b + 1)
                width_px = y1 - y0
                is_dashed = (seg_std >= 22.0 or seg_hdiff >= 10.0)
                kind = "dashed_line" if is_dashed else "thin_line"
                continuity, has_gap, gap_segs = _measure_continuity(lab, y0, y1, n_segments=n_segments)
                period_px = None
                if is_dashed and width_px >= 4 and sw >= 24:
                    p_res = _BS.estimate_band_period(strip_bgr[y0:y1, :], t_min=5, t_max=min(60, sw // 3), trim_frac=0.0)
                    if p_res.get("found"):
                        period_px = p_res.get("period_px")

                conf = round(float(min(1.0, (seg_vgrad / 90.0) * 0.65 + continuity * 0.35)), 3)
                rect_box = rect_box_fn(side, y0, y1)
                center_val = round((rect_box[1] + rect_box[3]) / 2.0, 1) if side in ("top", "bot") else round((rect_box[0] + rect_box[2]) / 2.0, 1)
                guides.append({
                    "id": f"{side}_{kind}_{len(guides)}",
                    "side": side,
                    "kind": kind,
                    "strip_y_range": [int(y0), int(y1)],
                    "rect_box_px": rect_box,
                    "center_px": center_val,
                    "width_px": int(width_px),
                    "gradient": round(seg_vgrad, 1),
                    "row_l_std": round(seg_std, 1),
                    "hdiff": round(seg_hdiff, 1),
                    "period_px": period_px,
                    "continuity": continuity,
                    "has_gap": has_gap,
                    "gap_segments": gap_segs,
                    "confidence": conf,
                })
                i += 2
                paired = True

        if not paired:
            y0, y1 = max(0, y_a - 1), min(sh, y_a + 2)
            seg_std = float(row_std[y_a])
            seg_hdiff = float(hdiff[y_a])
            seg_vgrad = float(vgrad[y_a])
            continuity, has_gap, gap_segs = _measure_continuity(lab, y0, y1, n_segments=n_segments)
            conf = round(float(min(1.0, (seg_vgrad / 95.0) * 0.65 + continuity * 0.35)), 3)
            rect_box = rect_box_fn(side, y0, y1)
            center_val = round((rect_box[1] + rect_box[3]) / 2.0, 1) if side in ("top", "bot") else round((rect_box[0] + rect_box[2]) / 2.0, 1)
            guides.append({
                "id": f"{side}_band_boundary_{len(guides)}",
                "side": side,
                "kind": "band_boundary",
                "strip_y_range": [int(y0), int(y1)],
                "rect_box_px": rect_box,
                "center_px": center_val,
                "width_px": int(y1 - y0),
                "gradient": round(seg_vgrad, 1),
                "row_l_std": round(seg_std, 1),
                "hdiff": round(seg_hdiff, 1),
                "period_px": None,
                "continuity": continuity,
                "has_gap": has_gap,
                "gap_segments": gap_segs,
                "confidence": conf,
            })
            i += 1

    return {
        "side": side,
        "status": "ok" if guides else "no_guides_found",
        "strip_size_px": [int(sw), int(sh)],
        "guides": guides,
    }


def detect_rug_guides(
    rect_bgr: np.ndarray,
    *,
    rug_id: str = "",
    rect_version: str = "",
    field_bounds: dict[str, Any] | list[dict[str, Any]] | None = None,
    corner_margin: float = 1.15,
    n_segments: int = 8,
) -> dict[str, Any]:
    """Полный поиск разделительных линий, пунктира и границ полос по 4 сторонам ковра."""
    h, w = rect_bgr.shape[:2]
    strips, map_fn = extract_side_strips_rect(rect_bgr, field_bounds=field_bounds, corner_margin=corner_margin)
    sides_out: dict[str, Any] = {}
    all_guides: list[dict[str, Any]] = []
    corner_boxes: list[list[int]] = []
    seen_corners: set[tuple[int, int, int, int]] = set()

    for side in ("top", "bot", "left", "right"):
        info = strips[side]
        for cb in info["corner_boxes_px"]:
            t = tuple(cb)
            if t not in seen_corners:
                seen_corners.add(t)
                corner_boxes.append(cb)
        res = detect_side_guides(info["img"], side, map_fn, n_segments=n_segments)
        res["window_box_px"] = info["window_box_px"]
        sides_out[side] = res
        all_guides.extend(res["guides"])

    counts = {"thin_line": 0, "dashed_line": 0, "band_boundary": 0, "with_gap": 0}
    for g in all_guides:
        counts[g["kind"]] = counts.get(g["kind"], 0) + 1
        if g.get("has_gap"):
            counts["with_gap"] += 1

    return {
        "version": CONTRACT_VERSION,
        "rug_id": rug_id,
        "rect_version": rect_version,
        "image_size_px": [int(w), int(h)],
        "corner_margin": corner_margin,
        "corner_exclusions_px": corner_boxes,
        "status": "ok" if all_guides else "no_guides_found",
        "counts": counts,
        "sides": sides_out,
    }


def render_guides_overlay(rect_bgr: np.ndarray, guides_result: dict[str, Any]) -> np.ndarray:
    """Нарисовать визуальное наложение найденных направляющих на копию rect-фото.

    Цвета (BGR):
      - `thin_line` (тонкая сплошная линия): бирюзовый (255, 255, 0)
      - `dashed_line` (пунктир/точки): жёлтый (0, 235, 255)
      - `band_boundary` (граница полос): пурпурный (255, 0, 220)
    Углы, исключённые из анализа, затемнены; линии с `has_gap=True` рисуются пунктирным штрихом.
    """
    vis = rect_bgr.copy()
    # Затемнение углов
    overlay = vis.copy()
    for x0, y0, x1, y1 in guides_result.get("corner_exclusions_px") or []:
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.35, vis, 0.65, 0.0, vis)

    colors = {
        "thin_line": (255, 255, 0),
        "dashed_line": (0, 235, 255),
        "band_boundary": (255, 0, 220),
    }

    for side, sinfo in (guides_result.get("sides") or {}).items():
        for g in sinfo.get("guides") or []:
            x0, y0, x1, y1 = g["rect_box_px"]
            col = colors.get(g["kind"], (200, 200, 200))
            has_gap = bool(g.get("has_gap"))
            thickness = 2 if g["kind"] in ("thin_line", "dashed_line") else 1
            if side in ("top", "bot"):
                yc = int(round((y0 + y1) / 2.0))
                if has_gap:
                    for x in range(x0, x1, 12):
                        cv2.line(vis, (x, yc), (min(x1, x + 6), yc), col, thickness)
                else:
                    cv2.line(vis, (x0, yc), (x1, yc), col, thickness)
            else:
                xc = int(round((x0 + x1) / 2.0))
                if has_gap:
                    for y in range(y0, y1, 12):
                        cv2.line(vis, (xc, y), (xc, min(y1, y + 6)), col, thickness)
                else:
                    cv2.line(vis, (xc, y0), (xc, y1), col, thickness)

    # Небольшая легенда сверху слева
    cv2.rectangle(vis, (8, 8), (240, 74), (15, 15, 15), -1)
    cv2.putText(vis, "T-158: thin_line (cyan)", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors["thin_line"], 1, cv2.LINE_AA)
    cv2.putText(vis, "dashed_line (yellow)", (14, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors["dashed_line"], 1, cv2.LINE_AA)
    cv2.putText(vis, "band_boundary (magenta)", (14, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors["band_boundary"], 1, cv2.LINE_AA)
    return vis
