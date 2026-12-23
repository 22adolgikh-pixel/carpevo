"""T-165: Калибровка масштаба ткацкой сетки по простым повторяющимся каймам и проверка по полю.

Локальный расчётный модуль для оценки геометрического периода P (в rect px),
фазы и накопленного сдвига повторов вдоль сторон каймы, независимого расчёта
масштаба по осям X и Y (rect px/клетку при известном N), независимой проверки
по центральному полю и формирования версионированного контракта T-157.

Не изменяет исходную разметку, не подгоняет поле к кайме и не выводит
физическую плотность узлов без явного подтверждения соответствия клетка <-> узел
и физических размеров ковра.
"""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np

CONTRACT_VERSION = "t165_scale_v1"


def _parabolic_peak(arr: np.ndarray, idx: int) -> float:
    """Субпиксельная параболическая интерполяция пика по 3 точкам."""
    if idx <= 0 or idx >= len(arr) - 1:
        return float(idx)
    y0, y1, y2 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
    denom = 2.0 * (y0 - 2.0 * y1 + y2)
    if abs(denom) < 1e-9:
        return float(idx)
    delta = (y0 - y2) / denom
    return float(idx) + float(np.clip(delta, -0.5, 0.5))


def estimate_band_period(
    band_bgr: np.ndarray,
    *,
    t_min: int | None = None,
    t_max: int | None = None,
    trim_frac: float = 0.08,
    min_std: float = 3.0,
) -> dict[str, Any]:
    """Оценить 1D-период и кандидатов повтора вдоль горизонтально ориентированной полосы каймы.

    Внешний край полосы — сверху (y=0), внутренний — снизу. Углы исключаются через trim_frac.
    Возвращает кандидатов периода (субпиксельно), оценку фазы, достоверность и флаг неоднозначности
    (например, при конфликте половинного/удвоенного периода или пустой полосе).
    """
    if band_bgr is None or band_bgr.ndim != 3:
        return {
            "found": False,
            "status": "undefined",
            "reason": "invalid_image",
            "period_px": None,
            "candidates": [],
            "ambiguous": False,
            "confidence": 0.0,
        }

    h, w = band_bgr.shape[:2]
    if h < 4 or w < 16:
        return {
            "found": False,
            "status": "undefined",
            "reason": "band_too_small",
            "period_px": None,
            "candidates": [],
            "ambiguous": False,
            "confidence": 0.0,
        }

    trim = int(round(w * trim_frac)) if (trim_frac > 0 and w >= 60) else 0
    core = band_bgr[:, trim : w - trim] if (w - 2 * trim) >= 16 else band_bgr
    hc, wc = core.shape[:2]

    lab = cv2.cvtColor(core, cv2.COLOR_BGR2LAB).astype(np.float32)
    flat_sd = float(np.mean(lab.reshape(-1, 3).std(axis=0)))
    if flat_sd < min_std:
        return {
            "found": False,
            "status": "undefined",
            "reason": "empty_or_flat_band",
            "period_px": None,
            "candidates": [],
            "ambiguous": False,
            "confidence": 0.0,
        }

    target_h = min(24, max(4, hc))
    if hc != target_h:
        resized = cv2.resize(core, (wc, target_h), interpolation=cv2.INTER_AREA)
        lab_r = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)
    else:
        lab_r = lab

    mu = lab_r.mean(axis=(0, 1), keepdims=True)
    sd = lab_r.std(axis=(0, 1), keepdims=True) + 1e-5
    norm = (lab_r - mu) / sd

    lo_t = max(4, int(t_min)) if t_min is not None else max(5, int(round(hc * 0.25)))
    hi_t = min(wc // 2, int(t_max)) if t_max is not None else min(wc // 2, max(lo_t + 4, int(round(hc * 4.0))))
    if hi_t <= lo_t + 1:
        return {
            "found": False,
            "status": "undefined",
            "reason": "lag_range_too_narrow",
            "period_px": None,
            "candidates": [],
            "ambiguous": False,
            "confidence": 0.0,
        }

    lags = list(range(lo_t, hi_t + 1))
    ncc_vals = np.zeros(len(lags), dtype=np.float32)
    l1_sims = np.zeros(len(lags), dtype=np.float32)
    for idx, t in enumerate(lags):
        a = norm[:, : wc - t, :]
        b = norm[:, t:, :]
        ncc_vals[idx] = float(np.mean(a * b))
        l1 = float(np.mean(np.abs(a - b)))
        l1_sims[idx] = 1.0 / (1.0 + l1)

    # Локальные максимумы NCC
    raw_peaks: list[dict[str, Any]] = []
    for i in range(1, len(lags) - 1):
        if ncc_vals[i] > ncc_vals[i - 1] and ncc_vals[i] >= ncc_vals[i + 1] and ncc_vals[i] > 0.12:
            sub_idx = _parabolic_peak(ncc_vals, i)
            p_sub = lo_t + sub_idx
            raw_peaks.append({
                "period_px": round(float(p_sub), 2),
                "ncc": round(float(ncc_vals[i]), 4),
                "l1_sim": round(float(l1_sims[i]), 4),
            })

    if not raw_peaks:
        best_i = int(np.argmax(ncc_vals))
        raw_peaks.append({
            "period_px": float(lags[best_i]),
            "ncc": round(float(ncc_vals[best_i]), 4),
            "l1_sim": round(float(l1_sims[best_i]), 4),
        })

    raw_peaks.sort(key=lambda c: (-c["ncc"], c["period_px"]))
    top_candidates = raw_peaks[:8]
    best = top_candidates[0]
    best_p = best["period_px"]
    best_ncc = best["ncc"]

    # Выбор примитивного периода: среди гармоник-делителей (best_p / k) с NCC >= 94% от пика
    # берём наименьший период.
    chosen = best
    for cand in sorted(top_candidates, key=lambda c: c["period_px"]):
        p_c = cand["period_px"]
        if p_c >= best_p * 0.95:
            continue
        ratio = best_p / max(1e-6, p_c)
        nearest_k = round(ratio)
        if nearest_k >= 2 and abs(ratio - nearest_k) <= 0.08 * nearest_k and cand["ncc"] >= best_ncc * 0.94:
            chosen = cand
            break

    # Проверка неоднозначности:
    # 1) Цветовой цикл / кратный период (например 2P заметно сильнее P, но P тоже сильный пик >= 0.70 * best_ncc)
    # 2) Конкурирующие негармонические пики (>= 92% от выбранного)
    ambiguous = False
    ambiguity_reason = None
    for cand in top_candidates:
        if cand is chosen:
            continue
        p_c = cand["period_px"]
        ratio = max(p_c, chosen["period_px"]) / max(1e-6, min(p_c, chosen["period_px"]))
        nearest_k = round(ratio)
        is_harmonic = nearest_k >= 2 and abs(ratio - nearest_k) <= 0.08 * nearest_k
        if is_harmonic:
            # Если более крупная гармоника (напр. 2P) заметно превосходит P (> +0.03 NCC), это цветовой/удвоенный цикл
            if p_c > chosen["period_px"] and cand["ncc"] > chosen["ncc"] + 0.03 and chosen["ncc"] >= cand["ncc"] * 0.70:
                ambiguous = True
                ambiguity_reason = "harmonic_multi_cycle_conflict"
                break
            if p_c < chosen["period_px"] and cand["ncc"] >= chosen["ncc"] * 0.70:
                ambiguous = True
                ambiguity_reason = "half_period_harmonic_conflict"
                break
        elif cand["ncc"] >= chosen["ncc"] * 0.92:
            ambiguous = True
            ambiguity_reason = "competing_non_harmonic_peaks"
            break

    top_candidates = top_candidates[:5]

    med_ncc = float(np.median(ncc_vals))
    contrast = max(0.0, chosen["ncc"] - med_ncc)
    conf = round(float(min(1.0, max(0.0, chosen["ncc"] * 0.65 + contrast * 0.7))), 3)
    repeats = round(wc / max(1e-6, chosen["period_px"]), 2)
    found = bool(chosen["ncc"] >= 0.25 and repeats >= 1.8)

    # Фаза первого повтора и трекинг накопленного сдвига по окнам
    drift_info = measure_windowed_drift(core, chosen["period_px"])
    phase_px = round(float(trim + drift_info["phase_px"]), 2)

    return {
        "found": found,
        "status": "conditional" if found else "undefined",
        "reason": None if found else "low_confidence_or_few_repeats",
        "period_px": chosen["period_px"],
        "fitted_period_px": drift_info["fitted_period_px"],
        "phase_px": phase_px,
        "spread_px": drift_info["spread_px"],
        "last_repeat_drift_px": drift_info["last_repeat_drift_px"],
        "repeats": repeats,
        "tracked_repeats": drift_info["tracked_repeats"],
        "confidence": conf,
        "ambiguous": ambiguous,
        "ambiguity_reason": ambiguity_reason,
        "candidates": top_candidates,
        "trim_px": int(trim),
        "clean_width_px": int(wc),
    }


def measure_windowed_drift(core_bgr: np.ndarray, nominal_period_px: float) -> dict[str, Any]:
    """Измерить фазу по первому окну-привязке и накопленный сдвиг у последнего повтора."""
    hc, wc = core_bgr.shape[:2]
    p_int = max(4, int(round(nominal_period_px)))
    if wc < p_int * 2 + 2:
        return {
            "fitted_period_px": round(float(nominal_period_px), 3),
            "phase_px": 0.0,
            "spread_px": 0.0,
            "last_repeat_drift_px": 0.0,
            "tracked_repeats": 0,
        }

    lab = cv2.cvtColor(core_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Найти начальную фазу по первому окну: сдвиг с минимальной граничной энергией в [0, p_int)
    col_energy = np.mean(np.abs(lab[:, 1:, :] - lab[:, :-1, :]), axis=(0, 2))
    phi0 = 0
    if len(col_energy) >= p_int:
        phi0 = int(np.argmin(col_energy[:p_int]))

    if phi0 + p_int >= wc:
        phi0 = 0

    tmpl = lab[:, phi0 : phi0 + p_int, :]
    tmpl = (tmpl - tmpl.mean(axis=(0, 1), keepdims=True)) / (tmpl.std(axis=(0, 1), keepdims=True) + 1e-5)

    n_pos = wc - p_int + 1
    scores = np.zeros(n_pos, dtype=np.float32)
    for x in range(n_pos):
        patch = lab[:, x : x + p_int, :]
        patch = (patch - patch.mean(axis=(0, 1), keepdims=True)) / (patch.std(axis=(0, 1), keepdims=True) + 1e-5)
        scores[x] = float(np.mean(tmpl * patch))

    peaks_k: list[int] = []
    peaks_x: list[float] = []
    k = 0
    while True:
        exp_x = phi0 + k * nominal_period_px
        if exp_x + p_int > wc:
            break
        lo = max(0, int(round(exp_x - nominal_period_px * 0.35)))
        hi = min(n_pos, int(round(exp_x + nominal_period_px * 0.35)) + 1)
        if hi <= lo:
            break
        rel_idx = int(np.argmax(scores[lo:hi]))
        idx = lo + rel_idx
        x_sub = _parabolic_peak(scores, idx)
        peaks_k.append(k)
        peaks_x.append(x_sub)
        k += 1

    if len(peaks_k) < 2:
        return {
            "fitted_period_px": round(float(nominal_period_px), 3),
            "phase_px": float(phi0),
            "spread_px": 0.0,
            "last_repeat_drift_px": 0.0,
            "tracked_repeats": len(peaks_k),
        }

    ks = np.asarray(peaks_k, dtype=np.float64)
    xs = np.asarray(peaks_x, dtype=np.float64)
    p_fit, phi_fit = np.polyfit(ks, xs, 1)
    residuals = xs - (p_fit * ks + phi_fit)
    last_drift = float(xs[-1] - (xs[0] + nominal_period_px * ks[-1]))
    return {
        "fitted_period_px": round(float(p_fit), 3),
        "phase_px": round(float(phi_fit), 2),
        "spread_px": round(float(np.std(residuals)), 3),
        "last_repeat_drift_px": round(last_drift, 2),
        "tracked_repeats": len(peaks_k),
    }


def estimate_axis_scale(
    side_results: list[dict[str, Any]],
    *,
    cells_per_period: int | float | None = None,
    scheme_id: str | None = None,
    scheme_version: str | None = None,
    conflict_tol_frac: float = 0.05,
) -> dict[str, Any]:
    """Объединить оценки периода по одной оси (top/bot -> X, left/right -> Y) без смешивания осей."""
    valid = [r for r in side_results if r.get("found") and r.get("period_px")]
    if not valid:
        return {
            "status": "undefined",
            "period_px": None,
            "spread_px": None,
            "cells_per_period": cells_per_period,
            "px_per_cell": None,
            "scheme_id": scheme_id,
            "scheme_version": scheme_version,
            "confidence": 0.0,
            "side_conflict": False,
            "sides_used": [],
        }

    periods = np.asarray([float(r.get("fitted_period_px") or r["period_px"]) for r in valid], dtype=np.float64)
    confs = np.asarray([float(r.get("confidence", 0.5)) for r in valid], dtype=np.float64)
    weights = np.maximum(confs, 1e-3)
    p_mean = float(np.sum(periods * weights) / np.sum(weights))
    spread = float(np.max(periods) - np.min(periods)) if len(periods) > 1 else 0.0
    side_conflict = bool(len(periods) > 1 and (spread / max(1e-6, p_mean)) > conflict_tol_frac)

    side_options = []
    for r, p_val in zip(valid, periods):
        opt_px_cell = round(float(p_val) / float(cells_per_period), 4) if (cells_per_period and float(cells_per_period) > 0) else None
        side_options.append({
            "side": r.get("side"),
            "period_px": round(float(p_val), 3),
            "px_per_cell": opt_px_cell,
            "confidence": round(float(r.get("confidence", 0.5)), 3),
        })

    if side_conflict:
        # При конфликте сторон (напр. 10 и 30 px) не усредняем в искусственное среднее (20 px),
        # а возвращаем варианты по сторонам для явного выбора.
        return {
            "status": "conditional",
            "period_px": None,
            "spread_px": round(spread, 3),
            "cells_per_period": int(cells_per_period) if isinstance(cells_per_period, int) else cells_per_period,
            "px_per_cell": None,
            "scheme_id": scheme_id,
            "scheme_version": scheme_version,
            "confidence": round(float(np.mean(confs)), 3),
            "side_conflict": True,
            "sides_used": [r.get("side") for r in valid if r.get("side")],
            "options": side_options,
        }

    px_per_cell = None
    if cells_per_period is not None and float(cells_per_period) > 0:
        px_per_cell = round(p_mean / float(cells_per_period), 4)

    return {
        "status": "conditional",
        "period_px": round(p_mean, 3),
        "spread_px": round(spread, 3),
        "cells_per_period": int(cells_per_period) if isinstance(cells_per_period, int) else cells_per_period,
        "px_per_cell": px_per_cell,
        "scheme_id": scheme_id,
        "scheme_version": scheme_version,
        "confidence": round(float(np.mean(confs)), 3),
        "side_conflict": False,
        "sides_used": [r.get("side") for r in valid if r.get("side")],
        "options": side_options,
    }


def verify_field_scale(
    field_marks: list[dict[str, Any]],
    image_size_px: tuple[int, int],
    sx_px_per_cell: float | None,
    sy_px_per_cell: float | None,
    *,
    tol_frac: float = 0.15,
) -> dict[str, Any]:
    """Независимая проверка масштаба (sx, sy) по подтверждённым мотивам центрального поля.

    Соглашение о системе координат схемы: `scheme_w` и `scheme_h` задаются в исходной
    (неповёрнутой, 0°) системе клеток схемы (`scheme_space="unrotated_0deg"`).
    Поворот на `mark["angle"]` (90° или 270°) выполняется внутри этой функции ровно один раз,
    меняя местами (scheme_w, scheme_h) -> (scheme_h, scheme_w) перед умножением на (sx, sy).
    """
    iw, ih = image_size_px
    if sx_px_per_cell is None or sy_px_per_cell is None or sx_px_per_cell <= 0 or sy_px_per_cell <= 0:
        return {
            "checked": False,
            "reason": "no_px_per_cell_scale",
            "scheme_space": "unrotated_0deg",
            "n_marks": len(field_marks),
            "field_conflict": False,
            "comparisons": [],
        }

    comparisons: list[dict[str, Any]] = []
    err_x_list: list[float] = []
    err_y_list: list[float] = []

    for m in field_marks:
        sw = m.get("scheme_w")
        sh = m.get("scheme_h")
        box = m.get("box")
        if not sw or not sh or not box or len(box) != 4:
            continue
        obs_w = float(box[2]) * iw
        obs_h = float(box[3]) * ih
        if obs_w <= 1.0 or obs_h <= 1.0:
            continue
        angle = float(m.get("angle") or 0.0) % 360.0
        rot_90_270 = abs((angle % 180.0) - 90.0) <= 15.0
        eff_w = int(sh) if rot_90_270 else int(sw)
        eff_h = int(sw) if rot_90_270 else int(sh)
        pred_w = float(eff_w) * float(sx_px_per_cell)
        pred_h = float(eff_h) * float(sy_px_per_cell)
        err_x = (pred_w - obs_w) / obs_w
        err_y = (pred_h - obs_h) / obs_h
        err_x_list.append(abs(err_x))
        err_y_list.append(abs(err_y))
        comparisons.append({
            "mark_id": m.get("id"),
            "scheme_id": m.get("scheme_id") or m.get("scheme"),
            "angle_deg": round(angle, 1),
            "scheme_cells": [int(sw), int(sh)],
            "effective_cells": [eff_w, eff_h],
            "observed_px": [round(obs_w, 1), round(obs_h, 1)],
            "predicted_px": [round(pred_w, 1), round(pred_h, 1)],
            "rel_err_x": round(err_x, 4),
            "rel_err_y": round(err_y, 4),
            "within_tol": bool(abs(err_x) <= tol_frac and abs(err_y) <= tol_frac),
        })

    if not comparisons:
        return {
            "checked": False,
            "reason": "no_valid_field_marks_with_scheme",
            "scheme_space": "unrotated_0deg",
            "n_marks": 0,
            "field_conflict": False,
            "comparisons": [],
        }

    med_err_x = float(np.median(err_x_list))
    med_err_y = float(np.median(err_y_list))
    field_conflict = bool(med_err_x > tol_frac or med_err_y > tol_frac)
    return {
        "checked": True,
        "scheme_space": "unrotated_0deg",
        "n_marks": len(comparisons),
        "median_abs_rel_err_x": round(med_err_x, 4),
        "median_abs_rel_err_y": round(med_err_y, 4),
        "tol_frac": tol_frac,
        "field_conflict": field_conflict,
        "comparisons": comparisons,
    }


def build_scale_contract(
    *,
    rug_id: str,
    rect_version: str,
    image_size_px: tuple[int, int],
    bands: list[dict[str, Any]],
    axis_x: dict[str, Any],
    axis_y: dict[str, Any],
    field_check: dict[str, Any],
    geometric_repeat_cells: list[int] | None = None,
    color_cycle_cells: list[int] | None = None,
    manual_lock: dict[str, Any] | None = None,
    cell_to_knot_confirmed: bool = False,
    physical_size_cm: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Собрать версионированный контракт масштаба T-157/T-165 с сохранением ручной фиксации."""
    locked = bool(manual_lock and manual_lock.get("locked"))
    has_scale = axis_x.get("px_per_cell") is not None and axis_y.get("px_per_cell") is not None
    has_period = axis_x.get("period_px") is not None and axis_y.get("period_px") is not None
    has_conflict = bool(
        axis_x.get("side_conflict")
        or axis_y.get("side_conflict")
        or field_check.get("field_conflict")
    )

    if locked and (has_scale or has_period):
        status = "confirmed"
    elif has_scale or has_period or has_conflict:
        status = "conditional"
    else:
        status = "undefined"

    # Физическая плотность узлов выводится ТОЛЬКО при подтверждённом соответствии клетка<->узел,
    # заданных размерах в см, наличии масштаба и отсутствии нерешённого конфликта сторон/поля.
    physical_density = None
    if cell_to_knot_confirmed and physical_size_cm and has_scale and not has_conflict:
        w_cm, h_cm = physical_size_cm
        iw, ih = image_size_px
        if w_cm > 0 and h_cm > 0 and iw > 0 and ih > 0:
            knots_x = (iw / float(axis_x["px_per_cell"])) / (w_cm / 10.0)
            knots_y = (ih / float(axis_y["px_per_cell"])) / (h_cm / 10.0)
            physical_density = {
                "knots_per_dm_x": round(knots_x, 2),
                "knots_per_dm_y": round(knots_y, 2),
                "knots_per_sq_dm": round(knots_x * knots_y, 1),
            }

    return {
        "version": CONTRACT_VERSION,
        "rug_id": rug_id,
        "rect_version": rect_version,
        "image_size_px": [int(image_size_px[0]), int(image_size_px[1])],
        "status": status,
        "unit": "px_per_cell" if has_scale else ("px_per_period" if has_period else "none"),
        "axes": {"x": axis_x, "y": axis_y},
        "bands": bands,
        "field_check": field_check,
        "cycles": {
            "geometric_repeat_cells": geometric_repeat_cells,
            "color_cycle_cells": color_cycle_cells,
        },
        "manual_lock": manual_lock or {"locked": False, "lock_type": None, "locked_by": None, "locked_at": None},
        "physical_density": physical_density,
    }
