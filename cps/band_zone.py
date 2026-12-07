"""T-058: Automatic zone classification for rug bounding boxes using layout.field and layout.bands."""
from __future__ import annotations

from typing import Any, Dict, Optional

ZONE_LABELS: Dict[str, Dict[str, str]] = {
    "field": {"az": "Orta sahə", "en": "Central field", "ru": "Центральное поле"},
    "ana_hashiye": {"az": "Ana haşiyə", "en": "Main border", "ru": "Главная кайма"},
    "kicik_hashiye": {"az": "Kiçik haşiyə", "en": "Minor border", "ru": "Малая кайма"},
    "medaxil": {"az": "Mədaxil", "en": "Guard stripe", "ru": "Разделительная полоска"},
    "kunc": {"az": "Künc", "en": "Corner spandrel / miter", "ru": "Угол каймы (кюндж)"},
    "border": {"az": "Haşiyə", "en": "Border", "ru": "Кайма"},
    "unknown": {"az": "Naməlum zona", "en": "Unknown zone", "ru": "Неизвестная зона"},
}

_KIND_MAP = {
    "main": "ana_hashiye",
    "ana": "ana_hashiye",
    "minor": "kicik_hashiye",
    "kicik": "kicik_hashiye",
    "stripe": "medaxil",
    "medaxil": "medaxil",
    "end": "kicik_hashiye",
    "border": "border",
}


def _box_center(box: Dict[str, Any]) -> tuple[float, float]:
    if "cx" in box and "cy" in box:
        return float(box["cx"]), float(box["cy"])
    x = float(box.get("x", 0.0))
    y = float(box.get("y", 0.0))
    w = float(box.get("w", 0.0))
    h = float(box.get("h", 0.0))
    return x + w / 2.0, y + h / 2.0


def _field_rect(field: Any) -> Optional[tuple[float, float, float, float]]:
    if isinstance(field, dict):
        if all(k in field for k in ("x", "y", "w", "h")):
            x, y, w, h = float(field["x"]), float(field["y"]), float(field["w"]), float(field["h"])
            return x, y, x + w, y + h
        if all(k in field for k in ("x1", "y1", "x2", "y2")):
            return float(field["x1"]), float(field["y1"]), float(field["x2"]), float(field["y2"])
    if isinstance(field, (list, tuple)) and len(field) == 4:
        pts = [(float(p[0]), float(p[1])) for p in field if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(pts) == 4:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return min(xs), min(ys), max(xs), max(ys)
    return None


def classify_box_zone(box: Dict[str, Any], rug: Dict[str, Any]) -> Dict[str, Any]:
    """Classify a normalized box {x,y,w,h} into field/border/band zone using rug.layout."""
    layout = (rug or {}).get("layout") or {}
    if layout.get("nofield"):
        return {"zone": "field", "label": ZONE_LABELS["field"], "confidence": 0.9, "reason": "nofield"}

    frect = _field_rect(layout.get("field"))
    if not frect:
        return {"zone": "unknown", "label": ZONE_LABELS["unknown"], "confidence": 0.0, "reason": "no_field_layout"}

    fx1, fy1, fx2, fy2 = frect
    cx, cy = _box_center(box)

    if fx1 <= cx <= fx2 and fy1 <= cy <= fy2:
        return {"zone": "field", "label": ZONE_LABELS["field"], "confidence": 0.95, "reason": "inside_field"}

    # Outside field -> check corner miter vs border band depth
    in_x_band = cx < fx1 or cx > fx2
    in_y_band = cy < fy1 or cy > fy2
    if in_x_band and in_y_band:
        return {"zone": "kunc", "label": ZONE_LABELS["kunc"], "confidence": 0.85, "reason": "corner_intersection"}

    # Normalized depth from field edge toward rug edge (0.0 = field edge, 1.0 = outer edge)
    depths = []
    if cx < fx1 and fx1 > 1e-6:
        depths.append((fx1 - cx) / fx1)
    elif cx > fx2 and (1.0 - fx2) > 1e-6:
        depths.append((cx - fx2) / (1.0 - fx2))
    if cy < fy1 and fy1 > 1e-6:
        depths.append((fy1 - cy) / fy1)
    elif cy > fy2 and (1.0 - fy2) > 1e-6:
        depths.append((cy - fy2) / (1.0 - fy2))
    depth = max(depths) if depths else 0.5

    bands = layout.get("bands") or {}
    cuts = sorted(float(c) for c in (bands.get("cuts") or []) if isinstance(c, (int, float)))
    rings = list(bands.get("rings") or [])
    if cuts and rings:
        # cuts partition [0..1] into len(cuts)+1 rings from inner (field) to outer
        idx = 0
        for c in cuts:
            if depth >= c:
                idx += 1
        if idx < len(rings):
            raw_kind = str(rings[idx] or "").strip().lower()
            zone = _KIND_MAP.get(raw_kind, "border")
            return {
                "zone": zone,
                "label": ZONE_LABELS.get(zone, ZONE_LABELS["border"]),
                "confidence": 0.88,
                "depth": round(depth, 4),
                "ring_index": idx,
                "reason": "layout_bands",
            }

    # Heuristic fallback when cuts aren't marked yet: middle 25%-75% of border is usually main border
    zone = "ana_hashiye" if 0.20 <= depth <= 0.80 else "kicik_hashiye"
    return {
        "zone": zone,
        "label": ZONE_LABELS[zone],
        "confidence": 0.65,
        "depth": round(depth, 4),
        "reason": "depth_heuristic",
    }
