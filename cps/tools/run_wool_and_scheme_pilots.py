#!/usr/bin/env python3
"""Run Pilot 1 (Kerimov -> Wool Bridge & Mutation Diff) and Pilot 2 (Photo -> Whole-Carpet 3.5K Render)."""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.rug_to_scheme import reconstruct_rug_from_photo
from cps.wool_synth import (
    colorize_bw_scheme,
    render_clean_chart,
    render_mutation_diff,
    render_wool_pile,
    resize_array,
    rows_to_matrix,
)

OUT_DIR = REPO_ROOT / "eval_out" / "wool_pilot"


def _save_jpg(rgb: np.ndarray, path: Path, quality: int = 94) -> None:
    Image.fromarray(rgb).save(path, format="JPEG", quality=quality)


def _pad_and_label(img: np.ndarray, target_h: int, title: str, nearest: bool = False) -> np.ndarray:
    h, w = img.shape[:2]
    scale = target_h / float(h)
    nw = max(1, int(round(w * scale)))
    mode = "nearest" if nearest else ("box" if scale < 1.0 else "bicubic")
    resized = resize_array(img, nw, target_h, mode=mode)

    banner_h = 42
    canvas = Image.new("RGB", (nw, target_h + banner_h), (24, 25, 29))
    canvas.paste(Image.fromarray(resized), (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    except Exception:
        font = ImageFont.load_default()
    draw.text((12, 11), title, fill=(242, 238, 226), font=font)
    return np.asarray(canvas, dtype=np.uint8)


def _hstack_panels(panels: List[np.ndarray], gap: int = 14) -> np.ndarray:
    h = panels[0].shape[0]
    sep = np.full((h, gap, 3), (24, 25, 29), dtype=np.uint8)
    pieces: List[np.ndarray] = []
    for i, p in enumerate(panels):
        if i > 0:
            pieces.append(sep)
        pieces.append(p)
    return np.concatenate(pieces, axis=1)


def find_best_mutation_pair(
    schemes: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, Dict[str, float]]:
    candidates = [
        s
        for s in schemes
        if s.get("id")
        and s.get("rows")
        and 32 <= int(s.get("w", 0)) <= 75
        and 30 <= int(s.get("h", 0)) <= 75
        and (s.get("name") or "").strip()
    ][:150]

    mats = [(s, rows_to_matrix(s["rows"], s["w"], s["h"])) for s in candidates]
    best = None
    best_score = -1.0

    for i in range(len(mats)):
        sa, ma = mats[i]
        na = (sa.get("name") or "").strip().lower()
        for j in range(i + 1, len(mats)):
            sb, mb = mats[j]
            nb = (sb.get("name") or "").strip().lower()
            if abs(ma.shape[0] - mb.shape[0]) > 14 or abs(ma.shape[1] - mb.shape[1]) > 14:
                continue
            _, stats = render_mutation_diff(ma, mb, cell_px=4)
            iou = stats["iou_silhouette"]
            if 0.48 <= iou <= 0.78 and stats["added_in_b"] >= 45 and stats["lost_from_a"] >= 45:
                sc = iou + (0.08 if na != nb else 0.0)
                if sc > best_score:
                    best_score = sc
                    best = (sa, sb, ma, mb)

    assert best is not None, "Could not find suitable mutation pair"
    sa, sb, ma, mb = best
    diff_img, stats = render_mutation_diff(ma, mb, cell_px=10)
    return sa, sb, diff_img, stats


def run_pilot1_kerimov(schemes: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_id = {s["id"]: s for s in schemes if s.get("id") and s.get("rows")}

    # 1A. Color scheme -> High-res Wool (New Loom vs Antique Patina)
    sc_col = by_id["t166_f03"]  # Sumaxgulu 69x65
    mat_col = rows_to_matrix(sc_col["rows"], sc_col["w"], sc_col["h"])
    pal_col = sc_col["palette"]
    chart_col = render_clean_chart(mat_col, pal_col, cell_px=12)
    wool_col_fresh = render_wool_pile(mat_col, pal_col, px_per_knot=16, abrash_strength=0.42, pile_plush=0.72, age=0.05)
    wool_col_aged = render_wool_pile(mat_col, pal_col, px_per_knot=16, abrash_strength=0.52, pile_plush=0.60, age=0.60)

    board_1a = _hstack_panels(
        [
            _pad_and_label(chart_col, 720, f"Kerimov {sc_col['id']} ({sc_col['w']}x{sc_col['h']} knots)"),
            _pad_and_label(wool_col_fresh, 720, "2.5D Wool Render (New Loom, age=0.05)"),
            _pad_and_label(wool_col_aged, 720, "Time-Machine Patina & Wear (age=0.60)"),
        ]
    )
    _save_jpg(board_1a, OUT_DIR / "pilot1_color_scheme_wool.jpg")

    # 1B. B/W 3-tone scheme -> Symmetric Polychrome Wool Bridge
    sc_bw = by_id["t03_f01"]  # Kilimgulu 89x57
    mat_bw = rows_to_matrix(sc_bw["rows"], sc_bw["w"], sc_bw["h"])
    chart_bw = render_clean_chart(mat_bw, sc_bw["palette"], cell_px=10)
    mat_poly1, pal_poly1 = colorize_bw_scheme(mat_bw, palette_name="guba_indigo", seed=7)
    wool_poly1 = render_wool_pile(mat_poly1, pal_poly1, px_per_knot=15, abrash_strength=0.45, pile_plush=0.70, age=0.10)
    mat_poly2, pal_poly2 = colorize_bw_scheme(mat_bw, palette_name="gazakh_madder", seed=19)
    wool_poly2 = render_wool_pile(mat_poly2, pal_poly2, px_per_knot=15, abrash_strength=0.45, pile_plush=0.70, age=0.10)

    board_1b = _hstack_panels(
        [
            _pad_and_label(chart_bw, 560, f"B/W Kerimov {sc_bw['id']} ({sc_bw['w']}x{sc_bw['h']})"),
            _pad_and_label(wool_poly1, 560, "Polychrome Wool Bridge: Guba Indigo"),
            _pad_and_label(wool_poly2, 560, "Polychrome Wool Bridge: Gazakh Madder"),
        ]
    )
    _save_jpg(board_1b, OUT_DIR / "pilot1_bw_to_wool_bridge.jpg")

    # 1C. Knot-by-knot Mutation Diff
    sa, sb, diff_img, mut_stats = find_best_mutation_pair(schemes)
    ma = rows_to_matrix(sa["rows"], sa["w"], sa["h"])
    mb = rows_to_matrix(sb["rows"], sb["w"], sb["h"])
    ca = render_clean_chart(ma, sa["palette"], cell_px=10)
    cb = render_clean_chart(mb, sb["palette"], cell_px=10)
    board_1c = _hstack_panels(
        [
            _pad_and_label(ca, 560, f"Motif A: {sa['id']} ({sa.get('name','')})"),
            _pad_and_label(cb, 560, f"Motif B: {sb['id']} ({sb.get('name','')})"),
            _pad_and_label(diff_img, 560, f"Mutation Diff (IoU={mut_stats['iou_silhouette']:.2f}: blue=-A, red=+B)"),
        ]
    )
    _save_jpg(board_1c, OUT_DIR / "pilot1_mutation_diff.jpg")

    return {
        "color_scheme": {"id": sc_col["id"], "knots": [sc_col["w"], sc_col["h"]], "render_px": [wool_col_fresh.shape[1], wool_col_fresh.shape[0]]},
        "bw_bridge": {"id": sc_bw["id"], "knots": [sc_bw["w"], sc_bw["h"]], "render_px": [wool_poly1.shape[1], wool_poly1.shape[0]]},
        "mutation_pair": {"a": sa["id"], "a_name": sa.get("name"), "b": sb["id"], "b_name": sb.get("name"), **mut_stats},
    }


def run_pilot2_whole_rug(rug_id: str, knots_short: int = 220, n_colors: int = 8, px_per_knot: int = 14) -> Dict[str, Any]:
    t0 = time.monotonic()
    img_path = REPO_ROOT / "eval_out" / "wave1_rect_cache" / f"{rug_id}.jpg"
    res = reconstruct_rug_from_photo(
        img_path,
        knots_short_side=knots_short,
        n_colors=n_colors,
        px_per_knot=px_per_knot,
    )
    dt = round(time.monotonic() - t0, 2)

    orig = res["orig_rgb"]
    chart = res["chart_rgb"]
    fresh = res["wool_fresh_rgb"]
    aged = res["wool_antique_rgb"]
    sj = res["scheme_json"]

    (OUT_DIR / f"{rug_id}_scheme.json").write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    _save_jpg(fresh, OUT_DIR / f"{rug_id}_wool_4k_fresh.jpg", quality=93)

    overview = _hstack_panels(
        [
            _pad_and_label(orig, 900, f"1. Input Photo ({orig.shape[1]}x{orig.shape[0]} px)"),
            _pad_and_label(chart, 900, f"2. Knot Scheme ({sj['w']}x{sj['h']} = {sj['total_knots']:,} knots)"),
            _pad_and_label(fresh, 900, f"3. 3.5K Wool: New Loom ({fresh.shape[1]}x{fresh.shape[0]} px)"),
            _pad_and_label(aged, 900, "4. 3.5K Wool: Antique Patina"),
        ]
    )
    _save_jpg(overview, OUT_DIR / f"pilot2_{rug_id}_overview.jpg", quality=93)

    fh, fw = fresh.shape[:2]
    oh, ow = orig.shape[:2]
    ch, cw = chart.shape[:2]

    rx0, rx1, ry0, ry1 = 0.12, 0.44, 0.22, 0.50
    crop_orig = orig[int(oh * ry0) : int(oh * ry1), int(ow * rx0) : int(ow * rx1)]
    crop_chart = chart[int(ch * ry0) : int(ch * ry1), int(cw * rx0) : int(cw * rx1)]
    crop_fresh = fresh[int(fh * ry0) : int(fh * ry1), int(fw * rx0) : int(fw * rx1)]

    macro = _hstack_panels(
        [
            _pad_and_label(crop_orig, 680, "Macro: Original Photo (4x zoom)", nearest=False),
            _pad_and_label(crop_chart, 680, "Macro: Extracted Knot Matrix", nearest=True),
            _pad_and_label(crop_fresh, 680, "Macro 1:1: Synthesized Ghiordes Knots + Abrash"),
        ]
    )
    _save_jpg(macro, OUT_DIR / f"pilot2_{rug_id}_macro.jpg", quality=95)

    if sj["healed_area_pct"] >= 0.3:
        bx0, bx1, by0, by1 = 0.02, 0.48, 0.66, 0.98
        c_orig = orig[int(oh * by0) : int(oh * by1), int(ow * bx0) : int(ow * bx1)]
        c_chart = chart[int(ch * by0) : int(ch * by1), int(cw * bx0) : int(cw * bx1)]
        c_fresh = fresh[int(fh * by0) : int(fh * by1), int(fw * bx0) : int(fw * bx1)]
        heal_board = _hstack_panels(
            [
                _pad_and_label(c_orig, 620, "Damaged Corner (exposed warps & tear)"),
                _pad_and_label(c_chart, 620, f"Symmetry Self-Healed Matrix ({sj['healed_area_pct']}% healed)", nearest=True),
                _pad_and_label(c_fresh, 620, "Restored High-Res Wool Pile"),
            ]
        )
        _save_jpg(heal_board, OUT_DIR / f"pilot2_{rug_id}_self_healing.jpg", quality=94)

    return {
        "rug_id": rug_id,
        "elapsed_s": dt,
        "input_px": [orig.shape[1], orig.shape[0]],
        "knots": [sj["w"], sj["h"]],
        "total_knots": sj["total_knots"],
        "output_px": [fresh.shape[1], fresh.shape[0]],
        "palette": sj["palette"],
        "palette_names": sj["palette_names"],
        "symmetry": sj["symmetry"],
        "healed_area_pct": sj["healed_area_pct"],
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(REPO_ROOT / "site" / "proto" / "inputs" / "schemes_db_full.json.gz", "rt", encoding="utf-8") as f:
        schemes = json.load(f)

    print("Running Pilot 1 (Kerimov -> Wool Bridge & Mutation Diff)...", flush=True)
    p1 = run_pilot1_kerimov(schemes)
    print("  Pilot 1 done:", json.dumps(p1, ensure_ascii=False), flush=True)

    p2 = []
    for rid in ("azr_kuba_konagkend43", "azcm_114"):
        print(f"Running Pilot 2 on {rid}...", flush=True)
        r2 = run_pilot2_whole_rug(rid, knots_short=260, n_colors=10, px_per_knot=14)
        print("  Pilot 2 done:", json.dumps(r2, ensure_ascii=False), flush=True)
        p2.append(r2)

    summary = {"pilot1_kerimov": p1, "pilot2_whole_rugs": p2}
    (OUT_DIR / "pilot_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"All outputs saved to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
