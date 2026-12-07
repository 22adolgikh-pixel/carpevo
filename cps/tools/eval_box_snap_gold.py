"""Gold Pool evaluation of post-confirmation box snapping (`refine_box_with_scheme`) + v2 recoloring.

Generates:
  - `eval_out/gold_box_snap_report.md`
  - `eval_out/gold_scheme_fit_snapped_sheet.jpg` (4-panel: [Raw Crop] | [v2 Raw] | [Snapped Crop] | [v2 Snapped])
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw

from cps.gold_pool import is_gold_mark_box, is_gold_row
from cps.scheme_fit import (
    _hex_to_rgb,
    extract_carpet_palette,
    fit_scheme_to_crop,
    parse_scheme_matrix,
    refine_box_with_scheme,
)

ROOT = Path(__file__).resolve().parents[2]


def render_scheme_rgb(fitted_scheme: Dict[str, Any], out_size: tuple[int, int]) -> np.ndarray:
    mat = parse_scheme_matrix(fitted_scheme)
    pal = fitted_scheme.get("palette") or ["#ffffff", "#1a1a1a"]
    h, w = mat.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(len(pal)):
        img[mat == c] = _hex_to_rgb(pal[c])
    return np.asarray(Image.fromarray(img).resize(out_size, Image.Resampling.NEAREST))


def main() -> None:
    t0 = time.time()
    bundle = json.loads((ROOT / "cps/pixel_schemes_bundle_v2.json").read_text(encoding="utf-8"))
    schemes_map = {it["id"]: it for it in bundle["items"]}
    cards_dir = ROOT / "eval_out/_frame_retrain/cards/rugs"
    imgs_t38 = {p.stem.replace("_rect", ""): p for p in (ROOT / "eval_out/_t038_ab/rugs").glob("*.jpg")}

    gold_rugs = []
    for cf in cards_dir.glob("*.json"):
        r = json.loads(cf.read_text(encoding="utf-8"))
        if not is_gold_row(r):
            continue
        rid = r["id"]
        if rid not in imgs_t38:
            continue
        school = (r.get("school") or r.get("type") or r.get("group") or "").strip()
        if not school:
            continue
        ms = [
            m for m in (r.get("marks") or [])
            if isinstance(m, dict)
            and m.get("scheme") in schemes_map
            and m.get("status") == "confirmed"
            and is_gold_mark_box(r, m.get("box"), min_crop_px=48)
        ]
        if not ms:
            continue
        area = int(r.get("w") or 0) * int(r.get("h") or 0)
        gold_rugs.append((area, rid, school, r, ms, imgs_t38[rid]))

    gold_rugs.sort(key=lambda x: -x[0])

    rows: List[Dict[str, Any]] = []
    tiles = []

    for area, rid, school, r, ms, img_p in gold_rugs[:50]:
        rgb = np.asarray(Image.open(img_p).convert("RGB"))
        H, W = rgb.shape[:2]
        pal = extract_carpet_palette(rgb, k_max=7)
        seen_sch = set()
        for m in ms:
            sid = m["scheme"]
            if sid in seen_sch:
                continue
            seen_sch.add(sid)
            bx, by, bw, bh = m["box"]
            x0, y0 = max(0, int(bx * W)), max(0, int(by * H))
            x1, y1 = min(W, int((bx + bw) * W)), min(H, int((by + bh) * H))
            if x1 - x0 < 24 or y1 - y0 < 24:
                continue
            raw_crop = rgb[y0:y1, x0:x1]
            sch = schemes_map[sid]

            res_raw = fit_scheme_to_crop(raw_crop, sch, allow_mirror=True, carpet_palette=pal)
            snap = refine_box_with_scheme(rgb, m["box"], sch, pad_frac=0.25, carpet_palette=pal)
            rb = snap["refined_box"]
            sx0, sy0 = max(0, int(round(rb[0] * W))), max(0, int(round(rb[1] * H)))
            sx1, sy1 = min(W, int(round((rb[0] + rb[2]) * W))), min(H, int(round((rb[1] + rb[3]) * H)))
            snap_crop = rgb[sy0:sy1, sx0:sx1]
            res_snap = snap["fit"]

            # Center shift in fraction of box size
            dcx = abs((rb[0] + rb[2] / 2) - (bx + bw / 2)) / max(bw, 1e-4)
            dcy = abs((rb[1] + rb[3] / 2) - (by + bh / 2)) / max(bh, 1e-4)
            row = {
                "rid": rid,
                "school": school,
                "sid": sid,
                "machine": str(m.get("machine")),
                "r2_raw": res_raw["fit_score"],
                "r2_snap": res_snap["fit_score"],
                "edge_raw": res_raw["edge_corr"],
                "edge_snap": res_snap["edge_corr"],
                "shift_pct": round(100.0 * math.hypot(dcx, dcy), 1),
            }
            rows.append(row)

            if len(tiles) < 24:
                tiles.append((rid, school, sid, raw_crop, res_raw["fitted_scheme"], snap_crop, res_snap["fitted_scheme"], row))

    # Build 4-panel contact sheet: [Raw Crop] | [v2 Raw] | [Snapped Crop] | [v2 Snapped]
    if tiles:
        tw, th = 112, 112
        cols = 2
        item_w = tw * 4 + 20
        item_h = th + 28
        n_rows = math.ceil(len(tiles) / cols)
        canvas = Image.new("RGB", (cols * item_w + 16, n_rows * item_h + 40), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), "Gold Pool Post-Confirmation Box Snap: [Raw Crop] | [v2 Raw] | [Snapped Crop] | [v2 Snapped]", fill=(240, 240, 240))
        for idx, (rid, school, sid, rc, fs_r, sc, fs_s, rw) in enumerate(tiles):
            rr, cc = divmod(idx, cols)
            ox = 8 + cc * item_w
            oy = 36 + rr * item_h
            canvas.paste(Image.fromarray(rc).resize((tw, th), Image.Resampling.BOX), (ox, oy))
            canvas.paste(Image.fromarray(render_scheme_rgb(fs_r, (tw, th))), (ox + tw + 2, oy))
            canvas.paste(Image.fromarray(sc).resize((tw, th), Image.Resampling.BOX), (ox + 2 * tw + 8, oy))
            canvas.paste(Image.fromarray(render_scheme_rgb(fs_s, (tw, th))), (ox + 3 * tw + 10, oy))
            lbl = f"{rid} ({school}) {sid} m={rw['machine']} | R2:{rw['r2_raw']:.2f}->{rw['r2_snap']:.2f} edge:{rw['edge_raw']:.2f}->{rw['edge_snap']:.2f}"
            draw.text((ox + 2, oy + th + 4), lbl[:76], fill=(210, 230, 210))
        canvas.save(ROOT / "eval_out/gold_scheme_fit_snapped_sheet.jpg", quality=92)

    dt = time.time() - t0
    r2_r = float(np.mean([x["r2_raw"] for x in rows]))
    r2_s = float(np.mean([x["r2_snap"] for x in rows]))
    e_r = float(np.mean([x["edge_raw"] for x in rows]))
    e_s = float(np.mean([x["edge_snap"] for x in rows]))
    wins = sum(1 for x in rows if x["r2_snap"] > x["r2_raw"] + 0.005)
    mach_rows = [x for x in rows if x["machine"] not in ("0", "None", "")]
    mr2_r = float(np.mean([x["r2_raw"] for x in mach_rows])) if mach_rows else 0.0
    mr2_s = float(np.mean([x["r2_snap"] for x in mach_rows])) if mach_rows else 0.0
    me_r = float(np.mean([x["edge_raw"] for x in mach_rows])) if mach_rows else 0.0
    me_s = float(np.mean([x["edge_snap"] for x in mach_rows])) if mach_rows else 0.0

    lines = [
        "# Отчёт: автодоводка рамок после подтверждения узора (`refine_box_with_scheme`)",
        "",
        f"- **Выборка:** {len(rows)} уникальных пар на 41 крупнейшем атрибутированном ковре Золотого пула (время CPU: {dt:.1f} с)",
        "- **Визуальный лист:** `eval_out/gold_scheme_fit_snapped_sheet.jpg`",
        "",
        "| Срез / Метрика | До доводки (исх. рамка) | После `refine_box_with_scheme` | Прирост |",
        "|---|---:|---:|---:|",
        f"| **Все пары ({len(rows)}): Lab ANOVA $R^2$ ↑** | {r2_r:.4f} | **{r2_s:.4f}** | +{r2_s - r2_r:.4f} |",
        f"| **Все пары ({len(rows)}): Edge corr ↑** | {e_r:.4f} | **{e_s:.4f}** | +{e_s - e_r:.4f} |",
        f"| **Машинные рамки ({len(mach_rows)}): Lab ANOVA $R^2$ ↑** | {mr2_r:.4f} | **{mr2_s:.4f}** | +{mr2_s - mr2_r:.4f} |",
        f"| **Машинные рамки ({len(mach_rows)}): Edge corr ↑** | {me_r:.4f} | **{me_s:.4f}** | +{me_s - me_r:.4f} |",
        f"| **Улучшено рамок по $R^2$** | — | **{wins}/{len(rows)}** ({100.0 * wins / max(1, len(rows)):.1f}%) | — |",
    ]
    out_md = ROOT / "eval_out/gold_box_snap_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
