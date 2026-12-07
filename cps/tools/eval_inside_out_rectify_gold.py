"""Evaluate Inside-Out Field-Guided Straightening (`cps/inside_out_rectify.py`) on Gold Pool carpets.

Measures:
  1. How many `tb_asym >= 20%` carpets are truncated/cropped (one end border missing `< 3.5%`, opposite `>= 7%`)
     vs wavy/fringed whole carpets.
  2. Symmetry improvement (`lr_score`, `ud_score`) and central-field straightness before vs after
     `straighten_by_field_curves()` on Gold Pool carpets with `curves` from `t043` / `layout.field`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw

from cps.gold_pool import is_gold_row
from cps.inside_out_rectify import straighten_by_field_curves
from cps.rug_to_scheme import detect_symmetry_axes
from cps.wool_synth import rgb_to_lab

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    t0 = time.time()
    cards_dir = ROOT / "eval_out/_frame_retrain/cards/rugs"
    fp_raw = json.loads((ROOT / "eval_out/t043_field_net_gold_preds.json").read_text(encoding="utf-8"))
    fpreds = fp_raw.get("preds") or {}

    imgs_w1 = {p.stem.replace("_rect", ""): p for p in (ROOT / "eval_out/wave1_rect_cache").glob("*.jpg")}
    imgs_t38 = {p.stem.replace("_rect", ""): p for p in (ROOT / "eval_out/_t038_ab/rugs").glob("*.jpg")}
    all_imgs = {**imgs_w1, **imgs_t38}

    # 1. Classify all 643 Gold Pool bordered predictions: truncated vs symmetric vs skewed
    n_total, n_asym, n_trunc = 0, 0, 0
    for rid, rec in fpreds.items():
        if not isinstance(rec, dict) or not rec.get("has_border"):
            continue
        box = rec.get("box") or []
        if len(box) != 4:
            continue
        x0, y0, x1, y1 = [float(v) for v in box]
        ml, mt, mr, mb = x0, y0, 1.0 - x1, 1.0 - y1
        if min(ml, mt, mr, mb) < 0.005:
            continue
        n_total += 1
        tb_asym = abs(mt - mb) / max(0.5 * (mt + mb), 1e-6)
        if tb_asym >= 0.20:
            n_asym += 1
            if min(mt, mb) < 0.04 and max(mt, mb) >= 0.065:
                n_trunc += 1

    # 2. Evaluate Inside-Out straightening on 60 Gold Pool carpets that have human/machine `curves` with actual variation
    # Note: t043_field_net_gold_preds stores box-derived flat curves; human `layout.field.curves` has 24 real wavy stations!
    rows: List[Dict[str, Any]] = []
    tiles = []
    for cf in sorted(cards_dir.glob("*.json")):
        r = json.loads(cf.read_text(encoding="utf-8"))
        if not is_gold_row(r):
            continue
        rid = r["id"]
        if rid not in all_imgs:
            continue
        fld = (r.get("layout") or {}).get("field") or {}
        if not (fld.get("curves") and fld.get("w") and fld.get("h")):
            continue
        rgb = np.asarray(Image.open(all_imgs[rid]).convert("RGB"))
        sym_before = detect_symmetry_axes(rgb_to_lab(rgb))
        warped, meta = straighten_by_field_curves(rgb, fld, strength=0.85)
        if not meta.get("applied"):
            continue
        sym_after = detect_symmetry_axes(rgb_to_lab(warped))
        rows.append({
            "rid": rid,
            "max_shift_px": meta["max_shift_px"],
            "rails": meta["tl_tr_tt_tb"],
            "lr_before": sym_before["lr_score"],
            "lr_after": sym_after["lr_score"],
            "ud_before": sym_before["ud_score"],
            "ud_after": sym_after["ud_score"],
        })
        if len(tiles) < 8 and meta["max_shift_px"] >= 3.0:
            tiles.append((rid, rgb, warped, rows[-1]))
        if len(rows) >= 60:
            break

    if tiles:
        max_w, max_h = 180, 240
        cols = 2
        iw, ih = max_w * 3 + 22, max_h + 32
        nrows = (len(tiles) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * iw + 16, nrows * ih + 42), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), "Inside-Out Field Straightening (True Aspect + Green Rail Guide): [Before] | [After] | [Left Border Zoom: Before/After]", fill=(240, 240, 240))
        for idx, (rid, b_im, a_im, rw) in enumerate(tiles):
            rr, cc = divmod(idx, cols)
            ox, oy = 8 + cc * iw, 36 + rr * ih
            H_im, W_im = b_im.shape[:2]
            sc = min(max_w / W_im, max_h / H_im)
            tw, th = max(24, int(round(W_im * sc))), max(24, int(round(H_im * sc)))
            dx_pad = (max_w - tw) // 2
            dy_pad = (max_h - th) // 2

            # Load target left/right rails if available in meta
            b_pil = Image.fromarray(b_im).resize((tw, th), Image.Resampling.BOX)
            a_pil = Image.fromarray(a_im).resize((tw, th), Image.Resampling.BOX)
            tl, tr, tt, tb = rw["rails"]
            for im_draw in (ImageDraw.Draw(b_pil), ImageDraw.Draw(a_pil)):
                lx = int(round(tl * tw))
                rx = int(round(tr * tw))
                ty = int(round(tt * th))
                by = int(round(tb * th))
                im_draw.line([(lx, ty), (lx, by)], fill=(0, 230, 140), width=1)
                im_draw.line([(rx, ty), (rx, by)], fill=(0, 230, 140), width=1)

            canvas.paste(b_pil, (ox + dx_pad, oy + dy_pad))
            canvas.paste(a_pil, (ox + max_w + 6 + dx_pad, oy + dy_pad))

            # 3rd panel: Zoomed vertical strip around left rail (top half=Before, bottom half=After, or side-by-side)
            lx_px = int(round(tl * W_im))
            sw = max(24, int(round(W_im * 0.14)))
            x0 = max(0, lx_px - sw // 2)
            x1 = min(W_im, x0 + sw)
            strip_b = Image.fromarray(b_im[:, x0:x1]).resize((max_w // 2 - 2, max_h), Image.Resampling.BILINEAR)
            strip_a = Image.fromarray(a_im[:, x0:x1]).resize((max_w // 2 - 2, max_h), Image.Resampling.BILINEAR)
            zx = ox + 2 * max_w + 12
            canvas.paste(strip_b, (zx, oy))
            canvas.paste(strip_a, (zx + max_w // 2 + 2, oy))
            zd = ImageDraw.Draw(canvas)
            zd.line([(zx + (max_w // 2 - 2) // 2, oy), (zx + (max_w // 2 - 2) // 2, oy + max_h)], fill=(0, 230, 140), width=1)
            zd.line([(zx + max_w // 2 + 2 + (max_w // 2 - 2) // 2, oy), (zx + max_w // 2 + 2 + (max_w // 2 - 2) // 2, oy + max_h)], fill=(0, 230, 140), width=1)

            lbl = f"{rid} shift={rw['max_shift_px']}px LR:{rw['lr_before']:.3f}->{rw['lr_after']:.3f}"
            draw.text((ox + 2, oy + max_h + 4), lbl[:68], fill=(210, 230, 210))
        canvas.save(ROOT / "eval_out/gold_inside_out_sheet.jpg", quality=92)

    dt = time.time() - t0
    lr_b = float(np.mean([x["lr_before"] for x in rows])) if rows else 0.0
    lr_a = float(np.mean([x["lr_after"] for x in rows])) if rows else 0.0
    ud_b = float(np.mean([x["ud_before"] for x in rows])) if rows else 0.0
    ud_a = float(np.mean([x["ud_after"] for x in rows])) if rows else 0.0
    wins = sum(1 for x in rows if x["lr_after"] > x["lr_before"] + 0.002)

    lines = [
        "# Отчёт: диагностика обрезков/бахромы и Inside-Out выпрямление (`eval_inside_out_rectify_gold`)",
        "",
        f"- **Время прогона (CPU):** {dt:.1f} с",
        "",
        "## 1. Разделение `Fringe-Guard` (643 ковра Золотого пула с каймой)",
        f"- **Всего с асимметрией торцов ≥ 20%:** **{n_asym}** ({100.0 * n_asym / max(1, n_total):.1f}%)",
        f"- **Из них с обрезанным торцом (`min_tb < 4%` и `max_tb ≥ 6.5%`, скрытый `cropped`):** **{n_trunc}** ({100.0 * n_trunc / max(1, n_asym):.1f}% от асимметричных)",
        f"- **Остальные (бахрома / перекос торца):** **{n_asym - n_trunc}**",
        "",
        f"## 2. Inside-Out выпрямление по кривым внутреннего поля ({len(rows)} ковров Золотого пула)",
        f"- **Визуальный лист:** `eval_out/gold_inside_out_sheet.jpg`",
        "",
        "| Метрика | До Inside-Out | После Inside-Out | Изменение |",
        "|---|---:|---:|---:|",
        f"| **Лево-право симметрия (`lr_score` ↑)** | {lr_b:.4f} | **{lr_a:.4f}** | {lr_a - lr_b:+.4f} |",
        f"| **Верх-низ симметрия (`ud_score` ↑)** | {ud_b:.4f} | **{ud_a:.4f}** | {ud_a - ud_b:+.4f} |",
        f"| **Улучшение симметрии (по коврам)** | — | **{wins}/{len(rows)}** | — |",
    ]
    out_md = ROOT / "eval_out/gold_inside_out_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
