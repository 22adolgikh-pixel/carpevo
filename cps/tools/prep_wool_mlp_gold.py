"""Prepare full training + 5-fold GroupKFold evaluation payload for Colab T4 MLP InfoNCE Projector.

Includes:
  - All confirmed `(rug, scheme)` marks across all local rugs with images (~140 rugs, ~2,400 crops)
  - Marks the exact 76 Gold Pool evaluation pairs (`is_eval_76=True`) from `eval_pattern_search_gold.py`
    so every fold evaluates out-of-sample (strictly disjoint `rid` between train and test!) on the
    exact same 76 Gold Pool queries as `A0..B3`.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from cps.elem_suggest_v2 import crop_oval_bgr
from cps.gold_pool import is_gold_mark_box, is_gold_row
from cps.knot_scale import quad_box, selection_knots, size_factor

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    bundle_p = ROOT / "cps/pixel_schemes_bundle_v2.json"
    bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
    items = bundle["items"]
    schemes_map = {it["id"]: it for it in items}
    sch_wh = [(max(1, int(it.get("w") or 1)), max(1, int(it.get("h") or 1))) for it in items]

    cards_dir = ROOT / "eval_out/_frame_retrain/cards/rugs"
    imgs_t38 = {p.stem.replace("_rect", ""): p for p in (ROOT / "eval_out/_t038_ab/rugs").glob("*.jpg")}
    imgs_w1 = {p.stem.replace("_rect", ""): p for p in (ROOT / "eval_out/wave1_rect_cache").glob("*.jpg")}
    all_imgs = {**imgs_w1, **imgs_t38}  # prefer high-res t38

    # Identify exact 41 Gold Pool eval rugs (first 50 sorted by area with confirmed marks in t38)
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
        gold_rugs.append((int(r.get("w") or 0) * int(r.get("h") or 0), rid))
    gold_rugs.sort(key=lambda x: -x[0])
    eval_rids = {rid for _, rid in gold_rugs[:50]}

    out_zip = ROOT / "eval_out/_wool_mlp_payload.zip"
    records: List[Dict[str, Any]] = []
    eval_76_keys = set()

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(bundle_p, "pixel_schemes_bundle_v2.json")
        zf.write(ROOT / "cps/wool_synth.py", "wool_synth.py")
        zf.write(ROOT / "cps/dyes.json", "dyes.json")
        zf.write(ROOT / "cps/models/scheme_kinship.json", "scheme_kinship.json")

        idx = 0
        for cf in sorted(cards_dir.glob("*.json")):
            r = json.loads(cf.read_text(encoding="utf-8"))
            rid = r["id"]
            if rid not in all_imgs:
                continue
            ms = [
                m for m in (r.get("marks") or [])
                if isinstance(m, dict)
                and m.get("scheme") in schemes_map
                and m.get("status") == "confirmed"
                and m.get("box")
                and len(m["box"]) == 4
            ]
            if not ms:
                continue

            rgb = np.asarray(Image.open(all_imgs[rid]).convert("RGB"))
            bgr = rgb[:, :, ::-1]
            H, W = rgb.shape[:2]
            rbox = quad_box((r.get("layout") or {}).get("quad"))
            seen_eval_sch = set()

            for m in ms:
                sid = m["scheme"]
                bx, by, bw, bh = m["box"]
                if bw * W < 20 or bh * H < 20:
                    continue

                is_eval = False
                if rid in eval_rids and is_gold_mark_box(r, m["box"], min_crop_px=48) and sid not in seen_eval_sch:
                    seen_eval_sch.add(sid)
                    is_eval = True
                    eval_76_keys.add((rid, sid))

                oval_bgr = crop_oval_bgr(bgr, m["box"], size=112, ctx=0.15)
                oval_rgb = oval_bgr[:, :, ::-1]
                buf = io.BytesIO()
                Image.fromarray(oval_rgb).save(buf, format="PNG")
                fname = f"crops/c{idx:04d}.png"
                zf.writestr(fname, buf.getvalue())

                ks_fac = None
                if is_eval:
                    est = selection_knots(r, m["box"], rug_box=rbox)
                    if est and est.get("est_w") and est.get("est_h"):
                        ks_fac = [round(float(size_factor(sw, sh, est)), 4) for sw, sh in sch_wh]
                    else:
                        ks_fac = [1.0] * len(sch_wh)

                sch = schemes_map[sid]
                motif = (sch.get("motif") or sch.get("az_name") or sch.get("name") or sid).strip().lower()
                records.append({
                    "idx": idx,
                    "file": fname,
                    "rid": rid,
                    "scheme_id": sid,
                    "motif": motif,
                    "aspect": round((bw * W) / max(bh * H, 1.0), 4),
                    "is_eval_76": is_eval,
                    "ks_fac": ks_fac,
                })
                idx += 1

        zf.writestr("records.json", json.dumps(records, ensure_ascii=False))

    n_eval = sum(1 for x in records if x["is_eval_76"])
    n_rugs = len({x["rid"] for x in records})
    print(f"Prepared {out_zip} ({out_zip.stat().st_size / (1024 * 1024):.1f} MB): {len(records)} marks across {n_rugs} rugs ({n_eval} Gold eval queries).")


if __name__ == "__main__":
    main()
