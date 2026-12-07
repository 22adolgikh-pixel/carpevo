"""Prepare local Gold Pool payload zip for Colab T4 `wool_synth -> DINOv3-S` Sim-to-Real benchmark."""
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

    out_zip = ROOT / "eval_out/_wool_dino_payload.zip"
    queries: List[Dict[str, Any]] = []

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(bundle_p, "pixel_schemes_bundle_v2.json")
        zf.write(ROOT / "cps/wool_synth.py", "wool_synth.py")
        zf.write(ROOT / "cps/dyes.json", "dyes.json")
        zf.write(ROOT / "cps/models/scheme_kinship.json", "scheme_kinship.json")

        q_idx = 0
        for area, rid, school, r, ms, img_p in gold_rugs[:50]:
            rgb = np.asarray(Image.open(img_p).convert("RGB"))
            bgr = rgb[:, :, ::-1]
            H, W = rgb.shape[:2]
            rbox = quad_box((r.get("layout") or {}).get("quad"))
            seen_sch = set()

            for m in ms:
                sid = m["scheme"]
                if sid in seen_sch:
                    continue
                seen_sch.add(sid)
                bx, by, bw, bh = m["box"]
                if bw * W < 24 or bh * H < 24:
                    continue
                oval_bgr = crop_oval_bgr(bgr, m["box"], size=112, ctx=0.15)
                oval_rgb = oval_bgr[:, :, ::-1]
                buf = io.BytesIO()
                Image.fromarray(oval_rgb).save(buf, format="PNG")
                fname = f"crops/q{q_idx:03d}.png"
                zf.writestr(fname, buf.getvalue())

                est = selection_knots(r, m["box"], rug_box=rbox)
                if est and est.get("est_w") and est.get("est_h"):
                    ks_fac = [round(float(size_factor(sw, sh, est)), 4) for sw, sh in sch_wh]
                else:
                    ks_fac = [1.0] * len(sch_wh)

                sch = schemes_map[sid]
                motif = (sch.get("motif") or sch.get("az_name") or sch.get("name") or sid).strip().lower()
                queries.append({
                    "q_idx": q_idx,
                    "file": fname,
                    "rid": rid,
                    "school": school,
                    "scheme_id": sid,
                    "motif": motif,
                    "aspect": round((bw * W) / max(bh * H, 1.0), 4),
                    "ks_fac": ks_fac,
                })
                q_idx += 1

        zf.writestr("queries.json", json.dumps(queries, ensure_ascii=False))

    print(f"Prepared {out_zip} ({out_zip.stat().st_size / 1024:.1f} KB) with {len(queries)} Gold Pool queries.")


if __name__ == "__main__":
    main()
