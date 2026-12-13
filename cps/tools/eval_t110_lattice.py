"""T-110: Оценка 2D-решётки поля на dev-наборе бенчмарка T-104."""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from cps import field_lattice as FL


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return inter / max(1e-8, a[2] * a[3] + b[2] * b[3] - inter)


def _map_box_raw_to_rect(box: Sequence[float], quad: Sequence[Sequence[float]]) -> List[float]:
    u = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    q = np.float32(quad)
    hm = cv2.getPerspectiveTransform(q, u)
    x, y, w, h = [float(v) for v in box]
    pts = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).reshape(-1, 1, 2)
    trans = cv2.perspectiveTransform(pts, hm).reshape(-1, 2)
    x0, y0 = np.clip(trans.min(0), 0.0, 1.0)
    x1, y1 = np.clip(trans.max(0), 0.0, 1.0)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def _field_box(card: Optional[Dict[str, Any]]) -> Tuple[float, float, float, float]:
    fb = ((card or {}).get("layout") or {}).get("field") or {}
    if all(k in fb for k in ("x", "y", "w", "h")) and float(fb["w"]) > 0 and float(fb["h"]) > 0:
        return float(fb["x"]), float(fb["y"]), float(fb["w"]), float(fb["h"])
    return 0.15, 0.15, 0.70, 0.70


def _dev_t1_by_rid(gold: Dict[str, Any], dev_ids: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
    by_rid: Dict[str, List[Dict[str, Any]]] = {rid: [] for rid in dev_ids}
    if isinstance(gold.get("T1"), list):
        dev_set = set(dev_ids)
        for item in gold["T1"]:
            rid = item.get("rid")
            if item.get("split") == "dev" and rid in dev_set:
                by_rid[rid].append(item)
        return by_rid
    # Legacy fallback if gold is keyed by rid
    rugs = gold.get("rugs") or gold
    for rid in dev_ids:
        t1 = (rugs.get(rid) or {}).get("T1") or []
        if t1:
            by_rid[rid].append({
                "rid": rid,
                "group": "legacy",
                "exemplar": t1[0]["box"],
                "targets": [g["box"] for g in t1],
                "zones": [g.get("zone") for g in t1],
            })
    return by_rid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="cps/tools/bench/gold.json")
    ap.add_argument("--dev", default="cps/tools/bench/dev_set.json")
    ap.add_argument("--rugs-dir", default="cps/data/rugs")
    ap.add_argument("--img-dir", default="cps/data/rug_rect")
    ap.add_argument("--fallback-img-dir", default="cps/data/rug_img")
    ap.add_argument("--out", default="eval_out/t110_lattice_prior.md")
    args = ap.parse_args()

    gold: Dict[str, Any] = json.load(open(args.gold, encoding="utf-8"))
    dev_raw = json.load(open(args.dev, encoding="utf-8"))
    dev_ids: List[str] = dev_raw if isinstance(dev_raw, list) else [r["rid"] for r in (dev_raw.get("rugs") or []) if r.get("rid")]
    t1_by_rid = _dev_t1_by_rid(gold, dev_ids)

    carpet_rows = []
    group_rows = []
    tot_cands = tot_gt = tot_hits35 = tot_hits50 = 0
    lat_cands = lat_gt = lat_hits35 = lat_hits50 = 0

    for rid in dev_ids:
        rect_p = os.path.join(args.img_dir, f"{rid}.jpg")
        raw_p = os.path.join(args.fallback_img_dir, f"{rid}.jpg")
        use_rect = os.path.exists(rect_p)
        p = rect_p if use_rect else raw_p
        if not os.path.exists(p):
            continue
        img = cv2.imread(p)
        if img is None:
            continue

        card_p = os.path.join(args.rugs_dir, f"{rid}.json")
        card = json.load(open(card_p, encoding="utf-8")) if os.path.exists(card_p) else None
        quad = ((card or {}).get("layout") or {}).get("quad")
        fx, fy, fw, fh = _field_box(card)
        h, w = img.shape[:2]
        x0, y0 = max(0, int(round(fx * w))), max(0, int(round(fy * h)))
        x1, y1 = min(w, int(round((fx + fw) * w))), min(h, int(round((fy + fh) * h)))
        crop = img[y0:y1, x0:x1]

        lat = FL.estimate_field_lattice(crop)
        has_lat = bool(lat.get("has_lattice"))
        groups = t1_by_rid.get(rid) or []
        carpet_rows.append((
            rid,
            "rect" if use_rect else "raw",
            has_lat,
            float(lat.get("score") or 0.0),
            lat.get("v1"),
            lat.get("v2"),
            len(groups),
            lat.get("reason", "ok"),
        ))

        for g in groups:
            ex_raw = g["exemplar"]
            seed = _map_box_raw_to_rect(ex_raw, quad) if (use_rect and quad and len(quad) == 4) else list(ex_raw)
            gt_raw = [b for b in (g.get("targets") or []) if iou(b, ex_raw) < 0.5]
            gt = [
                _map_box_raw_to_rect(b, quad) if (use_rect and quad and len(quad) == 4) else list(b)
                for b in gt_raw
            ]
            cands = (
                [c["box"] for c in FL.generate_lattice_candidates(seed, lat, field_box=(fx, fy, fw, fh))]
                if has_lat
                else []
            )
            hits35 = sum(1 for t in gt if any(iou(t, c) >= 0.35 for c in cands))
            hits50 = sum(1 for t in gt if any(iou(t, c) >= 0.50 for c in cands))
            prec35 = hits35 / max(1, len(cands)) if cands else 0.0
            rec35 = hits35 / max(1, len(gt)) if gt else 0.0
            tot_cands += len(cands)
            tot_gt += len(gt)
            tot_hits35 += hits35
            tot_hits50 += hits50
            if has_lat:
                lat_cands += len(cands)
                lat_gt += len(gt)
                lat_hits35 += hits35
                lat_hits50 += hits50
            zone = (g.get("zones") or [""])[0] or ""
            group_rows.append((rid, g.get("group", ""), zone, has_lat, len(cands), len(gt), hits35, prec35, rec35, hits50))

    p35 = tot_hits35 / max(1, tot_cands)
    r35 = tot_hits35 / max(1, tot_gt)
    f35 = 2 * p35 * r35 / max(1e-8, p35 + r35) if (p35 + r35) > 0 else 0.0
    p50 = tot_hits50 / max(1, tot_cands)
    r50 = tot_hits50 / max(1, tot_gt)
    f50 = 2 * p50 * r50 / max(1e-8, p50 + r50) if (p50 + r50) > 0 else 0.0

    lp35 = lat_hits35 / max(1, lat_cands)
    lr35 = lat_hits35 / max(1, lat_gt)
    lf35 = 2 * lp35 * lr35 / max(1e-8, lp35 + lr35) if (lp35 + lr35) > 0 else 0.0

    n_lat = sum(1 for r in carpet_rows if r[2])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    lines = [
        "# T-110 Lattice Prior Evaluation (dev_set)\n\n",
        f"- Dev carpets evaluated: `{len(carpet_rows)}` (`has_lattice=True` on `{n_lat}/{len(carpet_rows)}`)\n",
        f"- T1 dev groups evaluated: `{len(group_rows)}` (total non-exemplar targets: `{tot_gt}`)\n",
        f"- All T1 dev groups @ IoU>=0.35: Precision `{p35:.3f}` · Recall `{r35:.3f}` · F1 `{f35:.3f}` (`{tot_hits35}/{tot_gt}` hits, `{tot_cands}` cands)\n",
        f"- All T1 dev groups @ IoU>=0.50: Precision `{p50:.3f}` · Recall `{r50:.3f}` · F1 `{f50:.3f}` (`{tot_hits50}/{tot_gt}` hits)\n",
        f"- Repeating-lattice subset only @ IoU>=0.35: Precision `{lp35:.3f}` · Recall `{lr35:.3f}` · F1 `{lf35:.3f}` (`{lat_hits35}/{lat_gt}` hits, `{lat_cands}` cands)\n\n",
        "## Per-Carpet Lattice Detection (`dev_set`)\n\n",
        "| rug_id | img | has_lattice | score | v1 | v2 | T1_groups | reason |\n|---|---|---|---:|---|---|---:|---|\n",
    ]
    for rid, kind, hl, sc, v1, v2, ng, reason in carpet_rows:
        lines.append(f"| {rid} | {kind} | {hl} | {sc:.3f} | {v1 or '—'} | {v2 or '—'} | {ng} | {reason} |\n")
    lines.append("\n## Per-Group T1 Candidates (`dev_set`)\n\n")
    lines.append("| rug_id | group | zone | has_lattice | cands | gt | hits@0.35 | prec@0.35 | rec@0.35 | hits@0.50 |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|\n")
    for rid, grp, zone, hl, nc, ng, h35, pr, rc, h50 in group_rows:
        lines.append(f"| {rid} | {grp} | {zone} | {hl} | {nc} | {ng} | {h35} | {pr:.3f} | {rc:.3f} | {h50} |\n")

    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Wrote {args.out}: carpets={len(carpet_rows)} (has_lattice={n_lat}), groups={len(group_rows)}, F1@0.35={f35:.3f}, F1@0.50={f50:.3f}")


if __name__ == "__main__":
    main()
