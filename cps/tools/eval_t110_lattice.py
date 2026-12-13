"""T-110: Оценка 2D-решётки поля на dev-наборе бенчмарка T-104."""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import cv2

from cps import field_lattice as FL


def iou(a: List[float], b: List[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return inter / max(1e-8, a[2] * a[3] + b[2] * b[3] - inter)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="cps/tools/bench/gold.json")
    ap.add_argument("--dev", default="cps/tools/bench/dev_set.json")
    ap.add_argument("--img-dir", default="cps/data/rug_rect")
    ap.add_argument("--fallback-img-dir", default="cps/data/rug_img")
    ap.add_argument("--out", default="eval_out/t110_lattice_prior.md")
    args = ap.parse_args()

    gold: Dict[str, Any] = json.load(open(args.gold, encoding="utf-8"))
    dev_ids: List[str] = json.load(open(args.dev, encoding="utf-8"))
    rows = []
    for rid in dev_ids:
        entry = (gold.get("rugs") or gold).get(rid) or {}
        t1 = entry.get("T1") or []
        if not t1:
            continue
        p = os.path.join(args.img_dir, f"{rid}.jpg")
        if not os.path.exists(p):
            p = os.path.join(args.fallback_img_dir, f"{rid}.jpg")
        if not os.path.exists(p):
            continue
        img = cv2.imread(p)
        if img is None:
            continue
        lat = FL.estimate_field_lattice(img)
        if not lat.get("has_lattice"):
            rows.append((rid, False, 0, len(t1), 0.0, 0.0))
            continue
        seed = t1[0]["box"]
        cands = [c["box"] for c in FL.generate_lattice_candidates(seed, lat)]
        gt = [g["box"] for g in t1[1:]]
        hits = sum(1 for g in gt if any(iou(g, c) >= 0.35 for c in cands))
        prec = hits / max(1, len(cands))
        rec = hits / max(1, len(gt))
        rows.append((rid, True, len(cands), len(gt), prec, rec))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    lines = ["# T-110 Lattice Prior Evaluation (dev_set)\n", f"Evaluated carpets: {len(rows)}\n\n"]
    lines.append("| rug_id | has_lattice | cands | gt | precision | recall |\n|---|---|---:|---:|---:|---:|\n")
    for rid, hl, nc, ng, pr, rc in rows:
        lines.append(f"| {rid} | {hl} | {nc} | {ng} | {pr:.3f} | {rc:.3f} |\n")
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Wrote {args.out} ({len(rows)} carpets)")


if __name__ == "__main__":
    main()
