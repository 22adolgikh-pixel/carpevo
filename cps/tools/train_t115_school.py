"""T-115: Train & evaluate structural school classifier (T6) excluding benchmark/leak carpets."""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter
from typing import Any, Dict, List

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from cps import school_struct as SS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rugs-dir", default="cps/data/rugs")
    ap.add_argument("--img-dir", default="cps/data/rug_img")
    ap.add_argument("--gold", default="cps/tools/bench/gold.json")
    ap.add_argument("--leak", default="cps/tools/bench/leak_exclude.json")
    ap.add_argument("--model-out", default="cps/models/school_struct_v1.json")
    ap.add_argument("--report-out", default="eval_out/t115_school.md")
    args = ap.parse_args()

    exclude = set(json.load(open(args.leak, encoding="utf-8")).get("exclude", [])) if os.path.exists(args.leak) else set()
    gold = json.load(open(args.gold, encoding="utf-8"))
    t6 = [g for g in (gold.get("T6") or []) if g.get("split") == "test"]
    target_schools = set(SS.SCHOOLS_MAIN)

    train_rugs: List[Dict[str, Any]] = []
    motif_counts: Counter = Counter()
    for fp in sorted(glob.glob(os.path.join(args.rugs_dir, "*.json"))):
        r = json.load(open(fp, encoding="utf-8"))
        rid = r.get("id") or os.path.splitext(os.path.basename(fp))[0]
        sch = r.get("school") or ""
        if rid in exclude or sch not in target_schools:
            continue
        train_rugs.append(r)
        for m in r.get("marks") or []:
            if m.get("motif"):
                motif_counts[m["motif"]] += 1

    vocab = [k for k, _ in motif_counts.most_common(64)]
    X_tr, y_tr = [], []
    for r in train_rugs:
        ip = os.path.join(args.img_dir, f"{r['id']}.jpg")
        img = cv2.imread(ip) if os.path.exists(ip) else None
        X_tr.append(SS.extract_structural_features(r, image_bgr=img, motif_vocab=vocab))
        y_tr.append(r["school"])

    clf = SS.SchoolStructClassifier().fit(np.vstack(X_tr), y_tr, motif_vocab=vocab)
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    with open(args.model_out, "w", encoding="utf-8") as w:
        json.dump(clf.to_dict(), w, ensure_ascii=False)

    y_true, y_pred = [], []
    for g in t6:
        rp = os.path.join(args.rugs_dir, f"{g['rid']}.json")
        if not os.path.exists(rp):
            continue
        r = json.load(open(rp, encoding="utf-8"))
        ip = os.path.join(args.img_dir, f"{g['rid']}.jpg")
        img = cv2.imread(ip) if os.path.exists(ip) else None
        x = SS.extract_structural_features(r, image_bgr=img, motif_vocab=vocab)
        y_true.append(g["school"])
        y_pred.append(clf.predict(x)["school"])

    acc = accuracy_score(y_true, y_pred) if y_true else 0.0
    mf1 = f1_score(y_true, y_pred, average="macro") if y_true else 0.0
    os.makedirs(os.path.dirname(args.report_out), exist_ok=True)
    with open(args.report_out, "w", encoding="utf-8") as w:
        w.write(
            f"# T-115 Structural School Classifier Report\n\n"
            f"- Train rugs (non-benchmark): {len(X_tr)}\n"
            f"- Test T6 evaluated: {len(y_true)}\n"
            f"- Accuracy: {acc:.4f}\n"
            f"- Macro-F1: {mf1:.4f}\n"
        )
    print(f"T-115 acc={acc:.4f} macro_f1={mf1:.4f} (n={len(y_true)})")


if __name__ == "__main__":
    main()
