"""T-115: Train & evaluate structural school classifier (T6) excluding benchmark/leak carpets."""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold

from cps import metric_learning as ML
from cps import school_struct as SS
from cps.tools.bench import score as bench_score


def _load_exclude(leak_path: str) -> set[str]:
    if not leak_path or not os.path.exists(leak_path):
        return set()
    data = json.load(open(leak_path, encoding="utf-8"))
    return (
        set(data.get("exclude") or [])
        | set(data.get("test_clusters") or [])
        | set(data.get("dev_clusters") or [])
    )


def _load_dv3(dv3_path: str) -> Optional[Dict[str, np.ndarray]]:
    if not dv3_path or not os.path.exists(dv3_path):
        return None
    z = np.load(dv3_path)
    ids = z["ids"]
    E = z["E"]
    # Index 1 is rectified carpet embedding (1536d CLS+mean); fall back to raw (0) if needed
    out: Dict[str, np.ndarray] = {}
    for i, rid in enumerate(ids):
        vec = E[i, 1] if E.ndim == 3 and E.shape[1] > 1 else E[i]
        if np.linalg.norm(vec) < 1e-6 and E.ndim == 3:
            vec = E[i, 0]
        out[str(rid)] = vec.astype(np.float32)
    return out


def _eval_with_optional_dv3(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    t6_rids: Sequence[str],
    vocab: Sequence[str],
    gold: Dict[str, Any],
    *,
    E_tr: Optional[np.ndarray] = None,
    E_te: Optional[np.ndarray] = None,
    pca_dim: int = 128,
) -> Dict[str, Any]:
    gkf = GroupKFold(n_splits=5)
    oof = np.empty_like(y_tr)
    for tr_i, va_i in gkf.split(X_tr, y_tr, groups):
        if E_tr is not None:
            k = min(pca_dim, E_tr[tr_i].shape[0], E_tr[tr_i].shape[1])
            pca = PCA(n_components=k, random_state=42).fit(E_tr[tr_i])
            X_f_tr = np.hstack([X_tr[tr_i], pca.transform(E_tr[tr_i])])
            X_f_va = np.hstack([X_tr[va_i], pca.transform(E_tr[va_i])])
        else:
            X_f_tr, X_f_va = X_tr[tr_i], X_tr[va_i]
        clf_f = SS.SchoolStructClassifier().fit(X_f_tr, y_tr[tr_i], motif_vocab=vocab)
        oof[va_i] = [clf_f.predict(x)["school"] for x in X_f_va]

    pca_full: Optional[PCA] = None
    if E_tr is not None and E_te is not None:
        k = min(pca_dim, E_tr.shape[0], E_tr.shape[1])
        pca_full = PCA(n_components=k, random_state=42).fit(E_tr)
        X_full_tr = np.hstack([X_tr, pca_full.transform(E_tr)])
        X_full_te = np.hstack([X_te, pca_full.transform(E_te)])
    else:
        X_full_tr, X_full_te = X_tr, X_te

    clf = SS.SchoolStructClassifier().fit(X_full_tr, y_tr, motif_vocab=vocab)
    pred_te = [clf.predict(x)["school"] for x in X_full_te]
    pred_rows = [{"task": "T6", "rid": rid, "school": pr} for rid, pr in zip(t6_rids, pred_te)]
    sc = bench_score.score(gold, {"T6": pred_rows}, "test", tasks=("T6",)).get("T6") or {}

    return {
        "clf": clf,
        "pca": pca_full,
        "pred_rows": pred_rows,
        "cv_acc": float(accuracy_score(y_tr, oof)),
        "cv_bal": float(balanced_accuracy_score(y_tr, oof)),
        "cv_mf1": float(f1_score(y_tr, oof, average="macro")),
        "cv_report": classification_report(y_tr, oof, digits=3, zero_division=0),
        "test_acc": float(accuracy_score(y_te, pred_te)) if len(y_te) else 0.0,
        "test_bal": float(balanced_accuracy_score(y_te, pred_te)) if len(y_te) else 0.0,
        "test_mf1": float(f1_score(y_te, pred_te, average="macro")) if len(y_te) else 0.0,
        "test_ci": sc.get("ci95") or {},
        "test_report": classification_report(y_te, pred_te, digits=3, zero_division=0) if len(y_te) else "",
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--rugs-dir", default="cps/data/rugs")
    ap.add_argument("--img-dir", default="cps/data/rug_img")
    ap.add_argument("--gold", default="cps/tools/bench/gold.json")
    ap.add_argument("--leak", default="cps/tools/bench/leak_exclude.json")
    ap.add_argument("--dv3", default="cps/data/dv3.npz")
    ap.add_argument("--no-dv3", action="store_true")
    ap.add_argument("--pca-dim", type=int, default=128)
    ap.add_argument("--model-out", default="cps/models/school_struct_v1.json")
    ap.add_argument("--pred-out", default="cps/tools/bench/preds/t115_t6.jsonl")
    ap.add_argument("--report-out", default="eval_out/t115_school.md")
    args = ap.parse_args()

    exclude = _load_exclude(args.leak)
    gold = json.load(open(args.gold, encoding="utf-8"))
    t6 = [g for g in (gold.get("T6") or []) if g.get("split") == "test"]
    target_schools = set(SS.SCHOOLS_MAIN)

    all_cards = [json.load(open(fp, encoding="utf-8")) for fp in sorted(glob.glob(os.path.join(args.rugs_dir, "*.json")))]
    clusters = ML.build_twin_clusters(all_cards)

    train_rugs: List[Dict[str, Any]] = []
    motif_counts: Counter = Counter()
    for r in all_cards:
        rid = r.get("id") or ""
        sch = r.get("school") or ""
        if not rid or rid in exclude or sch not in target_schools:
            continue
        train_rugs.append(r)
        for m in r.get("marks") or []:
            if m.get("motif"):
                motif_counts[m["motif"]] += 1

    vocab = [k for k, _ in motif_counts.most_common(64)]

    # Use image palette only when training rugs actually have images present in img-dir;
    # avoid partial-image train/test bias by checking full coverage on train.
    train_imgs_present = sum(1 for r in train_rugs if os.path.exists(os.path.join(args.img_dir, f"{r['id']}.jpg")))
    use_palette = train_imgs_present >= max(1, int(0.95 * len(train_rugs)))

    X_tr_list: List[np.ndarray] = []
    y_tr_list: List[str] = []
    grp_list: List[str] = []
    for r in train_rugs:
        ip = os.path.join(args.img_dir, f"{r['id']}.jpg")
        img = cv2.imread(ip) if (use_palette and os.path.exists(ip)) else None
        X_tr_list.append(SS.extract_structural_features(r, image_bgr=img, motif_vocab=vocab))
        y_tr_list.append(r["school"])
        grp_list.append(clusters.get(r["id"], r["id"]))

    X_tr = np.vstack(X_tr_list)
    y_tr = np.asarray(y_tr_list)
    groups = np.asarray(grp_list)

    t6_rids: List[str] = []
    X_te_list: List[np.ndarray] = []
    y_te_list: List[str] = []
    for g in t6:
        rp = os.path.join(args.rugs_dir, f"{g['rid']}.json")
        if not os.path.exists(rp):
            continue
        r = json.load(open(rp, encoding="utf-8"))
        ip = os.path.join(args.img_dir, f"{g['rid']}.jpg")
        img = cv2.imread(ip) if (use_palette and os.path.exists(ip)) else None
        X_te_list.append(SS.extract_structural_features(r, image_bgr=img, motif_vocab=vocab))
        y_te_list.append(g["school"])
        t6_rids.append(g["rid"])

    X_te = np.vstack(X_te_list) if X_te_list else np.zeros((0, X_tr.shape[1]), dtype=np.float32)
    y_te = np.asarray(y_te_list)

    res_struct = _eval_with_optional_dv3(X_tr, y_tr, groups, X_te, y_te, t6_rids, vocab, gold)
    chosen = res_struct
    chosen_name = "struct_only"

    dv3_map = None if args.no_dv3 else _load_dv3(args.dv3)
    res_dv3: Optional[Dict[str, Any]] = None
    if dv3_map and all(r["id"] in dv3_map for r in train_rugs) and all(rid in dv3_map for rid in t6_rids):
        E_tr = np.vstack([dv3_map[r["id"]] for r in train_rugs])
        E_te = np.vstack([dv3_map[rid] for rid in t6_rids]) if t6_rids else np.zeros((0, E_tr.shape[1]), dtype=np.float32)
        res_dv3 = _eval_with_optional_dv3(
            X_tr, y_tr, groups, X_te, y_te, t6_rids, vocab, gold,
            E_tr=E_tr, E_te=E_te, pca_dim=args.pca_dim,
        )
        chosen = res_dv3
        chosen_name = f"struct+dv3_pca{args.pca_dim}"

    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    model_obj = chosen["clf"].to_dict()
    model_obj["feature_mode"] = chosen_name
    if chosen["pca"] is not None:
        model_obj["dv3_pca_mean"] = np.round(chosen["pca"].mean_, 6).tolist()
        model_obj["dv3_pca_components"] = np.round(chosen["pca"].components_, 6).tolist()
    with open(args.model_out, "w", encoding="utf-8") as w:
        json.dump(model_obj, w, ensure_ascii=False)

    os.makedirs(os.path.dirname(args.pred_out), exist_ok=True)
    with open(args.pred_out, "w", encoding="utf-8") as w:
        for row in chosen["pred_rows"]:
            w.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _fmt_ci(ci_dict: Dict[str, Any], k: str) -> str:
        c = ci_dict.get(k)
        return f"[{c[0]:.3f}–{c[1]:.3f}]" if c else "—"

    os.makedirs(os.path.dirname(args.report_out), exist_ok=True)
    lines = [
        "# T-115 Structural School Classifier Report\n\n",
        f"- Train rugs (non-benchmark, twin-leak excluded): `{len(X_tr)}` (`leak_exclude={len(exclude)}`, palette_used=`{use_palette}` `{train_imgs_present}/{len(train_rugs)}`)\n",
        f"- Test T6 evaluated: `{len(y_te)}` (frozen `gold.json` test split)\n",
        f"- Selected model saved to `{args.model_out}`: `{chosen_name}`\n\n",
        "## Model Comparison (5-fold GroupKFold by twin cluster & Frozen T6 Test)\n\n",
        "| Variant | GKF-5 Acc (7 schools) | GKF-5 BalAcc | GKF-5 Macro-F1 | T6 Test Acc [95% CI] | T6 BalAcc [95% CI] | T6 Macro-F1 |\n",
        "|---|---:|---:|---:|---|---|---:|\n",
        (
            f"| Structural only (`geom+motifs`) | {res_struct['cv_acc']:.4f} | {res_struct['cv_bal']:.4f} | {res_struct['cv_mf1']:.4f} | "
            f"{res_struct['test_acc']:.3f} {_fmt_ci(res_struct['test_ci'], 'acc')} | "
            f"{res_struct['test_bal']:.3f} {_fmt_ci(res_struct['test_ci'], 'balanced_acc')} | {res_struct['test_mf1']:.3f} |\n"
        ),
    ]
    if res_dv3 is not None:
        lines.append(
            f"| Structural + DINOv3-B PCA-{args.pca_dim} | {res_dv3['cv_acc']:.4f} | {res_dv3['cv_bal']:.4f} | {res_dv3['cv_mf1']:.4f} | "
            f"{res_dv3['test_acc']:.3f} {_fmt_ci(res_dv3['test_ci'], 'acc')} | "
            f"{res_dv3['test_bal']:.3f} {_fmt_ci(res_dv3['test_ci'], 'balanced_acc')} | {res_dv3['test_mf1']:.3f} |\n"
        )
    lines.extend([
        "\n## Per-School Breakdown (Selected Model)\n\n",
        "### 5-fold GroupKFold CV (all 7 schools)\n```\n",
        chosen["cv_report"],
        "```\n\n### Frozen T6 Test (`n=25`)\n```\n",
        chosen["test_report"],
        "```\n",
    ])
    with open(args.report_out, "w", encoding="utf-8") as w:
        w.writelines(lines)

    print(
        f"T-115 ({chosen_name}) GKF5 acc={chosen['cv_acc']:.4f} mf1={chosen['cv_mf1']:.4f} | "
        f"T6 acc={chosen['test_acc']:.4f} bal={chosen['test_bal']:.4f} mf1={chosen['test_mf1']:.4f} (n={len(y_te)})"
    )


if __name__ == "__main__":
    main()
