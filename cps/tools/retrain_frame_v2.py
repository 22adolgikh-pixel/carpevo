"""Переобучение модели кадра (DINOv3-B + табличные признаки, LogisticRegression C=0.02).

Скачивает данные (или читает из eval_out/_frame_retrain), строит признаки как cps/rugs.py (_f2_new),
проверяет на 5-fold StratifiedKFold, калибрует IsotonicRegression, подбирает auto_p (precision >= 0.985),
сравнивает со старым frame_v2.json и сохраняет обновлённые cps/models/frame_v2.json и frame_v2_lr.json.

Использование:
    python3 cps/tools/retrain_frame_v2.py --data eval_out/_frame_retrain [--apply]
"""
import argparse, json, os, sys, time
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
CPS_DIR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, CPS_DIR)
import dv3
import frame_model

CLASSES = ["whole", "cropped", "detail", "not_rug"]
C_REG = 0.02


def build_features(ids, E, rugs_dir):
    X, valid_ids, labels = [], [], {}
    for n, rid in enumerate(ids):
        p = os.path.join(rugs_dir, rid + ".json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p, encoding="utf-8"))
        try:
            tab = np.array(frame_model.feat(r)[:-2], np.float32)
        except Exception:
            continue
        parts = [dv3.nz(E[n, 0, :768]), dv3.nz(E[n, 0, 768:]), dv3.nz(E[n, 1, :768]), dv3.nz(E[n, 1, 768:])]
        x = np.concatenate(parts + [tab])
        if x.shape[0] != 3092 or not np.isfinite(x).all():
            continue
        X.append(x)
        valid_ids.append(rid)
        if r.get("frame_by") in ("micro", "hand") and r.get("frame") in CLASSES:
            labels[rid] = CLASSES.index(r["frame"])
    return np.vstack(X), valid_ids, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="eval_out/_frame_retrain")
    ap.add_argument("--apply", action="store_true", help="перезаписать cps/models/frame_v2.json и frame_v2_lr.json")
    args = ap.parse_args()

    z = np.load(os.path.join(args.data, "dv3.npz"))
    ids = [str(i) for i in z["ids"]]
    E = z["E"].astype(np.float32)
    rugs_dir = os.path.join(args.data, "cards", "rugs")

    X_all, valid_ids, labels = build_features(ids, E, rugs_dir)
    X_all = X_all.astype(np.float64)
    idx_map = {rid: i for i, rid in enumerate(valid_ids)}

    labeled_idx = [i for i, rid in enumerate(valid_ids) if rid in labels]
    X_tr = X_all[labeled_idx]
    y_tr = np.array([labels[valid_ids[i]] for i in labeled_idx], dtype=np.int64)
    print(f"Всего ковров с признаками: {len(valid_ids)}, размеченных людьми: {len(y_tr)}")
    for k, c in enumerate(CLASSES):
        print(f"  {c}: {int((y_tr == k).sum())}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros((len(y_tr), len(CLASSES)), dtype=np.float64)
    for tr, va in skf.split(X_tr, y_tr):
        sc = StandardScaler()
        clf = LogisticRegression(C=C_REG, max_iter=1000, random_state=42)
        clf.fit(sc.fit_transform(X_tr[tr]), y_tr[tr])
        oof[va] = clf.predict_proba(sc.transform(X_tr[va]))

    pred = oof.argmax(1)
    acc = float((pred == y_tr).mean())
    p_max = oof.max(1)
    correct = (pred == y_tr).astype(np.float64)

    # Изотоническая калибровка на OOF
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_max, correct)
    grid_x = [round(0.25 + 0.0125 * i, 4) for i in range(61)]
    grid_y = [round(float(v), 4) for v in iso.predict(grid_x)]

    # Подбор auto_p: минимальный порог P(whole), где precision(whole) >= 0.985
    best_auto_p = 0.99
    best_auto_n = 0
    for thr in np.linspace(0.90, 0.995, 191):
        mask = (oof.argmax(1) == 0) & (oof[:, 0] >= thr)
        n_sel = int(mask.sum())
        if n_sel >= 100 and float((y_tr[mask] == 0).mean()) >= 0.985:
            best_auto_p = round(float(thr), 3)
            best_auto_n = n_sel
            break

    mask_98 = (oof.argmax(1) == 0) & (oof[:, 0] >= best_auto_p)
    prec_auto = float((y_tr[mask_98] == 0).mean()) if mask_98.any() else 0.0
    print(f"5-fold CV accuracy: {acc:.4f} (было в v2: 0.8910)")
    print(f"auto_p: {best_auto_p} (выбрано whole: {best_auto_n}, precision: {prec_auto:.4f})")

    # Сравнение со старой моделью frame_v2.json
    f2_path = os.path.join(CPS_DIR, "models", "frame_v2.json")
    old_f2 = json.load(open(f2_path, encoding="utf-8"))
    old_p = old_f2.get("p") or {}
    both_idx = [j for j, i in enumerate(labeled_idx) if valid_ids[i] in old_p]
    old_preds = [np.argmax(old_p[valid_ids[labeled_idx[j]]][:4]) for j in both_idx]
    old_acc = float(np.mean([old_preds[k] == y_tr[both_idx[k]] for k in range(len(both_idx))]))
    new_acc_both = float(np.mean([pred[j] == y_tr[j] for j in both_idx]))
    print(f"На пересечении со старым frame_v2 ({len(both_idx)} ковров): old={old_acc:.4f}, new_oof={new_acc_both:.4f}")

    # Финальная модель на всех размеченных
    sc_full = StandardScaler()
    clf_full = LogisticRegression(C=C_REG, max_iter=1000, random_state=42)
    clf_full.fit(sc_full.fit_transform(X_tr), y_tr)
    all_probs = clf_full.predict_proba(sc_full.transform(X_all))

    # В p записываем предсказания финальной модели (для неразмеченных именно она и работает; cv/iso/auto_p посчитаны строго по OOF)
    p_out = {}
    for i, rid in enumerate(valid_ids):
        pr = all_probs[i]
        multi = float(old_p[rid][4]) if rid in old_p and len(old_p[rid]) > 4 else 0.0
        p_out[rid] = [round(float(v), 3) for v in pr] + [round(multi, 3)]

    new_f2 = {
        "v": 3,
        "t": int(time.time()),
        "model": "dinov3-b lr rect",
        "classes": CLASSES,
        "iso": [grid_x, grid_y],
        "auto_p": best_auto_p,
        "cv": {"n": int(len(y_tr)), "acc": round(acc, 3), "auto_whole_98": best_auto_n},
        "p": p_out,
        "flags": old_f2.get("flags") or {},
    }
    new_lr = {
        "classes": CLASSES,
        "feat": "rect",
        "mean": [round(float(v), 6) for v in sc_full.mean_],
        "scale": [round(float(v), 6) for v in sc_full.scale_],
        "coef": [[round(float(v), 6) for v in row] for row in clf_full.coef_],
        "b": [round(float(v), 6) for v in clf_full.intercept_],
        "dims": [768, 768, 768, 768, 20],
    }

    if args.apply:
        lr_path = os.path.join(CPS_DIR, "models", "frame_v2_lr.json")
        json.dump(new_f2, open(f2_path, "w", encoding="utf-8"), separators=(",", ":"))
        json.dump(new_lr, open(lr_path, "w", encoding="utf-8"), separators=(",", ":"))
        print("Сохранено:", f2_path, lr_path)
    else:
        print("Dry-run завершён (для сохранения передайте --apply)")


if __name__ == "__main__":
    main()
