"""T-115: Structural carpet school classifier (geometry + motif histogram + palette + optional embeddings)."""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCHOOLS_MAIN: Tuple[str, ...] = (
    "guba",
    "shirvan",
    "baku",
    "ganja",
    "gazakh",
    "karabakh",
    "tabriz",
)

ZONES_ORDER: Tuple[str, ...] = ("field", "ana_hashiye", "kicik_hashiye", "medaxil", "kunc")


def extract_palette_stats(image_bgr: Optional[np.ndarray]) -> List[float]:
    """Extract 12-d compact Lab + HSV palette statistics from a carpet image."""
    if image_bgr is None or image_bgr.size == 0:
        return [0.0] * 12
    import cv2

    small = cv2.resize(image_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[:, :, 0] * 2.0, hsv[:, :, 1] / 255.0, hsv[:, :, 2] / 255.0
    # Carpet dye family fractions: madder red, indigo blue, saffron/ochre yellow, ivory/white, dark/brown
    red_frac = float(np.mean(((h < 22) | (h > 335)) & (s > 0.25) & (v > 0.18)))
    blue_frac = float(np.mean((h >= 190) & (h <= 255) & (s > 0.20) & (v > 0.12)))
    yellow_frac = float(np.mean((h >= 28) & (h <= 62) & (s > 0.25) & (v > 0.25)))
    ivory_frac = float(np.mean((s < 0.22) & (v > 0.68)))
    dark_frac = float(np.mean(v < 0.22))
    return [
        float(lab[:, :, 0].mean()), float(lab[:, :, 0].std()),
        float(lab[:, :, 1].mean()), float(lab[:, :, 1].std()),
        float(lab[:, :, 2].mean()), float(lab[:, :, 2].std()),
        float(s.mean()),
        red_frac, blue_frac, yellow_frac, ivory_frac, dark_frac,
    ]


def extract_structural_features(
    rug: Dict[str, Any],
    *,
    image_bgr: Optional[np.ndarray] = None,
    motif_vocab: Optional[Sequence[str]] = None,
    emb: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Build fixed-length feature vector combining layout geometry, zone/motif counts, palette, and optional emb."""
    w = float(rug.get("w") or 1.0)
    h = float(rug.get("h") or 1.0)
    aspect = w / max(1.0, h)

    layout = rug.get("layout") or {}
    field = layout.get("field") or {}
    fw = float(field.get("w") or 0.0)
    fh = float(field.get("h") or 0.0)
    field_area = fw * fh
    field_aspect = (fw * w) / max(1.0, fh * h) if fh > 0 else aspect
    bands = layout.get("bands") or {}
    n_rings = float(len(bands.get("rings") or []))

    marks = [m for m in (rug.get("marks") or []) if m.get("status") != "rejected"]
    n_marks = float(len(marks))
    zone_counts = {z: 0.0 for z in ZONES_ORDER}
    for m in marks:
        z = m.get("zone") or ""
        if z in zone_counts:
            zone_counts[z] += 1.0
    denom = max(1.0, n_marks)
    zone_fracs = [zone_counts[z] / denom for z in ZONES_ORDER]

    geom = [
        math.log1p(aspect),
        field_area,
        math.log1p(field_aspect),
        n_rings / 6.0,
        min(1.0, n_marks / 40.0),
        1.0 if rug.get("fragment") else 0.0,
        *zone_fracs,
    ]

    vocab = list(motif_vocab or ())
    motif_vec = [0.0] * len(vocab)
    if vocab:
        idx = {k: i for i, k in enumerate(vocab)}
        for m in marks:
            mid = m.get("motif") or ""
            if mid in idx:
                motif_vec[idx[mid]] += 1.0 / denom

    palette = extract_palette_stats(image_bgr)
    base = np.asarray(geom + motif_vec + palette, dtype=np.float32)
    if emb is not None:
        ev = np.asarray(emb, dtype=np.float32).ravel()
        nrm = float(np.linalg.norm(ev))
        if nrm > 1e-6:
            ev = ev / nrm
        return np.concatenate([base, ev])
    return base


class SchoolStructClassifier:
    """Blended LogisticRegression + Cosine-Prototype classifier for carpet schools (T6)."""

    def __init__(self, proto_weight: float = 0.25) -> None:
        self.proto_weight = float(proto_weight)
        self.classes_: List[str] = []
        self.centroids_: Optional[np.ndarray] = None
        self.motif_vocab: List[str] = []
        self.scaler_mean_: Optional[np.ndarray] = None
        self.scaler_scale_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: Sequence[str], motif_vocab: Optional[Sequence[str]] = None) -> "SchoolStructClassifier":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(list(y))
        self.motif_vocab = list(motif_vocab or ())
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(Xs, y_arr)
        self.classes_ = [str(c) for c in clf.classes_]
        self.scaler_mean_ = np.asarray(scaler.mean_, dtype=np.float64)
        self.scaler_scale_ = np.where(np.asarray(scaler.scale_, dtype=np.float64) == 0.0, 1.0, np.asarray(scaler.scale_, dtype=np.float64))
        self.coef_ = np.asarray(clf.coef_, dtype=np.float64)
        self.intercept_ = np.asarray(clf.intercept_, dtype=np.float64)

        cents = []
        for c in self.classes_:
            mu = Xs[y_arr == c].mean(axis=0)
            nrm = float(np.linalg.norm(mu))
            cents.append(mu / (nrm + 1e-8))
        self.centroids_ = np.vstack(cents).astype(np.float32)
        return self

    def predict_proba_one(self, x: np.ndarray) -> Dict[str, float]:
        assert self.scaler_mean_ is not None and self.scaler_scale_ is not None
        assert self.coef_ is not None and self.intercept_ is not None
        xv = np.asarray(x, dtype=np.float64).ravel()
        xs = (xv - self.scaler_mean_) / self.scaler_scale_
        logits_lr = xs @ self.coef_.T + self.intercept_
        if len(self.classes_) == 2 and logits_lr.size == 1:
            p1 = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, float(logits_lr[0])))))
            lr_p = np.array([1.0 - p1, p1], dtype=np.float64)
        else:
            logits_lr = logits_lr - float(np.max(logits_lr))
            ep_lr = np.exp(logits_lr)
            lr_p = ep_lr / float(np.sum(ep_lr))

        if self.centroids_ is not None and self.proto_weight > 0:
            xn = xs / (float(np.linalg.norm(xs)) + 1e-8)
            logits = (self.centroids_ @ xn) * 5.0
            logits = logits - float(logits.max())
            ep = np.exp(logits)
            pr_p = ep / float(ep.sum())
            blended = (1.0 - self.proto_weight) * lr_p + self.proto_weight * pr_p
        else:
            blended = lr_p
        return {c: round(float(p), 5) for c, p in zip(self.classes_, blended)}

    def predict(self, x: np.ndarray) -> Dict[str, Any]:
        probs = self.predict_proba_one(x)
        ranked = sorted(probs.items(), key=lambda kv: -kv[1])
        return {
            "school": ranked[0][0] if ranked else None,
            "confidence": ranked[0][1] if ranked else 0.0,
            "top3": [{"school": k, "p": v} for k, v in ranked[:3]],
            "probs": probs,
        }

    def to_dict(self) -> Dict[str, Any]:
        assert self.scaler_mean_ is not None and self.scaler_scale_ is not None
        assert self.coef_ is not None and self.intercept_ is not None
        return {
            "v": 1,
            "proto_weight": self.proto_weight,
            "classes": self.classes_,
            "motif_vocab": self.motif_vocab,
            "scaler_mean": self.scaler_mean_.tolist(),
            "scaler_scale": self.scaler_scale_.tolist(),
            "coef": self.coef_.tolist(),
            "intercept": self.intercept_.tolist(),
            "centroids": self.centroids_.tolist() if self.centroids_ is not None else None,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SchoolStructClassifier":
        obj = cls(proto_weight=float(d.get("proto_weight", 0.25)))
        obj.classes_ = list(d["classes"])
        obj.motif_vocab = list(d.get("motif_vocab") or ())
        obj.scaler_mean_ = np.asarray(d["scaler_mean"], dtype=np.float64)
        obj.scaler_scale_ = np.where(np.asarray(d["scaler_scale"], dtype=np.float64) == 0.0, 1.0, np.asarray(d["scaler_scale"], dtype=np.float64))
        obj.coef_ = np.asarray(d["coef"], dtype=np.float64)
        obj.intercept_ = np.asarray(d["intercept"], dtype=np.float64)
        if d.get("centroids") is not None:
            obj.centroids_ = np.asarray(d["centroids"], dtype=np.float32)
        return obj
