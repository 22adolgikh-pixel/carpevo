"""Offline localization from a discrete scheme. No reference photo or fitted palette."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from cps import rug_match as rm
from cps.tools.cross_rug_diagnose import suppress
from cps.tools.cross_rug_pairs import load, iou
from cps.tools.repeat_gallery import selection

# Arbitrary contrast codes for the detector only. Never saved as yarn colors.
CODES = dict(zip(".12345678", (0, 255, 96, 192, 48, 160, 224, 128, 64)))
SCALES = (0.4, 0.5, 0.63, 0.79, 1.0, 1.26, 1.59, 2.0, 2.52, 3.17, 4.0)


def decode(record):
    rows = record["rows"]
    if (
        not rows
        or not rows[0]
        or any(len(r) != record["w"] for r in rows)
        or len(rows) != record["h"]
    ):
        raise ValueError("Invalid grid dimensions")
    return np.array([[CODES[c] for c in row] for row in rows], dtype=np.uint8)


def peaks(scores, w, h, W, H):
    # Normalize per orientation/scale to reduce small-template bias.
    std = float(scores.std())
    if std < 1e-6:
        return []
    mean = float(scores.mean())
    mask = scores == cv2.dilate(
        scores, np.ones((max(3, h // 2), max(3, w // 2)), np.uint8)
    )
    y, x = np.nonzero(mask & (scores > mean + std))
    top = np.argsort(-scores[y, x])[:40]
    return [
        (
            (float(scores[y[i], x[i]]) - mean) / std,
            [int(x[i]) / W, int(y[i]) / H, w / W, h / H],
        )
        for i in top
    ]


def candidates(template, photo, limit=40):
    modes = {"contrast": [], "contour": [], "mixed": []}
    if template.std() < 1e-6 or photo.std() < 1e-6:
        return modes
    H, W = photo.shape
    bgr = cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)
    _, edge = rm._maps(bgr)
    c, s = rm._ori(bgr)
    energy = c * c + s * s
    seen = set()
    for scale in SCALES:
        w, h = round(template.shape[1] * scale), round(template.shape[0] * scale)
        if min(w, h) < 7 or max(w, h) > max(H, W):
            continue
        patch = cv2.resize(template, (w, h), interpolation=cv2.INTER_LINEAR)
        for side in (patch, patch[:, ::-1]):
            for k in range(4):
                p = np.ascontiguousarray(np.rot90(side, k))
                ph, pw = p.shape
                key = (p.shape, p.tobytes())
                if key in seen or ph > H or pw > W or p.std() < 1:
                    continue
                seen.add(key)
                raw = np.abs(cv2.matchTemplate(photo, p, cv2.TM_CCOEFF_NORMED))
                modes["contrast"].extend(peaks(raw, pw, ph, W, H))
                rgb = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
                _, e = rm._maps(rgb)
                a, b = rm._ori(rgb)
                shape = rm._score_maps(edge, c, s, energy, e, a, b)
                if shape is not None:
                    modes["contour"].extend(peaks(shape, pw, ph, W, H))
                    modes["mixed"].extend(peaks((shape + raw) * 0.5, pw, ph, W, H))
    return {
        name: [b for _, b in suppress(p, 0.45)[:limit]] for name, p in modes.items()
    }


def locate(template, photo, limit=40):
    return candidates(template, photo, limit)["mixed"]


def evaluate(job):
    folder, record, q = job
    cv2.setNumThreads(1)
    im = load(folder, q)
    options = candidates(decode(record), im)
    return dict(
        rid=q["rid"],
        scheme=q["scheme"],
        pos=q["pos"],
        ranks={
            k: next(
                (i for i, b in enumerate(boxes, 1) if iou(b, q["box"]) >= 0.5), None
            )
            for k, boxes in options.items()
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bank", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    records = json.loads(args.bank.read_bytes())
    bank = {
        r["id"]: r for r in (records["items"] if isinstance(records, dict) else records)
    }
    jobs = [
        (args.folder, bank[s], q) for s, batch in selection().items() for q in batch
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(evaluate, jobs):
            print(json.dumps(r, ensure_ascii=False), flush=True)
