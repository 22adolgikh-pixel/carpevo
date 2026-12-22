"""Score a scheme by the fraction of image variance explained by its regions."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from cps.tools.scheme_localize import (
    SCALES,
    decode,
    peaks,
    suppress,
    selection,
    iou,
    load,
)


def region_map(photo, template):
    # Center the patch indicator functions and sum their squared correlations.
    # The masks partition the window, giving the between-region / total SS ratio.
    result = None
    for value in np.unique(template):
        mask = (template == value).astype(np.float32)
        p = float(mask.mean())
        if not 0 < p < 1:
            continue
        response = cv2.matchTemplate(
            photo.astype(np.float32, copy=False), mask, cv2.TM_CCOEFF_NORMED
        )
        term = (1 - p) * response**2
        result = term if result is None else result + term
    return result


def search(template, photo):
    H, W = photo.shape
    photo = photo.astype(np.float32)
    all_peaks = []
    seen = set()
    for scale in SCALES:
        w, h = round(template.shape[1] * scale), round(template.shape[0] * scale)
        if min(w, h) < 7 or max(w, h) > max(W, H):
            continue
        patch = cv2.resize(template, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
        for side in (patch, patch[:, ::-1]):
            for k in range(4):
                p = np.ascontiguousarray(np.rot90(side, k))
                ph, pw = p.shape
                key = (p.shape, p.tobytes())
                if key in seen or ph > H or pw > W:
                    continue
                seen.add(key)
                score = region_map(photo, p)
                if score is not None:
                    all_peaks.extend(peaks(score, pw, ph, W, H))
    return [b for _, b in suppress(all_peaks, 0.45)[:40]]


def run(job):
    folder, record, q = job
    cv2.setNumThreads(1)
    boxes = search(decode(record), load(folder, q))
    return dict(
        rid=q["rid"],
        scheme=q["scheme"],
        pos=q["pos"],
        ranks={
            "regions": next(
                (j for j, b in enumerate(boxes, 1) if iou(b, q["box"]) >= 0.5), None
            )
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bank", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    records = json.loads(args.bank.read_bytes())
    bank = {
        r["id"]: r for r in (records["items"] if isinstance(records, dict) else records)
    }
    jobs = [
        (args.folder, bank[s], q) for s, batch in selection().items() for q in batch
    ]
    with ProcessPoolExecutor(5) as pool:
        for r in pool.map(run, jobs):
            print(json.dumps(r, ensure_ascii=False), flush=True)
