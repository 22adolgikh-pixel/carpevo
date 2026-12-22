"""Offline field-only search. Target annotations are used only for scoring."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import cv2
import numpy as np
from cps.repeat_rerank import resolve_field_rect
from cps.tools.scheme_localize import candidates, decode
from cps.tools.scheme_regions import search
from cps.tools.repeat_probe import iou

IDS = ["t106_f01", "t113_f01", "t35_f05", "t40_f03", "t105_f01"]


def field_bounds(layout, shape):
    field, found = resolve_field_rect({"layout": layout})
    if not found or not field:
        raise ValueError("Field geometry required")
    curves = layout.get("field", {}).get("curves", {})
    if any(max(v) - min(v) > 1 for v in curves.values()):
        raise ValueError("This experiment requires a straight field boundary")
    h, w = shape
    x, y, u, v = field
    return int(np.ceil(x * w)), int(np.ceil(y * h)), int(u * w), int(v * h)


def project(box, rect, shape):
    x, y, w, h = box
    a, b, c, d = rect
    H, W = shape
    return [
        (a + x * (c - a)) / W,
        (b + y * (d - b)) / H,
        w * (c - a) / W,
        h * (d - b) / H,
    ]


def foreground(field):
    # Find the low-intensity valley without treating reds as background.
    dark = field[field <= np.percentile(field, 75)]
    t, _ = cv2.threshold(dark, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return np.where(field > t, 255, 0).astype("uint8"), t


def detect(job):
    record, im, rect = job
    cv2.setNumThreads(1)
    a, b, c, d = rect
    field = im[b:d, a:c]
    bw, t = foreground(field)
    template = decode(record)
    output = {}
    for mode, photo in [("whole", im), ("field", field), ("dark", bw)]:
        sets = candidates(template, photo)
        sets["regions"] = search(template, photo)
        output[mode] = {
            name: [
                box if mode == "whole" else project(box, rect, im.shape)
                for box in boxes
            ]
            for name, boxes in sets.items()
        }
    return dict(scheme=record["id"], threshold=t, proposals=output)


def match(boxes, truth):
    left = dict(truth)
    matched = {}
    for rank, b in enumerate(boxes, 1):
        if not left:
            break
        key = max(left, key=lambda k: iou(b, left[k]))
        if iou(b, left[key]) >= 0.5:
            matched[key] = rank
            del left[key]
    return matched


def evaluate(result, marks):
    truth = {
        m["id"]: m["rect_box"]
        for m in marks
        if m.get("zone") == "field"
        and m.get("status") == "confirmed"
        and m.get("scheme") == result["scheme"]
    }
    result["truth"] = truth
    result["ranks"] = {
        mode: {name: match(boxes, truth) for name, boxes in sets.items()}
        for mode, sets in result["proposals"].items()
    }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bank", type=Path)
    ap.add_argument("card", type=Path)
    ap.add_argument("rectified")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    card = json.loads(args.card.read_bytes())
    bank = json.loads(args.bank.read_bytes())
    by_id = {r["id"]: r for r in (bank["items"] if isinstance(bank, dict) else bank)}
    photo = cv2.imread(args.rectified, cv2.IMREAD_GRAYSCALE)
    scale = 720 / max(photo.shape)
    im = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rect = field_bounds(card["layout"], im.shape)
    with ProcessPoolExecutor(5) as pool:
        for r in pool.map(detect, [(by_id[s], im, rect) for s in IDS]):
            print(
                json.dumps(evaluate(r, card["marks"]), separators=(",", ":")),
                flush=True,
            )
