"""Evaluate all known repeats for a pair of local rectified images."""

import argparse
import json
from pathlib import Path
import cv2
from cps.tools.scheme_localize import candidates, decode
from cps.tools.scheme_regions import search
from cps.tools.repeat_probe import hits


def run(prefix, bank):
    d = json.loads(Path(prefix + ".json").read_bytes())
    im = cv2.imread(prefix + ".jpg", 0)
    ratio = 720 / max(im.shape)
    im = cv2.resize(im, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    for s in ["t40_f03", "t106_f01"]:
        boxes = [
            m["rect_box"]
            for m in d["marks"]
            if m.get("scheme") == s and m["status"] == "confirmed"
        ]
        if not boxes:
            continue
        t = decode(bank[s])
        results = candidates(t, im)
        results["regions"] = search(t, im)
        yield dict(
            rid=d["id"],
            scheme=s,
            targets=len(boxes),
            hits40={k: hits(v, boxes) for k, v in results.items()},
            proposals=results,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bank", type=Path)
    ap.add_argument("prefix", nargs="+")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    data = json.loads(args.bank.read_bytes())
    bank = {r["id"]: r for r in (data["items"] if isinstance(data, dict) else data)}
    for prefix in args.prefix:
        for r in run(prefix, bank):
            print(json.dumps(r), flush=True)
