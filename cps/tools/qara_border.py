"""Qaraqaşlı straight border study. The rendering data contains no photo pixels."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

# Pixel intervals on the top normalized to a 332px-wide reference border.
# Search windows avoid half/double harmonics and exclude corners.
TRACKS = {
    "dash1": (6, 16, 16, 28),
    "outer": (16, 45, 39, 55),
    "dash3": (46, 55, 11, 19),
    "diamond": (55, 115, 69, 87),
    "stair": (116, 127, 16, 25),
    "main": (133, 277, 285, 342),
    "dash6": (281, 291, 13, 25),
    "inner": (292, 318, 39, 55),
}


def measure(a, depth):
    result = {}
    for key, (lo, hi, first, last) in TRACKS.items():
        z = a[round(lo * depth / 332) : round(hi * depth / 332), 380:-380].astype(
            np.float64
        )
        z -= z.mean(axis=1, keepdims=True)

        def score(n):
            x, y = z[:, :-n], z[:, n:]
            return float(
                (x * y).sum() / max(1.0e-6, np.sqrt((x * x).sum() * (y * y).sum()))
            )

        corr, lag = max((score(n), n) for n in range(first, last + 1))
        result[key] = dict(px=lag, correlation=round(corr, 3), window=[first, last])
    return result


def repeat(bank, key, n):
    rows = bank[key]["rows"]
    assert all(all(v == line[i % n] for i, v in enumerate(line)) for line in rows)
    return [line[:n].translate(str.maketrans("1.", "03")) for line in rows]


def curls():
    # Hand-drawn study. Seamless step hooks in two alternating colours.
    hook = [
        "000111110",
        "001110011",
        "011000011",
        "011100000",
        "001111100",
        "000001110",
        "110000110",
        "110011100",
        "011111000",
    ]
    return ["2" * 19] + [r.replace("1", "2") + "0" + r for r in hook] + ["2" * 19]


def diamonds():
    # Idealized sequence of four motifs with a dark outline and stepped lobes.
    colors = [(0, 1), (1, 0), (4, 1), (2, 0)]
    grid = []
    for y in range(24):
        line = ""
        for outer, center in colors:
            for x in range(-15, 16):
                u, v = abs(x), abs(y - 11.5)
                d = u + v
                r = 3
                if d >= 16:
                    r = 0 if d < 18 else (1 if d < 20 else 4)
                if d >= 23:
                    r = 0
                if d <= 12 and max(u, v) <= 10:
                    r = 0
                if d <= 10 and max(u, v) <= 9:
                    r = outer
                if d <= 6:
                    r = 3
                if d <= 5:
                    r = 0
                if d <= 3:
                    r = center
                if x == 0 and v < 1:
                    r = 3
                line += str(r)
        grid.append(line)
    return grid


def build(card, photo, bank, main):
    if card["id"] != "cm_423a0b4434":
        raise ValueError("Only the Qaraqaşlı study is calibrated")
    field = card["layout"]["field"]
    curves = field["curves"]
    sides = ["top", "right", "bot", "left"]
    if any(len(set(curves[k])) != 1 for k in sides):
        raise ValueError("Straight field required")
    h, w = photo.shape[:2]
    if (w, h) != (1590, 2600):
        raise ValueError("Use the 1590 × 2600 rectified photo")
    depths = [
        curves[k][0] * (h / field["h"] if i % 2 == 0 else w / field["w"])
        for i, k in enumerate(sides)
    ]
    bands = card["layout"]["bands"]
    cuts = [0, *bands["cuts"], 1]
    assert len(cuts) == 9 and all(u < v for u, v in zip(cuts, cuts[1:]))
    periods = [measure(np.rot90(photo, k), d) for k, d in enumerate(depths)]
    # Palette indices are display roles. Combine dark and light red for this draft.
    primary = [r.translate(str.maketrans("012345", "011342")) for r in main["rows"]]
    inner = curls()
    outer = [line.translate(str.maketrans("12", "21")) for line in inner[::-1]]
    tiles = {
        "edge": ["1" * 9] * 2 + ["0" * 9, "333300000", "0" * 9, "0" * 9],
        "outer": outer,
        "dash3": repeat(bank, "t135_f03", 6),
        "diamond": diamonds(),
        "stair": repeat(bank, "t135_f11", 8),
        "main": primary,
        "dash6": repeat(bank, "t135_f10", 6),
        "inner": inner,
        "end": ["0", "3", "3", "1", "0"],
    }
    return dict(
        rid=card["id"],
        width=w,
        height=h,
        depths=depths,
        cuts=cuts,
        sides=sides,
        rings=bands["rings"],
        periods=periods,
        tiles=tiles,
        palette=["#1d1721", "#b51e24", "#efaa32", "#ffe7b2", "#988170"],
        candidates={"dash3": "t135_f03", "stair": "t135_f11", "dash6": "t135_f10"},
        status="draft; proportions from layout; corners and phases unresolved",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["card", "photo", "bank", "main", "output"]:
        ap.add_argument(k, type=Path)
    args = ap.parse_args()
    read = lambda p: json.loads(p.read_bytes())
    b = read(args.bank)
    bank = {r["id"]: r for r in (b["items"] if isinstance(b, dict) else b)}
    data = build(
        read(args.card),
        np.asarray(Image.open(args.photo).convert("RGB")),
        bank,
        read(args.main),
    )
    args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
