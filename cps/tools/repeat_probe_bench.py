"""Compare repeat_probe.py control vs Studio find_hybrid_repeats and ablate CPU hypotheses.

Runs strictly read-only on local cards/photos (no DB writes, no prod changes).
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "cps")):
    if p not in sys.path:
        sys.path.insert(0, p)

from cps import repeat_rerank as RR
from cps import rug_rect
from cps.tools import repeat_probe as RP


def _load_rug_and_groups(card_path: Path, rect_path: Path) -> Tuple[Dict[str, Any], np.ndarray, List[Dict[str, Any]]]:
    card = json.loads(card_path.read_text(encoding="utf-8"))
    quad = (card.get("layout") or {}).get("quad")
    if quad and len(quad) == 4:
        for m in card.get("marks") or []:
            if m.get("status") == "confirmed" and m.get("group") and not m.get("rect_box"):
                m["rect_box"] = rug_rect.raw_box_to_rect_box(m["box"], quad)
    img_bgr = cv2.imread(str(rect_path))
    if img_bgr is None:
        raise FileNotFoundError(str(rect_path))
    H, W = img_bgr.shape[:2]

    groups = defaultdict(list)
    for m in card.get("marks") or []:
        if m.get("status") != "confirmed" or not m.get("group"):
            continue
        rb = m.get("rect_box")
        if not rb or len(rb) != 4:
            continue
        x, y, w, h = [float(v) for v in rb]
        if not (0 <= x < x + w <= 1.0001 and 0 <= y < y + h <= 1.0001):
            continue
        grp = groups[str(m["group"])]
        if all(RP.iou(rb, prev["rect_box"]) < 0.92 for prev in grp):
            grp.append(m)

    eval_groups = []
    for g, marks in groups.items():
        if len(marks) < 2:
            continue
        eval_groups.append({
            "rug": card["id"],
            "group": g,
            "seed": marks[0],
            "targets": marks[1:],
        })
    return card, img_bgr, eval_groups


def _sobel_mag(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def _ncc_map(image: np.ndarray, tpl: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h, w = tpl.shape
    H, W = image.shape
    if h >= H or w >= W or min(h, w) < 2:
        return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.float32)
    t = tpl.astype(np.float64)
    t = t - t.mean()
    norm = float(np.linalg.norm(t))
    if norm < 1e-8:
        return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.float32)
    img64 = image.astype(np.float64)
    def sums(a: np.ndarray) -> np.ndarray:
        s = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return s[h:, w:] - s[h:, :-w] - s[:-h, w:] + s[:-h, :-w]
    var = sums(img64 * img64) - sums(img64) ** 2 / float(w * h)
    denom = norm * np.sqrt(np.maximum(var, 1e-9))
    corr = fftconvolve(img64, t[::-1, ::-1], mode="valid") / denom
    corr[var < 1e-8] = 0.0
    return corr.astype(np.float32), var.astype(np.float32)


def _probe_ablate(
    pil_im: Image.Image,
    seed_rect_norm: Sequence[float],
    *,
    mirrors: bool = False,
    abs_ncc: bool = False,
    edges: bool = False,
    fuse_edge: bool = False,
    scales: Sequence[float] = (1.0,),
    limit: int = 40,
) -> List[Tuple[float, List[float]]]:
    im = pil_im.convert("L")
    im.thumbnail((900, 900))
    gray = np.asarray(im, dtype=np.float32)
    W, H = im.size
    x, y, w, h = [float(v) for v in seed_rect_norm]
    a, b = round(x * W), round(y * H)
    sw, sh = round((x + w) * W) - a, round((y + h) * H) - b
    seed_px = (a, b, sw, sh)
    edge_img = _sobel_mag(gray) if (edges or fuse_edge) else None

    cands: List[Tuple[float, List[float]]] = []
    for sc in scales:
        tw = max(4, int(round(sw * sc)))
        th = max(4, int(round(sh * sc)))
        if tw >= W - 1 or th >= H - 1:
            continue
        def _run_channel(img_ch: np.ndarray, use_abs: bool) -> np.ndarray:
            patch = img_ch[b:b + sh, a:a + sw]
            if sc != 1.0:
                patch = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
            tpls = [patch]
            if mirrors:
                tpls.extend([patch[::-1], patch[:, ::-1], patch[::-1, ::-1]])
            maps = []
            for t in tpls:
                cm, _ = _ncc_map(img_ch, t)
                if cm.size == 0:
                    continue
                maps.append(np.abs(cm) if use_abs else cm)
            if not maps:
                return np.empty((0, 0), dtype=np.float32)
            return np.maximum.reduce(maps)

        if edges:
            sc_map = _run_channel(edge_img, False)
        elif fuse_edge:
            m_i = _run_channel(gray, abs_ncc)
            m_e = _run_channel(edge_img, False)
            if m_i.size == 0 or m_e.size == 0:
                continue
            sc_map = 0.55 * m_i + 0.45 * m_e
        else:
            sc_map = _run_channel(gray, abs_ncc)

        if sc_map.size == 0:
            continue
        # Extract top candidates per scale with greedy NMS
        work = sc_map.copy()
        for _ in range(limit):
            j, i = map(int, np.unravel_index(work.argmax(), work.shape))
            val = float(work[j, i])
            if not np.isfinite(val) or val <= -1e8:
                break
            nb = [i / W, j / H, tw / W, th / H]
            if RP.iou((i, j, tw, th), seed_px) < 0.3:
                cands.append((val, nb))
            work[max(0, j - th // 2):j + th // 2 + 1, max(0, i - tw // 2):i + tw // 2 + 1] = -np.inf

    # Cross-scale NMS
    cands.sort(key=lambda t: -t[0])
    out: List[Tuple[float, List[float]]] = []
    for val, nb in cands:
        if all(RP.iou(nb, prev) < 0.45 for _, prev in out):
            out.append((val, nb))
            if len(out) >= limit:
                break
    return out


def _eval_hits(preds_norm: Sequence[Sequence[float]], truth_norm: Sequence[Sequence[float]]) -> int:
    left = [list(b) for b in truth_norm]
    for p in preds_norm:
        if not left:
            break
        best = max(left, key=lambda b: RP.iou(p, b))
        if RP.iou(p, best) >= 0.5:
            left.remove(best)
    return len(truth_norm) - len(left)


def _strip_group(card: Dict[str, Any], group_id: str) -> Dict[str, Any]:
    clean = dict(card)
    clean["marks"] = [
        m for m in (card.get("marks") or [])
        if str(m.get("group") or m.get("id") or "") != str(group_id)
    ]
    return clean


def _best_iou_and_rank(preds: Sequence[Sequence[float]], target: Sequence[float]) -> Tuple[float, int]:
    best_iou = 0.0
    first_rank = -1
    for idx, p in enumerate(preds, 1):
        ov = RP.iou(p, target)
        if ov > best_iou:
            best_iou = ov
        if first_rank < 0 and ov >= 0.5:
            first_rank = idx
    return round(best_iou, 3), first_rank


def main() -> None:
    datasets = [
        ("cm_423a0b4434", REPO_ROOT / "cps/data/rugs/cm_423a0b4434.json", REPO_ROOT / "cps/data/rug_rect/cm_423a0b4434.jpg"),
        ("kerimov_vol2_p133_3", REPO_ROOT / "cps/data/rugs/kerimov_vol2_p133_3.json", REPO_ROOT / "eval_out/wave1_rect_cache/kerimov_vol2_p133_3.jpg"),
    ]

    variants = [
        ("direct", dict(mirrors=False, abs_ncc=False, edges=False, fuse_edge=False, scales=(1.0,))),
        ("mirrors", dict(mirrors=True, abs_ncc=False, edges=False, fuse_edge=False, scales=(1.0,))),
        ("abs_ncc_mirrors", dict(mirrors=True, abs_ncc=True, edges=False, fuse_edge=False, scales=(1.0,))),
        ("edges_mirrors", dict(mirrors=True, abs_ncc=False, edges=True, fuse_edge=False, scales=(1.0,))),
        ("fuse_abs_edges_mirrors", dict(mirrors=True, abs_ncc=True, edges=False, fuse_edge=True, scales=(1.0,))),
        ("mirrors_scales", dict(mirrors=True, abs_ncc=False, edges=False, fuse_edge=False, scales=(0.85, 1.0, 1.15))),
        ("fuse_abs_edges_m_sc", dict(mirrors=True, abs_ncc=True, edges=False, fuse_edge=True, scales=(0.85, 1.0, 1.15))),
    ]

    totals = {name: {"targets": 0, "k10": 0, "k40": 0, "times": []} for name, _ in variants}
    totals["studio_hybrid_all"] = {"targets": 0, "k10": 0, "k40": 0, "times": []}
    totals["studio_hybrid_060"] = {"targets": 0, "k10": 0, "k40": 0, "times": []}
    totals["studio_hybrid_080"] = {"targets": 0, "k10": 0, "k40": 0, "times": []}

    group_rows: List[Dict[str, Any]] = []
    studio_losses: List[Dict[str, Any]] = []

    for rid, card_p, rect_p in datasets:
        card, img_bgr, eval_groups = _load_rug_and_groups(card_p, rect_p)
        pil_im = Image.open(rect_p)
        ident = lambda b: [float(v) for v in b[:4]]
        for eg in eval_groups:
            seed_rb = eg["seed"]["rect_box"]
            truth_rb = [m["rect_box"] for m in eg["targets"]]
            n_t = len(truth_rb)
            g_row: Dict[str, Any] = {"rug": rid, "group": eg["group"], "seed": eg["seed"]["id"], "targets": n_t}

            for name, kw in variants:
                t0 = time.perf_counter()
                preds = [b for _, b in _probe_ablate(pil_im, seed_rb, limit=40, **kw)]
                dt = time.perf_counter() - t0
                h10 = _eval_hits(preds[:10], truth_rb)
                h40 = _eval_hits(preds[:40], truth_rb)
                totals[name]["targets"] += n_t
                totals[name]["k10"] += h10
                totals[name]["k40"] += h40
                totals[name]["times"].append(dt)
                g_row[f"{name}_10"] = h10
                g_row[f"{name}_40"] = h40

            # Studio find_hybrid_repeats (single-seed, target marks stripped)
            clean_card = _strip_group(card, eg["group"])
            t0 = time.perf_counter()
            res = RR.find_hybrid_repeats(
                img_bgr,
                seed_rb,
                card=clean_card,
                exemplar_zone=str(eg["seed"].get("zone") or "") or None,
                exclude=[seed_rb],
                limit=80,
            )
            dt = time.perf_counter() - t0
            items = list(res.get("cands") or [])
            items.sort(key=lambda it: -float(it.get("score") or 0.0))
            g_row["studio_stats"] = res.get("stats") or {}
            boxes_all = [it["box"] for it in items]
            boxes_060 = [it["box"] for it in items if float(it.get("score") or 0.0) >= 0.60]
            boxes_080 = [it["box"] for it in items if float(it.get("score") or 0.0) >= 0.80]
            for key, bx in (("studio_hybrid_all", boxes_all), ("studio_hybrid_060", boxes_060), ("studio_hybrid_080", boxes_080)):
                h10 = _eval_hits(bx[:10], truth_rb)
                h40 = _eval_hits(bx[:40], truth_rb)
                totals[key]["targets"] += n_t
                totals[key]["k10"] += h10
                totals[key]["k40"] += h40
                totals[key]["times"].append(dt)
                g_row[f"{key}_10"] = h10
                g_row[f"{key}_40"] = h40
            g_row["studio_n_all"] = len(boxes_all)
            g_row["studio_n_060"] = len(boxes_060)
            g_row["studio_n_080"] = len(boxes_080)
            group_rows.append(g_row)

            # Focus loss analysis on hard groups
            if eg["group"] in ("mmx0fyxh5", "xmmv47m164", "m6b00c48ae566435_0"):
                probe_preds = [b for _, b in _probe_ablate(pil_im, seed_rb, mirrors=True, limit=40)]
                misses = []
                for tm in eg["targets"]:
                    p_iou, p_rnk = _best_iou_and_rank(probe_preds, tm["rect_box"])
                    s_iou, s_rnk = _best_iou_and_rank(boxes_all, tm["rect_box"])
                    s060_iou, s060_rnk = _best_iou_and_rank(boxes_060, tm["rect_box"])
                    if p_rnk < 0 or s060_rnk < 0:
                        misses.append({
                            "id": tm["id"],
                            "probe_mirrors": {"iou": p_iou, "rank": p_rnk},
                            "studio_all": {"iou": s_iou, "rank": s_rnk},
                            "studio_060": {"iou": s060_iou, "rank": s060_rnk},
                        })
                studio_losses.append({"rug": rid, "group": eg["group"], "targets": n_t, "misses": misses})

    summary = {}
    for name, st in totals.items():
        ts = sorted(st["times"])
        p50 = ts[len(ts) // 2] if ts else 0.0
        p95 = ts[min(len(ts) - 1, int(len(ts) * 0.95))] if ts else 0.0
        summary[name] = {
            "targets": st["targets"],
            "k10": st["k10"],
            "r10": round(st["k10"] / max(1, st["targets"]), 4),
            "k40": st["k40"],
            "r40": round(st["k40"] / max(1, st["targets"]), 4),
            "p50_ms": round(p50 * 1000, 1),
            "p95_ms": round(p95 * 1000, 1),
        }

    out = {"summary": summary, "groups": group_rows, "hard_group_misses": studio_losses}
    out_p = REPO_ROOT / "eval_out" / "repeat_probe_bench.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== SUMMARY (16 groups, 2 rugs) ===")
    print(f"{'method':24s} {'@10':>10s} {'R@10':>7s} {'@40':>10s} {'R@40':>7s} {'p50ms':>7s} {'p95ms':>7s}")
    for name, s in summary.items():
        print(f"{name:24s} {s['k10']:3d}/{s['targets']:<3d}    {s['r10']*100:5.1f}% {s['k40']:3d}/{s['targets']:<3d}    {s['r40']*100:5.1f}% {s['p50_ms']:7.1f} {s['p95_ms']:7.1f}")
    print("\n=== HARD GROUPS ===")
    for g in group_rows:
        if g["group"] in ("mmx0fyxh5", "xmmv47m164", "m6b00c48ae566435_0"):
            print(f"{g['group']:20s} n={g['targets']:2d} | dir={g['direct_40']:2d} mir={g['mirrors_40']:2d} abs+m={g['abs_ncc_mirrors_40']:2d} edg+m={g['edges_mirrors_40']:2d} fuse={g['fuse_abs_edges_mirrors_40']:2d} fuse+sc={g['fuse_abs_edges_m_sc_40']:2d} | studio_all={g['studio_hybrid_all_40']:2d}(tot={g['studio_n_all']}) s060={g['studio_hybrid_060_40']:2d}(tot={g['studio_n_060']})")


if __name__ == "__main__":
    main()
