"""Gold Pool A/B benchmark for Pattern Search (Ablation A0 -> A1 -> A2 + Super-Crop).

Pure numpy + Pillow (zero cv2/torch dependency).
Evaluates on the largest attributed Gold Pool carpets with confirmed scheme marks:
  - A0: Silhouette + Aspect + Knot Scale (`knot_scale.size_factor`)
  - A1: A0 + Family Deduplication (`cps/models/scheme_kinship.json`)
  - A2: Color-Inversion-Invariant Lab-Gradient Orientation Descriptor (4-dir HOG) + Knot Scale + Family Dedup
  - Super-Crop test: single crop vs median of >=3 repeated instances on the same Gold Pool carpet.

Run:
    python3 -m cps.tools.eval_pattern_search_gold
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from cps.gold_pool import is_gold_mark_box, is_gold_row
from cps.knot_scale import quad_box, selection_knots, size_factor
from cps.scheme_fit import _apply_d4, _hex_to_rgb, _rgb_to_lab, parse_scheme_matrix

ROOT = Path(__file__).resolve().parents[2]
GRID = 24


def _scheme_to_rgb(scheme: Dict[str, Any]) -> np.ndarray:
    mat = parse_scheme_matrix(scheme)
    pal = scheme.get("palette") or scheme.get("pal") or ["#ffffff", "#1a1a1a"]
    h, w = mat.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(len(pal)):
        rgb[mat == c] = _hex_to_rgb(pal[c])
    return rgb


def _crop_sil_vec(crop_rgb: np.ndarray) -> np.ndarray:
    """Baseline silhouette vector (24x24) from Lab distance to outer border median."""
    pil = Image.fromarray(crop_rgb).resize((GRID, GRID), Image.Resampling.BOX)
    lab = _rgb_to_lab(np.asarray(pil, dtype=np.float32))
    ring = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
    bg = np.median(ring, axis=0)
    sal = np.linalg.norm(lab - bg[None, None, :], axis=-1)
    thr = max(8.0, float(np.percentile(sal, 50)))
    sil = np.clip((sal - thr * 0.5) / max(thr, 1.0), 0.0, 1.0).reshape(-1)
    n = float(np.linalg.norm(sil))
    return (sil / n).astype(np.float32) if n > 1e-6 else np.zeros(GRID * GRID, dtype=np.float32)


def _scheme_sil_d4(mat: np.ndarray) -> np.ndarray:
    """8 D4 silhouette vectors for a scheme matrix."""
    vecs = []
    for flip in (False, True):
        for rk in range(4):
            m = _apply_d4(mat, rk, flip)
            fg = (m > 0).astype(np.uint8) * 255
            im = Image.fromarray(fg).resize((GRID, GRID), Image.Resampling.BILINEAR)
            v = np.asarray(im, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(v))
            vecs.append((v / n) if n > 1e-6 else np.zeros_like(v))
    return np.stack(vecs, axis=0).astype(np.float32)


def _grad_orient_vec(lab: np.ndarray) -> np.ndarray:
    """Color-inversion-invariant 4-orientation Lab gradient descriptor on GRIDxGRID (downsampled to 12x12x4 = 576)."""
    # Gradient magnitude across L, a, b channels (invariant to color swaps/inversion!)
    gx = lab[:, 2:, :] - lab[:, :-2, :]
    gy = lab[2:, :, :] - lab[:-2, :, :]
    # Trim to (GRID-2, GRID-2)
    gx_c = gx[1:-1, :, :]
    gy_c = gy[:, 1:-1, :]
    # Dominant channel energy per direction: horizontal, vertical, diag+, diag-
    mag_x = np.linalg.norm(gx_c, axis=-1)
    mag_y = np.linalg.norm(gy_c, axis=-1)
    gd1 = lab[2:, 2:, :] - lab[:-2, :-2, :]
    gd2 = lab[2:, :-2, :] - lab[:-2, 2:, :]
    mag_d1 = np.linalg.norm(gd1, axis=-1) * 0.707
    mag_d2 = np.linalg.norm(gd2, axis=-1) * 0.707

    # 4 orientation channels: [horiz-edge (mag_y), vert-edge (mag_x), diag1, diag2]
    # Pool 2x2 to 11x11x4 = 484 dims (robust to 1-knot jitter)
    H2 = (mag_x.shape[0] // 2) * 2
    W2 = (mag_x.shape[1] // 2) * 2
    feats = []
    for ch in (mag_y[:H2, :W2], mag_x[:H2, :W2], mag_d1[:H2, :W2], mag_d2[:H2, :W2]):
        pooled = ch.reshape(H2 // 2, 2, W2 // 2, 2).mean(axis=(1, 3))
        feats.append(pooled)
    vec = np.stack(feats, axis=-1).reshape(-1).astype(np.float32)
    # Soft-log compression to prevent a single high-contrast border from dominating
    vec = np.log1p(vec / 8.0)
    n = float(np.linalg.norm(vec))
    return (vec / n).astype(np.float32) if n > 1e-6 else np.zeros_like(vec)


def _crop_grad_vec(crop_rgb: np.ndarray) -> np.ndarray:
    pil = Image.fromarray(crop_rgb).filter(ImageFilter.GaussianBlur(radius=0.8)).resize((GRID, GRID), Image.Resampling.BOX)
    lab = _rgb_to_lab(np.asarray(pil, dtype=np.float32))
    return _grad_orient_vec(lab)


def _scheme_grad_d4(mat: np.ndarray) -> np.ndarray:
    """8 D4 color-agnostic boundary-orientation descriptors for a scheme matrix."""
    vecs = []
    for flip in (False, True):
        for rk in range(4):
            m = _apply_d4(mat, rk, flip)
            # Assign distinct synthetic Lab points per layer so ALL layer transitions produce equal-strength edges
            mh, mw = m.shape
            se_x = (m[:, 1:] != m[:, :-1]).astype(np.float32)
            se_y = (m[1:, :] != m[:-1, :]).astype(np.float32)
            se_d1 = (m[1:, 1:] != m[:-1, :-1]).astype(np.float32) * 0.707
            se_d2 = (m[1:, :-1] != m[:-1, 1:]).astype(np.float32) * 0.707
            # Resize each edge map to 11x11 (matching pooled crop size)
            out_s = (GRID - 2) // 2
            chs = []
            for e in (se_y, se_x, se_d1, se_d2):
                if e.size == 0:
                    chs.append(np.zeros((out_s, out_s), dtype=np.float32))
                else:
                    im = Image.fromarray((e * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.5))
                    im = im.resize((out_s, out_s), Image.Resampling.BOX)
                    chs.append(np.asarray(im, dtype=np.float32) / 255.0)
            v = np.stack(chs, axis=-1).reshape(-1).astype(np.float32)
            v = np.log1p(v * 3.0)
            n = float(np.linalg.norm(v))
            vecs.append((v / n) if n > 1e-6 else np.zeros_like(v))
    return np.stack(vecs, axis=0).astype(np.float32)


def _metrics_from_ranks(ranks: List[int]) -> Dict[str, float]:
    if not ranks:
        return {"hit1": 0.0, "hit5": 0.0, "hit10": 0.0, "hit20": 0.0, "mrr": 0.0, "med": 0.0}
    arr = np.array(ranks, dtype=np.float32)
    return {
        "hit1": round(100.0 * float((arr <= 1).mean()), 1),
        "hit5": round(100.0 * float((arr <= 5).mean()), 1),
        "hit10": round(100.0 * float((arr <= 10).mean()), 1),
        "hit20": round(100.0 * float((arr <= 20).mean()), 1),
        "mrr": round(float((1.0 / arr).mean()), 4),
        "med": round(float(np.median(arr)), 1),
    }


def main() -> None:
    t0 = time.time()
    bundle = json.loads((ROOT / "cps/pixel_schemes_bundle_v2.json").read_text(encoding="utf-8"))
    items = bundle["items"]
    schemes_map = {it["id"]: it for it in items}

    # Load strict B&W <-> color duplicate families (`bw_color_pairs`, sim >= 0.95) without giant transitive chaining
    kin_path = ROOT / "cps/models/scheme_kinship.json"
    parent: Dict[str, str] = {it["id"]: it["id"] for it in items}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    if kin_path.exists():
        kin = json.loads(kin_path.read_text(encoding="utf-8"))
        for pr in kin.get("bw_color_pairs") or []:
            a, b = pr.get("a"), pr.get("b")
            if float(pr.get("sim") or 0.0) >= 0.95 and a in parent and b in parent:
                union(a, b)

    sid_to_fam: Dict[str, str] = {it["id"]: find(it["id"]) for it in items}
    n_fams = len(set(sid_to_fam.values()))

    # Precompute bank for all 1,183 schemes
    sids = [it["id"] for it in items]
    N = len(sids)
    sil_bank = np.zeros((N, 8, GRID * GRID), dtype=np.float32)
    out_s = (GRID - 2) // 2
    grad_bank = np.zeros((N, 8, out_s * out_s * 4), dtype=np.float32)
    sch_wh = np.zeros((N, 2), dtype=np.float32)
    sch_motif = []
    sch_fam = []

    for i, it in enumerate(items):
        mat = parse_scheme_matrix(it)
        sil_bank[i] = _scheme_sil_d4(mat)
        grad_bank[i] = _scheme_grad_d4(mat)
        sch_wh[i] = [max(1, int(it.get("w") or mat.shape[1])), max(1, int(it.get("h") or mat.shape[0]))]
        sch_motif.append((it.get("motif") or it.get("az_name") or it.get("name") or it["id"]).strip().lower())
        sch_fam.append(sid_to_fam[it["id"]])

    # Gather largest attributed Gold Pool carpets with local high-res images
    cards_dir = ROOT / "eval_out/_frame_retrain/cards/rugs"
    imgs_t38 = {p.stem.replace("_rect", ""): p for p in (ROOT / "eval_out/_t038_ab/rugs").glob("*.jpg")}

    gold_rugs = []
    for cf in cards_dir.glob("*.json"):
        r = json.loads(cf.read_text(encoding="utf-8"))
        if not is_gold_row(r):
            continue
        rid = r["id"]
        if rid not in imgs_t38:
            continue
        school = (r.get("school") or r.get("type") or r.get("group") or "").strip()
        if not school:
            continue
        ms = [
            m for m in (r.get("marks") or [])
            if isinstance(m, dict)
            and m.get("scheme") in schemes_map
            and m.get("status") == "confirmed"
            and is_gold_mark_box(r, m.get("box"), min_crop_px=48)
        ]
        if not ms:
            continue
        area = int(r.get("w") or 0) * int(r.get("h") or 0)
        gold_rugs.append((area, rid, school, r, ms, imgs_t38[rid]))

    gold_rugs.sort(key=lambda x: -x[0])

    ranks_a0, ranks_a1, ranks_a2 = [], [], []
    ranks_single, ranks_super = [], []
    n_rugs_eval = 0
    schools_seen: Dict[str, int] = {}

    def score_crop(crop_rgb: np.ndarray, rug: Dict[str, Any], box: List[float], rug_box: Any) -> Tuple[np.ndarray, np.ndarray]:
        q_sil = _crop_sil_vec(crop_rgb)
        q_grad = _crop_grad_vec(crop_rgb)
        # Max cosine over 8 D4 orientations
        s_sil = np.einsum("ijk,k->ij", sil_bank, q_sil).max(axis=1)
        s_grad = np.einsum("ijk,k->ij", grad_bank, q_grad).max(axis=1)

        # Aspect ratio penalty (symmetric)
        ch, cw = crop_rgb.shape[:2]
        asp_c = max(cw / max(ch, 1), ch / max(cw, 1))
        asp_s = np.maximum(sch_wh[:, 0] / sch_wh[:, 1], sch_wh[:, 1] / sch_wh[:, 0])
        asp_pen = np.exp(-0.5 * np.abs(np.log(asp_c / np.maximum(asp_s, 1e-3))))

        # Knot scale factor (`T-038`)
        est = selection_knots(rug, box, rug_box=rug_box)
        ks_fac = np.ones(N, dtype=np.float32)
        if est and est.get("est_w") and est.get("est_h"):
            for i in range(N):
                ks_fac[i] = float(size_factor(int(sch_wh[i, 0]), int(sch_wh[i, 1]), est))

        score_a0 = (s_sil * (0.7 + 0.3 * asp_pen)) * ks_fac
        score_a2 = ((0.35 * s_sil + 0.65 * s_grad) * (0.7 + 0.3 * asp_pen)) * ks_fac
        return score_a0, score_a2

    def rank_target(scores: np.ndarray, target_sid: str, target_motif: str, dedup_family: bool) -> int:
        order = np.argsort(-scores)
        seen_fams = set()
        rank = 0
        target_fam = sid_to_fam[target_sid]
        for idx in order:
            fam = sch_fam[idx]
            if dedup_family:
                if fam in seen_fams:
                    continue
                seen_fams.add(fam)
            rank += 1
            if sids[idx] == target_sid or sch_motif[idx] == target_motif:
                return rank
        return rank + 1

    for area, rid, school, r, ms, img_p in gold_rugs[:50]:
        rgb = np.asarray(Image.open(img_p).convert("RGB"))
        H, W = rgb.shape[:2]
        rbox = quad_box((r.get("layout") or {}).get("quad"))
        n_rugs_eval += 1

        # Group marks by scheme for Super-Crop test
        by_scheme: Dict[str, List[Tuple[List[float], np.ndarray]]] = {}
        for m in ms:
            bx, by, bw, bh = m["box"]
            x0, y0 = max(0, int(bx * W)), max(0, int(by * H))
            x1, y1 = min(W, int((bx + bw) * W)), min(H, int((by + bh) * H))
            if x1 - x0 < 24 or y1 - y0 < 24:
                continue
            by_scheme.setdefault(m["scheme"], []).append((m["box"], rgb[y0:y1, x0:x1]))

        for sid, insts in by_scheme.items():
            box0, crop0 = insts[0]
            target_motif = (schemes_map[sid].get("motif") or schemes_map[sid].get("az_name") or schemes_map[sid].get("name") or sid).strip().lower()
            sc_a0, sc_a2 = score_crop(crop0, r, box0, rbox)
            r0 = rank_target(sc_a0, sid, target_motif, dedup_family=False)
            r1 = rank_target(sc_a0, sid, target_motif, dedup_family=True)
            r2 = rank_target(sc_a2, sid, target_motif, dedup_family=True)
            ranks_a0.append(r0)
            ranks_a1.append(r1)
            ranks_a2.append(r2)
            schools_seen[school] = schools_seen.get(school, 0) + 1

            # Super-Crop test: if >=3 repeated instances of this scheme exist on the same carpet
            if len(insts) >= 3:
                th, tw = 96, 96
                stack = np.stack([
                    np.asarray(Image.fromarray(c).resize((tw, th), Image.Resampling.BOX), dtype=np.float32)
                    for _, c in insts[:12]
                ], axis=0)
                super_crop = np.median(stack, axis=0).astype(np.uint8)
                _, sc_sup = score_crop(super_crop, r, box0, rbox)
                ranks_single.append(r2)
                ranks_super.append(rank_target(sc_sup, sid, target_motif, dedup_family=True))

    m0 = _metrics_from_ranks(ranks_a0)
    m1 = _metrics_from_ranks(ranks_a1)
    m2 = _metrics_from_ranks(ranks_a2)
    ms_1 = _metrics_from_ranks(ranks_single)
    ms_sup = _metrics_from_ranks(ranks_super)
    dt = time.time() - t0

    lines = [
        "# A/B-отчёт: поиск схем на Золотом пуле (`eval_pattern_search_gold`)",
        "",
        f"- **Выборка:** **{len(ranks_a0)}** уникальных подтверждённых пар `(ковёр, схема)` на **{n_rugs_eval}** крупнейших атрибутированных коврах Золотого пула.",
        f"- **Школы:** {schools_seen}",
        f"- **Время прогона (CPU):** {dt:.1f} с",
        "",
        "## 1. Ablation: База → Семьи (`T-049`) → Инвариантные Lab-градиенты (4 направления)",
        "",
        "| Метод | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR | Мед. ранг |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **A0:** Силуэт + пропорции + масштаб (`T-038`) | {m0['hit1']}% | {m0['hit5']}% | {m0['hit10']}% | {m0['hit20']}% | {m0['mrr']:.4f} | {m0['med']} |",
        f"| **A1:** A0 + дедупликация по семьям (`T-049`) | {m1['hit1']}% | {m1['hit5']}% | {m1['hit10']}% | {m1['hit20']}% | {m1['mrr']:.4f} | {m1['med']} |",
        f"| **A2:** A1 + Lab-градиенты (инвариант к инверсии) | **{m2['hit1']}%** | **{m2['hit5']}%** | **{m2['hit10']}%** | **{m2['hit20']}%** | **{m2['mrr']:.4f}** | **{m2['med']}** |",
        "",
        f"## 2. Тест «Супер-кроп» (медиана ≥3 повторов одного узора на том же ковре, N={len(ranks_single)})",
        "",
        "| Вход | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR | Мед. ранг |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **1 случайный кроп (A2)** | {ms_1['hit1']}% | {ms_1['hit5']}% | {ms_1['hit10']}% | {ms_1['hit20']}% | {ms_1['mrr']:.4f} | {ms_1['med']} |",
        f"| **Супер-кроп (медиана повторов, A2)** | **{ms_sup['hit1']}%** | **{ms_sup['hit5']}%** | **{ms_sup['hit10']}%** | **{ms_sup['hit20']}%** | **{ms_sup['mrr']:.4f}** | **{ms_sup['med']}** |",
    ]
    out_md = ROOT / "eval_out/gold_pattern_search_ab_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
