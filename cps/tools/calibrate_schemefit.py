"""T-130: Leave-One-Out Calibration of SchemeFit (`cps/scheme_fit.py`) from `data/recolor_etalons.jsonl`.

Tunes:
  - `merge_de`: symmetric sub-region merge threshold in CIE Lab
  - `thin_pct` & `outline_dark_bias`: thin 1-knot dark outline contrast extraction
  - `palette_adj_penalty`, `palette_snap_max_de`, `palette_min_de`: carpet palette quantization weights

Measures mean and median CIEDE2000 (ΔE00) before and after LOO calibration, writes
`eval_out/t130_schemefit_calib.md`, and saves `cps/models/schemefit_calib_v1.json` when improved.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

CPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CPS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))

try:
    from cps import scheme_fit as SF
except ImportError:
    import scheme_fit as SF


def _render_scheme_rgb(rows: Sequence[str], palette: Sequence[str]) -> np.ndarray:
    mat = SF.parse_scheme_matrix({"rows": list(rows)})
    h, w = mat.shape
    pal_rgb = np.array([SF._hex_to_rgb(hx) for hx in (palette or ["#808080"])], dtype=np.float32)
    idx = np.clip(mat, 0, max(0, len(pal_rgb) - 1))
    return pal_rgb[idx]


def scheme_de00(
    pred_rows: Sequence[str],
    pred_palette: Sequence[str],
    gt_rows: Sequence[str],
    gt_palette: Sequence[str],
) -> Tuple[float, float]:
    """Compute `(mean_de00, median_de00)` between predicted and ground-truth recolored schemes."""
    pred_rgb = _render_scheme_rgb(pred_rows, pred_palette)
    gt_rgb = _render_scheme_rgb(gt_rows, gt_palette)
    pred_lab = SF._rgb_to_lab(pred_rgb)

    ph, pw = pred_rgb.shape[:2]
    gh, gw = gt_rgb.shape[:2]
    candidates: List[np.ndarray] = []
    if (ph, pw) == (gh, gw):
        candidates.append(gt_rgb)
    # Check D4 symmetries matching pred shape in case etalon was saved rotated/flipped
    for flip_h in (False, True):
        for rot_k in range(4):
            g = np.rot90(gt_rgb, k=rot_k)
            if flip_h:
                g = np.fliplr(g)
            if g.shape[:2] == (ph, pw):
                candidates.append(g)
    if not candidates:
        resized = np.asarray(
            Image.fromarray(np.clip(gt_rgb, 0, 255).astype(np.uint8)).resize((pw, ph), Image.Resampling.NEAREST),
            dtype=np.float32,
        )
        candidates.append(resized)

    best_mean = 1e9
    best_med = 1e9
    for cand_rgb in candidates:
        de = SF.delta_e_2000(pred_lab, SF._rgb_to_lab(cand_rgb))
        m_val = float(np.mean(de))
        if m_val < best_mean:
            best_mean = m_val
            best_med = float(np.median(de))
    return best_mean, best_med


def load_etalons(etalons_path: Path) -> List[Dict[str, Any]]:
    if not etalons_path.exists():
        return []
    by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    anon: List[Dict[str, Any]] = []
    with etalons_path.open("r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                continue
            if not isinstance(rec, dict) or not rec.get("rows") or not rec.get("palette"):
                continue
            k = (str(rec.get("rid") or ""), str(rec.get("mark_id") or ""), str(rec.get("scheme_id") or ""))
            if k == ("", "", ""):
                anon.append(rec)
            else:
                by_key[k] = rec
    return list(by_key.values()) + anon


def _load_bundle_schemes(bundle_path: Path) -> Dict[str, Dict[str, Any]]:
    if not bundle_path.exists():
        return {}
    try:
        raw = json.loads(bundle_path.read_text(encoding="utf-8"))
        items = raw.get("items") if isinstance(raw, dict) else raw
        return {str(it["id"]): it for it in (items or []) if isinstance(it, dict) and it.get("id")}
    except Exception:
        return {}


def _resolve_scheme(rec: Dict[str, Any], work_dir: Path, bundle: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if isinstance(rec.get("base_scheme"), dict) and rec["base_scheme"].get("rows"):
        return rec["base_scheme"]
    sid = str(rec.get("scheme_id") or "").strip()
    if sid and work_dir.exists():
        wp = work_dir / f"{sid}.json"
        if wp.exists():
            try:
                wd = json.loads(wp.read_text(encoding="utf-8"))
                mat = wd.get("matrix") or {}
                if mat.get("rows"):
                    return {
                        "id": sid,
                        "name": (wd.get("meta") or {}).get("name") or sid,
                        "name_az": (wd.get("meta") or {}).get("name_az") or sid,
                        "w": int(mat.get("w") or len(mat["rows"][0])),
                        "h": int(mat.get("h") or len(mat["rows"])),
                        "rows": mat["rows"],
                        "palette": wd.get("palette") or ["#ffffff", "#1a1a1a", "#b8b8b8"],
                        "palette_names": wd.get("palette_names") or [],
                    }
            except Exception:
                pass
    if sid and sid in bundle:
        b = bundle[sid]
        mat = b.get("matrix") or b
        if mat.get("rows"):
            return {
                "id": sid,
                "name": b.get("name") or sid,
                "w": int(mat.get("w") or len(mat["rows"][0])),
                "h": int(mat.get("h") or len(mat["rows"])),
                "rows": mat["rows"],
                "palette": b.get("palette") or ["#ffffff", "#1a1a1a", "#b8b8b8"],
            }
    # Fallback: collapse target rows into 3-layer B&W structural scheme if no work scheme on disk
    rows = rec.get("rows") or []
    if rows:
        return {
            "id": sid or "etalon",
            "w": len(rows[0]),
            "h": len(rows),
            "rows": rows,
            "palette": rec.get("palette") or ["#ffffff", "#1a1a1a"],
        }
    return None


def _resolve_crop_and_carpet(
    rec: Dict[str, Any],
    img_dir: Path,
    rect_dir: Path,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if rec.get("crop_rgb") is not None:
        crop = np.asarray(rec["crop_rgb"], dtype=np.uint8)
        carp = np.asarray(rec["carpet_rgb"], dtype=np.uint8) if rec.get("carpet_rgb") is not None else crop
        return crop, carp
    if rec.get("crop_path") and Path(rec["crop_path"]).exists():
        crop = np.asarray(Image.open(rec["crop_path"]).convert("RGB"))
        return crop, crop
    rid = str(rec.get("rid") or "").strip()
    if not rid:
        return None, None
    img_p = None
    for d in (rect_dir, img_dir):
        if not d or not d.exists():
            continue
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            p = d / f"{rid}{ext}"
            if p.exists():
                img_p = p
                break
        if img_p is not None:
            break
    if img_p is None:
        return None, None
    rgb = np.asarray(Image.open(img_p).convert("RGB"))
    H, W = rgb.shape[:2]
    box = rec.get("box") or []
    if isinstance(box, (list, tuple)) and len(box) == 4:
        bx, by, bw, bh = [float(v) for v in box]
        x0 = max(0, int(round(bx * W)))
        y0 = max(0, int(round(by * H)))
        x1 = min(W, max(x0 + 4, int(round((bx + bw) * W))))
        y1 = min(H, max(y0 + 4, int(round((by + bh) * H))))
        return rgb[y0:y1, x0:x1], rgb
    return rgb, rgb


def _prepare_sample(
    rec: Dict[str, Any],
    work_dir: Path,
    img_dir: Path,
    rect_dir: Path,
    bundle: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    scheme = _resolve_scheme(rec, work_dir, bundle)
    crop_rgb, carpet_rgb = _resolve_crop_and_carpet(rec, img_dir, rect_dir)
    if scheme is None or crop_rgb is None or carpet_rgb is None:
        return None
    if crop_rgb.shape[0] < 4 or crop_rgb.shape[1] < 4:
        return None

    # Precompute orientation/alignment once per etalon since it is invariant to recolor calibration
    mat0 = SF.parse_scheme_matrix(scheme)
    ch, cw = crop_rgb.shape[:2]
    crop_asp = cw / max(float(ch), 1.0)
    best: Optional[Dict[str, Any]] = None
    for flip_h in (False, True):
        for rot_k in range(4):
            m = SF._apply_d4(mat0, rot_k, flip_h)
            mh, mw = m.shape
            sch_asp = mw / max(float(mh), 1.0)
            asp_pen = 0.18 * abs(np.log(max(sch_asp, 1e-3) / max(crop_asp, 1e-3)))
            samp = SF._sample_crop_grid(crop_rgb, mw, mh, 1.0, 1.0, 0.0, 0.0)
            lab = SF._rgb_to_lab(samp)
            sc = SF._lab_anova_r2(m, lab) + 0.35 * SF._edge_alignment(m, lab) - asp_pen
            if best is None or sc > best["score"]:
                best = {"score": sc, "mat": m, "aligned_rgb": samp, "aligned_lab": lab}
    assert best is not None

    # Pre-cache carpet palettes for each candidate palette_min_de
    pal_cache: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
    for mde in (10.0, 14.0, 18.0):
        pal_cache[mde] = SF.extract_carpet_palette(carpet_rgb, k_max=7, min_de=mde)

    return {
        "rid": str(rec.get("rid") or ""),
        "mark_id": str(rec.get("mark_id") or ""),
        "scheme_id": str(rec.get("scheme_id") or scheme.get("id") or ""),
        "crop_rgb": crop_rgb,
        "carpet_rgb": carpet_rgb,
        "scheme": scheme,
        "gt_rows": list(rec["rows"]),
        "gt_palette": list(rec["palette"]),
        "mat_orig": best["mat"],
        "aligned_rgb": best["aligned_rgb"],
        "aligned_lab": best["aligned_lab"],
        "orig_palette": list(scheme.get("palette") or ["#ffffff", "#1a1a1a"]),
        "palette_names": list(scheme.get("palette_names") or []),
        "pal_cache": pal_cache,
    }


def _eval_sample(sample: Dict[str, Any], calib: Dict[str, float], dyes: List[Dict[str, Any]]) -> Tuple[float, float]:
    mde = float(calib.get("palette_min_de", 14.0))
    cp = sample["pal_cache"].get(mde)
    if cp is None:
        cp = SF.extract_carpet_palette(sample["carpet_rgb"], k_max=7, min_de=mde)
    out_mat, pred_pal, _, _ = SF._apply_recolor_passes(
        mat_orig=sample["mat_orig"],
        aligned_rgb=sample["aligned_rgb"],
        aligned_lab=sample["aligned_lab"],
        orig_palette=sample["orig_palette"],
        palette_names=sample["palette_names"],
        dyes=dyes,
        carpet_palette=cp,
        split_regions=True,
        calib=calib,
    )
    return scheme_de00(SF.matrix_to_rows(out_mat), pred_pal, sample["gt_rows"], sample["gt_palette"])


def _tune_params_on_subset(
    subset: List[Dict[str, Any]],
    dyes: List[Dict[str, Any]],
) -> Tuple[Dict[str, float], float]:
    """Joint `(merge_de, palette_min_de)` search followed by coordinate refinement minimizing mean ΔE00."""
    best_cfg = dict(SF.DEFAULT_CALIB)
    best_score = float(np.mean([_eval_sample(s, best_cfg, dyes)[0] for s in subset]))

    # Joint search over merge_de x palette_min_de (coupled in region splitting + palette snapping)
    for mde in (10.0, 14.0, 18.0, 22.0, 28.0):
        for pmd in (10.0, 14.0, 18.0):
            cand = dict(best_cfg)
            cand["merge_de"] = float(mde)
            cand["palette_min_de"] = float(pmd)
            sc = float(np.mean([_eval_sample(s, cand, dyes)[0] for s in subset]))
            if sc + 1e-6 < best_score:
                best_score = sc
                best_cfg = cand

    grids: List[Tuple[str, List[float]]] = [
        ("thin_pct", [50.0, 65.0, 75.0, 85.0]),
        ("outline_dark_bias", [0.0, 0.35, 0.70]),
        ("palette_adj_penalty", [10.0, 18.0, 26.0]),
        ("palette_snap_max_de", [20.0, 28.0, 36.0]),
        ("merge_de", [10.0, 14.0, 18.0, 22.0, 28.0]),
        ("palette_min_de", [10.0, 14.0, 18.0]),
    ]
    for _pass in range(2):
        changed = False
        for key, vals in grids:
            for v in vals:
                cand = dict(best_cfg)
                cand[key] = float(v)
                sc = float(np.mean([_eval_sample(s, cand, dyes)[0] for s in subset]))
                if sc + 1e-6 < best_score:
                    best_score = sc
                    best_cfg = cand
                    changed = True
        if not changed:
            break
    return best_cfg, best_score


def run_calibration(
    *,
    etalons_path: Optional[Path] = None,
    work_dir: Optional[Path] = None,
    img_dir: Optional[Path] = None,
    rect_dir: Optional[Path] = None,
    out_model: Optional[Path] = None,
    out_report: Optional[Path] = None,
    samples_override: Optional[List[Dict[str, Any]]] = None,
    force_save: bool = False,
) -> Dict[str, Any]:
    """Run LOO calibration of SchemeFit on etalons, write report, and save model if improved."""
    et_p = etalons_path or (REPO_ROOT / "data" / "recolor_etalons.jsonl")
    w_dir = work_dir or (REPO_ROOT / "data" / "work")
    i_dir = img_dir or (REPO_ROOT / "data" / "rug_img")
    r_dir = rect_dir or (REPO_ROOT / "data" / "rect")
    model_p = out_model or (CPS_DIR / "models" / "schemefit_calib_v1.json")
    report_p = out_report or (REPO_ROOT / "eval_out" / "t130_schemefit_calib.md")

    dyes = SF.load_dyes()
    bundle = _load_bundle_schemes(CPS_DIR / "pixel_schemes_bundle_v2.json")

    raw_records = samples_override if samples_override is not None else load_etalons(et_p)
    samples: List[Dict[str, Any]] = []
    for rec in raw_records:
        sp = _prepare_sample(rec, w_dir, i_dir, r_dir, bundle)
        if sp is not None:
            samples.append(sp)

    now = int(time.time())
    if len(samples) < 2:
        report_p.parent.mkdir(parents=True, exist_ok=True)
        report_p.write_text(
            f"# T-130 SchemeFit Calibration Report\n\n"
            f"- Etalons file: `{et_p}`\n"
            f"- Usable etalons: `{len(samples)}` (need ≥ 2 for Leave-One-Out calibration)\n"
            f"- Status: `skipped` (keeping defaults)\n",
            encoding="utf-8",
        )
        return {
            "ok": True,
            "status": "insufficient_etalons",
            "n_etalons": len(samples),
            "improved": False,
            "report": str(report_p),
        }

    base_means: List[float] = []
    base_meds: List[float] = []
    for s in samples:
        bm, bmed = _eval_sample(s, SF.DEFAULT_CALIB, dyes)
        base_means.append(bm)
        base_meds.append(bmed)

    loo_means: List[float] = []
    loo_meds: List[float] = []
    per_item_rows: List[str] = []
    for i, held in enumerate(samples):
        train_sub = [s for j, s in enumerate(samples) if j != i]
        fold_cfg, _ = _tune_params_on_subset(train_sub, dyes)
        lm, lmed = _eval_sample(held, fold_cfg, dyes)
        loo_means.append(lm)
        loo_meds.append(lmed)
        per_item_rows.append(
            f"| {held['rid'] or i} | {held['scheme_id']} | {base_means[i]:.2f} | {lm:.2f} | {base_meds[i]:.2f} | {lmed:.2f} |"
        )

    final_cfg, full_mean = _tune_params_on_subset(samples, dyes)
    base_mean = float(np.mean(base_means))
    base_med = float(np.median(base_meds))
    loo_mean = float(np.mean(loo_means))
    loo_med = float(np.median(loo_meds))

    improved = (loo_mean + 1e-4 < base_mean) or (abs(loo_mean - base_mean) <= 1e-4 and loo_med + 1e-4 < base_med)
    saved = False
    if improved or force_save:
        model_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "v": 1,
            "trained_ts": now,
            "n_etalons": len(samples),
            "improved": bool(improved),
            "baseline_mean_de00": round(base_mean, 4),
            "baseline_median_de00": round(base_med, 4),
            "loo_mean_de00": round(loo_mean, 4),
            "loo_median_de00": round(loo_med, 4),
            "full_mean_de00": round(full_mean, 4),
            "params": {k: round(float(final_cfg[k]), 4) for k in SF.DEFAULT_CALIB},
        }
        model_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        SF.load_calibration(model_p, force_reload=True)
        saved = True

    report_p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# T-130 SchemeFit Leave-One-Out Calibration Report",
        "",
        f"- Etalons evaluated: `{len(samples)}` (source: `{et_p}`)",
        f"- Baseline (`DEFAULT_CALIB`): mean ΔE₀₀ = `{base_mean:.2f}`, median ΔE₀₀ = `{base_med:.2f}`",
        f"- Calibrated (LOO): mean ΔE₀₀ = `{loo_mean:.2f}`, median ΔE₀₀ = `{loo_med:.2f}`",
        f"- Improved on LOO: `{improved}` · Model saved: `{saved}` (`{model_p}`)",
        "",
        "## Selected Parameters",
        "```json",
        json.dumps(final_cfg, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Per-Etalon Leave-One-Out ΔE₀₀",
        "| Carpet (`rid`) | Scheme | Before Mean | LOO Mean | Before Median | LOO Median |",
        "|---|---|---:|---:|---:|---:|",
        *per_item_rows,
        "",
    ]
    report_p.write_text("\n".join(lines), encoding="utf-8")

    return {
        "ok": True,
        "status": "calibrated" if saved else "not_improved",
        "n_etalons": len(samples),
        "improved": bool(improved),
        "saved": bool(saved),
        "baseline_mean_de00": round(base_mean, 4),
        "baseline_median_de00": round(base_med, 4),
        "loo_mean_de00": round(loo_mean, 4),
        "loo_median_de00": round(loo_med, 4),
        "params": final_cfg,
        "model_path": str(model_p) if saved else None,
        "report": str(report_p),
    }


def main():
    ap = argparse.ArgumentParser(description="T-130: Leave-One-Out SchemeFit Calibration")
    ap.add_argument("--etalons", default=str(REPO_ROOT / "data" / "recolor_etalons.jsonl"))
    ap.add_argument("--work-dir", default=str(REPO_ROOT / "data" / "work"))
    ap.add_argument("--img-dir", default=str(REPO_ROOT / "data" / "rug_img"))
    ap.add_argument("--rect-dir", default=str(REPO_ROOT / "data" / "rect"))
    ap.add_argument("--out-model", default=str(CPS_DIR / "models" / "schemefit_calib_v1.json"))
    ap.add_argument("--out-report", default=str(REPO_ROOT / "eval_out" / "t130_schemefit_calib.md"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    res = run_calibration(
        etalons_path=Path(args.etalons),
        work_dir=Path(args.work_dir),
        img_dir=Path(args.img_dir),
        rect_dir=Path(args.rect_dir),
        out_model=Path(args.out_model),
        out_report=Path(args.out_report),
        force_save=args.force,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
