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
import hashlib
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
    from cps import recolor_etalons as RE
    from cps import scheme_fit as SF
except ImportError:
    import recolor_etalons as RE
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


def load_etalons_multi(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    """T-156: действующие записи (legacy + явные эталоны) без отозванных, заменённых и стилизаций."""
    return [r for r in RE.load_state(paths).records if r.get("rows") and r.get("palette")]


def load_etalons(etalons_path: Path) -> List[Dict[str, Any]]:
    return load_etalons_multi([etalons_path])


def _scan_rugs_manual_recolors(rugs_dir: Optional[Path]) -> List[Dict[str, Any]]:
    """Fallback: collect manual mark recolors stored in `data/rugs/*.json`."""
    if not rugs_dir or not rugs_dir.exists():
        return []
    out: List[Dict[str, Any]] = []
    for p in sorted(rugs_dir.glob("*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rid = str(r.get("id") or p.stem)
        for m in (r.get("marks") or []):
            rc = RE.mark_coloring(m)  # стилизация проекта сюда не попадает
            if not rc:
                continue
            out.append({
                "rid": rid,
                "mark_id": str(m.get("id") or ""),
                "scheme_id": str(m.get("scheme") or ""),
                "box": m.get("box") or [],
                "angle": int(m.get("angle") or 0),
                "flip": int(m.get("flip") or 0),
                "palette": list(rc["palette"]),
                "rows": list(rc["rows"]),
                "ts": int(rc.get("t") or r.get("updated") or 0),
                "source": "rug_mark_recolor",
            })
    return out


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
    # T-168: без исходной схемы пример исключается (no_scheme) — целевые rows не могут быть входом
    return None


def _resolve_image_path(
    rec: Dict[str, Any],
    img_dir: Path,
    rect_dir: Path,
    *,
    img_resolver: Optional[Any] = None,
    raw_resolver: Optional[Any] = None,
    rect_resolver: Optional[Any] = None,
    source_paths: Optional[Dict[str, str]] = None,
) -> Optional[Path]:
    """T-168/T-180: единый поиск пути изображения с учётом `space` (без подмены raw на rect)."""
    rid = str(rec.get("rid") or "").strip()
    if not rid:
        return None
    space = rec.get("space")
    space_key = space if space in ("raw", "rect") else ""
    img_p: Optional[Path] = None

    if space in ("raw", "rect"):
        resolver = raw_resolver if space == "raw" else rect_resolver
        if space == "raw":
            search_dirs = [img_dir]
        else:
            search_dirs = [rect_dir]
            if rect_dir and rect_dir.parent / "rug_rect" != rect_dir:
                search_dirs.insert(0, rect_dir.parent / "rug_rect")
    else:
        resolver = img_resolver
        search_dirs = [rect_dir, img_dir]
        if rect_dir and rect_dir.parent.exists() and rect_dir.parent / "rug_rect" != rect_dir:
            search_dirs.insert(0, rect_dir.parent / "rug_rect")

    if resolver is not None:
        try:
            rp = resolver(rid)
            if rp and Path(rp).exists():
                img_p = Path(rp)
        except Exception:
            img_p = None
    elif source_paths:
        rec_p = source_paths.get(f"{rid}:{space_key}")
        if rec_p and Path(rec_p).exists():
            img_p = Path(rec_p)

    if img_p is None and not (space in ("raw", "rect") and resolver is not None):
        for d in search_dirs:
            if not d or not d.exists():
                continue
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                p = d / f"{rid}{ext}"
                if p.exists():
                    img_p = p
                    break
            if img_p is not None:
                break
    return img_p


def _crop_from_rgb(
    rgb: np.ndarray,
    rec: Dict[str, Any],
    rid: str,
    rugs_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    H, W = rgb.shape[:2]
    box = rec.get("box") or []
    if (not isinstance(box, (list, tuple)) or len(box) != 4) and rugs_dir and rugs_dir.exists():
        rp_json = rugs_dir / f"{rid}.json"
        mid = str(rec.get("mark_id") or "")
        if rp_json.exists() and mid:
            try:
                rj = json.loads(rp_json.read_text(encoding="utf-8"))
                mk = next((m for m in (rj.get("marks") or []) if m.get("id") == mid), None)
                if mk and isinstance(mk.get("box"), (list, tuple)) and len(mk["box"]) == 4:
                    box = mk["box"]
            except Exception:
                pass
    if isinstance(box, (list, tuple)) and len(box) == 4:
        bx, by, bw, bh = [float(v) for v in box]
        x0 = max(0, int(round(bx * W)))
        y0 = max(0, int(round(by * H)))
        x1 = min(W, max(x0 + 4, int(round((bx + bw) * W))))
        y1 = min(H, max(y0 + 4, int(round((by + bh) * H))))
        return rgb[y0:y1, x0:x1], rgb
    return rgb, rgb


def _resolve_crop_and_carpet(
    rec: Dict[str, Any],
    img_dir: Path,
    rect_dir: Path,
    *,
    rugs_dir: Optional[Path] = None,
    img_resolver: Optional[Any] = None,
    raw_resolver: Optional[Any] = None,
    rect_resolver: Optional[Any] = None,
    source_paths: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if rec.get("crop_rgb") is not None:
        crop = np.asarray(rec["crop_rgb"], dtype=np.uint8)
        carp = np.asarray(rec["carpet_rgb"], dtype=np.uint8) if rec.get("carpet_rgb") is not None else crop
        return crop, carp
    if rec.get("crop_path") and Path(rec["crop_path"]).exists():
        with Image.open(rec["crop_path"]) as im:
            crop = np.asarray(im.convert("RGB"))
        return crop, crop
    rid = str(rec.get("rid") or "").strip()
    img_p = _resolve_image_path(
        rec, img_dir, rect_dir,
        img_resolver=img_resolver, raw_resolver=raw_resolver, rect_resolver=rect_resolver,
        source_paths=source_paths,
    )
    if img_p is None:
        return None, None
    with Image.open(img_p) as im:
        rgb = np.asarray(im.convert("RGB"))
    return _crop_from_rgb(rgb, rec, rid, rugs_dir=rugs_dir)


def _prepare_sample(
    rec: Dict[str, Any],
    work_dir: Path,
    img_dir: Path,
    rect_dir: Path,
    bundle: Dict[str, Dict[str, Any]],
    *,
    rugs_dir: Optional[Path] = None,
    img_resolver: Optional[Any] = None,
    raw_resolver: Optional[Any] = None,
    rect_resolver: Optional[Any] = None,
    skip_reasons: Optional[Dict[str, int]] = None,
) -> Optional[Dict[str, Any]]:
    scheme = _resolve_scheme(rec, work_dir, bundle)
    if scheme is None:
        if skip_reasons is not None:
            skip_reasons["no_scheme"] = skip_reasons.get("no_scheme", 0) + 1
        return None
    crop_rgb, carpet_rgb = _resolve_crop_and_carpet(
        rec, img_dir, rect_dir, rugs_dir=rugs_dir, img_resolver=img_resolver, raw_resolver=raw_resolver, rect_resolver=rect_resolver
    )
    if crop_rgb is None or carpet_rgb is None:
        if skip_reasons is not None:
            why = {"raw": "no_raw_image", "rect": "no_rect_image"}.get(rec.get("space"), "no_image")
            skip_reasons[why] = skip_reasons.get(why, 0) + 1
        return None
    if crop_rgb.shape[0] < 4 or crop_rgb.shape[1] < 4:
        if skip_reasons is not None:
            skip_reasons["bad_crop"] = skip_reasons.get("bad_crop", 0) + 1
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

    # Pre-split connected regions once per etalon (invariant to all calibration params)
    pre_split = None
    if len(np.unique(best["mat"])) <= 4:
        pre_split = SF._split_connected_regions(best["mat"], outline_idx=1, min_region_px=6)

    return {
        "rid": str(rec.get("rid") or ""),
        "mark_id": str(rec.get("mark_id") or ""),
        "scheme_id": str(rec.get("scheme_id") or scheme.get("id") or ""),
        "scheme": scheme,
        "gt_rows": list(rec["rows"]),
        "gt_palette": list(rec["palette"]),
        "mat_orig": best["mat"],
        "aligned_rgb": best["aligned_rgb"],
        "aligned_lab": best["aligned_lab"],
        "orig_palette": list(scheme.get("palette") or ["#ffffff", "#1a1a1a"]),
        "palette_names": list(scheme.get("palette_names") or []),
        "pal_cache": pal_cache,
        "pre_split": pre_split,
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
        skip_dyes=True,
        pre_split=sample.get("pre_split"),
    )
    return scheme_de00(SF.matrix_to_rows(out_mat), pred_pal, sample["gt_rows"], sample["gt_palette"])


def _candidate_configs() -> List[Dict[str, float]]:
    """Build compact, diverse calibration grid (joint merge_de x palette_min_de + single-axis sweeps)."""
    cfgs: List[Dict[str, float]] = []
    seen: set[Tuple[Tuple[str, float], ...]] = set()

    def add(c: Dict[str, float]) -> None:
        key = tuple((k, round(float(c[k]), 4)) for k in sorted(SF.DEFAULT_CALIB))
        if key not in seen:
            seen.add(key)
            cfgs.append({k: float(c[k]) for k in SF.DEFAULT_CALIB})

    add(SF.DEFAULT_CALIB)
    for mde in (10.0, 14.0, 18.0, 22.0, 28.0):
        for pmd in (10.0, 14.0, 18.0):
            c = dict(SF.DEFAULT_CALIB)
            c["merge_de"] = mde
            c["palette_min_de"] = pmd
            add(c)
    for mde in (10.0, 14.0, 18.0, 22.0):
        for tp in (50.0, 65.0, 75.0, 85.0):
            for odb in (0.0, 0.35, 0.70):
                c = dict(SF.DEFAULT_CALIB)
                c["merge_de"] = mde
                c["thin_pct"] = tp
                c["outline_dark_bias"] = odb
                add(c)
    for pen in (10.0, 18.0, 26.0):
        for smax in (20.0, 28.0, 36.0):
            c = dict(SF.DEFAULT_CALIB)
            c["palette_adj_penalty"] = pen
            c["palette_snap_max_de"] = smax
            add(c)
    return cfgs


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _collect_raw_records(
    et_list: Sequence[Path],
    rg_dir: Optional[Path],
    *,
    verified_only: bool = False,
) -> Tuple[List[Dict[str, Any]], Any]:
    state = RE.load_state(et_list)
    raw_records = load_etalons_multi(et_list)
    seen_keys = {(str(r.get("rid") or ""), str(r.get("mark_id") or ""), str(r.get("scheme_id") or "")) for r in raw_records}
    if not verified_only and rg_dir and rg_dir.exists():
        for mr in _scan_rugs_manual_recolors(rg_dir):
            mk = (mr["rid"], mr["mark_id"], mr["scheme_id"])
            if mk not in seen_keys and (mr["rid"], mr["mark_id"]) not in state.decided:
                raw_records.append(mr)
                seen_keys.add(mk)
    return raw_records, state


def _sha256_rgb(rgb: np.ndarray) -> str:
    h, w = rgb.shape[:2]
    st = hashlib.sha256()
    st.update(f"{w}x{h}:".encode("ascii"))
    st.update(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
    return st.hexdigest()


def inspect_calibration_dataset(
    *,
    etalons_paths: Sequence[Path],
    work_dir: Optional[Path] = None,
    img_dir: Optional[Path] = None,
    rect_dir: Optional[Path] = None,
    rugs_dir: Optional[Path] = None,
    bundle_path: Optional[Path] = None,
    img_resolver: Optional[Any] = None,
    raw_resolver: Optional[Any] = None,
    rect_resolver: Optional[Any] = None,
    source_paths: Optional[Dict[str, str]] = None,
    verified_only: bool = False,
    records_override: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """T-178/T-180: Вычислить фактический состав и SHA-256 отпечаток пригодной выборки калибровки.

    Включает содержимое фактически используемого изображения (декодируется и хэшируется
    один раз на уникальный путь источника за проход). Не подменяет raw на rect.
    """
    w_dir = work_dir or (REPO_ROOT / "data" / "work")
    i_dir = img_dir or (REPO_ROOT / "data" / "rug_img")
    r_dir = rect_dir or (REPO_ROOT / "data" / "rug_rect")
    rg_dir = rugs_dir or (i_dir.parent / "rugs")
    b_path = bundle_path or (CPS_DIR / "pixel_schemes_bundle_v2.json")
    bundle = _load_bundle_schemes(b_path)

    if records_override is not None:
        raw_records = list(records_override)
        state = RE.load_state(etalons_paths)
    else:
        raw_records, state = _collect_raw_records(etalons_paths, rg_dir, verified_only=verified_only)

    skip_reasons: Dict[str, int] = {}
    usable_entries: List[Dict[str, Any]] = []
    usable_ts: List[float] = []
    resolved_sources: Dict[str, str] = {}
    # Кэш декодирования и хэша пикселей: один раз на уникальный путь источника за проход
    img_cache: Dict[Path, Tuple[np.ndarray, str]] = {}
    n_verified = 0
    n_legacy = 0

    for rec in raw_records:
        if verified_only and rec.get("purpose") != "reference":
            skip_reasons["legacy_excluded_verified_only"] = skip_reasons.get("legacy_excluded_verified_only", 0) + 1
            continue
        if not rec.get("rows") or not rec.get("palette"):
            skip_reasons["empty_payload"] = skip_reasons.get("empty_payload", 0) + 1
            continue
        scheme = _resolve_scheme(rec, w_dir, bundle)
        if scheme is None:
            skip_reasons["no_scheme"] = skip_reasons.get("no_scheme", 0) + 1
            continue

        rid = str(rec.get("rid") or "").strip()
        space = rec.get("space")
        space_key = space if space in ("raw", "rect") else ""
        image_sha = ""
        if rec.get("crop_rgb") is not None:
            crop_rgb = np.asarray(rec["crop_rgb"], dtype=np.uint8)
            image_sha = _sha256_rgb(crop_rgb)
        elif rec.get("crop_path") and Path(rec["crop_path"]).exists():
            cp = Path(rec["crop_path"]).resolve()
            if cp not in img_cache:
                with Image.open(cp) as im:
                    rgb = np.asarray(im.convert("RGB"))
                img_cache[cp] = (rgb, _sha256_rgb(rgb))
            crop_rgb, image_sha = img_cache[cp]
        else:
            img_p = _resolve_image_path(
                rec, i_dir, r_dir,
                img_resolver=img_resolver, raw_resolver=raw_resolver, rect_resolver=rect_resolver,
                source_paths=source_paths,
            )
            if img_p is None:
                why = {"raw": "no_raw_image", "rect": "no_rect_image"}.get(space, "no_image")
                skip_reasons[why] = skip_reasons.get(why, 0) + 1
                continue
            rp = img_p.resolve()
            if rp not in img_cache:
                with Image.open(rp) as im:
                    rgb = np.asarray(im.convert("RGB"))
                img_cache[rp] = (rgb, _sha256_rgb(rgb))
            rgb, image_sha = img_cache[rp]
            resolved_sources[f"{rid}:{space_key}"] = str(rp)
            crop_rgb, _ = _crop_from_rgb(rgb, rec, rid, rugs_dir=rg_dir)

        if crop_rgb.shape[0] < 4 or crop_rgb.shape[1] < 4:
            skip_reasons["bad_crop"] = skip_reasons.get("bad_crop", 0) + 1
            continue

        box = rec.get("box") or []
        norm_box = [round(float(x), 5) for x in box] if isinstance(box, (list, tuple)) and len(box) == 4 else []
        ts_val = float(rec.get("ts") or rec.get("t") or 0.0)
        usable_ts.append(ts_val)
        if rec.get("purpose") == "reference":
            n_verified += 1
        else:
            n_legacy += 1
        usable_entries.append({
            "rid": rid,
            "mark_id": str(rec.get("mark_id") or ""),
            "scheme_id": str(rec.get("scheme_id") or ""),
            "purpose": str(rec.get("purpose") or ""),
            "source": str(rec.get("source") or "jsonl"),
            "space": space_key,
            "ts": ts_val,
            "box": norm_box,
            "image_sha": image_sha,
            "payload_sha": _sha256_json({"rows": rec.get("rows") or [], "palette": rec.get("palette") or []}),
            "scheme_sha": _sha256_json({
                "w": scheme.get("w"),
                "h": scheme.get("h"),
                "rows": (scheme.get("matrix") or {}).get("rows") or scheme.get("rows") or [],
            }),
        })

    usable_entries.sort(key=lambda e: (e["rid"], e["mark_id"], e["scheme_id"], e["source"], e["payload_sha"]))
    fingerprint = _sha256_json({"verified_only": bool(verified_only), "usable": usable_entries})
    revoked_ts = [float(r.get("ts") or r.get("t") or 0.0) for r in getattr(state, "revoked_records", [])]

    return {
        "dataset_fingerprint": fingerprint,
        "verified_only": bool(verified_only),
        "usable_count": len(usable_entries),
        "n_verified": n_verified,
        "n_legacy": n_legacy,
        "skip_reasons": skip_reasons,
        "resolved_sources": resolved_sources,
        "unique_images_hashed": len(img_cache),
        "latest_usable_ts": max(usable_ts) if usable_ts else 0.0,
        "latest_revoked_ts": max(revoked_ts) if revoked_ts else 0.0,
    }


def run_calibration(
    *,
    etalons_path: Optional[Path] = None,
    etalons_paths: Optional[Sequence[Path]] = None,
    work_dir: Optional[Path] = None,
    img_dir: Optional[Path] = None,
    rect_dir: Optional[Path] = None,
    rugs_dir: Optional[Path] = None,
    img_resolver: Optional[Any] = None,
    raw_resolver: Optional[Any] = None,
    rect_resolver: Optional[Any] = None,
    verified_only: bool = False,
    out_model: Optional[Path] = None,
    out_report: Optional[Path] = None,
    samples_override: Optional[List[Dict[str, Any]]] = None,
    force_save: bool = False,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run LOO calibration of SchemeFit on etalons, write report, and save model if improved."""
    et_p = etalons_path or (REPO_ROOT / "data" / "recolor_etalons.jsonl")
    et_list = list(etalons_paths) if etalons_paths else [et_p]
    w_dir = work_dir or (REPO_ROOT / "data" / "work")
    i_dir = img_dir or (REPO_ROOT / "data" / "rug_img")
    r_dir = rect_dir or (REPO_ROOT / "data" / "rug_rect")
    rg_dir = rugs_dir or (i_dir.parent / "rugs")
    model_p = out_model or (CPS_DIR / "models" / "schemefit_calib_v1.json")
    report_p = out_report or (REPO_ROOT / "eval_out" / "t130_schemefit_calib.md")

    dyes = SF.load_dyes()
    bundle = _load_bundle_schemes(CPS_DIR / "pixel_schemes_bundle_v2.json")

    if samples_override is not None:
        raw_records = list(samples_override)
        state = RE.load_state(et_list)
        ds_info = inspect_calibration_dataset(
            etalons_paths=et_list, work_dir=w_dir, img_dir=i_dir, rect_dir=r_dir, rugs_dir=rg_dir,
            img_resolver=img_resolver, raw_resolver=raw_resolver, rect_resolver=rect_resolver,
            verified_only=verified_only, records_override=raw_records,
        )
    else:
        raw_records, state = _collect_raw_records(et_list, rg_dir, verified_only=verified_only)
        ds_info = inspect_calibration_dataset(
            etalons_paths=et_list, work_dir=w_dir, img_dir=i_dir, rect_dir=r_dir, rugs_dir=rg_dir,
            img_resolver=img_resolver, raw_resolver=raw_resolver, rect_resolver=rect_resolver,
            verified_only=verified_only, records_override=raw_records,
        )

    if verified_only:
        raw_records = [r for r in raw_records if r.get("purpose") == "reference"]

    dataset_dirs = {
        "work_dir": str(w_dir),
        "img_dir": str(i_dir),
        "rect_dir": str(r_dir),
        "rugs_dir": str(rg_dir),
    }

    skip_reasons: Dict[str, int] = {}
    samples: List[Dict[str, Any]] = []
    n_verified = 0
    for rec in raw_records:
        sp = _prepare_sample(
            rec, w_dir, i_dir, r_dir, bundle,
            rugs_dir=rg_dir, img_resolver=img_resolver, raw_resolver=raw_resolver, rect_resolver=rect_resolver, skip_reasons=skip_reasons,
        )
        if sp is not None:
            samples.append(sp)
            n_verified += rec.get("purpose") == "reference"

    now = int(time.time())
    if len(samples) < 2:
        report_p.parent.mkdir(parents=True, exist_ok=True)
        report_p.write_text(
            f"# T-130 SchemeFit Calibration Report\n\n"
            f"- Etalons sources: `{[str(p) for p in et_list]}` (`raw={len(raw_records)}`)\n"
            f"- Usable etalons: `{len(samples)}` (need ≥ 2 for Leave-One-Out calibration)\n"
            f"- Skipped reasons: `{json.dumps(skip_reasons)}`\n"
            f"- Status: `skipped` (keeping defaults)\n",
            encoding="utf-8",
        )
        return {
            "ok": True,
            "status": "insufficient_etalons",
            "raw_etalons": len(raw_records),
            "n_etalons": len(samples),
            "n_verified": n_verified,
            "n_legacy": len(samples) - n_verified,
            "skipped_reasons": skip_reasons,
            "improved": False,
            "report": str(report_p),
        }

    cfgs = _candidate_configs()
    n_cfg = len(cfgs)
    n_smp = len(samples)
    mean_mat = np.zeros((n_cfg, n_smp), dtype=np.float64)
    med_mat = np.zeros((n_cfg, n_smp), dtype=np.float64)
    for ci, cfg in enumerate(cfgs):
        for si, s in enumerate(samples):
            m_val, md_val = _eval_sample(s, cfg, dyes)
            mean_mat[ci, si] = m_val
            med_mat[ci, si] = md_val
        if progress_cb is not None:
            try:
                progress_cb(ci + 1, n_cfg)
            except Exception:
                pass

    base_means = mean_mat[0].tolist()
    base_meds = med_mat[0].tolist()

    loo_means: List[float] = []
    loo_meds: List[float] = []
    per_item_rows: List[str] = []
    total_mean_per_cfg = mean_mat.sum(axis=1)
    for i, held in enumerate(samples):
        # Exact LOO selection: minimize mean ΔE00 over all j != i
        loo_train_means = (total_mean_per_cfg - mean_mat[:, i]) / max(1, n_smp - 1)
        best_ci = int(np.argmin(loo_train_means))
        lm = float(mean_mat[best_ci, i])
        lmed = float(med_mat[best_ci, i])
        loo_means.append(lm)
        loo_meds.append(lmed)
        per_item_rows.append(
            f"| {held['rid'] or i} | {held['scheme_id']} | {base_means[i]:.2f} | {lm:.2f} | {base_meds[i]:.2f} | {lmed:.2f} |"
        )

    best_full_ci = int(np.argmin(mean_mat.mean(axis=1)))
    final_cfg = dict(cfgs[best_full_ci])
    full_mean = float(mean_mat[best_full_ci].mean())
    base_mean = float(np.mean(base_means))
    base_med = float(np.median(base_meds))
    loo_mean = float(np.mean(loo_means))
    loo_med = float(np.median(loo_meds))

    improved = (loo_mean + 1e-4 < base_mean) or (abs(loo_mean - base_mean) <= 1e-4 and loo_med + 1e-4 < base_med)
    best_candidate_params = {k: round(float(final_cfg[k]), 4) for k in SF.DEFAULT_CALIB}
    default_params = {k: round(float(SF.DEFAULT_CALIB[k]), 4) for k in SF.DEFAULT_CALIB}

    # принятая модель = не дефолтные параметры; load_calibration понимает и плоский формат
    previous = SF.load_calibration(model_p, force_reload=True)  # нет файла или он битый → дефолт

    if improved or force_save:
        deployed_params = dict(best_candidate_params)
        status = "calibrated"
        model_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "v": 1,
            "trained_ts": now,
            "n_etalons": len(samples),
            "improved": bool(improved),
            "forced": bool(force_save and not improved),
            "status": status,
            "baseline_mean_de00": round(base_mean, 4),
            "baseline_median_de00": round(base_med, 4),
            "loo_mean_de00": round(loo_mean, 4),
            "loo_median_de00": round(loo_med, 4),
            "full_mean_de00": round(full_mean, 4),
            "params": deployed_params,
            "best_candidate_params": best_candidate_params,
            "verified_only": bool(verified_only),
            "dataset_fingerprint": ds_info["dataset_fingerprint"],
            "skip_reasons": ds_info["skip_reasons"],
            "dataset_dirs": dataset_dirs,
            "resolved_sources": ds_info["resolved_sources"],
            "last_check": {
                "ts": now,
                "n_etalons": len(samples),
                "verified_only": bool(verified_only),
                "dataset_fingerprint": ds_info["dataset_fingerprint"],
                "skip_reasons": ds_info["skip_reasons"],
                "resolved_sources": ds_info["resolved_sources"],
                "baseline_mean_de00": round(base_mean, 4),
                "loo_mean_de00": round(loo_mean, 4),
                "best_candidate_params": best_candidate_params,
            },
        }
        model_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        SF.load_calibration(model_p, force_reload=True)
        saved = True
    elif previous != SF.DEFAULT_CALIB:
        # При отсутствии выигрыша не затираем ранее принятую модель без force_save
        deployed_params = {k: round(float(previous[k]), 4) for k in SF.DEFAULT_CALIB}
        status = "not_improved_kept_existing"
        saved = False  # параметры не заменены
        old = json.loads(model_p.read_text(encoding="utf-8"))
        old = old if isinstance(old.get("params"), dict) else {}
        payload = {
            **old,
            "v": 1,
            "trained_ts": now,
            "n_etalons": len(samples),
            "status": status,
            "params": deployed_params,
            "verified_only": bool(verified_only),
            "dataset_fingerprint": ds_info["dataset_fingerprint"],
            "skip_reasons": ds_info["skip_reasons"],
            "dataset_dirs": dataset_dirs,
            "accepted_ts": old.get("accepted_ts", old.get("trained_ts")),
            "accepted_n_etalons": old.get("accepted_n_etalons", old.get("n_etalons")),
            "last_check": {
                "ts": now,
                "n_etalons": len(samples),
                "verified_only": bool(verified_only),
                "dataset_fingerprint": ds_info["dataset_fingerprint"],
                "skip_reasons": ds_info["skip_reasons"],
                "baseline_mean_de00": round(base_mean, 4),
                "loo_mean_de00": round(loo_mean, 4),
                "best_candidate_params": best_candidate_params,
            },
        }
        model_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        SF.load_calibration(model_p, force_reload=True)
    else:
        deployed_params = dict(default_params)
        status = "checked_default_optimal"
        model_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "v": 1,
            "trained_ts": now,
            "n_etalons": len(samples),
            "improved": False,
            "status": status,
            "baseline_mean_de00": round(base_mean, 4),
            "baseline_median_de00": round(base_med, 4),
            "loo_mean_de00": round(loo_mean, 4),
            "loo_median_de00": round(loo_med, 4),
            "full_mean_de00": round(full_mean, 4),
            "params": deployed_params,
            "best_candidate_params": best_candidate_params,
            "verified_only": bool(verified_only),
            "dataset_fingerprint": ds_info["dataset_fingerprint"],
            "skip_reasons": ds_info["skip_reasons"],
            "dataset_dirs": dataset_dirs,
            "resolved_sources": ds_info["resolved_sources"],
            "last_check": {
                "ts": now,
                "n_etalons": len(samples),
                "verified_only": bool(verified_only),
                "dataset_fingerprint": ds_info["dataset_fingerprint"],
                "skip_reasons": ds_info["skip_reasons"],
                "resolved_sources": ds_info["resolved_sources"],
                "baseline_mean_de00": round(base_mean, 4),
                "loo_mean_de00": round(loo_mean, 4),
                "best_candidate_params": best_candidate_params,
            },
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
        f"- Improved on LOO: `{improved}` · Status: `{status}` · Model saved: `{saved}` (`{model_p}`)",
        "",
        "## Deployed Parameters",
        "```json",
        json.dumps(deployed_params, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Best Full-Set Candidate",
        "```json",
        json.dumps(best_candidate_params, ensure_ascii=False, indent=2),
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
        "status": status,
        "n_etalons": len(samples),
        "n_verified": n_verified,
        "n_legacy": len(samples) - n_verified,
        "improved": bool(improved),
        "saved": bool(saved),
        "baseline_mean_de00": round(base_mean, 4),
        "baseline_median_de00": round(base_med, 4),
        "loo_mean_de00": round(loo_mean, 4),
        "loo_median_de00": round(loo_med, 4),
        "params": deployed_params,
        "deployed_params": deployed_params,
        "best_candidate_params": best_candidate_params,
        "verified_only": bool(verified_only),
        "dataset_fingerprint": ds_info["dataset_fingerprint"],
        "skip_reasons": ds_info["skip_reasons"],
        "resolved_sources": ds_info["resolved_sources"],
        "unique_images_hashed": ds_info["unique_images_hashed"],
        "model_path": str(model_p) if model_p.exists() else None,
        "report": str(report_p),
    }


def main():
    ap = argparse.ArgumentParser(description="T-130: Leave-One-Out SchemeFit Calibration")
    ap.add_argument("--etalons", default=str(REPO_ROOT / "data" / "recolor_etalons.jsonl"))
    ap.add_argument("--work-dir", default=str(REPO_ROOT / "data" / "work"))
    ap.add_argument("--img-dir", default=str(REPO_ROOT / "data" / "rug_img"))
    ap.add_argument("--rect-dir", default=str(REPO_ROOT / "data" / "rug_rect"))
    ap.add_argument("--out-model", default=str(CPS_DIR / "models" / "schemefit_calib_v1.json"))
    ap.add_argument("--out-report", default=str(REPO_ROOT / "eval_out" / "t130_schemefit_calib.md"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verified-only", action="store_true", help="T-150: только явно проверенные эталоны")
    args = ap.parse_args()
    res = run_calibration(
        etalons_paths=RE.log_paths(Path(args.etalons)),  # оба журнала: отзыв может лежать во втором
        work_dir=Path(args.work_dir),
        img_dir=Path(args.img_dir),
        rect_dir=Path(args.rect_dir),
        out_model=Path(args.out_model),
        out_report=Path(args.out_report),
        force_save=args.force,
        verified_only=args.verified_only,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
