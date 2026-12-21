"""Zone-aware element search & scheme suggestion (`T-025`).

Enhances manual selection element/scheme suggestions in Studio:
  1. Zone awareness (`field` vs `border`):
     - In `border`, uses rectangular aspect-preserving crops (never clipping elongated
       border rapports with an oval), evaluates 4 rotations (0/90/180/270 deg), and
       filters/boosts candidates with `role == "border"`.
     - In `field`, uses standard 112x112 oval crops (`crop_oval_bgr`).
  2. Prototype adaptation / fine-tuning on confirmed manual `marks` + optional
     cached top-20 reranking hook.
  3. Fast inference (`<= 1.5 s`, typically `< 30 ms` on precomputed bank).

Pure `numpy` + `Pillow` (no hard `cv2`/`torch` dependency), isolated from `cps/rugs.py`.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
DICT_PATH = REPO_ROOT / "cps" / "models" / "dictionary.json"

CROP_SIZE = 112


def _resize_np(arr: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize `(H, W)` or `(H, W, C)` uint8/float32 array to `(new_w, new_h)` via Pillow."""
    w_new, h_new = size
    if arr.dtype != np.uint8:
        pil = Image.fromarray(arr.astype(np.float32))
        return np.asarray(pil.resize((w_new, h_new), Image.BILINEAR), dtype=np.float32)
    pil = Image.fromarray(arr)
    return np.asarray(pil.resize((w_new, h_new), Image.BILINEAR), dtype=np.uint8)


def detect_zone(
    box: Sequence[float],
    field_bbox: Optional[Sequence[float]] = None,
) -> str:
    """Infer whether normalized selection `box=[x, y, w, h]` lies in `border` or `field`."""
    x, y, bw, bh = [float(v) for v in box[:4]]
    cx, cy = x + bw / 2.0, y + bh / 2.0

    if field_bbox is not None and len(field_bbox) >= 4:
        fx, fy, fw, fh = [float(v) for v in field_bbox[:4]]
        margin = 0.015
        if cx < fx - margin or cx > fx + fw + margin or cy < fy - margin or cy > fy + fh + margin:
            return "border"
        return "field"

    aspect = max(bw / max(bh, 1e-4), bh / max(bw, 1e-4))
    near_edge = cx < 0.16 or cx > 0.84 or cy < 0.16 or cy > 0.84
    if near_edge or aspect >= 2.2:
        return "border"
    return "field"


def crop_oval_bgr(
    img_bgr: np.ndarray,
    box: Sequence[float],
    size: int = CROP_SIZE,
    ctx: float = 0.15,
) -> np.ndarray:
    """Standard CARPETS.WIKI 112x112 oval crop on neutral gray=127 background."""
    h, w = img_bgr.shape[:2]
    x, y, bw, bh = [float(v) for v in box[:4]]
    cx, cy = (x + bw / 2.0) * w, (y + bh / 2.0) * h
    side = max(4.0, max(bw * w, bh * h) * (1.0 + 2.0 * ctx))

    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x1 = int(round(cx + side / 2.0))
    y1 = int(round(cy + side / 2.0))

    # Pad with edge replication if crop extends beyond image
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)
    src = img_bgr
    if pad_l or pad_t or pad_r or pad_b:
        src = np.pad(img_bgr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
        x0 += pad_l
        x1 += pad_l
        y0 += pad_t
        y1 += pad_t

    patch = src[max(0, y0):max(1, y1), max(0, x0):max(1, x1)]
    resized = _resize_np(patch, (size, size))

    mask_img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask_img)
    rx = max(2, int(round(bw * w / side * size / 2.0)))
    ry = max(2, int(round(bh * h / side * size / 2.0)))
    cx_m, cy_m = size // 2, size // 2
    draw.ellipse((cx_m - rx, cy_m - ry, cx_m + rx, cy_m + ry), fill=255)
    mask = np.asarray(mask_img, dtype=np.uint8)
    return np.where(mask[:, :, None] > 0, resized, np.uint8(127))


def crop_border_rect_bgr(
    img_bgr: np.ndarray,
    box: Sequence[float],
    size: int = CROP_SIZE,
    pad: float = 0.08,
) -> np.ndarray:
    """Aspect-preserving rectangular crop on neutral gray=127 (no oval clipping for borders)."""
    h, w = img_bgr.shape[:2]
    x, y, bw, bh = [float(v) for v in box[:4]]
    x0 = max(0, int(round((x - pad * bw) * w)))
    y0 = max(0, int(round((y - pad * bh) * h)))
    x1 = min(w, int(round((x + (1.0 + pad) * bw) * w)))
    y1 = min(h, int(round((y + (1.0 + pad) * bh) * h)))
    if x1 <= x0 or y1 <= y0:
        return np.full((size, size, 3), 127, dtype=np.uint8)

    patch = img_bgr[y0:y1, x0:x1]
    ph, pw = patch.shape[:2]
    scale = min(size / max(1, pw), size / max(1, ph))
    nw = max(1, int(round(pw * scale)))
    nh = max(1, int(round(ph * scale)))
    resized = _resize_np(patch, (nw, nh))
    canvas = np.full((size, size, 3), 127, dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def crop_zone_aware(
    img_bgr: np.ndarray,
    box: Sequence[float],
    zone: str,
    size: int = CROP_SIZE,
) -> np.ndarray:
    if zone == "border":
        return crop_border_rect_bgr(img_bgr, box, size=size)
    return crop_oval_bgr(img_bgr, box, size=size, ctx=0.15)


def rot4_views(img_bgr: np.ndarray) -> List[Tuple[int, np.ndarray]]:
    """Return 4 canonical rotations `(angle_deg, img_bgr)`."""
    return [(k * 90, np.rot90(img_bgr, k).copy()) for k in range(4)]


def d4_views(img_bgr: np.ndarray) -> List[Tuple[int, np.ndarray]]:
    """Return 8 dihedral D4 views `(angle_deg, img_bgr)` (4 rotations x {id, flip})."""
    flip = img_bgr[:, ::-1, :].copy()
    return (
        [(k * 90, np.rot90(img_bgr, k).copy()) for k in range(4)]
        + [(k * 90, np.rot90(flip, k).copy()) for k in range(4)]
    )


def pool_embeddings(embs: Sequence[np.ndarray], eps: float = 1e-8) -> np.ndarray:
    """L2-normalized mean of one or more same-rug repeat crop embeddings."""
    arr = np.stack([np.asarray(e, dtype=np.float32) for e in embs], axis=0)
    mean_v = arr.mean(axis=0)
    norm = float(np.linalg.norm(mean_v))
    return (mean_v / norm).astype(np.float32) if norm > eps else mean_v.astype(np.float32)


def render_scheme_bgr(scheme: Dict[str, Any], size: int = CROP_SIZE) -> np.ndarray:
    """Render a scheme dict (`w`, `h`, `rows`, `palette`) into a `size x size` BGR image."""
    w, h = int(scheme["w"]), int(scheme["h"])
    rows = scheme["rows"]
    pal = scheme.get("palette") or ["#ffffff", "#1a1a1a", "#b8b8b8"]
    bgr_pal: List[Tuple[int, int, int]] = []
    for hx in pal:
        hx = hx.lstrip("#")
        if len(hx) == 6:
            bgr_pal.append((int(hx[4:6], 16), int(hx[2:4], 16), int(hx[0:2], 16)))
        else:
            bgr_pal.append((255, 255, 255))

    canvas = np.full((h, w, 3), 127, dtype=np.uint8)
    for j, row in enumerate(rows[:h]):
        for i in range(min(w, len(row))):
            ch = row[i]
            idx = 0 if ch == "." else int(ch, 36)
            if 0 <= idx < len(bgr_pal):
                canvas[j, i] = bgr_pal[idx]

    scale = min(size / max(1, w), size / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    pil = Image.fromarray(canvas).resize((nw, nh), Image.NEAREST)
    out = np.full((size, size, 3), 127, dtype=np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = np.asarray(pil, dtype=np.uint8)
    return out


def extract_visual_descriptor(img_bgr: np.ndarray) -> np.ndarray:
    """Fast, deterministic 192-d multi-grid structural + color descriptor (L2-normalized)."""
    small = np.asarray(Image.fromarray(img_bgr).resize((32, 32), Image.BILINEAR), dtype=np.float32) / 255.0
    # BGR -> luminance
    gray = 0.114 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.299 * small[:, :, 2]
    g_norm = (gray - float(gray.mean())) / (float(gray.std()) + 1e-4)

    gy, gx = np.gradient(g_norm)
    mag = np.sqrt(gx * gx + gy * gy)

    lum_8x8 = _resize_np(g_norm, (8, 8)).reshape(-1)
    gx_4 = _resize_np(np.abs(gx).astype(np.float32), (4, 4)).reshape(-1)
    gy_4 = _resize_np(np.abs(gy).astype(np.float32), (4, 4)).reshape(-1)
    mag_4 = _resize_np(mag.astype(np.float32), (4, 4)).reshape(-1)

    col_4 = (np.asarray(Image.fromarray((small * 255).astype(np.uint8)).resize((4, 4), Image.BILINEAR), dtype=np.float32) / 255.0).reshape(-1)

    ang = (np.arctan2(gy, gx) + np.pi) * (16.0 / np.pi)
    bins = np.clip(ang.astype(np.int32), 0, 31)
    hist = np.bincount(bins.reshape(-1), weights=mag.reshape(-1), minlength=32).astype(np.float32)
    hist = hist / (float(hist.sum()) + 1e-5)

    vec = np.concatenate([lum_8x8, gx_4, gy_4, mag_4, col_4, hist]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


def extract_cpu_v3_descriptor(img_bgr: np.ndarray) -> np.ndarray:
    """Improved pure-CPU 240-d descriptor (numpy + Pillow only, zero cv2/torch).

    Combines contrast-stretched luminance structure (8x8), multi-scale gradient
    energy (3x4x4), strictly rotation-invariant radial ring profile (16-d),
    illumination-invariant opponent chromaticity grids & histograms (64-d),
    gradient orientation histogram (32-d), and fine Laplacian energy (4x4).
    """
    arr = np.asarray(Image.fromarray(img_bgr).resize((48, 48), Image.BILINEAR), dtype=np.float32) / 255.0
    b, g, r = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    lo, hi = float(np.percentile(gray, 2)), float(np.percentile(gray, 98))
    g_stretch = np.clip((gray - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    g_norm = (g_stretch - float(g_stretch.mean())) / (float(g_stretch.std()) + 1e-4)

    gy, gx = np.gradient(g_norm)
    mag = np.sqrt(gx * gx + gy * gy)

    lum_8 = _resize_np(g_norm, (8, 8)).reshape(-1) * 1.15
    gx_4 = _resize_np(np.abs(gx).astype(np.float32), (4, 4)).reshape(-1) * 0.75
    gy_4 = _resize_np(np.abs(gy).astype(np.float32), (4, 4)).reshape(-1) * 0.75
    mag_4 = _resize_np(mag.astype(np.float32), (4, 4)).reshape(-1) * 0.90

    yy, xx = np.mgrid[0:48, 0:48].astype(np.float32)
    rad = np.sqrt(((xx - 23.5) / 24.0) ** 2 + ((yy - 23.5) / 24.0) ** 2)
    ring_feats: List[float] = []
    for k in range(8):
        rm = (rad >= k / 8.0) & (rad < (k + 1) / 8.0)
        if np.any(rm):
            ring_feats.append(float(g_norm[rm].mean()))
            ring_feats.append(float(mag[rm].mean()))
        else:
            ring_feats.extend([0.0, 0.0])
    radial = np.asarray(ring_feats, dtype=np.float32) * 0.6

    rg = (r - g) / (r + g + b + 0.15)
    yb = (0.5 * (r + g) - b) / (r + g + b + 0.15)
    rg_4 = _resize_np(rg.astype(np.float32), (4, 4)).reshape(-1) * 1.4
    yb_4 = _resize_np(yb.astype(np.float32), (4, 4)).reshape(-1) * 1.4

    sat = np.sqrt(rg * rg + yb * yb)
    hue = (np.arctan2(yb, rg) + np.pi) * (16.0 / (2.0 * np.pi))
    h_bins = np.clip(hue.astype(np.int32), 0, 15)
    h_hist = np.bincount(h_bins.reshape(-1), weights=sat.reshape(-1), minlength=16).astype(np.float32)
    h_hist = h_hist / (float(h_hist.sum()) + 1e-5) * 1.2

    l_bins = np.clip((g_stretch * 16.0).astype(np.int32), 0, 15)
    l_hist = np.bincount(l_bins.reshape(-1), minlength=16).astype(np.float32)
    l_hist = l_hist / (float(l_hist.sum()) + 1e-5) * 0.8

    ang = (np.arctan2(gy, gx) + np.pi) * (16.0 / np.pi)
    o_bins = np.clip(ang.astype(np.int32), 0, 31)
    o_hist = np.bincount(o_bins.reshape(-1), weights=mag.reshape(-1), minlength=32).astype(np.float32)
    o_hist = o_hist / (float(o_hist.sum()) + 1e-5) * 1.0

    lap = (
        np.roll(g_norm, 1, 0) + np.roll(g_norm, -1, 0)
        + np.roll(g_norm, 1, 1) + np.roll(g_norm, -1, 1)
        - 4.0 * g_norm
    )
    lap_4 = _resize_np(np.abs(lap).astype(np.float32), (4, 4)).reshape(-1) * 0.45

    vec = np.concatenate([lum_8, gx_4, gy_4, mag_4, radial, rg_4, yb_4, h_hist, l_hist, o_hist, lap_4]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


def load_dictionary_roles(dict_path: Path = DICT_PATH) -> Dict[str, Dict[str, Any]]:
    """Map motif id -> `{role, az, en, ru}` from `cps/models/dictionary.json`."""
    if not dict_path.exists():
        return {}
    items = json.loads(dict_path.read_text(encoding="utf-8")).get("items") or []
    return {
        x["id"]: {
            "role": x.get("role") or "unknown",
            "az": x.get("az") or x["id"],
            "en": x.get("en") or x["id"],
            "ru": x.get("ru") or x["id"],
        }
        for x in items
    }


class ZoneAwareSuggestIndex:
    """In-memory index supporting zone filtering, 4-rotation matching, and marks adaptation."""

    def __init__(
        self,
        schemes: Sequence[Dict[str, Any]],
        dict_meta: Optional[Dict[str, Dict[str, Any]]] = None,
        embed_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        self.dict_meta = dict_meta if dict_meta is not None else load_dictionary_roles()
        self.embed_fn = embed_fn or extract_visual_descriptor
        self.schemes: List[Dict[str, Any]] = []
        self.scheme_vecs: Optional[np.ndarray] = None
        self.marks_vecs: Optional[np.ndarray] = None
        self.marks_meta: List[Dict[str, Any]] = []
        self._rerank_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._build_schemes(schemes)

    def _build_schemes(self, schemes: Sequence[Dict[str, Any]]) -> None:
        vecs: List[np.ndarray] = []
        meta: List[Dict[str, Any]] = []
        for s in schemes:
            img = s.get("img_bgr")
            if img is None:
                continue
            sid = s["id"]
            motif_id = s.get("motif") or sid
            dinfo = self.dict_meta.get(motif_id) or {}
            role = s.get("role") or dinfo.get("role") or "field"
            vecs.append(self.embed_fn(img))
            meta.append({
                "id": sid,
                "motif": motif_id,
                "role": role,
                "az": s.get("az") or dinfo.get("az") or motif_id,
                "en": s.get("en") or dinfo.get("en") or motif_id,
                "ru": s.get("ru") or dinfo.get("ru") or motif_id,
            })
        self.schemes = meta
        if vecs:
            self.scheme_vecs = np.stack(vecs).astype(np.float32)
        else:
            self.scheme_vecs = np.zeros((0, 192), dtype=np.float32)

    def fit_marks_prototypes(self, marks: Sequence[Dict[str, Any]]) -> int:
        """Adapt/fine-tune index with confirmed manual `marks` prototypes."""
        vecs: List[np.ndarray] = []
        meta: List[Dict[str, Any]] = []
        for m in marks:
            img = m.get("img_bgr")
            motif_id = m.get("motif")
            if img is None or not motif_id:
                continue
            dinfo = self.dict_meta.get(motif_id) or {}
            role = m.get("role") or dinfo.get("role") or "field"
            vecs.append(self.embed_fn(img))
            meta.append({
                "motif": motif_id,
                "rug_id": m.get("rug_id") or "",
                "role": role,
                "az": dinfo.get("az") or motif_id,
                "en": dinfo.get("en") or motif_id,
                "ru": dinfo.get("ru") or motif_id,
            })
        self.marks_meta = meta
        self.marks_vecs = np.stack(vecs).astype(np.float32) if vecs else None
        self._rerank_cache.clear()
        return len(meta)

    def suggest(
        self,
        img_bgr: np.ndarray,
        box: Sequence[float],
        *,
        zone: Optional[str] = None,
        field_bbox: Optional[Sequence[float]] = None,
        exclude_rug_id: Optional[str] = None,
        top_k: int = 6,
        use_rot4: bool = True,
        use_d4: bool = False,
        extra_crops: Optional[Sequence[np.ndarray]] = None,
        filter_by_zone: bool = True,
        reranker: Optional[Callable[[np.ndarray, List[Dict[str, Any]]], List[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """Return top-k motif/scheme suggestions with zone awareness and <=1.5s latency.

        When `extra_crops` (confirmed repeats of the same motif on the *same* rug)
        are provided, query vectors are L2-normalized averages per orientation.
        """
        t0 = time.perf_counter()
        resolved_zone = zone or detect_zone(box, field_bbox=field_bbox)
        crop = crop_zone_aware(img_bgr, box, resolved_zone)

        if use_d4:
            views = d4_views(crop)
        elif use_rot4:
            views = rot4_views(crop)
        else:
            views = [(0, crop)]
        q_vecs = np.stack([self.embed_fn(v) for _, v in views]).astype(np.float32)  # [R, D]

        if extra_crops:
            all_sets = [q_vecs]
            for ec in extra_crops:
                if ec is None:
                    continue
                if use_d4:
                    ev = d4_views(ec)
                elif use_rot4:
                    ev = rot4_views(ec)
                else:
                    ev = [(0, ec)]
                all_sets.append(np.stack([self.embed_fn(v) for _, v in ev]).astype(np.float32))
            q_vecs = np.stack([pool_embeddings([s[r] for s in all_sets]) for r in range(len(views))]).astype(np.float32)

        best_by_motif: Dict[str, Dict[str, Any]] = {}

        if self.scheme_vecs is not None and len(self.schemes):
            # Use float32 einsum to avoid spurious macOS Accelerate fp64 matmul RuntimeWarnings
            sim_mat = np.einsum("nd,rd->nr", self.scheme_vecs.astype(np.float32), q_vecs)
            best_rot_idx = np.argmax(sim_mat, axis=1)
            best_sim = sim_mat[np.arange(len(self.schemes)), best_rot_idx]

            for idx, sm in enumerate(self.schemes):
                role = sm["role"]
                if filter_by_zone and resolved_zone == "border" and role != "border":
                    continue
                if filter_by_zone and resolved_zone == "field" and role == "border":
                    continue
                score = float(best_sim[idx])
                mid = sm["motif"]
                rot_deg = views[int(best_rot_idx[idx])][0]
                if mid not in best_by_motif or score > best_by_motif[mid]["score"]:
                    best_by_motif[mid] = {
                        "motif": mid,
                        "scheme_id": sm["id"],
                        "role": role,
                        "az": sm["az"],
                        "en": sm["en"],
                        "ru": sm["ru"],
                        "score": round(score, 4),
                        "best_rotation": rot_deg,
                        "source": "scheme",
                    }

        if self.marks_vecs is not None and len(self.marks_meta):
            sim_m = np.einsum("nd,rd->nr", self.marks_vecs.astype(np.float32), q_vecs)
            best_rot_m = np.argmax(sim_m, axis=1)
            best_sim_m = sim_m[np.arange(len(self.marks_meta)), best_rot_m]
            for idx, mm in enumerate(self.marks_meta):
                if exclude_rug_id and mm.get("rug_id") == exclude_rug_id:
                    continue
                role = mm["role"]
                if filter_by_zone and resolved_zone == "border" and role != "border":
                    continue
                if filter_by_zone and resolved_zone == "field" and role == "border":
                    continue
                score = float(best_sim_m[idx]) + 0.05
                mid = mm["motif"]
                rot_deg = views[int(best_rot_m[idx])][0]
                if mid not in best_by_motif or score > best_by_motif[mid]["score"]:
                    best_by_motif[mid] = {
                        "motif": mid,
                        "scheme_id": "",
                        "role": role,
                        "az": mm["az"],
                        "en": mm["en"],
                        "ru": mm["ru"],
                        "score": round(score, 4),
                        "best_rotation": rot_deg,
                        "source": "marks_prototype",
                    }

        ranked = sorted(best_by_motif.values(), key=lambda x: -x["score"])[:20]

        if reranker is not None and ranked:
            ckey = hashlib.sha1(crop.tobytes()).hexdigest()[:16] + f":{resolved_zone}"
            if ckey in self._rerank_cache:
                ranked = self._rerank_cache[ckey]
            else:
                ranked = reranker(crop, ranked)
                self._rerank_cache[ckey] = ranked

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "zone": resolved_zone,
            "latency_ms": elapsed_ms,
            "candidates": ranked[:top_k],
        }


def install_elem_suggest_routes(app: Any, index_provider: Callable[[], ZoneAwareSuggestIndex]) -> None:
    """Register `/api/open/elem_suggest_v2_health` and `POST /api/elem_suggest_v2`."""
    from fastapi import Body
    from fastapi.responses import JSONResponse

    @app.get("/api/open/elem_suggest_v2_health")
    def elem_suggest_v2_health():
        idx = index_provider()
        return {
            "ok": True,
            "schemes": len(idx.schemes),
            "marks_prototypes": len(idx.marks_meta),
        }

    @app.post("/api/elem_suggest_v2")
    def api_elem_suggest_v2(payload: Dict[str, Any] = Body(...)):
        box = payload.get("box") or [0.25, 0.25, 0.2, 0.2]
        zone = payload.get("zone")
        field_bbox = payload.get("field_bbox")
        top_k = int(payload.get("top_k") or 6)
        img_path = payload.get("img_path")
        if not img_path or not Path(img_path).exists():
            return JSONResponse({"error": "img_path required"}, status_code=400)
        img = np.asarray(Image.open(str(img_path)).convert("RGB"))[:, :, ::-1].copy()
        idx = index_provider()
        return idx.suggest(img, box, zone=zone, field_bbox=field_bbox, top_k=top_k)
