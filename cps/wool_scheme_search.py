"""Production Sim-to-Real Scheme Search (`cps/wool_scheme_search.py`).

Pure numpy inference (< 2 ms per query on CPU, zero torch dependency) using:
  - `cps/models/wool_mlp_bank.npz`: precomputed projected `wool_synth` bank `(1183, 6, 256)` float16
    + pure-numpy weights of `ResidualProjector` (`encode_photo`).
  - Integrates `knot_scale.size_factor` (`T-038`), `zone_search.zone_factor` (`T-041`),
    aspect-ratio guard, and strict B&W<->color family deduplication (`T-049`).

Accepts `(K, 768)` DINOv3-S embeddings (e.g. 4 or 8 rotations from `element_embed.emb_rot`),
projects them into the 256-dim Sim-to-Real space, and returns ranked scheme candidates.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CPS_DIR = Path(__file__).resolve().parent
DEFAULT_BANK_PATH = CPS_DIR / "models" / "wool_mlp_bank.npz"


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact GELU activation in pure numpy via vectorized math.erf."""
    v_erf = np.frompyfunc(math.erf, 1, 1)
    erf_val = np.asarray(v_erf(x / math.sqrt(2.0)), dtype=np.float32)
    return 0.5 * x * (1.0 + erf_val)


class WoolSchemeSearcher:
    """Fast pure-numpy searcher matching DINOv3-S crop embeddings against 1,183 wool_synth schemes."""

    def __init__(self, bank_path: Optional[Path] = None) -> None:
        self.bank_path = Path(bank_path) if bank_path else DEFAULT_BANK_PATH
        self._loaded = False
        self.bank: Optional[np.ndarray] = None  # [N, P, 256] float32
        self.ids: List[str] = []
        self.wh: Optional[np.ndarray] = None    # [N, 2]
        self.motifs: List[str] = []
        self.families: List[str] = []
        self.weights: Dict[str, np.ndarray] = {}
        self.zones: Optional[List[str]] = None

    def available(self) -> bool:
        return self.bank_path.exists()

    def load(self) -> bool:
        if self._loaded:
            return self.bank is not None
        self._loaded = True
        if not self.bank_path.exists():
            return False
        with np.load(self.bank_path, allow_pickle=False) as z:
            self.bank = z["bank"].astype(np.float32)
            self.ids = [str(s) for s in z["ids"]]
            self.wh = z["wh"].astype(np.float32)
            self.motifs = [str(s) for s in z["motifs"]]
            self.families = [str(s) for s in z["families"]]
            self.weights = {
                k: z[k].astype(np.float32)
                for k in ("ln_w", "ln_b", "l1_w", "l1_b", "l2_w", "l2_b", "skip_w", "pd_w", "pd_b")
            }
        try:
            from cps import zone_search as ZS
            self.zones = [ZS.scheme_zone(fid, None, (int(w), int(h))) for fid, (w, h) in zip(self.ids, self.wh)]
        except Exception:
            try:
                import zone_search as ZS
                self.zones = [ZS.scheme_zone(fid, None, (int(w), int(h))) for fid, (w, h) in zip(self.ids, self.wh)]
            except Exception:
                self.zones = ["field"] * len(self.ids)
        return True

    def encode_photo(self, emb_768: np.ndarray) -> np.ndarray:
        """Project `(R, 768)` or `(768,)` DINOv3-S embedding into L2-normalized 256-dim Sim-to-Real space."""
        if not self.load():
            raise RuntimeError(f"wool_mlp_bank not found at {self.bank_path}")
        x = np.asarray(emb_768, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        w = self.weights
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            xn = ((x - mu) / np.sqrt(var + 1e-5) * w["ln_w"] + w["ln_b"]).astype(np.float64)
            h1 = _gelu(xn @ w["l1_w"].astype(np.float64).T + w["l1_b"].astype(np.float64))
            h = (h1 @ w["l2_w"].astype(np.float64).T + w["l2_b"].astype(np.float64)) + (x.astype(np.float64) @ w["skip_w"].astype(np.float64).T)
            out = h + 0.35 * (_gelu(h) @ w["pd_w"].astype(np.float64).T + w["pd_b"].astype(np.float64))
        norms = np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)
        return (out / norms).astype(np.float32)

    def search_from_emb(
        self,
        emb_768: np.ndarray,
        *,
        aspect: float = 1.0,
        est: Optional[Dict[str, Any]] = None,
        zone: Optional[str] = None,
        limit: int = 12,
        dedup_family: bool = True,
    ) -> List[Dict[str, Any]]:
        """Rank all 1,183 schemes given `(R, 768)` DINOv3-S embeddings of a crop."""
        if not self.load() or self.bank is None or self.wh is None:
            return []
        q_proj = self.encode_photo(emb_768)  # [R, 256]

        # Max cosine over query orientations, then 0.6 * top1 + 0.4 * top2 over 6 historical palettes
        sim_wp = np.einsum("npd,rd->npr", self.bank, q_proj).max(axis=2)  # [N, P]
        if sim_wp.shape[1] >= 2:
            sim_sorted = np.sort(sim_wp, axis=1)
            sim_wool = 0.6 * sim_sorted[:, -1] + 0.4 * sim_sorted[:, -2]
        else:
            sim_wool = sim_wp[:, 0]

        asp_c = max(float(aspect), 1.0 / max(float(aspect), 1e-3))
        asp_s = np.maximum(self.wh[:, 0] / np.maximum(self.wh[:, 1], 1.0), self.wh[:, 1] / np.maximum(self.wh[:, 0], 1.0))
        asp_pen = np.exp(-0.35 * np.abs(np.log(asp_c / np.maximum(asp_s, 1e-3))))

        N = len(self.ids)
        ks_fac = np.ones(N, dtype=np.float32)
        if est and est.get("w") and est.get("h"):
            try:
                from cps.knot_scale import size_factor
            except ImportError:
                from knot_scale import size_factor
            for i in range(N):
                ks_fac[i] = float(size_factor(est, (int(self.wh[i, 0]), int(self.wh[i, 1]))))

        z_fac = np.ones(N, dtype=np.float32)
        if zone and self.zones:
            try:
                from cps import zone_search as ZS
                zf_fn = ZS.zone_factor
            except Exception:
                try:
                    import zone_search as ZS
                    zf_fn = ZS.zone_factor
                except Exception:
                    zf_fn = lambda qz, sz: 1.35 if qz == sz else (0.75 if qz in ("field", "border") and sz in ("field", "border") else 1.0)
            z_fac = np.array([zf_fn(zone, sz) for sz in self.zones], dtype=np.float32)

        scores = np.maximum(sim_wool, 0.0) * (0.75 + 0.25 * asp_pen) * ks_fac * z_fac
        order = np.argsort(-scores)

        out: List[Dict[str, Any]] = []
        seen_fams = set()
        for idx in order:
            fam = self.families[idx]
            if dedup_family:
                if fam in seen_fams:
                    continue
                seen_fams.add(fam)
            out.append({
                "id": self.ids[idx],
                "motif": self.motifs[idx],
                "family_id": fam,
                "score": round(float(scores[idx]), 4),
                "raw_sim": round(float(sim_wool[idx]), 4),
                "kw": int(self.wh[idx, 0]),
                "kh": int(self.wh[idx, 1]),
                "size_f": round(float(ks_fac[idx]), 3),
                "zone": self.zones[idx] if self.zones else "field",
            })
            if len(out) >= limit:
                break
        return out


_DEFAULT_SEARCHER: Optional[WoolSchemeSearcher] = None


def get_searcher() -> WoolSchemeSearcher:
    global _DEFAULT_SEARCHER
    if _DEFAULT_SEARCHER is None:
        _DEFAULT_SEARCHER = WoolSchemeSearcher()
    return _DEFAULT_SEARCHER


def suggest_for_shape_hint(
    img_bgr: np.ndarray,
    box: Sequence[float],
    smeta: Dict[str, Dict[str, Any]],
    est: Optional[Dict[str, Any]] = None,
    zone: Optional[str] = None,
    limit: int = 8,
    ee_mod: Any = None,
) -> Optional[List[Dict[str, Any]]]:
    """Drop-in Sim-to-Real scheme suggestions for `/api/rugs/{rid}/shape_hint`.

    Uses `element_embed` (`dinov3_elem`, 112x112 oval) + pure-numpy `wool_mlp_bank.npz`.
    Returns `None` if `dinov3_elem` or bank isn't loaded yet so caller falls back cleanly.
    """
    searcher = get_searcher()
    if not searcher.available():
        return None
    if ee_mod is None:
        try:
            import element_embed as ee_mod  # type: ignore
        except ImportError:
            try:
                from cps import element_embed as ee_mod  # type: ignore
            except ImportError:
                return None
    if not ee_mod.available("match"):
        return None
    try:
        small_img = ee_mod.small(img_bgr, "match")
        emb = ee_mod.emb_rot(small_img, box, "match")
    except Exception:
        return None
    if emb is None or len(emb) == 0:
        return None

    h, w = img_bgr.shape[:2]
    aspect = (float(box[2]) * w) / max(float(box[3]) * h, 1.0)
    raw = searcher.search_from_emb(emb, aspect=aspect, est=est, zone=zone, limit=limit * 2, dedup_family=True)

    out: List[Dict[str, Any]] = []
    seen = set()
    for it in raw:
        fid = it["id"]
        m = smeta.get(fid) or {}
        key = m.get("motif") or (m.get("name") or it["motif"] or fid).strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "id": fid,
            "name": m.get("name") or "",
            "motif": m.get("motif") or "",
            "done": bool(m.get("done")),
            "score": round(float(it["score"]), 3),
            "angle": 0,
            "flip": 0,
            "kw": it["kw"],
            "kh": it["kh"],
            "size_f": it["size_f"],
            "zone": it["zone"],
            "engine": "wool_mlp",
        })
        if len(out) >= limit:
            break
    return out or None
