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
BRIDGE_BANK_PATH = CPS_DIR / "models" / "scheme_bridge_t108.npz"
MOTIF_BANK_PATH = CPS_DIR / "models" / "motif_names_t109.npz"


def resolve_scheme_bank_path(bank_path: Optional[Path] = None) -> Path:
    """Prefer `scheme_bridge_t108.npz` when present, falling back to `wool_mlp_bank.npz`."""
    if bank_path is not None:
        return Path(bank_path)
    if BRIDGE_BANK_PATH.exists():
        return BRIDGE_BANK_PATH
    return DEFAULT_BANK_PATH


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact GELU activation in pure numpy via vectorized math.erf."""
    v_erf = np.frompyfunc(math.erf, 1, 1)
    erf_val = np.asarray(v_erf(x / math.sqrt(2.0)), dtype=np.float32)
    return 0.5 * x * (1.0 + erf_val)


def pool_query_embeddings(embs: Sequence[np.ndarray], eps: float = 1e-9) -> np.ndarray:
    """Pool one or more same-rug repeat crop embeddings into an L2-normalized `(R, D)` array.

    Each element may be `(D,)` or `(R, D)`. Verified on `motif_names_t109.npz` to lift
    cross-carpet Top-1 from 65.99% -> 71.60% (raw) and 72.66% (centered), MRR 0.7202 -> 0.7861.
    """
    if not embs:
        raise ValueError("embs must be non-empty")
    mats = []
    for e in embs:
        a = np.asarray(e, dtype=np.float32)
        if a.ndim == 1:
            a = a[None, :]
        norms = np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), eps)
        mats.append(a / norms)
    # If all repeats share the same shape (R, D), average per orientation; otherwise mean across all rows
    shapes = {m.shape for m in mats}
    if len(shapes) == 1:
        pooled = np.mean(np.stack(mats, axis=0), axis=0)
    else:
        pooled = np.mean(np.concatenate(mats, axis=0), axis=0, keepdims=True)
    norms = np.maximum(np.linalg.norm(pooled, axis=-1, keepdims=True), eps)
    return (pooled / norms).astype(np.float32)


class WoolSchemeSearcher:
    """Fast pure-numpy searcher matching crop embeddings against scheme banks (`scheme_bridge_t108.npz` -> `wool_mlp_bank.npz`)."""

    def __init__(self, bank_path: Optional[Path] = None, fallback_path: Optional[Path] = None) -> None:
        self.explicit_path = Path(bank_path) if bank_path else None
        self.bank_path = resolve_scheme_bank_path(bank_path)
        self.fallback_path = Path(fallback_path) if fallback_path else DEFAULT_BANK_PATH
        self._fallback_searcher: Optional["WoolSchemeSearcher"] = None
        self._loaded = False
        self.bank: Optional[np.ndarray] = None  # [N, P, D] float32
        self.ids: List[str] = []
        self.wh: Optional[np.ndarray] = None    # [N, 2]
        self.motifs: List[str] = []
        self.families: List[str] = []
        self.weights: Dict[str, np.ndarray] = {}
        self.proj_kind: str = "identity"
        self.engine_name: str = "wool_mlp"
        self.zones: Optional[List[str]] = None

    def available(self) -> bool:
        return self.bank_path.exists() or self.fallback_path.exists()

    def load(self) -> bool:
        if self._loaded:
            return self.bank is not None
        self._loaded = True
        if not self.bank_path.exists():
            if self.explicit_path is None and self.fallback_path.exists():
                self.bank_path = self.fallback_path
            else:
                return False
        with np.load(self.bank_path, allow_pickle=False) as z:
            self.bank = z["bank"].astype(np.float32)
            if self.bank.ndim == 2:
                self.bank = self.bank[:, None, :]
            self.ids = [str(s) for s in z["ids"]]
            self.wh = z["wh"].astype(np.float32) if "wh" in z else np.full((len(self.ids), 2), 24.0, dtype=np.float32)
            self.motifs = [str(s) for s in z["motifs"]] if "motifs" in z else [""] * len(self.ids)
            self.families = [str(s) for s in z["families"]] if "families" in z else list(self.ids)
            mlp_keys = ("ln_w", "ln_b", "l1_w", "l1_b", "l2_w", "l2_b", "skip_w", "pd_w", "pd_b")
            if all(k in z for k in mlp_keys):
                self.weights = {k: z[k].astype(np.float32) for k in mlp_keys}
                self.proj_kind = "mlp"
            elif "proj_w" in z:
                self.weights = {
                    "proj_w": z["proj_w"].astype(np.float32),
                    "proj_b": z["proj_b"].astype(np.float32) if "proj_b" in z else np.zeros(z["proj_w"].shape[0], dtype=np.float32),
                }
                self.proj_kind = "linear"
            else:
                self.weights = {}
                self.proj_kind = "identity"
            if "engine" in z:
                eng = z["engine"]
                self.engine_name = str(eng.item() if hasattr(eng, "item") else eng)
            elif "scheme_bridge" in self.bank_path.name:
                self.engine_name = "scheme_bridge_t108"
            else:
                self.engine_name = "wool_mlp"
        try:
            from cps import zone_search as ZS
            self.zones = [ZS.scheme_zone(fid, {"motif": mot}, (int(w), int(h))) for fid, mot, (w, h) in zip(self.ids, self.motifs, self.wh)]
        except Exception:
            try:
                import zone_search as ZS
                self.zones = [ZS.scheme_zone(fid, {"motif": mot}, (int(w), int(h))) for fid, mot, (w, h) in zip(self.ids, self.motifs, self.wh)]
            except Exception:
                self.zones = ["field"] * len(self.ids)
        return True

    def encode_photo(self, emb: np.ndarray) -> np.ndarray:
        """Project `(R, D)` or `(D,)` crop embedding into L2-normalized bank space."""
        if not self.load() or self.bank is None:
            raise RuntimeError(f"scheme bank not found at {self.bank_path}")
        x = np.asarray(emb, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        w = self.weights
        if self.proj_kind == "mlp" and x.shape[-1] == w["ln_w"].shape[0]:
            mu = x.mean(axis=-1, keepdims=True)
            var = x.var(axis=-1, keepdims=True)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                xn = ((x - mu) / np.sqrt(var + 1e-5) * w["ln_w"] + w["ln_b"]).astype(np.float64)
                h1 = _gelu(xn @ w["l1_w"].astype(np.float64).T + w["l1_b"].astype(np.float64))
                h = (h1 @ w["l2_w"].astype(np.float64).T + w["l2_b"].astype(np.float64)) + (x.astype(np.float64) @ w["skip_w"].astype(np.float64).T)
                out = h + 0.35 * (_gelu(h) @ w["pd_w"].astype(np.float64).T + w["pd_b"].astype(np.float64))
        elif self.proj_kind == "linear" and x.shape[-1] == w["proj_w"].shape[1]:
            out = x.astype(np.float64) @ w["proj_w"].astype(np.float64).T + w["proj_b"].astype(np.float64)
        elif x.shape[-1] == self.bank.shape[-1]:
            out = x.astype(np.float64)
        else:
            raise ValueError(f"Embedding dim {x.shape[-1]} incompatible with {self.bank_path.name} (expected bank dim {self.bank.shape[-1]})")
        norms = np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)
        return (out / norms).astype(np.float32)

    def _get_fallback(self) -> Optional["WoolSchemeSearcher"]:
        if self.bank_path == self.fallback_path or not self.fallback_path.exists():
            return None
        if self._fallback_searcher is None:
            self._fallback_searcher = WoolSchemeSearcher(bank_path=self.fallback_path, fallback_path=self.fallback_path)
        return self._fallback_searcher

    def search_from_emb(
        self,
        emb_768: np.ndarray,
        *,
        aspect: float = 1.0,
        est: Optional[Dict[str, Any]] = None,
        zone: Optional[str] = None,
        zone_weight: float = 0.0,
        limit: int = 12,
        dedup_family: bool = True,
        extra_embs: Optional[Sequence[np.ndarray]] = None,
    ) -> List[Dict[str, Any]]:
        """Rank schemes given `(R, D)` embeddings of a crop (falls back to `wool_mlp_bank.npz` if dim mismatches).

        If `extra_embs` (confirmed repeats of the same motif on the same rug) are provided,
        they are L2-normalized and averaged with `emb_768` before projection/matching.
        `zone_weight` blends `zone_search.zone_factor` with `1.0` (default `0.0`: disabled,
        because the raw `0.45x` penalty dropped Top-1 from 78.34% -> 68.86% on 1,034 real
        `dinov3_elem` rectified marks by penalizing elongated field motifs such as `t104_f04`).
        """
        if not self.load() or self.bank is None or self.wh is None:
            fb = self._get_fallback()
            return fb.search_from_emb(
                emb_768, aspect=aspect, est=est, zone=zone, zone_weight=zone_weight,
                limit=limit, dedup_family=dedup_family, extra_embs=extra_embs,
            ) if fb else []
        q_in = pool_query_embeddings([emb_768, *list(extra_embs)]) if extra_embs else emb_768
        try:
            q_proj = self.encode_photo(q_in)  # [R, D]
        except ValueError:
            fb = self._get_fallback()
            if fb is not None:
                return fb.search_from_emb(
                    emb_768, aspect=aspect, est=est, zone=zone, zone_weight=zone_weight,
                    limit=limit, dedup_family=dedup_family, extra_embs=extra_embs,
                )
            return []

        # Max cosine over query orientations, then 0.6 * top1 + 0.4 * top2 over bank palettes/rotations
        sim_wp = np.einsum("npd,rd->npr", self.bank, q_proj).max(axis=2)  # [N, P]
        if sim_wp.shape[1] >= 2 and self.engine_name == "wool_mlp":
            sim_sorted = np.sort(sim_wp, axis=1)
            sim_wool = 0.6 * sim_sorted[:, -1] + 0.4 * sim_sorted[:, -2]
        elif sim_wp.shape[1] >= 2:
            sim_wool = sim_wp.max(axis=1)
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
        if zone and zone_weight > 0.0 and self.zones:
            try:
                from cps import zone_search as ZS
                zf_fn = ZS.zone_factor
            except Exception:
                try:
                    import zone_search as ZS
                    zf_fn = ZS.zone_factor
                except Exception:
                    zf_fn = lambda qz, sz: 1.35 if qz == sz else (0.75 if qz in ("field", "border") and sz in ("field", "border") else 1.0)
            raw_zf = np.array([zf_fn(zone, sz) for sz in self.zones], dtype=np.float32)
            z_fac = 1.0 + float(zone_weight) * (raw_zf - 1.0)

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
                "engine": self.engine_name,
            })
            if len(out) >= limit:
                break
        return out


class MotifNamesBank:
    """Compact CPU k-NN bank (`cps/models/motif_names_t109.npz`) for T-109 motif naming."""

    def __init__(self, bank_path: Optional[Path] = None) -> None:
        self.bank_path = Path(bank_path) if bank_path else MOTIF_BANK_PATH
        self._loaded = False
        self.embs: Optional[np.ndarray] = None  # [M, D]
        self.bank_mean: Optional[np.ndarray] = None  # [1, D]
        self.motifs: List[str] = []
        self.names: List[str] = []
        self.schemes: List[str] = []
        self.proj_w: Optional[np.ndarray] = None
        self.proj_b: Optional[np.ndarray] = None

    def available(self) -> bool:
        return self.bank_path.exists()

    def load(self) -> bool:
        if self._loaded:
            return self.embs is not None
        self._loaded = True
        if not self.bank_path.exists():
            return False
        with np.load(self.bank_path, allow_pickle=False) as z:
            embs = z["embs"].astype(np.float32)
            norms = np.maximum(np.linalg.norm(embs, axis=-1, keepdims=True), 1e-9)
            self.embs = embs / norms
            self.bank_mean = self.embs.mean(axis=0, keepdims=True).astype(np.float32)
            self.motifs = [str(s) for s in z["motifs"]]
            self.names = [str(s) for s in z["names"]] if "names" in z else list(self.motifs)
            self.schemes = [str(s) for s in z["schemes"]] if "schemes" in z else [""] * len(self.motifs)
            self.proj_w = z["proj_w"].astype(np.float32) if "proj_w" in z else None
            self.proj_b = z["proj_b"].astype(np.float32) if "proj_b" in z else None
        return True

    def predict_from_emb(
        self,
        emb: np.ndarray,
        *,
        top_k_nn: int = 15,
        limit: int = 5,
        extra_embs: Optional[Sequence[np.ndarray]] = None,
        center: bool = False,
    ) -> List[Dict[str, Any]]:
        """Predict motif names via k-NN voting over `motif_names_t109.npz`.

        Optional `extra_embs` enables intra-rug multi-repeat query pooling and
        `center=True` applies mean-centering to both bank and query (verified to lift
        cross-carpet retrieval from Top-1 65.99%/MRR 0.7202 to 72.66%/MRR 0.7861).
        """
        if not self.load() or self.embs is None or len(self.embs) == 0:
            return []
        x = pool_query_embeddings([emb, *list(extra_embs)]) if extra_embs else np.asarray(emb, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if self.proj_w is not None and x.shape[-1] == self.proj_w.shape[1]:
            x = x @ self.proj_w.T + (self.proj_b if self.proj_b is not None else 0.0)
        elif x.shape[-1] != self.embs.shape[-1]:
            return []
        if center and self.bank_mean is not None:
            b_mat = self.embs - self.bank_mean
            b_mat = b_mat / np.maximum(np.linalg.norm(b_mat, axis=-1, keepdims=True), 1e-9)
            x = x - self.bank_mean
        else:
            b_mat = self.embs
        x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
        sims = np.einsum("md,rd->mr", b_mat.astype(np.float32), x.astype(np.float32)).max(axis=1)
        k = min(int(top_k_nn), len(sims))
        top_idx = np.argsort(-sims)[:k]
        votes: Dict[str, Dict[str, Any]] = {}
        for idx in top_idx:
            mot = self.motifs[idx]
            if not mot:
                continue
            w = max(0.0, float(sims[idx]))
            rec = votes.setdefault(mot, {"motif": mot, "name": self.names[idx], "scheme": self.schemes[idx], "score": 0.0, "votes": 0})
            rec["score"] += w
            rec["votes"] += 1
            if not rec["scheme"] and self.schemes[idx]:
                rec["scheme"] = self.schemes[idx]
        ranked = sorted(votes.values(), key=lambda r: (-r["score"], -r["votes"]))[:limit]
        tot = sum(r["score"] for r in ranked) or 1.0
        for r in ranked:
            r["score"] = round(r["score"] / tot, 4)
            r["engine"] = "motif_names_t109"
        return ranked


_DEFAULT_SEARCHER: Optional[WoolSchemeSearcher] = None
_DEFAULT_MOTIF_BANK: Optional[MotifNamesBank] = None


def get_searcher() -> WoolSchemeSearcher:
    global _DEFAULT_SEARCHER
    resolved = resolve_scheme_bank_path()
    if _DEFAULT_SEARCHER is None or _DEFAULT_SEARCHER.bank_path != resolved:
        _DEFAULT_SEARCHER = WoolSchemeSearcher(bank_path=resolved)
    return _DEFAULT_SEARCHER


def get_motif_bank() -> MotifNamesBank:
    global _DEFAULT_MOTIF_BANK
    if _DEFAULT_MOTIF_BANK is None:
        _DEFAULT_MOTIF_BANK = MotifNamesBank()
    return _DEFAULT_MOTIF_BANK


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

    Uses `scheme_bridge_t108.npz` when compatible, falling back cleanly to `wool_mlp_bank.npz`.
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
            "engine": it.get("engine") or searcher.engine_name,
        })
        if len(out) >= limit:
            break
    return out or None
