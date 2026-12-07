"""T-070 (finishes T-038): Unified fast passport index for all 1,183 pattern schemes."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


class SchemePassportIndex:
    """In-memory unified index merging bundle/work metadata, semantic classes, and kinship/tags."""

    def __init__(self, repo_root: Optional[Path] = None, work_dir: Optional[str] = None):
        self.root = repo_root or Path(__file__).resolve().parent.parent
        self.work_dir = work_dir
        self._passports: Dict[str, Dict[str, Any]] = {}
        self._loaded = False

    def _safe_json(self, p: Path) -> Any:
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def load(self, force: bool = False) -> Dict[str, Dict[str, Any]]:
        if self._loaded and not force:
            return self._passports

        here = Path(__file__).resolve().parent
        models_dir = (self.root / "cps" / "models") if (self.root / "cps" / "models").exists() else (here / "models")
        kinship = self._safe_json(models_dir / "scheme_kinship.json") or {}
        classes_raw = self._safe_json(models_dir / "scheme_classes.json") or {}
        bundle_p = (self.root / "cps" / "pixel_schemes_bundle_v2.json") if (self.root / "cps" / "pixel_schemes_bundle_v2.json").exists() else (here / "pixel_schemes_bundle_v2.json")
        bundle_raw = self._safe_json(bundle_p) or {}

        kin_schemes = kinship.get("kinship") or kinship.get("schemes") or {}
        tags_by_id = kinship.get("tags_by_id") or {}
        bw_pairs = kinship.get("bw_color_pairs") or []
        pair_map: Dict[str, List[str]] = {}
        for p in bw_pairs:
            a = p.get("bw_id") or p.get("a")
            b = p.get("color_id") or p.get("b")
            if a and b:
                pair_map.setdefault(str(a), []).append(str(b))
                pair_map.setdefault(str(b), []).append(str(a))

        bundle_schemes: Dict[str, Dict[str, Any]] = {}
        raw_s = bundle_raw.get("items") if isinstance(bundle_raw, dict) and "items" in bundle_raw else (
            bundle_raw.get("schemes", bundle_raw) if isinstance(bundle_raw, dict) else bundle_raw
        )
        if isinstance(raw_s, dict):
            for k, v in raw_s.items():
                if isinstance(v, dict):
                    bundle_schemes[str(k)] = v
        elif isinstance(raw_s, list):
            for it in raw_s:
                if isinstance(it, dict) and it.get("id"):
                    bundle_schemes[str(it["id"])] = it

        all_ids = sorted(set(kin_schemes.keys()) | set(tags_by_id.keys()) | set(bundle_schemes.keys()))
        passports: Dict[str, Dict[str, Any]] = {}
        for fid in all_ids:
            ks = kin_schemes.get(fid) or {}
            bs = bundle_schemes.get(fid) or {}
            mat = bs.get("matrix") if isinstance(bs.get("matrix"), dict) else bs
            rows = mat.get("rows") or []
            w = int(mat.get("w") or (len(rows[0]) if rows else 0) or ks.get("w") or 0)
            h = int(mat.get("h") or len(rows) or ks.get("h") or 0)
            role = str(bs.get("role") or bs.get("zone") or ("border" if w > 0 and h > 0 and (w / max(1, h) >= 2.2 or h / max(1, w) >= 2.2) else "motif"))
            concept_id = str(bs.get("concept") or bs.get("concept_id") or "")
            sem_cls = classes_raw.get(concept_id) if isinstance(classes_raw, dict) and concept_id else None
            tags = list(tags_by_id.get(fid) or ks.get("tags") or [])
            bw_twins = list(pair_map.get(fid, []))
            if isinstance(ks, dict) and isinstance(ks.get("bw_color_twins"), list):
                for tw in ks["bw_color_twins"]:
                    tid = tw.get("id") if isinstance(tw, dict) else tw
                    if tid and str(tid) not in bw_twins:
                        bw_twins.append(str(tid))

            passports[fid] = {
                "id": fid,
                "w": w,
                "h": h,
                "aspect": round(w / float(h), 3) if w and h else 0.0,
                "role": role,
                "is_bw": bool(ks.get("is_bw", False) if isinstance(ks, dict) else False),
                "family_id": ks.get("family_id") if isinstance(ks, dict) else None,
                "tags": tags,
                "bw_color_twins": bw_twins[:6],
                "semantic_class": sem_cls,
                "name": bs.get("name") or bs.get("az") or bs.get("ru") or fid,
                "table": bs.get("table"),
                "fig": bs.get("fig"),
            }

        self._passports = passports
        self._loaded = True
        return self._passports

    def query(
        self,
        *,
        q: str = "",
        tag: str = "",
        role: str = "",
        bw: Optional[bool] = None,
        min_w: int = 0,
        max_w: int = 0,
        limit: int = 100,
    ) -> Dict[str, Any]:
        data = self.load()
        ql = q.strip().lower()
        out = []
        for p in data.values():
            if ql and ql not in p["id"].lower() and ql not in str(p["name"]).lower():
                continue
            if tag and tag not in p["tags"]:
                continue
            if role and p["role"] != role:
                continue
            if bw is not None and p["is_bw"] != bw:
                continue
            if min_w and p["w"] and p["w"] < min_w:
                continue
            if max_w and p["w"] and p["w"] > max_w:
                continue
            out.append(p)
        return {
            "total_indexed": len(data),
            "matched": len(out),
            "items": out[:max(1, min(500, limit))],
        }

    def get(self, fid: str) -> Optional[Dict[str, Any]]:
        return self.load().get(fid)
