"""T-070 (finishes T-038): Unified fast passport index for all 1,183 pattern schemes."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def build_scheme_families(kinship: Dict[str, Any]) -> Dict[str, Any]:
    """Group schemes into deterministic base-silhouette families from scheme_kinship.json.

    Uses greedy star clustering (no mega-chain components): prefers b/w drawings with
    higher neighbor degree as family leaders, linking tight silhouette variants (sim >= 0.90)
    and cross b/w <-> color pairs (sim >= 0.87), capped at 12 members per family.
    """
    kin_map = kinship.get("kinship") or kinship.get("schemes") or {}
    tags_by_id = kinship.get("tags_by_id") or {}
    bw_pairs = kinship.get("bw_color_pairs") or []

    # Build quick lookup of b/w <-> color pairs per scheme
    pairs_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for p in bw_pairs:
        a = str(p.get("bw_id") or p.get("a") or "")
        b = str(p.get("color_id") or p.get("b") or "")
        if not a or not b:
            continue
        item = {"a": a, "b": b, "sim": float(p.get("sim") or p.get("similarity") or 0.0)}
        pairs_by_id.setdefault(a, []).append(item)
        pairs_by_id.setdefault(b, []).append(item)

    if not isinstance(kin_map, dict):
        return {"families": {}, "family_of": {}, "bw_color_pairs": bw_pairs}

    all_ids = sorted(set(kin_map.keys()) | set(tags_by_id.keys()))

    def _is_color(fid: str) -> bool:
        tgs = tags_by_id.get(fid) or []
        return "color" in tgs and "bw" not in tgs

    def _deg(fid: str) -> int:
        nbrs = kin_map.get(fid)
        if not isinstance(nbrs, list):
            return 0
        return sum(1 for v in nbrs if isinstance(v, dict) and float(v.get("sim") or 0.0) >= 0.90)

    order = sorted(all_ids, key=lambda fid: (-_deg(fid), _is_color(fid), fid))

    assigned: Dict[str, str] = {}
    families: Dict[str, Dict[str, Any]] = {}

    for leader in order:
        if leader in assigned:
            continue
        members: List[str] = [leader]
        assigned[leader] = leader
        nbrs = kin_map.get(leader)
        if isinstance(nbrs, list):
            for v in nbrs:
                if not isinstance(v, dict):
                    continue
                nb = str(v.get("id") or "")
                if not nb or nb in assigned:
                    continue
                sc = float(v.get("sim") or 0.0)
                cross = bool(v.get("cross_bw_color"))
                if sc >= 0.90 or (cross and sc >= 0.87):
                    members.append(nb)
                    assigned[nb] = leader
                    if len(members) >= 12:
                        break
        # Also pull direct high-confidence bw<->color twins into the family if unassigned
        for p in pairs_by_id.get(leader, []):
            other = p["b"] if p["a"] == leader else p["a"]
            if other and other not in assigned and p["sim"] >= 0.87 and len(members) < 12:
                members.append(other)
                assigned[other] = leader

        fam_pairs: List[Dict[str, Any]] = []
        seen_pairs = set()
        mset = set(members)
        for mid in members:
            for p in pairs_by_id.get(mid, []):
                pk = (min(p["a"], p["b"]), max(p["a"], p["b"]))
                if pk not in seen_pairs and (p["a"] in mset or p["b"] in mset):
                    seen_pairs.add(pk)
                    fam_pairs.append(p)
        # Synthesize cross_bw_color pairs from kinship list if not in top-200 bw_color_pairs
        for mid in members:
            mnbrs = kin_map.get(mid)
            if not isinstance(mnbrs, list):
                continue
            for v in mnbrs:
                if not isinstance(v, dict) or not v.get("cross_bw_color"):
                    continue
                nb = str(v.get("id") or "")
                if not nb:
                    continue
                pk = (min(mid, nb), max(mid, nb))
                if pk not in seen_pairs and float(v.get("sim") or 0.0) >= 0.87:
                    seen_pairs.add(pk)
                    fam_pairs.append({"a": mid, "b": nb, "sim": round(float(v.get("sim") or 0.0), 4)})

        fam_pairs.sort(key=lambda x: -float(x.get("sim") or 0.0))
        families[leader] = {
            "base_id": leader,
            "members": members,
            "bw_color_pairs": fam_pairs[:12],
        }

    return {
        "families": families,
        "family_of": assigned,
        "bw_color_pairs": bw_pairs,
    }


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
        fam_info = build_scheme_families(kinship)
        family_of = fam_info.get("family_of") or {}
        families_map = fam_info.get("families") or {}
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
            w = int(mat.get("w") or (len(rows[0]) if rows else 0) or (ks.get("w") if isinstance(ks, dict) else 0) or 0)
            h = int(mat.get("h") or len(rows) or (ks.get("h") if isinstance(ks, dict) else 0) or 0)
            role = str(bs.get("role") or bs.get("zone") or ("border" if w > 0 and h > 0 and (w / max(1, h) >= 2.2 or h / max(1, w) >= 2.2) else "motif"))
            concept_id = str(bs.get("concept") or bs.get("concept_id") or "")
            sem_cls = classes_raw.get(concept_id) if isinstance(classes_raw, dict) and concept_id else None
            tags = list(tags_by_id.get(fid) or (ks.get("tags") if isinstance(ks, dict) else []) or [])
            bw_twins = list(pair_map.get(fid, []))
            if isinstance(ks, dict) and isinstance(ks.get("bw_color_twins"), list):
                for tw in ks["bw_color_twins"]:
                    tid = tw.get("id") if isinstance(tw, dict) else tw
                    if tid and str(tid) not in bw_twins:
                        bw_twins.append(str(tid))
            elif isinstance(ks, list):
                for tw in ks:
                    if isinstance(tw, dict) and tw.get("cross_bw_color") and tw.get("id"):
                        tid = str(tw["id"])
                        if tid not in bw_twins:
                            bw_twins.append(tid)

            fam_id = (ks.get("family_id") if isinstance(ks, dict) else None) or family_of.get(fid)
            is_bw = bool(ks.get("is_bw")) if isinstance(ks, dict) and "is_bw" in ks else ("bw" in tags and "color" not in tags)
            fam_members = (families_map.get(fam_id) or {}).get("members") if fam_id else None

            passports[fid] = {
                "id": fid,
                "w": w,
                "h": h,
                "aspect": round(w / float(h), 3) if w and h else 0.0,
                "role": role,
                "is_bw": is_bw,
                "family_id": fam_id,
                "family_members": fam_members or [fid],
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
