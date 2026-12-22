"""T-067: Unified FastAPI extension router for Carpet Studio & /m.

Keeps `cps/rugs.py` lean by isolating new endpoints for:
- T-016: Human translation verification queue (/api/micro/translation_next, translation_vote)
- T-019: Guest expert invite tokens (/api/expert/invites, /api/expert/verify)
- T-053: Display names & codes (/api/rugs/display_names)
- T-056: Scheme kinship & structural tags (/api/scheme_kinship/{fid}, /api/scheme_tags)
- T-057: Kinship verification card in /m (/api/micro/kinship_next, kinship_vote)
- T-058: Automatic box zone from layout.bands (/api/rugs/{rid}/box_zone)
- T-061: Canonical twins map (/api/twins/canonical)
- T-062: Gold Pool school & composition gaps (/api/gold/gaps)
- T-063: Unknown motif incubator clusters (/api/incubator/clusters)
- T-064: Full-rug knot-matrix SVG assembly (/api/rugs/{rid}/assemble.svg)
"""
from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse, Response

try:
    from . import band_zone as BZ
    from . import bands_micro as BM
    from . import batch_export as BE
    from . import carpet_naming as CN
    from . import expert_triage as ET
    from . import field_lattice as FL
    from . import fringe_edge as FE
    from . import gold_gaps as GG
    from . import latif_growth as LG
    from . import latif_registry as LR
    from . import latif_search_compare as LSC
    from . import motif_reconcile as MR
    from . import recolor_etalons as RE
    from . import revision_center as RC
    from . import scheme_passport as SP
    from . import school_struct as SS
    from . import showcase_pool as SHP
    from . import touchdesigner_export as TDE
    from . import translation_queue as TQ
except ImportError:
    import band_zone as BZ
    import bands_micro as BM
    import batch_export as BE
    import carpet_naming as CN
    import expert_triage as ET
    import field_lattice as FL
    import fringe_edge as FE
    import gold_gaps as GG
    import latif_growth as LG
    import latif_registry as LR
    import latif_search_compare as LSC
    import motif_reconcile as MR
    import recolor_etalons as RE
    import revision_center as RC
    import scheme_passport as SP
    import school_struct as SS
    import showcase_pool as SHP
    import touchdesigner_export as TDE
    import translation_queue as TQ


def install_extensions(
    app: Any,
    DATA: str,
    D_WORK: str,
    *,
    load_rug: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    d_rugs: Optional[str] = None,
    img_path_fn: Optional[Callable[[str], Optional[str]]] = None,
    rect_path_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> APIRouter:
    """Register Studio/m extension routes onto FastAPI `app`."""
    router = APIRouter()
    rugs_dir = d_rugs or os.path.join(DATA, "rugs")
    repo_root = Path(__file__).resolve().parent.parent
    dict_path = str(Path(__file__).resolve().parent / "models" / "dictionary.json")
    kinship_path = str(Path(__file__).resolve().parent / "models" / "scheme_kinship.json")
    invites_path = os.path.join(DATA, "expert_invites.json")
    kinship_votes_path = os.path.join(DATA, "kinship_votes.jsonl")
    trans_log_path = os.path.join(DATA, "translation_reviews.jsonl")
    bands_log_path = os.path.join(DATA, "bands_reviews.jsonl")

    def _load_rug_safe(rid: str) -> Optional[Dict[str, Any]]:
        if load_rug is not None:
            return load_rug(rid)
        p = os.path.join(rugs_dir, f"{rid}.json")
        if not os.path.exists(p):
            return None
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    scheme_likes_path = os.path.join(DATA, "scheme_likes.json")
    scheme_variants_path = os.path.join(DATA, "scheme_variants.json")
    _like_lock = threading.Lock()
    _var_lock = threading.Lock()
    _fam_cache: Dict[str, Any] = {"sig": None, "data": None}

    def _load_scheme_likes() -> Dict[str, Dict[str, int]]:
        if os.path.exists(scheme_likes_path):
            try:
                d = json.loads(Path(scheme_likes_path).read_text(encoding="utf-8"))
                return d if isinstance(d, dict) else {}
            except Exception:
                pass
        return {}

    def _load_scheme_variants() -> Dict[str, Dict[str, Any]]:
        if os.path.exists(scheme_variants_path):
            try:
                d = json.loads(Path(scheme_variants_path).read_text(encoding="utf-8"))
                return d if isinstance(d, dict) else {}
            except Exception:
                pass
        return {}

    def _load_kinship() -> Dict[str, Any]:
        if os.path.exists(kinship_path):
            try:
                with open(kinship_path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"schemes": {}, "families": [], "bw_color_pairs": [], "tags": {}}

    # ---- T-053: Carpet display names & codes ----
    @router.get("/api/rugs/display_names")
    def api_rugs_display_names(limit: int = 2000):
        items: List[Dict[str, Any]] = []
        if os.path.isdir(rugs_dir):
            for fn in sorted(os.listdir(rugs_dir)):
                if not fn.endswith(".json"):
                    continue
                rid = fn[:-5]
                r = _load_rug_safe(rid)
                if not r:
                    continue
                r_copy = dict(r)
                r_copy.setdefault("id", rid)
                items.append(r_copy)
                if len(items) >= limit:
                    break
        named = CN.build_carpet_display_names(items)
        return {"count": len(named), "items": named}

    # ---- T-056: Scheme kinship & structural tags ----
    @router.get("/api/scheme_tags")
    def api_scheme_tags():
        data = _load_kinship()
        tag_labels = data.get("tag_catalog") or data.get("tags") or {}
        try:
            try:
                from . import scheme_kinship as SK
            except ImportError:
                import scheme_kinship as SK
            if hasattr(SK, "TAG_LABELS"):
                tag_labels = SK.TAG_LABELS
        except Exception:
            pass
        tags_by_id = data.get("tags_by_id") or {}
        kin_map = data.get("kinship") or data.get("schemes") or {}
        schemes_out = {}
        for fid in set(tags_by_id.keys()) | set(kin_map.keys()):
            info = kin_map.get(fid) if isinstance(kin_map.get(fid), dict) else {}
            schemes_out[fid] = {
                "tags": tags_by_id.get(fid) or info.get("tags") or [],
                "is_bw": bool(info.get("is_bw", False)),
                "family_id": info.get("family_id"),
            }
        return {
            "tags": tag_labels,
            "schemes": schemes_out,
            "pair_count": int(data.get("bw_color_pair_count") or len(data.get("bw_color_pairs") or [])),
        }

    @router.get("/api/scheme_kinship/{fid}")
    def api_scheme_kinship(fid: str):
        data = _load_kinship()
        schemes = data.get("kinship") or data.get("schemes") or {}
        if fid not in schemes:
            return JSONResponse({"error": "not_found"}, status_code=404)
        info = schemes[fid]
        tags = (data.get("tags_by_id") or {}).get(fid) or (info.get("tags") if isinstance(info, dict) else [])
        pairs = [
            p for p in (data.get("bw_color_pairs") or [])
            if p.get("bw_id") == fid or p.get("color_id") == fid or p.get("a") == fid or p.get("b") == fid
        ]
        return {
            "id": fid,
            "info": info,
            "tags": tags,
            "bw_color_pairs": pairs[:10],
        }

    # ---- T-126: Scheme likes & Family grouping ("Семейство → Детали") ----
    @router.get("/api/schemes/likes")
    def api_scheme_likes(request: Request):
        u = getattr(request.state, "user", None) or "local"
        all_likes = _load_scheme_likes()
        mine = all_likes.get(u) or {}
        counts: Dict[str, int] = {}
        for user_map in all_likes.values():
            if isinstance(user_map, dict):
                for fid in user_map:
                    counts[fid] = counts.get(fid, 0) + 1
        return {
            "ids": sorted(mine, key=lambda k: -int(mine.get(k) or 0)),
            "counts": counts,
            "user": u,
        }

    @router.post("/api/schemes/{fid}/like")
    def api_scheme_like(fid: str, request: Request, body: dict = Body(default={})):
        fid = str(fid or "").strip()
        if not fid:
            return JSONResponse({"ok": False, "error": "scheme_id_required"}, status_code=400)
        u = getattr(request.state, "user", None) or "local"
        with _like_lock:
            all_likes = _load_scheme_likes()
            mine = all_likes.setdefault(u, {})
            if "on" in body:
                on = bool(body.get("on"))
            else:
                on = fid not in mine
            if on:
                mine[fid] = int(time.time())
            else:
                mine.pop(fid, None)
            Path(scheme_likes_path).parent.mkdir(parents=True, exist_ok=True)
            tmp = scheme_likes_path + ".part"
            Path(tmp).write_text(json.dumps(all_likes, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, scheme_likes_path)
            counts: Dict[str, int] = {}
            for user_map in all_likes.values():
                if isinstance(user_map, dict):
                    for k in user_map:
                        counts[k] = counts.get(k, 0) + 1
            ids_sorted = sorted(mine, key=lambda k: -int(mine.get(k) or 0))
        return {
            "ok": True,
            "id": fid,
            "liked": on,
            "on": on,
            "ids": ids_sorted,
            "count": len(ids_sorted),
            "total_likes": counts.get(fid, 0),
        }

    @router.get("/api/scheme_families")
    def api_scheme_families():
        sig = None
        if os.path.exists(kinship_path):
            try:
                st = os.stat(kinship_path)
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                sig = None
        if _fam_cache["data"] is not None and _fam_cache["sig"] == sig:
            return _fam_cache["data"]
        data = _load_kinship()
        built = SP.build_scheme_families(data)
        families = built.get("families") or {}
        res = {
            "families": families,
            "family_of": built.get("family_of") or {},
            "bw_color_pairs": built.get("bw_color_pairs") or [],
            "tags_by_id": data.get("tags_by_id") or {},
            "family_count": len(families),
            "multi_family_count": sum(1 for v in families.values() if len(v.get("members") or []) > 1),
        }
        _fam_cache["sig"] = sig
        _fam_cache["data"] = res
        return res

    # ---- T-057: Kinship verification card in /m ----
    @router.get("/api/micro/kinship_next")
    def api_micro_kinship_next():
        data = _load_kinship()
        pairs = data.get("bw_color_pairs") or []
        voted = set()
        if os.path.exists(kinship_votes_path):
            try:
                with open(kinship_votes_path, encoding="utf-8") as f:
                    for line in f:
                        rec = json.loads(line)
                        if rec.get("pair_key"):
                            voted.add(rec["pair_key"])
            except Exception:
                pass
        for p in pairs:
            a = p.get("bw_id") or p.get("a") or ""
            b = p.get("color_id") or p.get("b") or ""
            key = f"{a}__{b}"
            if key in voted:
                continue
            return {
                "done": False,
                "pair": {
                    "pair_key": key,
                    "a": a,
                    "b": b,
                    "sim": p.get("sim") or p.get("similarity") or 0.0,
                },
                "remaining": max(0, len(pairs) - len(voted)),
            }
        return {"done": True, "pair": None, "remaining": 0}

    @router.post("/api/micro/kinship_vote")
    def api_micro_kinship_vote(body: dict = Body(default={})):
        pair_key = str(body.get("pair_key") or "").strip()
        vote = str(body.get("vote") or "").strip()
        who = str(body.get("who") or "expert").strip()
        if not pair_key or vote not in ("same_family", "different", "skip"):
            return JSONResponse({"ok": False, "error": "invalid_payload"}, status_code=400)
        Path(kinship_votes_path).parent.mkdir(parents=True, exist_ok=True)
        with open(kinship_votes_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"pair_key": pair_key, "vote": vote, "who": who}, ensure_ascii=False) + "\n")
        return {"ok": True, "pair_key": pair_key, "vote": vote}

    # ---- T-016: Human translation verification queue ----
    @router.get("/api/micro/translation_next")
    def api_micro_translation_next():
        return TQ.next_translation_item(dict_path=dict_path, log_path=trans_log_path)

    @router.post("/api/micro/translation_vote")
    def api_micro_translation_vote(body: dict = Body(default={})):
        res = TQ.submit_translation_vote(
            item_id=str(body.get("id") or ""),
            decision=str(body.get("decision") or ""),
            reviewer=str(body.get("reviewer") or ""),
            az=body.get("az"),
            en=body.get("en"),
            ru=body.get("ru"),
            dict_path=dict_path,
            log_path=trans_log_path,
        )
        if not res.get("ok"):
            return JSONResponse(res, status_code=400)
        return res

    # ---- T-019: Guest expert invite tokens ----
    def _load_invites() -> List[Dict[str, Any]]:
        if os.path.exists(invites_path):
            try:
                with open(invites_path, encoding="utf-8") as f:
                    d = json.load(f)
                return d if isinstance(d, list) else []
            except Exception:
                pass
        return []

    @router.get("/api/expert/invites")
    def api_expert_invites():
        invs = _load_invites()
        return {
            "invites": [
                {
                    "expert_id": i.get("expert_id"),
                    "display_name": i.get("display_name"),
                    "regions": i.get("regions", ["all"]),
                    "active": bool(i.get("active", True)),
                }
                for i in invs
            ]
        }

    @router.post("/api/expert/invites")
    def api_expert_create_invite(body: dict = Body(default={})):
        display_name = str(body.get("display_name") or "Guest Expert").strip()
        expert_id = str(body.get("expert_id") or f"exp_{secrets.token_hex(4)}").strip()
        regions = body.get("regions") or ["caucasus"]
        if isinstance(regions, str):
            regions = [r.strip() for r in regions.split(",") if r.strip()]
        raw_token = secrets.token_urlsafe(18)
        token_sha = ET.hash_invite_token(raw_token)
        invs = _load_invites()
        invs.append({
            "expert_id": expert_id,
            "display_name": display_name,
            "regions": regions,
            "token_sha256": token_sha,
            "active": True,
        })
        Path(invites_path).parent.mkdir(parents=True, exist_ok=True)
        with open(invites_path, "w", encoding="utf-8") as f:
            json.dump(invs, f, ensure_ascii=False, indent=2)
        return {
            "ok": True,
            "expert_id": expert_id,
            "display_name": display_name,
            "regions": regions,
            "token": raw_token,
            "invite_url": f"/m?guest={raw_token}",
        }

    @router.get("/api/expert/verify")
    def api_expert_verify(token: str = ""):
        if not token.strip():
            return JSONResponse({"valid": False, "error": "missing_token"}, status_code=401)
        th = ET.hash_invite_token(token)
        for inv in _load_invites():
            if inv.get("active", True) and inv.get("token_sha256") == th:
                return {
                    "valid": True,
                    "mode": "expertise_only",
                    "expert_id": inv.get("expert_id"),
                    "display_name": inv.get("display_name"),
                    "regions": inv.get("regions", ["all"]),
                }
        return JSONResponse({"valid": False, "error": "invalid_token"}, status_code=403)

    # ---- T-058: Box zone classification from layout.bands ----
    @router.post("/api/rugs/{rid}/box_zone")
    def api_rug_box_zone(rid: str, body: dict = Body(default={})):
        r = _load_rug_safe(rid)
        if not r:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return BZ.classify_box_zone(body, r)

    # ---- T-061: Twins canonical map ----
    @router.get("/api/twins/canonical")
    def api_twins_canonical():
        for cand in (repo_root / "data" / "twins_canonical_map.json", Path(DATA) / "twins_canonical_map.json"):
            if cand.exists():
                try:
                    return json.loads(cand.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return {"clusters": [], "hidden_ids": [], "master_by_id": {}, "summary": {"clusters": 0, "hidden": 0}}

    # ---- T-062: Gold Pool gaps ----
    @router.get("/api/gold/gaps")
    def api_gold_gaps():
        return GG.compute_gold_gaps(rugs_dir, dict_path=dict_path)

    # ---- T-063: Unknown motif incubator clusters ----
    @router.get("/api/incubator/clusters")
    def api_incubator_clusters(min_examples: int = 5, min_rugs: int = 3):
        clusters_path = repo_root / "eval_out" / "zeroshot_all_clusters_v2.json"
        if not clusters_path.exists():
            return {"count": 0, "clusters": [], "note": "zeroshot_all_clusters_v2.json not found"}
        try:
            try:
                from . import motif_incubator as MI
            except ImportError:
                import motif_incubator as MI
            raw = json.loads(clusters_path.read_text(encoding="utf-8"))
            selected = MI.build_incubator_queue(raw, min_examples=min_examples, min_rugs=min_rugs)
            return {"count": len(selected), "clusters": selected[:120]}
        except Exception as e:
            return {"count": 0, "clusters": [], "error": str(e)}

    # ---- T-064: Full-rug knot-matrix SVG assembly ----
    @router.get("/api/rugs/{rid}/assemble.svg")
    def api_rug_assemble_svg(rid: str):
        try:
            from . import rug_assembler as RA
            from .vector_export import export_pattern_vector
        except ImportError:
            import rug_assembler as RA
            from vector_export import export_pattern_vector
        r = _load_rug_safe(rid)
        if not r:
            return JSONResponse({"error": "not_found"}, status_code=404)
        try:
            layout = r.get("layout") or {}
            field_raw = layout.get("field")
            field_box = (0.15, 0.15, 0.85, 0.85)
            if isinstance(field_raw, dict) and all(k in field_raw for k in ("x", "y", "w", "h")):
                fx, fy, fw, fh = float(field_raw["x"]), float(field_raw["y"]), float(field_raw["w"]), float(field_raw["h"])
                field_box = (fx, fy, fx + fw, fy + fh)
            elif isinstance(field_raw, (list, tuple)) and len(field_raw) == 4 and isinstance(field_raw[0], (list, tuple)):
                xs = [float(p[0]) for p in field_raw]
                ys = [float(p[1]) for p in field_raw]
                field_box = (min(xs), min(ys), max(xs), max(ys))
            # Load up to 12 placed schemes from marks
            field_elements = []
            for m in (r.get("marks") or [])[:12]:
                if m.get("status") == "rejected":
                    continue
                fid = m.get("scheme") or m.get("figure")
                box = m.get("box")
                if not fid or not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                wp = os.path.join(D_WORK, f"{fid}.json")
                if not os.path.exists(wp):
                    continue
                with open(wp, encoding="utf-8") as fh:
                    wdata = json.load(fh)
                mat = wdata.get("matrix") or {}
                if mat.get("rows"):
                    field_elements.append({"box": box, "scheme": {**mat, "id": fid}})
            assembled = RA.assemble_rug(
                w_knots=int(r.get("knots_w") or 120),
                h_knots=int(r.get("knots_h") or 180),
                field_box=field_box,
                field_elements=field_elements,
                rug_id=rid,
            )
            svg, _ = export_pattern_vector({**assembled, "id": rid, "slug": rid})
            return Response(content=svg, media_type="image/svg+xml")
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=422)

    passport_idx = SP.SchemePassportIndex(repo_root=repo_root, work_dir=D_WORK)

    # ---- T-069: Latif Neural Network Registry ----
    @router.get("/api/latif/status")
    def api_latif_status():
        return LR.get_latif_status(repo_root=repo_root)

    # ---- T-119: Latif Weekly Growth Dashboard ----
    @router.get("/api/latif/growth")
    def api_latif_growth():
        return LG.get_growth_summary(repo_root=repo_root)

    # ---- T-110: 2D Translational Lattice Prior ----
    @router.post("/api/rugs/{rid}/lattice")
    def api_rug_lattice(rid: str, body: Dict[str, Any] = Body(default_factory=dict)):
        import cv2
        rug = _load_rug_safe(rid)
        if not rug:
            return JSONResponse({"error": "not_found"}, status_code=404)
        p = (rect_path_fn(rid) if rect_path_fn else None) or (img_path_fn(rid) if img_path_fn else None)
        if not p or not os.path.exists(p):
            return JSONResponse({"error": "image_not_found"}, status_code=404)
        img = cv2.imread(p)
        if img is None:
            return JSONResponse({"error": "image_unreadable"}, status_code=422)
        h, w = img.shape[:2]
        fb = (rug.get("layout") or {}).get("field") or {"x": 0.15, "y": 0.15, "w": 0.70, "h": 0.70}
        fx, fy, fw, fh = float(fb.get("x", 0.15)), float(fb.get("y", 0.15)), float(fb.get("w", 0.70)), float(fb.get("h", 0.70))
        x0, y0 = max(0, int(round(fx * w))), max(0, int(round(fy * h)))
        x1, y1 = min(w, int(round((fx + fw) * w))), min(h, int(round((fy + fh) * h)))
        crop = img[y0:y1, x0:x1]
        lat = FL.estimate_field_lattice(crop, min_score=float(body.get("min_score", 0.25)))
        seed_box = body.get("seed_box")
        cands = (
            FL.generate_lattice_candidates(seed_box, lat, field_box=(fx, fy, fw, fh))
            if seed_box and lat.get("has_lattice")
            else []
        )
        return {"rid": rid, "field_box": [fx, fy, fw, fh], "lattice": lat, "candidates": cands}

    # ---- Wave 5 Track A1: T-115 school_suggest & T-114 quad_uncertainty ----
    _school_clf_cache: Dict[str, Any] = {"mtime": None, "clf": None}
    _batch_sug_cache: Dict[str, Any] = {"mtime": None, "rugs": {}}

    def _load_batch_suggestions() -> Dict[str, Any]:
        bp = Path(DATA) / "wave5_batch_suggestions.json"
        if not bp.exists():
            return {}
        try:
            mt = bp.stat().st_mtime
            if _batch_sug_cache["mtime"] != mt:
                raw = json.loads(bp.read_text(encoding="utf-8"))
                _batch_sug_cache["rugs"] = raw.get("rugs") if isinstance(raw, dict) else {}
                _batch_sug_cache["mtime"] = mt
            return _batch_sug_cache["rugs"] or {}
        except Exception:
            return {}

    @router.get("/api/rugs/{rid}/school_suggest")
    def api_rug_school_suggest(rid: str):
        import cv2
        rug = _load_rug_safe(rid)
        if not rug:
            return JSONResponse({"error": "not_found"}, status_code=404)

        batch_entry = (_load_batch_suggestions().get(rid) or {}).get("school_suggest") or rug.get("batch_school_suggest")
        if isinstance(batch_entry, dict) and batch_entry.get("school"):
            return {
                "rid": rid,
                "model_present": True,
                "batch": True,
                "source": batch_entry.get("source") or "t115_batch_dinov3",
                "school": batch_entry.get("school"),
                "confidence": float(batch_entry.get("confidence") or 0.0),
                "top3": batch_entry.get("top3") or [{"school": batch_entry["school"], "p": float(batch_entry.get("confidence") or 0.0)}],
                "probs": batch_entry.get("probs") or {},
                "why": batch_entry.get("why") or "T-115 DINOv3 + структура",
            }

        model_path = repo_root / "cps" / "models" / "school_struct_v1.json"
        if not model_path.exists():
            model_path = Path(__file__).resolve().parent / "models" / "school_struct_v1.json"
        ip = (rect_path_fn(rid) if rect_path_fn else None) or (img_path_fn(rid) if img_path_fn else None)
        img = cv2.imread(ip) if (ip and os.path.exists(ip)) else None
        emb = rug.get("dinov3_emb")
        if not model_path.exists():
            feats = SS.extract_structural_features(rug, image_bgr=img, emb=emb)
            return {"rid": rid, "model_present": False, "batch": False, "school": None, "top3": [], "feature_dim": int(len(feats))}
        mt = model_path.stat().st_mtime
        if _school_clf_cache["mtime"] != mt or _school_clf_cache["clf"] is None:
            _school_clf_cache["clf"] = SS.SchoolStructClassifier.from_dict(json.loads(model_path.read_text(encoding="utf-8")))
            _school_clf_cache["mtime"] = mt
        clf = _school_clf_cache["clf"]
        x = SS.extract_structural_features(rug, image_bgr=img, motif_vocab=clf.motif_vocab, emb=emb)
        need_dim = len(clf.scaler_mean_) if clf.scaler_mean_ is not None else len(x)
        if len(x) < need_dim:
            import numpy as _np
            x = _np.pad(x, (0, need_dim - len(x)))
        elif len(x) > need_dim:
            x = x[:need_dim]
        pred = clf.predict(x)
        return {"rid": rid, "model_present": True, "batch": False, "source": "t115_struct", **pred}

    @router.post("/api/rugs/{rid}/quad_uncertainty")
    def api_rug_quad_uncertainty(rid: str, body: Dict[str, Any] = Body(default_factory=dict)):
        quads = body.get("quads") or []
        threshold = float(body.get("threshold", 0.015))
        dis = FE.quad_disagreement(quads)
        return {
            "rid": rid,
            **dis,
            "threshold": threshold,
            "needs_manual_review": dis["max_corner_spread"] > threshold,
        }

    # ---- T-070 (T-038): Unified Scheme Passport Index ----
    @router.get("/api/schemes/passport")
    def api_schemes_passport(
        q: str = "",
        tag: str = "",
        role: str = "",
        bw: Optional[str] = None,
        min_w: int = 0,
        max_w: int = 0,
        limit: int = 100,
    ):
        bw_val: Optional[bool] = None
        if bw in ("1", "true", "yes"):
            bw_val = True
        elif bw in ("0", "false", "no"):
            bw_val = False
        return passport_idx.query(q=q, tag=tag, role=role, bw=bw_val, min_w=min_w, max_w=max_w, limit=limit)

    @router.get("/api/schemes/{fid}/passport")
    def api_scheme_passport_one(fid: str):
        item = passport_idx.get(fid)
        if not item:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return item

    # ---- T-071: Fringe Asymmetry Suspects from Gold Pool field predictions ----
    @router.get("/api/gold/fringe_suspects")
    def api_gold_fringe_suspects(threshold: float = 0.20):
        try:
            from . import audit_policy as AP
        except ImportError:
            import audit_policy as AP
        preds_path = repo_root / "eval_out" / "t043_field_net_gold_preds.json"
        if not preds_path.exists():
            return {"count": 0, "truncated_count": 0, "threshold": threshold, "suspect_ids": [], "items": []}
        try:
            raw = json.loads(preds_path.read_text(encoding="utf-8"))
            preds = raw.get("preds", raw) if isinstance(raw, dict) else {}
        except Exception:
            preds = {}
        suspects = []
        truncated_count = 0
        for rid, rec in (preds.items() if isinstance(preds, dict) else []):
            if not isinstance(rec, dict) or not rec.get("has_border"):
                continue
            box = rec.get("box")
            fa = AP.fringe_asymmetry(box)
            if not fa:
                continue
            if fa["tb_asym"] >= threshold:
                if fa["kind"] == "truncated_end":
                    truncated_count += 1
                x0, y0, x1, y1 = [float(v) for v in box]
                suspects.append({
                    "id": rid,
                    "tb_asym": fa["tb_asym"],
                    "lr_asym": fa["lr_asym"],
                    "kind": fa["kind"],
                    "top_pct": round(y0 * 100, 2),
                    "bot_pct": round((1.0 - y1) * 100, 2),
                    "smax_pct": rec.get("smax_pct"),
                })
        suspects.sort(key=lambda x: -x["tb_asym"])
        return {
            "count": len(suspects),
            "truncated_count": truncated_count,
            "threshold": threshold,
            "suspect_ids": [s["id"] for s in suspects],
            "items": suspects[:200],
        }

    # ---- T-031: TouchDesigner Bundle Export (.zip) ----
    def _load_scheme_matrix(fid: str) -> Optional[Dict[str, Any]]:
        wp = os.path.join(D_WORK, f"{fid}.json")
        if os.path.exists(wp):
            try:
                wdata = json.loads(Path(wp).read_text(encoding="utf-8"))
                mat = wdata.get("matrix") or {}
                if mat.get("rows"):
                    return {**mat, "id": fid, "palette": mat.get("palette") or wdata.get("palette") or ["#1f3152", "#a62c28", "#efe6d2"]}
            except Exception:
                pass
        bp = Path(__file__).resolve().parent / "pixel_schemes_bundle_v2.json"
        if not bp.exists():
            bp = repo_root / "cps" / "pixel_schemes_bundle_v2.json"
        if bp.exists():
            try:
                raw = json.loads(bp.read_text(encoding="utf-8"))
                schemes = raw.get("items") if isinstance(raw, dict) and "items" in raw else (
                    raw.get("schemes", raw) if isinstance(raw, dict) else raw
                )
                if isinstance(schemes, dict) and fid in schemes:
                    s = schemes[fid]
                    mat = s.get("matrix") or s
                    if mat.get("rows"):
                        return mat
                elif isinstance(schemes, list):
                    for s in schemes:
                        if isinstance(s, dict) and str(s.get("id")) == fid:
                            mat = s.get("matrix") or s
                            if mat.get("rows"):
                                return mat
            except Exception:
                pass
        variants = _load_scheme_variants()
        if fid in variants:
            v = variants[fid]
            if v.get("rows"):
                return {"id": fid, "w": v.get("w") or len(v["rows"][0]), "h": v.get("h") or len(v["rows"]),
                        "palette": v.get("palette") or ["#ffffff", "#1a1a1a"], "rows": v["rows"]}
        return None

    @router.get("/api/patterns/{fid}/td_bundle.zip")
    def api_pattern_td_bundle(fid: str):
        sch = _load_scheme_matrix(fid)
        if not sch:
            return JSONResponse({"error": "scheme_not_found"}, status_code=404)
        blob = TDE.build_td_bundle_zip(sch, slug=fid)
        return Response(
            content=blob,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="carpevo_td_{fid}.zip"'},
        )

    @router.get("/api/rugs/{rid}/td_bundle.zip")
    def api_rug_td_bundle(rid: str):
        r = _load_rug_safe(rid)
        if not r:
            return JSONResponse({"error": "rug_not_found"}, status_code=404)
        # Fallback lightweight schematic matrix if full assembler unavailable
        rows = ["1" * 40] * 4 + ["11" + "2" * 36 + "11"] * 48 + ["1" * 40] * 4
        sch = {"w": 40, "h": 56, "rows": rows, "palette": ["#1f3152", "#a62c28", "#efe6d2"]}
        try:
            try:
                from . import rug_assembler as RA
            except ImportError:
                import rug_assembler as RA
            assembled = RA.assemble_rug(w_knots=int(r.get("knots_w") or 80), h_knots=int(r.get("knots_h") or 120), rug_id=rid)
            if assembled.get("rows"):
                sch = assembled
        except Exception:
            pass
        blob = TDE.build_td_bundle_zip(sch, slug=rid)
        return Response(
            content=blob,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="carpevo_td_{rid}.zip"'},
        )

    # ---- T-030 + T-135: 8K PBR Wool Pile Preview & Live Matrix Render ----
    def _render_pbr_png(
        rows: List[str],
        palette: List[str],
        *,
        w: Optional[int] = None,
        h: Optional[int] = None,
        long_side: int = 512,
        age: float = 0.12,
        relief: float = 2.6,
        add_selvedge: bool = False,
        add_fringe: bool = False,
    ) -> bytes:
        import io
        from PIL import Image
        try:
            from . import pbr_pile_render as PBR
            from .wool_synth import rows_to_matrix
        except ImportError:
            import pbr_pile_render as PBR
            from wool_synth import rows_to_matrix

        norm_pal: List[str] = []
        for hx in (palette or []):
            s = str(hx or "").strip()
            if not s.startswith("#"):
                s = "#" + s
            if len(s) not in (4, 7) or any(ch not in "0123456789abcdefABCDEF" for ch in s[1:]):
                s = "#888888"
            norm_pal.append(s)
        if not norm_pal:
            norm_pal = ["#1f3152", "#a62c28", "#efe6d2"]

        mat = rows_to_matrix(rows, w=w, h=h)
        side = max(128, min(2048, int(long_side)))
        age_v = max(0.0, min(1.0, float(age)))
        relief_v = max(0.2, min(8.0, float(relief)))
        cfg = PBR.PBRRenderConfig(
            target_long_side=side,
            age=age_v,
            normal_strength=relief_v,
            add_selvedge=bool(add_selvedge),
            add_fringe=bool(add_fringe),
        )
        maps = PBR.render_pbr_maps(mat, norm_pal, cfg)
        buf = io.BytesIO()
        Image.fromarray(maps["albedo"]).save(buf, format="PNG")
        return buf.getvalue()

    @router.get("/api/patterns/{fid}/pbr_preview.png")
    def api_pattern_pbr_preview(fid: str, long_side: int = 512, age: float = 0.12, relief: float = 2.6):
        sch = _load_scheme_matrix(fid)
        if not sch:
            return JSONResponse({"error": "scheme_not_found"}, status_code=404)
        try:
            png = _render_pbr_png(
                sch["rows"],
                sch.get("palette") or ["#1f3152", "#a62c28", "#efe6d2"],
                w=sch.get("w"),
                h=sch.get("h"),
                long_side=long_side,
                age=age,
                relief=relief,
            )
            return Response(content=png, media_type="image/png", headers={"Cache-Control": "public, max-age=60"})
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=501)

    @router.post("/api/pbr/render_matrix")
    def api_pbr_render_matrix(body: Dict[str, Any] = Body(default_factory=dict)):
        rows = body.get("rows")
        pal = body.get("palette")
        if not isinstance(rows, list) or not rows or not all(isinstance(r, str) and r for r in rows) or not isinstance(pal, list) or not pal:
            return JSONResponse({"ok": False, "error": "rows_and_palette_required"}, status_code=400)
        try:
            png = _render_pbr_png(
                rows,
                pal,
                w=body.get("w"),
                h=body.get("h"),
                long_side=int(body.get("long_side") or 512),
                age=float(body.get("age") if body.get("age") is not None else 0.12),
                relief=float(body.get("relief") if body.get("relief") is not None else 2.6),
                add_selvedge=bool(body.get("add_selvedge", False)),
                add_fringe=bool(body.get("add_fringe", False)),
            )
            return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})
        except Exception as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

    # ---- T-082: Border bands (/m) queue ----
    @router.get("/api/micro/bands_next")
    def api_micro_bands_next():
        return BM.next_bands_item(d_rugs=rugs_dir, log_path=bands_log_path)

    @router.post("/api/micro/bands_vote")
    def api_micro_bands_vote(body: dict = Body(default={})):
        res = BM.submit_bands_vote(
            rid=str(body.get("rid") or ""),
            cuts=list(body.get("cuts") or []),
            rings=list(body.get("rings") or []),
            who=str(body.get("who") or "operator"),
            decision=str(body.get("decision") or "ok"),
            d_rugs=rugs_dir,
            log_path=bands_log_path,
        )
        if not res.get("ok"):
            return JSONResponse(res, status_code=400)
        return res

    # ---- T-078: Pro Batch Export ZIP ----
    @router.post("/api/export/pack.zip")
    def api_export_pack_zip(body: dict = Body(default={})):
        ids = list(body.get("ids") or [])
        if not ids:
            return JSONResponse({"error": "ids_required"}, status_code=400)
        schemes = []
        for fid in ids[:50]:
            mat = _load_scheme_matrix(str(fid))
            if mat:
                schemes.append({**mat, "id": str(fid)})
        if not schemes:
            return JSONResponse({"error": "no_valid_schemes"}, status_code=404)
        blob = BE.build_batch_export_zip(schemes, pack_name=str(body.get("name") or "carpevo_pro_pack"))
        return Response(
            content=blob,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="carpevo_pro_pack.zip"'},
        )

    # ---- T-088: Sim-to-Real Wool MLP Scheme Search ----
    @router.post("/api/rugs/{rid}/wool_suggest")
    def api_rug_wool_suggest(rid: str, body: dict = Body(default={})):
        try:
            import numpy as np
            try:
                from . import wool_scheme_search as WSS
            except ImportError:
                import wool_scheme_search as WSS
        except Exception as e:
            return JSONResponse({"ok": False, "error": f"deps_unavailable: {e}"}, status_code=501)

        searcher = WSS.get_searcher()
        if not searcher.available():
            return JSONResponse({"ok": False, "error": "wool_mlp_bank_missing"}, status_code=503)

        box = body.get("box") or [0.25, 0.25, 0.25, 0.25]
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return JSONResponse({"ok": False, "error": "invalid_box"}, status_code=400)
        bx, by, bw, bh = [float(v) for v in box]
        limit = max(1, min(50, int(body.get("limit") or 12)))
        r = _load_rug_safe(rid) or {"id": rid}

        zone = body.get("zone")
        if not zone and r:
            try:
                zinfo = BZ.classify_box_zone({"x": bx, "y": by, "w": bw, "h": bh}, r)
                if zinfo.get("zone") == "field":
                    zone = "field"
                elif zinfo.get("zone") in ("ana_hashiye", "kicik_hashiye", "medaxil", "kunc"):
                    zone = "border"
            except Exception:
                zone = None

        est = None
        try:
            try:
                from . import knot_scale as KS
            except ImportError:
                import knot_scale as KS
            W_px = float(body.get("w") or r.get("w") or 1000)
            H_px = float(body.get("h") or r.get("h") or 1400)
            est = KS.selection_knots(r, [bx, by, bw, bh], W=W_px, H=H_px)
        except Exception:
            est = None

        emb_raw = body.get("emb_768")
        if emb_raw is not None:
            emb = np.asarray(emb_raw, dtype=np.float32)
        else:
            # Server path: extract DINOv3-S oval embedding via element_embed if available
            try:
                import cv2
                try:
                    from . import element_embed as EE
                except ImportError:
                    import element_embed as EE
                if not EE.available("match"):
                    return JSONResponse({"ok": False, "error": "dinov3_elem_not_loaded"}, status_code=503)
                img_candidates = [
                    os.path.join(DATA, "rugs", f"{rid}.jpg"),
                    str(repo_root / "eval_out" / "_t038_ab" / "rugs" / f"{rid}.jpg"),
                    str(repo_root / "eval_out" / "wave1_rect_cache" / f"{rid}.jpg"),
                ]
                img_p = next((p for p in img_candidates if os.path.exists(p)), None)
                if not img_p:
                    return JSONResponse({"ok": False, "error": "rug_image_not_found"}, status_code=404)
                img = EE.small(cv2.imread(img_p), "match")
                emb = EE.emb_rot(img, [bx, by, bw, bh], "match")
            except Exception as e:
                return JSONResponse({"ok": False, "error": str(e)}, status_code=501)

        aspect = float(body.get("aspect") or (bw * float(r.get("w") or 1000)) / max(bh * float(r.get("h") or 1400), 1.0))
        items = searcher.search_from_emb(emb, aspect=aspect, est=est, zone=zone, limit=limit, dedup_family=True)

        # Enrich with {az, en, ru} from dictionary.json
        dict_by_id = {}
        if os.path.exists(dict_path):
            try:
                raw_d = json.loads(Path(dict_path).read_text(encoding="utf-8"))
                d_items = raw_d.get("items") if isinstance(raw_d, dict) else raw_d
                for di in d_items or []:
                    if isinstance(di, dict) and di.get("id"):
                        dict_by_id[str(di["id"]).lower()] = di
            except Exception:
                pass
        for it in items:
            di = dict_by_id.get(str(it.get("motif") or "").lower())
            if di:
                it["names"] = {"az": di.get("az", ""), "en": di.get("en", ""), "ru": di.get("ru", "")}
        return {"ok": True, "rid": rid, "zone": zone, "count": len(items), "items": items}

    # ---- T-089: Post-Confirmation Box Snapping & v2 Recoloring ----
    def _resolve_rug_img(rid: str, body: dict) -> Optional[str]:
        img_p = body.get("image_path")
        if img_p and os.path.exists(str(img_p)):
            return str(img_p)
        if body.get("rect") and rect_path_fn:
            try:
                rp = rect_path_fn(rid)
                if rp and os.path.exists(rp):
                    return rp
            except Exception:
                pass
        if img_path_fn:
            try:
                ip = img_path_fn(rid)
                if ip and os.path.exists(ip):
                    return ip
            except Exception:
                pass
        cands = [
            os.path.join(DATA, "rug_rect", f"{rid}.jpg") if body.get("rect") else "",
            os.path.join(DATA, "rugs", f"{rid}.jpg"),
            os.path.join(DATA, "rug_img", f"{rid}.jpg"),
            str(repo_root / "eval_out" / "_t038_ab" / "rugs" / f"{rid}.jpg"),
            str(repo_root / "eval_out" / "wave1_rect_cache" / f"{rid}.jpg"),
        ]
        return next((p for p in cands if p and os.path.exists(p)), None)

    @router.post("/api/rugs/{rid}/refine_box")
    def api_rug_refine_box(rid: str, body: dict = Body(default={})):
        try:
            import numpy as np
            from PIL import Image
            try:
                from . import scheme_fit as SF
            except ImportError:
                import scheme_fit as SF
        except Exception as e:
            return JSONResponse({"ok": False, "error": f"deps_unavailable: {e}"}, status_code=501)

        sid = str(body.get("scheme_id") or body.get("scheme") or "").strip()
        box = body.get("box")
        if not sid or not isinstance(box, (list, tuple)) or len(box) != 4:
            return JSONResponse({"ok": False, "error": "scheme_id_and_box_required"}, status_code=400)
        sch = _load_scheme_matrix(sid)
        if not sch:
            return JSONResponse({"ok": False, "error": "scheme_not_found"}, status_code=404)

        img_p = _resolve_rug_img(rid, body)
        if not img_p:
            return JSONResponse({"ok": False, "error": "rug_image_not_found"}, status_code=404)

        rgb = np.asarray(Image.open(img_p).convert("RGB"))
        pal = SF.extract_carpet_palette(rgb, k_max=7)
        pad_frac = float(body.get("pad_frac") or 0.25)
        res = SF.refine_box_with_scheme(rgb, box, sch, pad_frac=pad_frac, carpet_palette=pal)
        return {"ok": True, "rid": rid, **res}

    # ---- T-097: Interactive Recolor Studio UI & ML Etalon Export ----
    @router.get("/api/schemes/{sid}/matrix")
    def api_scheme_matrix(sid: str):
        sch = _load_scheme_matrix(sid)
        if not sch:
            return JSONResponse({"ok": False, "error": "scheme_not_found"}, status_code=404)
        rows = list(sch.get("rows") or [])
        pal = list(sch.get("palette") or sch.get("pal") or ["#ffffff", "#1a1a1a"])
        sym_rows = rows
        sym_pal = list(pal)
        try:
            try:
                from . import scheme_fit as SF
            except ImportError:
                import scheme_fit as SF
            mat0 = SF.parse_scheme_matrix(sch)
            sym_mat, parent = SF._split_connected_regions(mat0, outline_idx=1, min_region_px=4)
            sym_rows = SF.matrix_to_rows(sym_mat)
            # новые регионы наследуют цвет родительского слоя — иначе в модалке они серые и схема не совпадает с превью
            n_new = int(sym_mat.max()) + 1
            sym_pal = [pal[parent.get(i, i)] if parent.get(i, i) < len(pal) else "#888888" for i in range(n_new)]
            for i in range(min(len(pal), n_new)):
                if i not in parent:
                    sym_pal[i] = pal[i]
        except Exception:
            pass
        return {
            "ok": True,
            "id": sid,
            "w": int(sch.get("w") or (len(rows[0]) if rows else 0)),
            "h": int(sch.get("h") or len(rows)),
            "palette": pal,
            "rows": rows,
            "sym_rows": sym_rows,
            "sym_palette": sym_pal,
        }

    @router.post("/api/rugs/{rid}/recolor_preview")
    def api_rug_recolor_preview(rid: str, body: dict = Body(default={})):
        try:
            import numpy as np
            from PIL import Image
            try:
                from . import scheme_fit as SF
            except ImportError:
                import scheme_fit as SF
        except Exception as e:
            return JSONResponse({"ok": False, "error": f"deps_unavailable: {e}"}, status_code=501)

        sid = str(body.get("scheme_id") or body.get("scheme") or "").strip()
        box = body.get("box")
        if not sid or not isinstance(box, (list, tuple)) or len(box) != 4:
            return JSONResponse({"ok": False, "error": "scheme_id_and_box_required"}, status_code=400)
        sch = _load_scheme_matrix(sid)
        if not sch:
            return JSONResponse({"ok": False, "error": "scheme_not_found"}, status_code=404)

        img_p = _resolve_rug_img(rid, body)
        if not img_p:
            return JSONResponse({"ok": False, "error": "rug_image_not_found"}, status_code=404)

        rgb = np.asarray(Image.open(img_p).convert("RGB"))
        H, W = rgb.shape[:2]

        def _crop_box(b):
            bx, by, bw, bh = [float(v) for v in b]
            x0 = max(0, int(round(bx * W)))
            y0 = max(0, int(round(by * H)))
            x1 = min(W, max(x0 + 4, int(round((bx + bw) * W))))
            y1 = min(H, max(y0 + 4, int(round((by + bh) * H))))
            return rgb[y0:y1, x0:x1]

        crops = [_crop_box(box)]
        raw_extra = body.get("boxes") or body.get("extra_boxes")
        if body.get("multi_repeat", True) and isinstance(raw_extra, (list, tuple)):
            seen = {tuple(round(float(v), 5) for v in box)}
            for eb in raw_extra:
                if isinstance(eb, (list, tuple)) and len(eb) == 4:
                    try:
                        key = tuple(round(float(v), 5) for v in eb)
                    except (TypeError, ValueError):
                        continue
                    if key not in seen and key[2] > 0 and key[3] > 0:
                        seen.add(key)
                        c = _crop_box(eb)
                        if c.size > 0:
                            crops.append(c)

        cpal = SF.extract_carpet_palette(rgb, k_max=7)
        carpet_hex = [SF._rgb_to_hex(c) for c in cpal[0]]
        try:
            if len(crops) >= 2 and hasattr(SF, "fit_scheme_multi_repeat"):
                res = SF.fit_scheme_multi_repeat(crops, sch, carpet_palette=cpal, split_regions=True)
            else:
                res = SF.fit_scheme_to_crop(crops[0], sch, carpet_palette=cpal, split_regions=True)
        except Exception as e:
            return JSONResponse({"ok": False, "error": f"fit_failed: {type(e).__name__}: {e}"}, status_code=422)
        fs = res.get("fitted_scheme") or {}
        ori = res.get("orientation") or {}
        repeats_used = sum(1 for rf in (res.get("repeat_fits") or []) if rf.get("used")) or int(res.get("n_repeats") or 1)
        out = {
            "ok": True,
            "rid": rid,
            "scheme_id": sid,
            "carpet_palette": carpet_hex,
            "palette": fs.get("palette") or [],
            "rows": fs.get("rows") or [],
            "r2": round(float(res.get("fit_score") or 0.0), 4),
            "rot_deg": int(ori.get("rot_deg") or 0),
            "flip_h": bool(ori.get("flip_h")),
            "repeats_used": repeats_used,
        }
        if "palette_spread_de" in res and res["palette_spread_de"] is not None:
            out["palette_spread_de"] = round(float(res["palette_spread_de"]), 2)
        return out

    def _space_img(rid: str, space: str) -> Optional[str]:
        """T-168: картинка строго той системы координат, в которой задана рамка эталона."""
        rid = os.path.basename(rid)
        fn = rect_path_fn if space == "rect" else img_path_fn
        sub = "rug_rect" if space == "rect" else "rug_img"
        try:
            p = fn(rid) if fn else os.path.join(DATA, sub, f"{rid}.jpg")
        except Exception:
            return None
        return p if p and os.path.exists(p) else None

    def _etalon_paths() -> List[Path]:
        paths = [Path(DATA) / "recolor_etalons.jsonl"]
        repo_et = repo_root / "data" / "recolor_etalons.jsonl"
        if repo_et.resolve() != paths[0].resolve():
            paths.append(repo_et)
        return paths

    def _recolor_etalon_stats() -> Dict[str, Any]:
        st = RE.load_state(_etalon_paths())
        n = len(st.records)
        target = 15
        for mp in (Path(DATA) / "micro_mission.json", repo_root / "data" / "micro_mission.json"):
            if mp.exists():
                try:
                    mcfg = json.loads(mp.read_text(encoding="utf-8"))
                    for g in (mcfg.get("goals") or []):
                        if g.get("id") == "recolor" and g.get("target"):
                            target = max(1, int(g["target"]))
                            break
                    break
                except Exception:
                    pass
        return {"etalon_count": n, "verified_count": len(st.verified), "legacy_count": len(st.legacy), "target": target}

    def _invalidate_mission() -> None:
        cb = getattr(app.state, "invalidate_mission_cache", None)
        if callable(cb):
            cb()

    @router.post("/api/rugs/{rid}/recolor_save")
    def api_rug_recolor_save(rid: str, request: Request, body: dict = Body(default={})):
        """T-156: один явно проверенный эталон. Палитра проекта сюда не пишется."""
        import time as _t
        if getattr(request.state, "role", None) == "viewer":
            return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
        if body.get("verified") is not True:
            return JSONResponse({"ok": False, "error": "not_verified"}, status_code=400)
        sid = str(body.get("scheme_id") or body.get("scheme") or "").strip()
        mid = str(body.get("mark_id") or "").strip()
        r = _load_rug_safe(os.path.basename(rid))
        m = next((x for x in ((r or {}).get("marks") or []) if str(x.get("id") or "") == mid), None)
        if not sid or not mid or not m or m.get("status") == "rejected":
            return JSONResponse({"ok": False, "error": "not_found"}, status_code=404)
        box = body.get("box") or m.get("box")
        space = "rect" if body.get("rect") and body.get("box") else "raw"
        err = RE.check_reference(palette=body.get("palette"), rows=body.get("rows"), box=box,
                                 image_path=_space_img(rid, space), has_scheme=bool(_load_scheme_matrix(sid)))
        if err:
            return JSONResponse({"ok": False, "error": err}, status_code=400)
        out_path = Path(DATA) / "recolor_etalons.jsonl"
        who = str(getattr(request.state, "user", None) or body.get("who") or "studio")
        RE.append_jsonl(out_path, RE.reference_record(
            rid=rid, mark_id=mid, scheme_id=sid, box=box, angle=body.get("angle"), flip=body.get("flip"),
            palette=body["palette"], rows=body["rows"], who=who, now=_t.time(), source="studio_reference", space=space))
        _invalidate_mission()
        return {"ok": True, "saved": True, "path": str(out_path), **_recolor_etalon_stats()}

    @router.post("/api/rugs/{rid}/recolor_revoke")
    def api_rug_recolor_revoke(rid: str, request: Request, body: dict = Body(default={})):
        """Отзыв: пара выбывает из отбора, строки в файле остаются."""
        import time as _t
        if getattr(request.state, "role", None) == "viewer":
            return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
        mid = str(body.get("mark_id") or "").strip()
        sid = str(body.get("scheme_id") or body.get("scheme") or "").strip()
        st = RE.load_state(_etalon_paths())
        r = _load_rug_safe(os.path.basename(rid)) or {}
        m = next((x for x in (r.get("marks") or []) if str(x.get("id") or "") == mid), None)
        has = any(str(e.get("rid")) == rid and str(e.get("mark_id") or "") == mid for e in st.records)
        has = has or bool(m and (rid, mid) not in st.decided and RE.mark_coloring(m))
        if not mid or not has:
            return JSONResponse({"ok": False, "error": "no_etalon"}, status_code=404)
        RE.append_jsonl(Path(DATA) / "recolor_etalons.jsonl", {
            "rid": rid, "mark_id": mid, "scheme_id": sid, "purpose": "revoked",
            "who": str(getattr(request.state, "user", None) or "studio"), "ts": _t.time(), "contract": RE.CONTRACT})
        _invalidate_mission()
        return {"ok": True, "revoked": True, **_recolor_etalon_stats()}

    def _usable_lines(p: Path) -> List[str]:
        """Строки эталонов без отзывов и без записей, заменённых явным эталоном."""
        st = RE.load_state(_etalon_paths())
        live = {(str(r.get("rid")), str(r.get("mark_id")), r.get("ts")) for r in st.verified}
        out = []
        for rec in RE.read_jsonl([p]):
            pair = (str(rec.get("rid") or ""), str(rec.get("mark_id") or ""))
            if (*pair, rec.get("ts")) in live if pair in st.decided else not rec.get("purpose"):
                out.append(json.dumps(rec, ensure_ascii=False).replace("\u2028", " "))
        return out

    @router.get("/api/schemes/{sid}/last_recolor")
    def api_scheme_last_recolor(sid: str, exclude_rid: str = "", exclude_mark: str = ""):
        """T-127: Return most recent saved recolor for scheme `sid` (from recolor_etalons.jsonl or rugs)."""
        sid = str(sid or "").strip()
        if not sid:
            return {"found": False}
        paths = [Path(DATA) / "recolor_etalons.jsonl"]
        repo_et = repo_root / "data" / "recolor_etalons.jsonl"
        if repo_et.resolve() != paths[0].resolve():
            paths.append(repo_et)
        best: Optional[Dict[str, Any]] = None
        for p in paths:
            if not p.exists():
                continue
            try:
                lines = _usable_lines(p)
            except OSError:
                continue
            for ln in reversed(lines):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    e = json.loads(ln)
                except Exception:
                    continue
                if str(e.get("scheme_id") or "") != sid:
                    continue
                if exclude_rid and str(e.get("rid") or "") == exclude_rid and (
                    not exclude_mark or str(e.get("mark_id") or "") == exclude_mark
                ):
                    continue
                if isinstance(e.get("rows"), list) and isinstance(e.get("palette"), list) and e["rows"]:
                    if best is None or int(e.get("ts") or 0) > int(best.get("ts") or 0):
                        best = {
                            "found": True,
                            "scheme_id": sid,
                            "rid": str(e.get("rid") or ""),
                            "mark_id": str(e.get("mark_id") or ""),
                            "angle": int(e.get("angle") or 0),
                            "flip": int(e.get("flip") or 0),
                            "palette": e["palette"],
                            "rows": e["rows"],
                            "who": str(e.get("who") or ""),
                            "ts": int(e.get("ts") or 0),
                        }
                    break
        if best:
            return best
        # Fallback: scan rug marks if recolor was stored directly on another rug card
        if os.path.isdir(rugs_dir):
            for fn in sorted(os.listdir(rugs_dir)):
                if not fn.endswith(".json"):
                    continue
                rid = fn[:-5]
                r = _load_rug_safe(rid)
                if not r:
                    continue
                for mk in r.get("marks") or []:
                    if str(mk.get("scheme") or "") != sid:
                        continue
                    if exclude_rid and rid == exclude_rid and (not exclude_mark or str(mk.get("id") or "") == exclude_mark):
                        continue
                    rc = mk.get("recolor")
                    if isinstance(rc, dict) and isinstance(rc.get("rows"), list) and rc["rows"] and isinstance(rc.get("palette"), list):
                        return {
                            "found": True,
                            "scheme_id": sid,
                            "rid": rid,
                            "mark_id": str(mk.get("id") or ""),
                            "angle": int(mk.get("angle") or 0),
                            "flip": int(mk.get("flip") or 0),
                            "palette": rc["palette"],
                            "rows": rc["rows"],
                            "who": str(rc.get("by") or mk.get("by") or ""),
                            "ts": int(rc.get("t") or r.get("updated") or 0),
                        }
        return {"found": False}

    @router.get("/api/schemes/{sid}/recolors")
    def api_scheme_recolors_list(sid: str, limit: int = 20):
        """Return list of saved color schemes (etalons & variants) for scheme `sid`."""
        sid = str(sid or "").strip()
        if not sid:
            return {"items": []}
        limit = max(1, min(50, int(limit)))
        items: List[Dict[str, Any]] = []
        seen = set()

        # 1. Local scheme variants
        for v in _load_scheme_variants().values():
            if str(v.get("parent_id") or "") != sid:
                continue
            rows = v.get("rows") or []
            pal = v.get("palette") or []
            if not rows or not pal:
                continue
            sig = (tuple(pal), tuple(rows[:4]))
            if sig in seen:
                continue
            seen.add(sig)
            items.append({
                "id": "var:" + str(v.get("id") or ""),
                "variant_id": str(v.get("id") or ""),
                "label": f"Вариант: {v.get('name') or v.get('id')}",
                "kind": "variant",
                "rid": str(v.get("rid") or ""),
                "angle": 0,
                "flip": 0,
                "w": int(v.get("w") or len(rows[0])),
                "h": int(v.get("h") or len(rows)),
                "mutation_tags": list(v.get("mutation_tags") or []),
                "diff_pct": v.get("diff_pct"),
                "palette": pal,
                "rows": rows,
                "ts": int(v.get("ts") or v.get("created_ts") or 0),
            })

        # 2. Saved etalons from recolor_etalons.jsonl (newest first)
        paths = [Path(DATA) / "recolor_etalons.jsonl"]
        repo_et = repo_root / "data" / "recolor_etalons.jsonl"
        if repo_et.resolve() != paths[0].resolve():
            paths.append(repo_et)
        for p in paths:
            if not p.exists():
                continue
            try:
                lines = _usable_lines(p)
            except OSError:
                continue
            for ln in reversed(lines):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    e = json.loads(ln)
                except Exception:
                    continue
                if str(e.get("scheme_id") or "") != sid:
                    continue
                rows = e.get("rows") or []
                pal = e.get("palette") or []
                if not isinstance(rows, list) or not rows or not isinstance(pal, list) or not pal:
                    continue
                sig = (tuple(pal), int(e.get("angle") or 0), int(e.get("flip") or 0), str(e.get("rid") or ""))
                if sig in seen:
                    continue
                seen.add(sig)
                rid_lbl = str(e.get("rid") or "")
                who_lbl = str(e.get("who") or "")
                items.append({
                    "id": f"et:{rid_lbl}:{e.get('mark_id') or ''}:{e.get('ts') or 0}",
                    "label": f"{rid_lbl or 'эталон'} ({len(pal)} цв.){' · ' + who_lbl if who_lbl else ''}",
                    "kind": "etalon",
                    "rid": rid_lbl,
                    "mark_id": str(e.get("mark_id") or ""),
                    "angle": int(e.get("angle") or 0),
                    "flip": int(e.get("flip") or 0),
                    "palette": pal,
                    "rows": rows,
                    "ts": int(e.get("ts") or 0),
                })
                if len(items) >= limit:
                    break
            if len(items) >= limit:
                break

        items.sort(key=lambda x: x.get("ts") or 0, reverse=True)
        return {"items": items[:limit]}

    _MUTATION_TAGS = ("color", "outline", "detail", "proportion", "custom")
    _IDX_CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"

    def _norm_hex(hx: str) -> str:
        s = str(hx or "").strip().lower()
        if not s:
            return ""
        if not s.startswith("#"):
            s = "#" + s
        if len(s) == 4:
            s = "#" + s[1] * 2 + s[2] * 2 + s[3] * 2
        return s

    def _norm_mutation_tags(raw: Any) -> List[str]:
        if raw is None:
            return []
        if isinstance(raw, str):
            toks = {t.strip().lower() for t in re.split(r"[,+\s;]+", raw) if t.strip()}
        elif isinstance(raw, (list, tuple, set)):
            toks = {str(x).strip().lower() for x in raw if str(x).strip()}
        else:
            toks = set()
        return [t for t in _MUTATION_TAGS if t in toks]

    def _load_parent_scheme_meta(pid: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {"parent_name": "", "motif": "", "family_id": None}
        if not pid:
            return out
        wp = os.path.join(D_WORK, f"{pid}.json")
        if os.path.exists(wp):
            try:
                wd = json.loads(Path(wp).read_text(encoding="utf-8"))
                m = wd.get("meta") or {}
                out["parent_name"] = str(m.get("name_az") or m.get("name") or "").strip()
                out["motif"] = str(m.get("concept_id") or m.get("motif") or "").strip()
            except Exception:
                pass
        if not out["parent_name"] or not out["motif"]:
            bp = _bundle_path()
            if bp and bp.exists():
                try:
                    raw = json.loads(bp.read_text(encoding="utf-8"))
                    schemes = raw.get("items") if isinstance(raw, dict) and "items" in raw else (
                        raw.get("schemes", raw) if isinstance(raw, dict) else raw
                    )
                    s = schemes.get(pid) if isinstance(schemes, dict) else next(
                        (x for x in (schemes if isinstance(schemes, list) else []) if isinstance(x, dict) and str(x.get("id")) == pid),
                        None,
                    )
                    if isinstance(s, dict):
                        out["parent_name"] = out["parent_name"] or str(s.get("name_az") or s.get("name") or "").strip()
                        out["motif"] = out["motif"] or str(s.get("motif") or "").strip()
                except Exception:
                    pass
        try:
            fams = api_scheme_families()
            out["family_id"] = (fams.get("family_of") or {}).get(pid)
        except Exception:
            pass
        return out

    def _compute_variant_diff_and_tags(
        vrows: List[str],
        vpal: List[str],
        parent_sch: Optional[Dict[str, Any]],
    ) -> Tuple[Optional[float], List[str]]:
        if not parent_sch or not parent_sch.get("rows"):
            return None, ["custom"]
        prows = [str(r) for r in (parent_sch.get("rows") or [])]
        ppal = [_norm_hex(c) for c in (parent_sch.get("palette") or parent_sch.get("pal") or ["#ffffff", "#1a1a1a"])]
        nvpal = [_norm_hex(c) for c in (vpal or [])]
        ph = len(prows)
        pw = max((len(r) for r in prows), default=0)
        vh = len(vrows)
        vw = max((len(r) for r in vrows), default=0)
        H = max(ph, vh)
        W = max(pw, vw)
        if H == 0 or W == 0:
            return 0.0, []

        def _cidx(rows_lst: List[str], yy: int, xx: int) -> int:
            rw = rows_lst[yy]
            if xx >= len(rw):
                return 0
            idx = _IDX_CHARS.find(rw[xx].lower())
            return idx if idx >= 0 else 0

        diff_cells = 0
        outline_diff = False
        prop_diff = (vw != pw) or (vh != ph)
        p_to_v_fg: Dict[int, set] = {}
        color_remap = False

        for yy in range(H):
            for xx in range(W):
                in_p = yy < ph and xx < pw
                in_v = yy < vh and xx < vw
                if not (in_p and in_v):
                    diff_cells += 1
                    outline_diff = True
                    continue
                pi = _cidx(prows, yy, xx)
                vi = _cidx(vrows, yy, xx)
                p_fg = pi != 0
                v_fg = vi != 0
                if p_fg != v_fg:
                    outline_diff = True
                pc = ppal[pi] if pi < len(ppal) else ""
                vc = nvpal[vi] if vi < len(nvpal) else ""
                if pc != vc:
                    diff_cells += 1
                if p_fg and v_fg:
                    p_to_v_fg.setdefault(pi, set()).add(vc)
                    if pi == vi and pc != vc:
                        color_remap = True
                elif (not p_fg) and (not v_fg) and pc != vc:
                    color_remap = True

        detail_diff = any(len(cols) > 1 for cols in p_to_v_fg.values())
        if not color_remap:
            for pi, cols in p_to_v_fg.items():
                if len(cols) == 1:
                    pc = ppal[pi] if pi < len(ppal) else ""
                    if next(iter(cols)) != pc:
                        color_remap = True
                        break

        tags: List[str] = []
        if color_remap:
            tags.append("color")
        if outline_diff and not prop_diff:
            tags.append("outline")
        elif outline_diff and prop_diff:
            # Check if overlapping region also changed foreground mask
            ov_h, ov_w = min(ph, vh), min(pw, vw)
            if any((_cidx(prows, yy, xx) != 0) != (_cidx(vrows, yy, xx) != 0) for yy in range(ov_h) for xx in range(ov_w)):
                tags.append("outline")
        if detail_diff:
            tags.append("detail")
        if prop_diff:
            tags.append("proportion")

        diff_pct = round(100.0 * diff_cells / (W * H), 2)
        return diff_pct, [t for t in _MUTATION_TAGS if t in tags]

    def _enrich_variant_record(v: Dict[str, Any]) -> Dict[str, Any]:
        rec = dict(v)
        pid = str(rec.get("parent_id") or "").strip() or None
        rec["parent_id"] = pid
        rows = [str(r) for r in (rec.get("rows") or [])]
        pal = [str(c) for c in (rec.get("palette") or [])]
        rec["w"] = int(rec.get("w") or (len(rows[0]) if rows else 0))
        rec["h"] = int(rec.get("h") or len(rows))
        tags = _norm_mutation_tags(rec.get("mutation_tags"))
        if pid is None and not tags:
            tags = ["custom"]
        rec["mutation_tags"] = tags
        if pid is None:
            rec["diff_pct"] = None if rec.get("diff_pct") is None else float(rec["diff_pct"])
        else:
            if rec.get("diff_pct") is None and rows:
                psch = _load_scheme_matrix(pid)
                dp, auto_tags = _compute_variant_diff_and_tags(rows, pal, psch)
                rec["diff_pct"] = dp
                if not rec["mutation_tags"] and auto_tags:
                    rec["mutation_tags"] = auto_tags
        return rec

    def _save_scheme_variants(variants: Dict[str, Dict[str, Any]]) -> None:
        Path(scheme_variants_path).parent.mkdir(parents=True, exist_ok=True)
        tmp = scheme_variants_path + ".part"
        Path(tmp).write_text(json.dumps(variants, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, scheme_variants_path)

    @router.get("/api/scheme_variants")
    def api_scheme_variants_list(parent_id: str = "", standalone: int = 0):
        """T-127 + T-143: List local scheme variants & mutations (including standalone parent_id=null)."""
        variants = _load_scheme_variants()
        items = [_enrich_variant_record(v) for v in variants.values() if isinstance(v, dict)]
        if standalone or parent_id in ("null", "__null__"):
            items = [v for v in items if v.get("parent_id") is None]
        elif parent_id:
            items = [v for v in items if str(v.get("parent_id") or "") == parent_id]
        items.sort(key=lambda v: -int(v.get("ts") or 0))
        return {"variants": items, "count": len(items)}

    @router.post("/api/scheme_variants")
    def api_scheme_variants_create(request: Request, body: dict = Body(default={})):
        """T-127 + T-143: Save edited matrix or standalone filler pattern as variant/mutation."""
        raw_pid = body.get("parent_id")
        if raw_pid is None and "scheme_id" in body:
            raw_pid = body.get("scheme_id")
        if raw_pid is None and "scheme" in body:
            raw_pid = body.get("scheme")
        parent_id: Optional[str] = str(raw_pid).strip() if raw_pid not in (None, "", "null") else None

        rows = body.get("rows")
        pal = body.get("palette")
        if not isinstance(rows, list) or not rows or not all(isinstance(r, str) and r for r in rows) or not isinstance(pal, list) or not pal:
            return JSONResponse({"ok": False, "error": "rows_and_palette_required"}, status_code=400)

        norm_rows = [str(r) for r in rows]
        w = max(len(r) for r in norm_rows)
        norm_rows = [r.ljust(w, "0") for r in norm_rows]
        h = len(norm_rows)
        norm_pal = [str(c) for c in pal]

        who = str(body.get("who") or getattr(request.state, "user", None) or "studio").strip()
        name = str(body.get("name") or "").strip()

        parent_sch = _load_scheme_matrix(parent_id) if parent_id else None
        pmeta = _load_parent_scheme_meta(parent_id) if parent_id else {"parent_name": "", "motif": "", "family_id": None}
        calc_diff, auto_tags = _compute_variant_diff_and_tags(norm_rows, norm_pal, parent_sch)

        explicit_tags = _norm_mutation_tags(body.get("mutation_tags"))
        if explicit_tags:
            mutation_tags = explicit_tags
        else:
            mutation_tags = auto_tags if parent_id else ["custom"]

        diff_pct = body.get("diff_pct")
        if diff_pct is not None:
            try:
                diff_pct = round(float(diff_pct), 2)
            except Exception:
                diff_pct = calc_diff
        else:
            diff_pct = calc_diff

        family_id = body.get("family_id") if "family_id" in body else pmeta.get("family_id")
        motif = str(body.get("motif") or pmeta.get("motif") or "").strip()
        parent_name = str(body.get("parent_name") or pmeta.get("parent_name") or "").strip()

        with _var_lock:
            variants = _load_scheme_variants()
            if parent_id:
                idx = 1 + sum(1 for v in variants.values() if str(v.get("parent_id") or "") == parent_id)
                vid = f"{parent_id}_v{idx}"
                while vid in variants:
                    idx += 1
                    vid = f"{parent_id}_v{idx}"
                default_name = f"{parent_name or parent_id} · вариант {idx}"
            else:
                idx = 1 + sum(1 for v in variants.values() if not v.get("parent_id"))
                vid = f"custom_v{idx}"
                while vid in variants:
                    idx += 1
                    vid = f"custom_v{idx}"
                default_name = f"Новый узор {idx}"

            rec = {
                "id": vid,
                "parent_id": parent_id,
                "parent_name": parent_name or None,
                "family_id": family_id,
                "motif": motif,
                "name": name or default_name,
                "w": w,
                "h": h,
                "palette": norm_pal,
                "rows": norm_rows,
                "mutation_tags": mutation_tags,
                "diff_pct": diff_pct,
                "zone": str(body.get("zone") or "").strip(),
                "rid": str(body.get("rid") or ""),
                "mark_id": str(body.get("mark_id") or ""),
                "who": who,
                "ts": int(time.time()),
            }
            variants[vid] = rec
            _save_scheme_variants(variants)
        _invalidate_rcn_cache()
        return {"ok": True, "variant": rec}

    @router.delete("/api/scheme_variants/{vid}")
    def api_scheme_variants_delete(vid: str):
        vid = str(vid or "").strip()
        with _var_lock:
            variants = _load_scheme_variants()
            if vid not in variants:
                return JSONResponse({"ok": False, "error": "variant_not_found"}, status_code=404)
            removed = variants.pop(vid)
            _save_scheme_variants(variants)
        _invalidate_rcn_cache()
        return {"ok": True, "deleted": vid, "variant": removed}

    # ---- T-101: One-Click Latif Auto-Decompose ----
    @router.post("/api/rugs/{rid}/auto_decompose")
    def api_rug_auto_decompose(rid: str, body: dict = Body(default={})):
        try:
            import numpy as np
            from PIL import Image
            try:
                from . import auto_decompose as AD
            except ImportError:
                import auto_decompose as AD
        except Exception as e:
            return JSONResponse({"ok": False, "error": f"deps_unavailable: {e}"}, status_code=501)

        img_p = _resolve_rug_img(rid, body)
        if not img_p:
            return JSONResponse({"ok": False, "error": "rug_image_not_found"}, status_code=404)

        card = body.get("card")
        if card is None:
            card = _load_rug_safe(rid) or {}
        rgb = np.asarray(Image.open(img_p).convert("RGB"))
        res = AD.auto_decompose_carpet(rgb, card=card, work_dir=D_WORK)

        # Enrich with T-108+T-113 / T-109 banks (fallback: wool_mlp_bank.npz) + ±25% scale filter
        try:
            res["items"] = AD.enrich_decomposed_items(
                rgb,
                res["items"],
                card=card,
                scale_info=res.get("scale"),
                smeta={},
            )
        except Exception:
            pass
        quad = ((card.get("layout") or {}).get("quad")) if isinstance(card, dict) else None
        used_rect = bool(body.get("rect")) and isinstance(quad, (list, tuple)) and len(quad) == 4 and (
            (rect_path_fn and img_p == rect_path_fn(rid)) or "rug_rect" in str(img_p)
        )
        if used_rect:
            try:
                try:
                    from . import rug_rect as RR_MOD
                except ImportError:
                    import rug_rect as RR_MOD
                for it in res.get("items") or []:
                    if isinstance(it, dict) and isinstance(it.get("box"), (list, tuple)) and len(it["box"]) == 4:
                        it["rect_box"] = [round(float(v), 5) for v in it["box"]]
                        it["box"] = RR_MOD.rect_box_to_raw_box(it["rect_box"], quad)
                        it["coord_space"] = "raw"
                res["coord_space"] = "raw"
            except Exception:
                pass
        return {"ok": True, "rid": rid, **res}

    # ---- T-125: Wave 5 Colab Batch Suggestions Import ----
    @router.post("/api/open/wave5_batch_import")
    def api_open_wave5_batch_import(body: Dict[str, Any] = Body(default_factory=dict)):
        try:
            try:
                from . import wave5_batch_import as W5I
            except ImportError:
                import wave5_batch_import as W5I
            res = W5I.import_batch_suggestions(body, DATA, apply_to_rugs=bool(body.get("apply_to_rugs", True)))
            _batch_sug_cache["mtime"] = None
            return res
        except ValueError as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
        except Exception as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

    # ---- T-023 / Static JS & i18n serving ----
    @router.get("/api/preloader_{n}.gif")
    def api_preloader_gif(n: int):
        """Прелоадер CPS: GIF без сжатия с потерями, пиксель в пиксель (22/44/60/120 px)."""
        if n not in (22, 44, 60, 120):
            return JSONResponse({"ok": False, "error": "no_such_size"}, status_code=404)
        p = Path(__file__).resolve().parent / "static" / f"preloader_{n}.gif"
        return Response(content=p.read_bytes(), media_type="image/gif",
                        headers={"Cache-Control": "public, max-age=86400"})

    @router.get("/api/studio_ext.js")
    def api_studio_ext_js():
        p = Path(__file__).resolve().parent / "static" / "studio_ext.js"
        return Response(content=p.read_text(encoding="utf-8"), media_type="application/javascript")

    @router.get("/api/m_ext.js")
    def api_m_ext_js():
        p = Path(__file__).resolve().parent / "static" / "m_ext.js"
        return Response(content=p.read_text(encoding="utf-8"), media_type="application/javascript")

    @router.get("/api/i18n/studio/{lang}.json")
    def api_studio_i18n(lang: str):
        if lang not in ("az", "en", "ru"):
            return JSONResponse({"error": "unsupported_lang"}, status_code=400)
        p = Path(__file__).resolve().parent / "i18n" / f"studio_{lang}.json"
        return JSONResponse(json.loads(p.read_text(encoding="utf-8")))

    # ---- T-136: Cross-catalog Motif & Scheme Reconciliation ----
    _rcn_cache: Dict[Any, Any] = {}
    _rcn_cache_ttl = 15.0

    def _invalidate_rcn_cache() -> None:
        _rcn_cache.clear()

    @router.get("/api/motifs/reconcile")
    def api_motifs_reconcile(zone: str = "", q: str = "", limit: int = 200):
        import time as _t
        ck = (str(zone or ""), str(q or ""), int(limit))
        now = _t.time()
        ent = _rcn_cache.get(ck)
        if ent and (now - ent[0]) < _rcn_cache_ttl:
            return ent[1]
        bundle_p = Path(__file__).resolve().parent / "pixel_schemes_bundle_v2.json"
        if not bundle_p.exists():
            bundle_p = repo_root / "cps" / "pixel_schemes_bundle_v2.json"
        res = MR.build_reconcile_groups(
            rugs_dir=Path(rugs_dir),
            work_dir=Path(D_WORK),
            load_rug_fn=_load_rug_safe,
            kinship_data=_load_kinship(),
            dict_path=Path(dict_path),
            bundle_path=bundle_p if bundle_p.exists() else None,
            variants_data=_load_scheme_variants(),
            zone=zone,
            q=q,
            limit=limit,
        )
        _rcn_cache[ck] = (now, res)
        return res

    @router.post("/api/motifs/reconcile/action")
    def api_motifs_reconcile_action(request: Request, body: Dict[str, Any] = Body(default_factory=dict)):
        internals = getattr(app.state, "_rugs_internals", None) or {}
        save_fn = internals.get("save")
        who = str(body.get("who") or getattr(request.state, "user", None) or "studio")
        code, res = MR.apply_reconcile_action(
            rugs_dir=Path(rugs_dir),
            rid=str(body.get("rid") or ""),
            mark_id=str(body.get("mark_id") or body.get("mid") or ""),
            action=str(body.get("action") or ""),
            scheme=str(body.get("scheme") or ""),
            scheme_variant=str(body.get("scheme_variant") or ""),
            variants_data=_load_scheme_variants(),
            who=who,
            load_rug_fn=_load_rug_safe,
            save_rug_fn=save_fn,
        )
        if code != 200:
            return JSONResponse(res, status_code=code)
        _invalidate_rcn_cache()
        return res

    @router.post("/api/motifs/reconcile/bulk")
    def api_motifs_reconcile_bulk(request: Request, body: Dict[str, Any] = Body(default_factory=dict)):
        internals = getattr(app.state, "_rugs_internals", None) or {}
        save_fn = internals.get("save")
        who = str(body.get("who") or getattr(request.state, "user", None) or "studio")
        action = str(body.get("action") or "")
        items = body.get("items") or []
        if action not in ("confirm", "detach") or not isinstance(items, list):
            return JSONResponse({"ok": False, "error": "invalid_bulk_request"}, status_code=400)
        ok_n, err_n = 0, 0
        for it in items:
            if not isinstance(it, dict):
                continue
            code, _ = MR.apply_reconcile_action(
                rugs_dir=Path(rugs_dir),
                rid=str(it.get("rid") or ""),
                mark_id=str(it.get("mark_id") or it.get("mid") or ""),
                action=action,
                scheme=str(it.get("scheme") or ""),
                scheme_variant=str(it.get("scheme_variant") or ""),
                variants_data=_load_scheme_variants(),
                who=who,
                load_rug_fn=_load_rug_safe,
                save_rug_fn=save_fn,
            )
            if code == 200:
                ok_n += 1
            else:
                err_n += 1
        _invalidate_rcn_cache()
        return {"ok": True, "action": action, "updated": ok_n, "errors": err_n}

    @router.post("/api/motifs/reconcile/purge_proposed")
    def api_motifs_reconcile_purge_proposed(request: Request, body: Dict[str, Any] = Body(default_factory=dict)):
        role = getattr(request.state, "role", None) or "admin"
        if role == "viewer":
            return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
        internals = getattr(app.state, "_rugs_internals", None) or {}
        save_fn = internals.get("save")
        mode = str(body.get("mode") or "all_proposed")
        dry_run = bool(body.get("dry_run", False))
        code, res = MR.purge_proposed_marks(
            rugs_dir=Path(rugs_dir),
            mode=mode,
            dry_run=dry_run,
            load_rug_fn=_load_rug_safe,
            save_rug_fn=save_fn,
        )
        if code != 200:
            return JSONResponse(res, status_code=code)
        if not dry_run:
            _invalidate_rcn_cache()
        return res

    # ---- T-138: Revision Center (Twins, Schools T-115, Recolors SchemeFit) ----
    def _models_dir() -> Path:
        p = repo_root / "cps" / "models"
        return p if p.exists() else (Path(__file__).resolve().parent / "models")

    def _bundle_path() -> Optional[Path]:
        bp = Path(__file__).resolve().parent / "pixel_schemes_bundle_v2.json"
        if not bp.exists():
            bp = repo_root / "cps" / "pixel_schemes_bundle_v2.json"
        return bp if bp.exists() else None

    @router.get("/api/revision/twins")
    def api_revision_twins(rect_hires: int = 1, status: str = "pending", q: str = "", limit: int = 120, offset: int = 0):
        return RC.build_twin_pairs(
            data_dir=Path(DATA),
            rugs_dir=Path(rugs_dir),
            models_dir=_models_dir(),
            load_rug_fn=_load_rug_safe,
            rect_hires=bool(rect_hires),
            status=status,
            q=q,
            limit=limit,
            offset=offset,
        )

    @router.post("/api/revision/twins/bulk")
    def api_revision_twins_bulk(request: Request, body: Dict[str, Any] = Body(default_factory=dict)):
        role = getattr(request.state, "role", None) or "admin"
        if role == "viewer":
            return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
        internals = getattr(app.state, "_rugs_internals", None) or {}
        who = str(body.get("who") or getattr(request.state, "user", None) or "studio")
        code, res = RC.apply_twins_bulk(
            rugs_dir=Path(rugs_dir),
            action=str(body.get("action") or ""),
            pairs=body.get("pairs") or [],
            who=who,
            load_rug_fn=_load_rug_safe,
            save_rug_fn=internals.get("save"),
            same_set_fn=internals.get("same_set"),
        )
        if code != 200:
            return JSONResponse(res, status_code=code)
        inv = getattr(app.state, "invalidate_mission_cache", None)
        if callable(inv):
            inv()
        return res

    @router.get("/api/revision/schools")
    def api_revision_schools(rect_hires: int = 1, filter: str = "pending", focus: str = "", q: str = "", limit: int = 120, offset: int = 0):
        eff_flt = focus or filter
        return RC.build_school_items(
            data_dir=Path(DATA),
            rugs_dir=Path(rugs_dir),
            models_dir=_models_dir(),
            load_rug_fn=_load_rug_safe,
            rect_hires=bool(rect_hires),
            flt=eff_flt,
            q=q,
            limit=limit,
            offset=offset,
        )

    @router.post("/api/revision/schools/bulk")
    def api_revision_schools_bulk(request: Request, body: Dict[str, Any] = Body(default_factory=dict)):
        role = getattr(request.state, "role", None) or "admin"
        if role == "viewer":
            return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
        internals = getattr(app.state, "_rugs_internals", None) or {}
        who = str(body.get("who") or getattr(request.state, "user", None) or "studio")
        code, res = RC.apply_schools_bulk(
            data_dir=Path(DATA),
            rugs_dir=Path(rugs_dir),
            items=body.get("items") or [],
            who=who,
            load_rug_fn=_load_rug_safe,
            save_rug_fn=internals.get("save"),
        )
        if code != 200:
            return JSONResponse(res, status_code=code)
        inv = getattr(app.state, "invalidate_mission_cache", None)
        if callable(inv):
            inv()
        return res

    @router.get("/api/revision/recolors")
    def api_revision_recolors(request: Request, rect_hires: int = 1, status: str = "pending", q: str = "", limit: int = 80, offset: int = 0, fit_limit: int = 24):
        return RC.build_recolor_items(
            who=str(getattr(request.state, "user", None) or "studio"),
            data_dir=Path(DATA),
            rugs_dir=Path(rugs_dir),
            work_dir=Path(D_WORK),
            repo_root=repo_root,
            bundle_path=_bundle_path(),
            load_rug_fn=_load_rug_safe,
            img_path_fn=img_path_fn,
            rect_hires=bool(rect_hires),
            status=status,
            q=q,
            limit=limit,
            offset=offset,
            fit_limit=fit_limit,
        )

    @router.post("/api/revision/recolors/review")
    def api_revision_recolors_review(request: Request, body: Dict[str, Any] = Body(default_factory=dict)):
        if getattr(request.state, "role", None) == "viewer":
            return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
        code, res = RC.review_recolors(
            data_dir=Path(DATA),
            rugs_dir=Path(rugs_dir),
            work_dir=Path(D_WORK),
            action=str(body.get("action") or ""),
            reason=str(body.get("reason") or ""),
            batch=str(body.get("batch") or ""),
            items=body.get("items") or [],
            who=str(getattr(request.state, "user", None) or "studio"),
            bundle_path=_bundle_path(),
            load_rug_fn=_load_rug_safe,
            img_path_fn=img_path_fn,
        )
        return res if code == 200 else JSONResponse(res, status_code=code)

    @router.post("/api/revision/recolors/review/undo")
    def api_revision_recolors_undo(request: Request, body: Dict[str, Any] = Body(default_factory=dict)):
        if getattr(request.state, "role", None) == "viewer":
            return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
        return RC.RR.undo_batch(Path(DATA), batch=str(body.get("batch") or ""),
                                who=str(getattr(request.state, "user", None) or "studio"))

    @router.post("/api/revision/recolors/bulk")
    def api_revision_recolors_bulk(request: Request, body: Dict[str, Any] = Body(default_factory=dict)):
        role = getattr(request.state, "role", None) or "admin"
        if role == "viewer":
            return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
        internals = getattr(app.state, "_rugs_internals", None) or {}
        who = str(body.get("who") or getattr(request.state, "user", None) or "studio")
        code, res = RC.apply_recolors_bulk(
            data_dir=Path(DATA),
            rugs_dir=Path(rugs_dir),
            work_dir=Path(D_WORK),
            action=str(body.get("action") or ""),
            items=body.get("items") or [],
            who=who,
            bundle_path=_bundle_path(),
            load_rug_fn=_load_rug_safe,
            save_rug_fn=internals.get("save"),
            img_path_fn=img_path_fn,
            verified=body.get("verified") is True,
        )
        if code != 200:
            return JSONResponse(res, status_code=code)
        inv = getattr(app.state, "invalidate_mission_cache", None)
        if callable(inv):
            inv()
        return res

    # ---- T-139: Showcase Pool (data/showcase_pool.json + 7-point checklist) ----
    _showcase_cache_ttl = float(os.environ.get("CPS_SHOWCASE_TTL", "10.0"))
    _showcase_cache: Dict[str, Any] = {"data": {}}
    _showcase_cache_lock = threading.Lock()

    def _invalidate_showcase_cache() -> None:
        with _showcase_cache_lock:
            _showcase_cache["data"].clear()

    _orig_inv_mission = getattr(app.state, "invalidate_mission_cache", None)
    if callable(_orig_inv_mission):
        def _inv_both() -> None:
            _invalidate_showcase_cache()
            _orig_inv_mission()
        app.state.invalidate_mission_cache = _inv_both
    else:
        app.state.invalidate_mission_cache = _invalidate_showcase_cache

    @router.get("/api/showcase/pool")
    def api_showcase_pool_get(school: str = ""):
        ck = str(school or "").strip().lower()
        now = time.monotonic()
        with _showcase_cache_lock:
            hit = _showcase_cache["data"].get(ck)
            if hit and (now - hit[0]) < _showcase_cache_ttl:
                return hit[1]
        res = SHP.get_showcase_pool_view(
            data_dir=Path(DATA),
            rugs_dir=Path(rugs_dir),
            repo_root=repo_root,
            load_rug_fn=_load_rug_safe,
            school_filter=school,
        )
        with _showcase_cache_lock:
            _showcase_cache["data"][ck] = (time.monotonic(), res)
        return res

    @router.post("/api/showcase/pool")
    def api_showcase_pool_post(request: Request, body: Dict[str, Any] = Body(default_factory=dict)):
        role = getattr(request.state, "role", None) or "admin"
        if role == "viewer":
            return JSONResponse({"ok": False, "error": "forbidden"}, status_code=403)
        who = str(body.get("who") or getattr(request.state, "user", None) or "studio")
        code, res = SHP.mutate_showcase_pool(
            data_dir=Path(DATA),
            rugs_dir=Path(rugs_dir),
            body=body,
            who=who,
            repo_root=repo_root,
            load_rug_fn=_load_rug_safe,
        )
        if code != 200:
            return JSONResponse(res, status_code=code)
        _invalidate_showcase_cache()
        return res

    # ---- T-137: Search tools comparison & T-105 Wave 5 conformal recheck ----
    @router.get("/api/latif/search_compare")
    def api_latif_search_compare():
        return LSC.build_search_comparison(repo_root)

    def _run_t105_recheck_req(body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        try:
            from .tools import run_t105_wave5_recheck as _T105
        except ImportError:
            from tools import run_t105_wave5_recheck as _T105
        try:
            from . import conformal_accept as _CA
        except ImportError:
            import conformal_accept as _CA
        b = body or {}
        sugg_p = str(b.get("suggestions_path") or "").strip() or None
        leak_p = str(b.get("leak_path") or "").strip() or None
        alpha = float(b["alpha"]) if isinstance(b.get("alpha"), (int, float)) else _CA.ALPHA
        delta = float(b["delta"]) if isinstance(b.get("delta"), (int, float)) else _CA.DELTA
        min_n = int(b["min_n"]) if isinstance(b.get("min_n"), (int, float)) else _CA.MIN_N
        out_rep = str(b.get("out_report") or "").strip() or None
        if not out_rep and b.get("write_report"):
            out_rep = str(repo_root / "eval_out" / "t105_wave5_recheck.md")
        return _T105.run_t105_wave5_recheck(
            DATA,
            suggestions_path=sugg_p,
            leak_path=leak_p,
            load_rug_fn=_load_rug_safe,
            alpha=alpha,
            delta=delta,
            min_n=min_n,
            out_report=out_rep,
        )

    @router.get("/api/latif/t105_recheck")
    def api_latif_t105_recheck_get():
        return _run_t105_recheck_req(None)

    @router.post("/api/latif/t105_recheck")
    def api_latif_t105_recheck_post(body: Dict[str, Any] = Body(default_factory=dict)):
        return _run_t105_recheck_req(body)

    # ---- T-092..T-101: Visual Roadmap page inside Studio ----
    @router.get("/roadmap")
    def api_roadmap_page():
        from fastapi.responses import HTMLResponse
        try:
            from . import roadmap_page as RP
        except ImportError:
            import roadmap_page as RP
        return HTMLResponse(RP.render_roadmap_html(repo_root))

    existing_paths = {getattr(r, "path", None) for r in app.routes}
    if "/api/latif/next_actions" not in existing_paths:
        @router.get("/api/latif/next_actions")
        def api_latif_next_actions():
            try:
                from . import latif_next_actions as _LNA
            except ImportError:
                import latif_next_actions as _LNA
            models_dir = (repo_root / "cps" / "models") if (repo_root / "cps" / "models").exists() else (Path(__file__).resolve().parent / "models")
            return _LNA.build_next_actions(data_dir=Path(DATA), models_dir=models_dir)

    if "/api/latif/calibrate_schemefit" not in existing_paths:
        @router.post("/api/latif/calibrate_schemefit")
        def api_latif_calibrate_schemefit(body: Dict[str, Any] = Body(default_factory=dict)):
            try:
                from cps.tools import calibrate_schemefit as _CS
            except ImportError:
                from tools import calibrate_schemefit as _CS
            models_dir = (repo_root / "cps" / "models") if (repo_root / "cps" / "models").exists() else (Path(__file__).resolve().parent / "models")
            et_paths = [Path(body["etalons_path"])] if body.get("etalons_path") else _etalon_paths()
            return _CS.run_calibration(
                etalons_paths=et_paths,
                raw_resolver=img_path_fn,
                rect_resolver=rect_path_fn,
                work_dir=Path(D_WORK),
                img_dir=Path(DATA) / "rug_img",
                rect_dir=Path(DATA) / "rug_rect",
                out_model=models_dir / "schemefit_calib_v1.json",
                out_report=repo_root / "eval_out" / "t130_schemefit_calib.md",
                force_save=bool(body.get("force")),
            )

    app.include_router(router)
    return router
