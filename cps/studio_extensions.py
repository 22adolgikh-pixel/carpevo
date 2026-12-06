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
import secrets
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Body
from fastapi.responses import JSONResponse, Response

from . import band_zone as BZ
from . import carpet_naming as CN
from . import expert_triage as ET
from . import gold_gaps as GG
from . import translation_queue as TQ


def install_extensions(
    app: Any,
    DATA: str,
    D_WORK: str,
    *,
    load_rug: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    d_rugs: Optional[str] = None,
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
        tag_labels = data.get("tags", {})
        try:
            from . import scheme_kinship as SK
            if hasattr(SK, "TAG_LABELS"):
                tag_labels = SK.TAG_LABELS
        except Exception:
            pass
        return {
            "tags": tag_labels,
            "schemes": {
                fid: {
                    "tags": info.get("tags", []),
                    "is_bw": info.get("is_bw", False),
                    "family_id": info.get("family_id"),
                }
                for fid, info in (data.get("schemes") or {}).items()
            },
            "pair_count": len(data.get("bw_color_pairs") or []),
        }

    @router.get("/api/scheme_kinship/{fid}")
    def api_scheme_kinship(fid: str):
        data = _load_kinship()
        schemes = data.get("schemes") or {}
        if fid not in schemes:
            return JSONResponse({"error": "not_found"}, status_code=404)
        info = schemes[fid]
        fam_id = info.get("family_id")
        siblings = [
            {"id": oid, **oinfo}
            for oid, oinfo in schemes.items()
            if oid != fid and fam_id and oinfo.get("family_id") == fam_id
        ]
        pairs = [
            p for p in (data.get("bw_color_pairs") or [])
            if p.get("bw_id") == fid or p.get("color_id") == fid or p.get("a") == fid or p.get("b") == fid
        ]
        return {
            "id": fid,
            "info": info,
            "siblings": siblings[:20],
            "bw_color_pairs": pairs[:10],
        }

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
        cand = repo_root / "data" / "twins_canonical_map.json"
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                return data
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
            from . import motif_incubator as MI
            raw = json.loads(clusters_path.read_text(encoding="utf-8"))
            selected = MI.build_incubator_queue(raw, min_examples=min_examples, min_rugs=min_rugs)
            return {"count": len(selected), "clusters": selected[:120]}
        except Exception as e:
            return {"count": 0, "clusters": [], "error": str(e)}

    # ---- T-064: Full-rug knot-matrix SVG assembly ----
    @router.get("/api/rugs/{rid}/assemble.svg")
    def api_rug_assemble_svg(rid: str):
        from . import rug_assembler as RA
        from .vector_export import export_pattern_vector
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
            svg, _ = export_pattern_vector(assembled, slug=rid)
            return Response(content=svg, media_type="image/svg+xml")
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=422)

    # ---- T-023 / Static JS & i18n serving ----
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

    app.include_router(router)
    return router
