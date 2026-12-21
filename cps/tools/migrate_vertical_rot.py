#!/usr/bin/env python3
"""Rotate horizontal carpet records to vertical orientation (layout.rot = 90).

Policy:
  - ALL carpets with a valid 4-point quad where rectified W > 1.05 * H should be
    displayed vertically (layout.rot = 90), EXCEPT explicitly kept horizontal
    rugs listed in cps/models/rot_keep_v1.json and rugs with an explicit
    layout.rot already set.
  - When rotating 0 -> 90 CW:
      * Normalized [0, 1] points: (x, y) -> (1 - y, x)
      * Normalized [0, 1] boxes (marks[*].rect_box): [x, y, w, h] -> [1 - y - h, x, h, w]
      * marks[*].box (raw photo coords) is NEVER modified.
      * layout.field.curves (pixel depths from top/bot/left/right edges) are rotated
        90 CW and field w/h are swapped:
          top'   = reversed(left)
          right' = top
          bot'   = reversed(right)
          left'  = bot
      * layout.field.nodes (v2 corners + side nodes in [0, 1]) are rotated 90 CW.
      * layout.field.quad (if 4-point normalized quad) is rotated 90 CW with
        corner cycling [BL, TL, TR, BR].
      * Post-T_ROT layout.field entries already stored in vertical coordinates
        (w < h and t >= T_ROT) are NOT double-rotated; only layout.rot = 90 is set.
      * Ambiguous cases (e.g. edge_fix at rot=0, aspect-ratio disagreement between
        Zhang-He and naive quad aspect, unexpected field/mark schemas) are flagged
        and skipped instead of corrupting coordinates.
      * Stale horizontal cps/data/rug_rect/<rid>.jpg files are removed (and
        regenerated when the source image is available locally).

Usage:
  venv/bin/python cps/tools/migrate_vertical_rot.py --dry-run
  venv/bin/python cps/tools/migrate_vertical_rot.py --apply
"""
import argparse
import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CPS_DIR = os.path.join(REPO_ROOT, "cps")
if CPS_DIR not in sys.path:
    sys.path.insert(0, CPS_DIR)

import rug_rect  # noqa: E402

ASPECT_THRESHOLD = 1.05
T_ROT = 1795521600  # matches cps/rugs.py T_ROT (v12.57)
SIDES = ("top", "bot", "left", "right")
DEFAULT_RUGS_DIR = os.path.join(CPS_DIR, "data", "rugs")
DEFAULT_RECT_DIR = os.path.join(CPS_DIR, "data", "rug_rect")
DEFAULT_IMG_DIR = os.path.join(CPS_DIR, "data", "rug_img")
DEFAULT_ROT_KEEP = os.path.join(CPS_DIR, "models", "rot_keep_v1.json")


def load_rot_keep(path: str = DEFAULT_ROT_KEEP) -> Set[str]:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return set(data.get("ids") or [])
    except (OSError, ValueError):
        return set()


def _r6(v: float) -> float:
    return round(float(v), 6)


def rot_pt_90cw(pt: Any) -> List[float]:
    """Rotate normalized [0, 1] point 90 deg clockwise: (x, y) -> (1 - y, x)."""
    x, y = float(pt[0]), float(pt[1])
    return [_r6(1.0 - y), _r6(x)]


def rot_box_90cw(box: Any) -> List[float]:
    """Rotate normalized [0, 1] box 90 deg clockwise: [x, y, w, h] -> [1 - y - h, x, h, w]."""
    x, y, w, h = [float(v) for v in box[:4]]
    return [_r6(1.0 - y - h), _r6(x), _r6(h), _r6(w)]


def rot_quad_90cw(quad: Any) -> List[List[float]]:
    """Rotate 4-point normalized quad (TL, TR, BR, BL) 90 deg CW.

    Old BL becomes new TL, old TL -> TR, old TR -> BR, old BR -> BL.
    """
    pts = [rot_pt_90cw(p) for p in quad]
    return [pts[3], pts[0], pts[1], pts[2]]


def rot_q_order(quad: Any, rot: int = 90) -> List[List[float]]:
    """Cycle corner order (matches cps/rugs.py rot_q) without changing raw photo coords."""
    k = (int(rot) // 90) % 4
    return [list(p) for p in (quad[-k:] + quad[:-k] if k else quad)]


def rot_field_curves_90cw(curves: Dict[str, Any]) -> Dict[str, List[float]]:
    """Rotate per-side pixel depth curves (top/bot/left/right) by 90 deg CW.

    Under (x', y') = (H - y, x):
      top'[s]   = left[1 - s]   -> reversed(left)
      right'[s] = top[s]        -> top
      bot'[s]   = right[1 - s]  -> reversed(right)
      left'[s]  = bot[s]        -> bot
    """
    return {
        "top": [float(v) for v in reversed(curves["left"])],
        "right": [float(v) for v in curves["top"]],
        "bot": [float(v) for v in reversed(curves["right"])],
        "left": [float(v) for v in curves["bot"]],
    }


def rot_field_nodes_90cw(nodes: Dict[str, Any]) -> Dict[str, Any]:
    """Rotate v2 field nodes dict (corners + per-side node lists in [0, 1]) 90 deg CW."""
    out = dict(nodes)
    out["c"] = rot_quad_90cw(nodes["c"])
    out["top"] = sorted([rot_pt_90cw(p) for p in (nodes.get("left") or [])], key=lambda p: p[0])
    out["right"] = sorted([rot_pt_90cw(p) for p in (nodes.get("top") or [])], key=lambda p: p[1])
    out["bot"] = sorted([rot_pt_90cw(p) for p in (nodes.get("right") or [])], key=lambda p: p[0])
    out["left"] = sorted([rot_pt_90cw(p) for p in (nodes.get("bot") or [])], key=lambda p: p[1])
    return out


def _is_valid_quad(q: Any) -> bool:
    if not isinstance(q, (list, tuple)) or len(q) != 4:
        return False
    try:
        for p in q:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                return False
            float(p[0])
            float(p[1])
        return True
    except (TypeError, ValueError):
        return False


def _is_valid_box(b: Any) -> bool:
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return False
    try:
        for v in b:
            float(v)
        return True
    except (TypeError, ValueError):
        return False


def _validate_field(field: Any, rect_w: int, rect_h: int) -> Tuple[str, Optional[str]]:
    """Classify layout.field as ('absent'|'none'|'vertical_already'|'horizontal'|'invalid', reason)."""
    if not field:
        return "absent", None
    if not isinstance(field, dict):
        return "invalid", "field_not_dict"

    has_curves = bool(field.get("curves"))
    has_nodes = bool(field.get("nodes"))
    has_quad = bool(field.get("quad"))
    if field.get("none") and not has_curves and not has_nodes and not has_quad:
        return "none", None

    if has_curves:
        cv = field["curves"]
        if not isinstance(cv, dict) or any(k not in cv or not isinstance(cv[k], list) or not cv[k] for k in SIDES):
            return "invalid", "curves_missing_sides"
        fw, fh = field.get("w") or 0, field.get("h") or 0
        if not (fw and fh):
            return "invalid", "curves_missing_wh"
        if fw < fh and (field.get("t") or 0) >= T_ROT:
            return "vertical_already", None
        if fw < fh:
            return "invalid", "curves_vertical_pre_trot"
        expected_ar = rect_w / float(rect_h)
        field_ar = fw / float(fh)
        if abs(field_ar - expected_ar) / max(1e-6, expected_ar) > 0.05:
            return "invalid", f"field_aspect_mismatch({fw}x{fh}_vs_{rect_w}x{rect_h})"

    if has_nodes:
        nd = field["nodes"]
        if not isinstance(nd, dict) or nd.get("v") != 2 or not _is_valid_quad(nd.get("c")):
            return "invalid", "nodes_invalid_v2"

    if has_quad and not _is_valid_quad(field["quad"]):
        return "invalid", "field_quad_invalid"

    if not (has_curves or has_nodes or has_quad):
        return "invalid", "field_unknown_schema"

    return "horizontal", None


def rot_layout_field_90cw(field: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of a horizontal layout.field rotated 90 deg CW."""
    out = copy.deepcopy(field)
    if out.get("curves"):
        out["curves"] = rot_field_curves_90cw(out["curves"])
        out["w"], out["h"] = out["h"], out["w"]
    if out.get("nodes"):
        out["nodes"] = rot_field_nodes_90cw(out["nodes"])
    if out.get("quad"):
        out["quad"] = rot_quad_90cw(out["quad"])
    return out


def rect_sizes(r: Dict[str, Any]) -> Tuple[int, int, float]:
    """Return (W, H, naive_ar) for r's quad at side=1200."""
    L = r.get("layout") or {}
    q = L.get("quad")
    w, h = r.get("w") or 0, r.get("h") or 0
    qp = np.array([[float(x) * w, float(y) * h] for x, y in q], np.float32)
    W, H = rug_rect.rect_size(qp, 1200, (w, h))
    d = lambda i, j: float(np.hypot(*(qp[i] - qp[j])))
    naive_ar = ((d(0, 1) + d(3, 2)) / 2.0) / max(1e-6, (d(0, 3) + d(1, 2)) / 2.0)
    return int(W), int(H), float(naive_ar)


def _find_src_img(rid: str, img_dir: str) -> Optional[str]:
    if not img_dir or not os.path.isdir(img_dir):
        return None
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p = os.path.join(img_dir, rid + ext)
        if os.path.exists(p):
            return p
    return None


def _is_rect_jpg_horizontal(path: str) -> bool:
    if not os.path.exists(path):
        return False
    im = cv2.imread(path)
    if im is None:
        return False
    return im.shape[1] > ASPECT_THRESHOLD * im.shape[0]


def migrate_rug_dict(
    r: Dict[str, Any],
    rot_keep: Set[str],
    now: Optional[int] = None,
) -> Tuple[str, Optional[Dict[str, Any]], Dict[str, Any]]:
    """Evaluate a single rug dict.

    Returns (status, updated_rug_or_None, detail_dict).
    status is one of:
      - "skip_no_quad"
      - "skip_not_horizontal"
      - "skip_rot_keep"
      - "skip_explicit_rot"
      - "flagged"          (ambiguous or edge_fix-corrupting; untouched)
      - "rotate"           (safe to set layout.rot = 90 with transformed coords)
    """
    rid = str(r.get("id") or "")
    L = r.get("layout") or {}
    q = L.get("quad")
    w, h = r.get("w") or 0, r.get("h") or 0
    if not (_is_valid_quad(q) and w and h):
        return "skip_no_quad", None, {"id": rid}

    W, H, naive_ar = rect_sizes(r)
    if W <= ASPECT_THRESHOLD * H:
        return "skip_not_horizontal", None, {"id": rid, "rect": [W, H]}

    if rid in rot_keep:
        return "skip_rot_keep", None, {"id": rid, "rect": [W, H]}

    if "rot" in L:
        return "skip_explicit_rot", None, {"id": rid, "rot": L.get("rot"), "rect": [W, H]}

    reasons: List[str] = []

    ef = r.get("edge_fix")
    if ef and int(ef.get("rot") or 0) == 0:
        reasons.append("edge_fix_rot0")

    if naive_ar <= ASPECT_THRESHOLD:
        reasons.append(f"aspect_mismatch(naive={naive_ar:.3f},rect={W / H:.3f})")

    field = L.get("field")
    field_kind, field_reason = _validate_field(field, W, H)
    if field_kind == "invalid":
        reasons.append(f"ambiguous_field({field_reason})")

    marks = r.get("marks") or []
    rbox_count = 0
    for m in marks:
        if not isinstance(m, dict):
            reasons.append("ambiguous_mark_not_dict")
            break
        if m.get("rect_box") is not None:
            if not _is_valid_box(m["rect_box"]):
                reasons.append(f"ambiguous_rect_box({m.get('id')})")
                break
            rbox_count += 1
        elif m.get("coord_space") == "rect":
            reasons.append(f"ambiguous_mark_rect_no_rbox({m.get('id')})")
            break

    if reasons:
        return "flagged", None, {
            "id": rid,
            "rect": [W, H],
            "raw": [w, h],
            "naive_ar": round(naive_ar, 3),
            "field_kind": field_kind,
            "marks": len(marks),
            "reasons": reasons,
        }

    out = copy.deepcopy(r)
    out_L = out.setdefault("layout", {})
    out_L["rot"] = 90
    out_L["rot_by"] = "migrate_vertical_rot"

    field_transformed = False
    if field_kind == "horizontal":
        out_L["field"] = rot_layout_field_90cw(field)
        field_transformed = True

    rbox_transformed = 0
    for m in out.get("marks") or []:
        if m.get("rect_box") is not None:
            m["rect_box"] = rot_box_90cw(m["rect_box"])
            rbox_transformed += 1

    if now is not None:
        out["updated"] = int(now)

    return "rotate", out, {
        "id": rid,
        "rect": [W, H],
        "raw": [w, h],
        "field_kind": field_kind,
        "field_transformed": field_transformed,
        "marks": len(marks),
        "rbox_transformed": rbox_transformed,
    }


def run_migration(
    rugs_dir: str = DEFAULT_RUGS_DIR,
    rect_dir: str = DEFAULT_RECT_DIR,
    img_dir: str = DEFAULT_IMG_DIR,
    rot_keep_path: str = DEFAULT_ROT_KEEP,
    apply: bool = False,
) -> Dict[str, Any]:
    rot_keep = load_rot_keep(rot_keep_path)
    now = int(time.time())
    summary: Dict[str, Any] = {
        "apply": apply,
        "total_rugs": 0,
        "with_quad": 0,
        "horizontal": 0,
        "skip_rot_keep": 0,
        "skip_explicit_rot": 0,
        "rotated": 0,
        "field_transformed": 0,
        "field_already_vertical": 0,
        "field_none": 0,
        "rbox_transformed": 0,
        "stale_rect_found": [],
        "stale_rect_removed": [],
        "stale_rect_regenerated": [],
        "flagged": [],
    }

    for fn in sorted(os.listdir(rugs_dir)):
        if not fn.endswith(".json"):
            continue
        path = os.path.join(rugs_dir, fn)
        summary["total_rugs"] += 1
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        if not r.get("id"):
            r["id"] = fn[:-5]
        status, updated, detail = migrate_rug_dict(r, rot_keep, now=now)

        if status != "skip_no_quad":
            summary["with_quad"] += 1
        if status in ("skip_rot_keep", "skip_explicit_rot", "flagged", "rotate"):
            summary["horizontal"] += 1

        if status == "skip_rot_keep":
            summary["skip_rot_keep"] += 1
        elif status == "skip_explicit_rot":
            summary["skip_explicit_rot"] += 1
        elif status == "flagged":
            summary["flagged"].append(detail)
        elif status == "rotate" and updated is not None:
            summary["rotated"] += 1
            if detail.get("field_transformed"):
                summary["field_transformed"] += 1
            elif detail.get("field_kind") == "vertical_already":
                summary["field_already_vertical"] += 1
            elif detail.get("field_kind") == "none":
                summary["field_none"] += 1
            summary["rbox_transformed"] += int(detail.get("rbox_transformed") or 0)

            rid = detail["id"]
            rect_jpg = os.path.join(rect_dir, rid + ".jpg")
            rect_qj = os.path.join(rect_dir, rid + ".q.json")
            is_stale = _is_rect_jpg_horizontal(rect_jpg)
            if is_stale:
                summary["stale_rect_found"].append(rid)

            if apply:
                tmp_path = path + ".tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(updated, f, ensure_ascii=False, indent=2)
                os.replace(tmp_path, path)

                if is_stale:
                    for p_del in (rect_jpg, rect_qj):
                        if os.path.exists(p_del):
                            os.remove(p_del)
                            if p_del == rect_jpg:
                                summary["stale_rect_removed"].append(rid)
                    src_img = _find_src_img(rid, img_dir)
                    if src_img:
                        im = cv2.imread(src_img)
                        if im is not None:
                            rq = rot_q_order(updated["layout"]["quad"], 90)
                            rect_im = rug_rect.rectify(im, rq, 1600)
                            os.makedirs(rect_dir, exist_ok=True)
                            tmp_jpg = rect_jpg + ".tmp.jpg"
                            cv2.imwrite(tmp_jpg, rect_im, [cv2.IMWRITE_JPEG_QUALITY, 90])
                            os.replace(tmp_jpg, rect_jpg)
                            meta = {
                                "quad": [[float(u), float(v)] for u, v in rq],
                                "w": int(rect_im.shape[1]),
                                "h": int(rect_im.shape[0]),
                                "t": now,
                                "fix_t": 0,
                            }
                            tmp_q = rect_qj + ".tmp"
                            with open(tmp_q, "w", encoding="utf-8") as f:
                                json.dump(meta, f)
                            os.replace(tmp_q, rect_qj)
                            summary["stale_rect_regenerated"].append(rid)

    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Migrate horizontal carpet JSONs to vertical layout.rot=90")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Report what would change without modifying files")
    mode.add_argument("--apply", action="store_true", help="Apply safe rotations and refresh stale rug_rect jpgs")
    ap.add_argument("--rugs-dir", default=DEFAULT_RUGS_DIR)
    ap.add_argument("--rect-dir", default=DEFAULT_RECT_DIR)
    ap.add_argument("--img-dir", default=DEFAULT_IMG_DIR)
    ap.add_argument("--rot-keep", default=DEFAULT_ROT_KEEP)
    ap.add_argument("--json", action="store_true", help="Emit full JSON summary")
    args = ap.parse_args(argv)

    summary = run_migration(
        rugs_dir=args.rugs_dir,
        rect_dir=args.rect_dir,
        img_dir=args.img_dir,
        rot_keep_path=args.rot_keep,
        apply=bool(args.apply),
    )

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        tag = "APPLY" if summary["apply"] else "DRY-RUN"
        print(f"[{tag}] total={summary['total_rugs']} with_quad={summary['with_quad']} horizontal={summary['horizontal']}")
        print(f"  rot_keep (untouched):     {summary['skip_rot_keep']}")
        print(f"  explicit rot (untouched): {summary['skip_explicit_rot']}")
        print(f"  flagged (skipped):        {len(summary['flagged'])}")
        print(f"  to rotate / rotated:      {summary['rotated']}")
        print(f"    field transformed:      {summary['field_transformed']}")
        print(f"    field already vertical: {summary['field_already_vertical']}")
        print(f"    field none:             {summary['field_none']}")
        print(f"    rect_box transformed:   {summary['rbox_transformed']}")
        print(f"  stale horizontal rug_rect found: {len(summary['stale_rect_found'])} {summary['stale_rect_found']}")
        if summary["apply"]:
            print(f"  stale rug_rect removed:     {len(summary['stale_rect_removed'])}")
            print(f"  stale rug_rect regenerated: {len(summary['stale_rect_regenerated'])}")
        for item in summary["flagged"]:
            print(f"  FLAG {item['id']}: rect={item['rect']} raw={item['raw']} naive_ar={item['naive_ar']} reasons={item['reasons']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
