"""Clean vector `<path>` SVG + structured `pattern.json` exporter (`T-007`).

Converts carpet/motif pixel matrices (`rows` or 2D int arrays) into:
  1. Valid, Figma/Illustrator/Inkscape-ready SVG with merged closed `<path>`
     contours (`fill-rule="evenodd"`), grouped by colour layers
     (`<g id="dye-qirmizi">`), and embedded `{az, en, ru}` metadata.
  2. Structured `pattern.json` with geometry, tight `bbox`, `rapport`,
     and localized HEX + colour palette (`{az, en, ru}`).

Keeps `cps/rugs.py` untouched.
"""
from __future__ import annotations

import html
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from cps.az_names import az_draft, has_cyr
except ImportError:
    from az_names import az_draft, has_cyr

CPS_DIR = Path(__file__).resolve().parent
REPO_ROOT = CPS_DIR.parent
DYES_PATH = CPS_DIR / "dyes.json"

# T-033: neutral English colour names for the palette IDs in `cps/dyes.json`.
# The IDs are historical (`dye_id`), but no dye analysis exists for these schemes,
# so the names describe the colour only. A dye is named only where a source states it.
_COLOR_EN: Dict[str, str] = {
    "qirmizi": "red",
    "zogali": "dark red",
    "narinci": "orange",
    "cehrayi": "pink",
    "sari": "yellow",
    "krem": "cream",
    "ag": "white",
    "laciverd": "dark blue",
    "goy": "blue",
    "mavi": "light blue",
    "yasil": "green",
    "aciq_yasil": "light green",
    "qehveyi": "brown",
    "qara": "black",
    "boz": "grey",
    "benovseyi": "violet",
}
_DYE_EN = _COLOR_EN  # backward-compatible alias


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = str(hex_color or "#000000").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (0, 0, 0)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return (0, 0, 0)


def load_dyes_catalog(path: Path = DYES_PATH) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return list(raw.get("dyes") or [])


def match_nearest_dye(hex_color: str, dyes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Match a HEX color to the nearest palette colour in `cps/dyes.json` (colour name only, not a dye claim)."""
    if not dyes:
        return {
            "id": "custom",
            "az": "xüsusi rəng",
            "en": "custom color",
            "ru": "пользовательский цвет",
            "hex": hex_color,
        }
    r1, g1, b1 = _hex_to_rgb(hex_color)
    best = dyes[0]
    best_dist = float("inf")
    for d in dyes:
        r2, g2, b2 = _hex_to_rgb(d.get("hex") or "#000000")
        dist = (r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2
        if dist < best_dist:
            best_dist = dist
            best = d
    did = best["id"]
    return {
        "id": did,
        "az": best.get("az") or did,
        "en": _COLOR_EN.get(did, did.replace("_", " ")),
        "ru": best.get("ru") or did,
        "hex": best.get("hex") or hex_color,
    }


def parse_matrix(rows_or_grid: Sequence[Any]) -> List[List[int]]:
    """Parse `rows` (strings like '...111...') or 2D int matrix into `List[List[int]]`."""
    grid: List[List[int]] = []
    for row in rows_or_grid:
        if isinstance(row, str):
            parsed: List[int] = []
            for ch in row:
                if ch in (".", " ", "0"):
                    parsed.append(0)
                elif "1" <= ch <= "9":
                    parsed.append(int(ch))
                elif "a" <= ch.lower() <= "z":
                    parsed.append(10 + ord(ch.lower()) - ord("a"))
                else:
                    parsed.append(0)
            grid.append(parsed)
        else:
            grid.append([int(v) for v in row])
    return grid


def _simplify_orthogonal_loop(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Remove collinear intermediate points from a closed polygon loop."""
    if len(pts) < 4:
        return pts
    # Remove duplicate closing point if present
    if pts[0] == pts[-1]:
        pts = pts[:-1]
    n = len(pts)
    if n < 3:
        return pts
    out: List[Tuple[float, float]] = []
    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
        dx2, dy2 = p2[0] - p1[0], p2[1] - p1[1]
        # Cross product == 0 -> collinear
        if abs(dx1 * dy2 - dy1 * dx2) > 1e-9:
            out.append(p1)
    return out if len(out) >= 3 else pts


def _chaikin_smooth(pts: List[Tuple[float, float]], iterations: int = 1) -> List[Tuple[float, float]]:
    """Optional Chaikin corner-cutting smoothing for organic curves."""
    cur = list(pts)
    for _ in range(iterations):
        nxt: List[Tuple[float, float]] = []
        n = len(cur)
        for i in range(n):
            p0 = cur[i]
            p1 = cur[(i + 1) % n]
            nxt.append((round(0.75 * p0[0] + 0.25 * p1[0], 3), round(0.75 * p0[1] + 0.25 * p1[1], 3)))
            nxt.append((round(0.25 * p0[0] + 0.75 * p1[0], 3), round(0.25 * p0[1] + 0.75 * p1[1], 3)))
        cur = nxt
    return cur


def _fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def extract_color_loops(grid: List[List[int]], color_idx: int) -> List[List[Tuple[float, float]]]:
    """Extract closed boundary loops (clockwise outer, CCW holes) for `color_idx`."""
    h = len(grid)
    w = len(grid[0]) if h else 0
    if w == 0 or h == 0:
        return []

    # Directed boundary edges around filled cells (clockwise around filled region)
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    for y in range(h):
        row = grid[y]
        for x in range(w):
            if row[x] != color_idx:
                continue
            # Top edge: (x, y) -> (x+1, y)
            if y == 0 or grid[y - 1][x] != color_idx:
                adj[(x, y)].append((x + 1, y))
            # Right edge: (x+1, y) -> (x+1, y+1)
            if x + 1 == w or row[x + 1] != color_idx:
                adj[(x + 1, y)].append((x + 1, y + 1))
            # Bottom edge: (x+1, y+1) -> (x, y+1)
            if y + 1 == h or grid[y + 1][x] != color_idx:
                adj[(x + 1, y + 1)].append((x, y + 1))
            # Left edge: (x, y+1) -> (x, y)
            if x == 0 or row[x - 1] != color_idx:
                adj[(x, y + 1)].append((x, y))

    loops: List[List[Tuple[float, float]]] = []
    while adj:
        start = min(adj.keys())
        curr = start
        loop: List[Tuple[float, float]] = [(float(curr[0]), float(curr[1]))]
        prev_dir: Optional[Tuple[int, int]] = None
        while True:
            nbrs = adj.get(curr)
            if not nbrs:
                break
            if len(nbrs) == 1 or prev_dir is None:
                nxt = nbrs.pop(0)
            else:
                # Prefer turning right or going straight to keep outer/hole loops cleanly separated
                dx, dy = prev_dir
                # Right turn relative to (dx, dy) in screen coords (y down) is (-dy, dx)
                right_dir = (-dy, dx)
                straight_dir = (dx, dy)
                chosen_idx = 0
                for idx, cand in enumerate(nbrs):
                    cdir = (cand[0] - curr[0], cand[1] - curr[1])
                    if cdir == right_dir:
                        chosen_idx = idx
                        break
                    if cdir == straight_dir:
                        chosen_idx = idx
                nxt = nbrs.pop(chosen_idx)
            if not nbrs:
                del adj[curr]
            prev_dir = (nxt[0] - curr[0], nxt[1] - curr[1])
            curr = nxt
            if curr == start:
                break
            loop.append((float(curr[0]), float(curr[1])))

        simp = _simplify_orthogonal_loop(loop)
        if len(simp) >= 3:
            loops.append(simp)
    return loops


def loops_to_path_d(loops: Sequence[Sequence[Tuple[float, float]]], smooth: bool = False) -> str:
    """Convert closed polygon loops into a single compact SVG `<path d="...">` string."""
    parts: List[str] = []
    for loop in loops:
        pts = _chaikin_smooth(list(loop), 1) if smooth else list(loop)
        if len(pts) < 3:
            continue
        x0, y0 = pts[0]
        cmds = [f"M{_fmt_num(x0)} {_fmt_num(y0)}"]
        if not smooth:
            cx, cy = x0, y0
            for x, y in pts[1:]:
                dx, dy = x - cx, y - cy
                if abs(dy) < 1e-9:
                    cmds.append(f"h{_fmt_num(dx)}")
                elif abs(dx) < 1e-9:
                    cmds.append(f"v{_fmt_num(dy)}")
                else:
                    cmds.append(f"l{_fmt_num(dx)} {_fmt_num(dy)}")
                cx, cy = x, y
        else:
            for x, y in pts[1:]:
                cmds.append(f"L{_fmt_num(x)} {_fmt_num(y)}")
        cmds.append("Z")
        parts.append("".join(cmds))
    return "".join(parts)


def legacy_rect_svg(grid: List[List[int]], palette: Sequence[str]) -> str:
    """Legacy `<rect>` SVG generator (matching `cps/backend.py`) for A/B size comparison."""
    h = len(grid)
    w = len(grid[0]) if h else 0
    colors = sorted({v for row in grid for v in row if v != 0})
    layers: List[str] = []
    for k in colors:
        rects: List[str] = []
        for j in range(h):
            i = 0
            while i < w:
                if grid[j][i] != k:
                    i += 1
                    continue
                n = 1
                while i + n < w and grid[j][i + n] == k:
                    n += 1
                rects.append(f'<rect x="{i}" y="{j}" width="{n}" height="1"/>')
                i += n
        col = palette[k] if k < len(palette) else "#000000"
        layers.append(f'<g id="color-{k}" fill="{col}">' + "".join(rects) + "</g>")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w * 10}" height="{h * 10}" shape-rendering="crispEdges">'
        + "".join(layers)
        + "</svg>"
    )


def _compute_content_bbox(grid: List[List[int]]) -> Dict[str, int]:
    h = len(grid)
    w = len(grid[0]) if h else 0
    min_x, min_y, max_x, max_y = w, h, -1, -1
    for y in range(h):
        for x in range(w):
            if grid[y][x] != 0:
                if x < min_x:
                    min_x = x
                if y < min_y:
                    min_y = y
                if x > max_x:
                    max_x = x
                if y > max_y:
                    max_y = y
    if max_x < min_x:
        return {"x": 0, "y": 0, "width": 0, "height": 0}
    return {"x": min_x, "y": min_y, "width": max_x - min_x + 1, "height": max_y - min_y + 1}


DICTIONARY_PATH = CPS_DIR / "models" / "dictionary.json"
_DICT_INDEX: Optional[Dict[str, Dict[str, Any]]] = None


def _dictionary_index() -> Dict[str, Dict[str, Any]]:
    """Map `motif_*` / `elem_*` site ids and dictionary ids to `dictionary.json` entries."""
    global _DICT_INDEX
    if _DICT_INDEX is None:
        idx: Dict[str, Dict[str, Any]] = {}
        try:
            items = json.loads(DICTIONARY_PATH.read_text(encoding="utf-8")).get("items") or []
        except (OSError, ValueError):
            items = []
        for e in items:
            if not isinstance(e, dict):
                continue
            if e.get("id"):
                idx.setdefault(str(e["id"]).lower(), e)
            for n in e.get("names") or []:
                n = str(n)
                if n.startswith(("motif_", "elem_")):
                    idx.setdefault(n.lower(), e)
        _DICT_INDEX = idx
    return _DICT_INDEX


def resolve_names_with_status(item: Dict[str, Any]) -> Tuple[Dict[str, str], str]:
    """Return `({az, en, ru}, translation_status)`.

    `en` never contains Cyrillic: it comes from `dictionary.json` (by `site_ids`)
    or falls back to the Latin `az` name with status `draft`. The Russian
    `translation` field of pixel schemes is a gloss of meaning, not an English name.
    """
    names = item.get("names_i18n") or item.get("names")
    if isinstance(names, dict) and names.get("az"):
        az_v = str(names["az"])
        en_v = str(names.get("en") or "")
        ru_v = str(names.get("ru") or az_v)
        status = str(item.get("translation_status") or "draft")
        if not en_v or has_cyr(en_v):
            en_v, status = az_v, "draft"
        return {"az": az_v, "en": en_v, "ru": ru_v}, status

    raw_name = str(item.get("name") or item.get("id") or "pattern").strip()
    entry = None
    for sid in item.get("site_ids") or []:
        entry = _dictionary_index().get(str(sid).lower())
        if entry:
            break
    if entry:
        az_v = str(entry.get("az") or "").strip()
        en_v = str(entry.get("en") or "").strip()
        ru_v = str(entry.get("ru") or raw_name).strip()
        status = str(entry.get("translation_status") or "draft")
        if az_v and not has_cyr(az_v) and en_v and not has_cyr(en_v):
            return {"az": az_v, "en": en_v, "ru": ru_v}, status

    az_val = str(item.get("az") or (az_draft(raw_name) if has_cyr(raw_name) else raw_name)).strip()
    ru_val = str(item.get("ru") or (raw_name if has_cyr(raw_name) else az_val)).strip()
    en_val = str(item.get("en") or "").strip()
    if not en_val or has_cyr(en_val):
        en_val = az_val
    return {"az": az_val, "en": en_val, "ru": ru_val}, "draft"


def _resolve_localized_names(item: Dict[str, Any]) -> Dict[str, str]:
    return resolve_names_with_status(item)[0]


def export_pattern_vector(
    item: Dict[str, Any],
    *,
    smooth: bool = False,
    scale: int = 10,
    include_background: bool = False,
    credit: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Export a pattern dict (`rows`/`grid`, `palette`, `id`/`slug`) to `(svg_str, pattern_json)`.

    `credit` (optional): `{"source_id", "ref", "text": {az, en, ru}}` for vectors redrawn from a
    printed scheme. It is embedded as `<desc>` + metadata so the citation travels with the file.
    """
    grid = parse_matrix(item.get("rows") or item.get("grid") or [])
    h = len(grid)
    w = len(grid[0]) if h else 0
    palette = list(item.get("palette") or ["#ffffff", "#1a1a1a"])
    slug = str(item.get("slug") or item.get("id") or "pattern").strip()
    loc_names = _resolve_localized_names(item)
    dyes_catalog = load_dyes_catalog()

    total_pixels = max(1, w * h)
    colors_present = sorted({v for row in grid for v in row if v != 0})
    used_dye_ids: Dict[str, int] = {}

    svg_layers: List[str] = []
    json_palette: List[Dict[str, Any]] = []
    json_layers: List[Dict[str, Any]] = []

    if include_background and palette:
        svg_layers.append(f'<g id="background" fill="{html.escape(palette[0])}"><rect width="{w}" height="{h}"/></g>')

    for k in colors_present:
        hex_col = palette[k] if k < len(palette) else "#1a1a1a"
        dye = match_nearest_dye(hex_col, dyes_catalog)
        base_did = dye["id"]
        cnt = used_dye_ids.get(base_did, 0) + 1
        used_dye_ids[base_did] = cnt
        layer_id = f"dye-{base_did}" if cnt == 1 else f"dye-{base_did}-{cnt}"

        loops = extract_color_loops(grid, k)
        path_d = loops_to_path_d(loops, smooth=smooth)
        px_count = sum(1 for row in grid for v in row if v == k)

        svg_layers.append(
            f'<g id="{html.escape(layer_id)}" data-dye="{html.escape(base_did)}" '
            f'data-hex="{html.escape(hex_col)}" fill="{html.escape(hex_col)}">'
            f'<path d="{path_d}" fill-rule="evenodd"/></g>'
        )
        json_palette.append({
            "index": k,
            "hex": hex_col,
            "dye_id": base_did,
            "dye_names": {"az": dye["az"], "en": dye["en"], "ru": dye["ru"]},
            "pixel_count": px_count,
            "coverage": round(px_count / total_pixels, 4),
        })
        json_layers.append({
            "layer_id": layer_id,
            "dye_id": base_did,
            "hex": hex_col,
            "loops": len(loops),
            "path_d": path_d,
        })

    bbox = _compute_content_bbox(grid)
    title_text = f"{loc_names['az']} / {loc_names['en']} / {loc_names['ru']}"

    meta_json = json.dumps(
        {
            "slug": slug,
            "names": loc_names,
            "palette": [{"dye_id": p["dye_id"], "hex": p["hex"]} for p in json_palette],
            **({"credit": credit} if credit else {}),
        },
        ensure_ascii=False,
    )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w * scale}" height="{h * scale}" '
        f'data-slug="{html.escape(slug)}" data-schema="carpets.wiki/vector/v1">\n'
        f'  <title>{html.escape(title_text)}</title>\n'
        + (f'  <desc>{html.escape(credit["text"]["en"])}</desc>\n' if credit else "")
        + f'  <metadata>{html.escape(meta_json)}</metadata>\n'
        + "".join(f"  {layer}\n" for layer in svg_layers)
        + "</svg>\n"
    )

    pattern_json: Dict[str, Any] = {
        "schema": "carpets.wiki/pattern/v1",
        "id": str(item.get("id") or slug),
        "slug": slug,
        "names": loc_names,
        **({"credit": credit} if credit else {}),
        "geometry": {
            "width": w,
            "height": h,
            "content_bbox": bbox,
            "smooth": smooth,
        },
        "rapport": {
            "unit_width": w,
            "unit_height": h,
            "tileable_x": False,
            "tileable_y": False,
        },
        "palette": json_palette,
        "layers": json_layers,
    }
    return svg, pattern_json


def _load_pattern_source(fid: str, d_work: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Resolve pattern matrix + metadata from `D_WORK/<fid>.json` or `pixel_schemes_bundle_v2.json`."""
    safe_id = Path(fid).name
    if d_work:
        wp = Path(d_work) / f"{safe_id}.json"
        if wp.exists():
            work = json.loads(wp.read_text(encoding="utf-8"))
            pix = work.get("M") or (work.get("grid") or {}).get("M") or work.get("rows")
            if pix:
                return {
                    "id": work.get("id") or safe_id,
                    "name": work.get("name") or safe_id,
                    "az": work.get("az") or "",
                    "ru": work.get("ru") or "",
                    "en": work.get("en") or "",
                    "palette": work.get("palette") or ["#ffffff", "#1a1a1a"],
                    "rows": pix,
                }
    bundle_path = CPS_DIR / "pixel_schemes_bundle_v2.json"
    if bundle_path.exists():
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        for item in bundle.get("items") or []:
            if item.get("id") == safe_id and item.get("rows"):
                return item
    return None


def install_export_routes(app: Any, d_work: Optional[str] = None) -> None:
    """Register `/api/open/export/{fid}.svg` and `/api/open/export/{fid}.json` on FastAPI `app`."""
    from fastapi import Query
    from fastapi.responses import JSONResponse, Response

    @app.get("/api/open/export/{fid}.svg")
    def export_svg(fid: str, smooth: int = Query(0)):
        src = _load_pattern_source(fid, d_work)
        if not src:
            return JSONResponse({"error": f"Pattern {fid!r} not found"}, status_code=404)
        svg_str, _ = export_pattern_vector(src, smooth=bool(smooth))
        safe = Path(fid).name
        return Response(
            content=svg_str,
            media_type="image/svg+xml",
            headers={
                "Content-Disposition": f'attachment; filename="{safe}.svg"',
                "Cache-Control": "public, max-age=3600",
            },
        )

    @app.get("/api/open/export/{fid}.json")
    def export_json(fid: str, smooth: int = Query(0)):
        src = _load_pattern_source(fid, d_work)
        if not src:
            return JSONResponse({"error": f"Pattern {fid!r} not found"}, status_code=404)
        _, pat_json = export_pattern_vector(src, smooth=bool(smooth))
        safe = Path(fid).name
        return Response(
            content=json.dumps(pat_json, ensure_ascii=False, indent=2),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{safe}.json"',
                "Cache-Control": "public, max-age=3600",
            },
        )
