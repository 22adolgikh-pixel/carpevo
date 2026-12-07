"""T-078: Pro Batch Export Packager (`cps/batch_export.py`).

Packages selected pattern schemes into a single clean ZIP archive containing:
  - `svg/<id>.svg`      (clean <path> vectors, zero pixel-rect bloat)
  - `json/<id>.json`    (structured metadata & neutral color palette)
  - `catalog.csv`       (summary table with dimensions, table/fig citations)
  - `ATTRIBUTION.txt`   (T-015 derived-diagram provenance & license notice)
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from typing import Any, Dict, List, Sequence

try:
    from .vector_export import export_pattern_vector
except ImportError:
    from vector_export import export_pattern_vector


def build_batch_export_zip(
    schemes: Sequence[Dict[str, Any]],
    *,
    max_items: int = 50,
    pack_name: str = "carpevo_pro_pack",
) -> bytes:
    """Create an in-memory ZIP bundle of clean <path> SVGs + JSONs + attribution."""
    selected = list(schemes)[:max(1, min(100, max_items))]
    csv_buf = io.StringIO()
    cw = csv.writer(csv_buf)
    cw.writerow(["id", "name", "w_knots", "h_knots", "table", "fig", "svg_bytes"])

    attr_lines: List[str] = [
        f"CARPETS.WIKI / CARPET STUDIO PRO EXPORT — {pack_name}",
        "=" * 64,
        "Notice (T-015): Original book scans/photos are never redistributed.",
        "All included SVG files are own derived vector diagrams with bibliographic citations.",
        "",
        "Included diagrams:",
    ]

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, raw in enumerate(selected):
            if not isinstance(raw, dict):
                continue
            sid = str(raw.get("id") or f"pattern_{idx}")
            mat = raw.get("matrix") if isinstance(raw.get("matrix"), dict) else raw
            if not mat.get("rows"):
                continue
            item = {**raw, **mat, "id": sid, "slug": sid}
            svg_str, meta_json = export_pattern_vector(item)
            zf.writestr(f"svg/{sid}.svg", svg_str)
            zf.writestr(f"json/{sid}.json", json.dumps(meta_json, ensure_ascii=False, indent=2))

            w = mat.get("w") or (len(mat["rows"][0]) if mat.get("rows") else 0)
            h = mat.get("h") or len(mat.get("rows") or [])
            tbl = raw.get("table") or ""
            fig = raw.get("fig") or ""
            name = raw.get("name") or raw.get("az") or sid
            cw.writerow([sid, name, w, h, tbl, fig, len(svg_str.encode("utf-8"))])

            cite = f"Kerimov Vol. I (1961), table {tbl}, fig. {fig}" if tbl else "Carpet Studio derived diagram"
            attr_lines.append(f"- {sid} ({name}): {cite}")

        zf.writestr("catalog.csv", csv_buf.getvalue())
        zf.writestr("ATTRIBUTION.txt", "\n".join(attr_lines) + "\n")

    return zbuf.getvalue()
