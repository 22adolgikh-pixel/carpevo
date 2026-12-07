"""T-080: Interactive School & Motif Atlas (`cps/school_atlas.py`).

Cross-references `data/schools_catalog.json` with real concept counts from
`cps/models/dictionary.json` to render an interactive multilingual SVG atlas
of the 4 carpet groups and 7 classical weaving schools of Azerbaijan.
"""
from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

# Approximate schematic coordinates (x, y) inside 640x400 SVG canvas
_SCHOOL_COORDS: Dict[str, tuple[int, int, str]] = {
    "quba": (435, 78, "#1f3152"),
    "sirvan": (395, 165, "#0f766e"),
    "baki": (525, 168, "#2563eb"),
    "qazax": (128, 132, "#9e2924"),
    "gence": (222, 165, "#b45309"),
    "qarabag": (265, 255, "#7f1d1d"),
    "tebriz": (245, 345, "#6d28d9"),
}

_DICT_TO_CATALOG = {
    "guba": "quba", "quba": "quba", "kuba": "quba",
    "shirvan": "sirvan", "sirvan": "sirvan",
    "baku": "baki", "baki": "baki",
    "ganja": "gence", "gence": "gence",
    "gazakh": "qazax", "qazax": "qazax",
    "karabakh": "qarabag", "qarabag": "qarabag",
    "tabriz": "tebriz", "tebriz": "tebriz",
}


def build_atlas_data(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    root = repo_root or Path(__file__).resolve().parent.parent
    sc_path = root / "data" / "schools_catalog.json"
    dict_path = root / "cps" / "models" / "dictionary.json"

    schools_raw = []
    if sc_path.exists():
        raw = json.loads(sc_path.read_text(encoding="utf-8"))
        schools_raw = raw.get("schools", []) if isinstance(raw, dict) else []

    concept_counts: Counter[str] = Counter()
    if dict_path.exists():
        d_raw = json.loads(dict_path.read_text(encoding="utf-8"))
        items = d_raw.get("items", []) if isinstance(d_raw, dict) else d_raw
        for it in items:
            if not isinstance(it, dict):
                continue
            for sc in it.get("schools") or []:
                norm = _DICT_TO_CATALOG.get(str(sc).strip().lower())
                if norm:
                    concept_counts[norm] += 1

    nodes: List[Dict[str, Any]] = []
    groups: List[Dict[str, Any]] = []
    for s in schools_raw:
        slug = str(s.get("slug") or "")
        entry = {
            "id": s.get("id"),
            "slug": slug,
            "parent_id": s.get("parent_id"),
            "names": s.get("names") or {},
            "description": s.get("description") or {},
            "dictionary_concepts": concept_counts.get(slug, 0),
        }
        if slug in _SCHOOL_COORDS:
            x, y, col = _SCHOOL_COORDS[slug]
            entry["x"] = x
            entry["y"] = y
            entry["color"] = col
            nodes.append(entry)
        else:
            groups.append(entry)

    return {"groups": groups, "schools": nodes, "total_schools": len(nodes)}


def render_atlas_html(lang: str = "az", repo_root: Optional[Path] = None) -> str:
    safe = lang if lang in ("az", "en", "ru") else "az"
    prefix = "" if safe == "az" else f"/{safe}"
    data = build_atlas_data(repo_root=repo_root)

    circles = []
    cards = []
    for s in data["schools"]:
        nm = str((s.get("names") or {}).get(safe) or s["slug"])
        desc = str((s.get("description") or {}).get(safe) or "")
        cnt = int(s["dictionary_concepts"])
        r = max(22, min(42, 18 + cnt // 25))
        href = f"{prefix}/mekteb/{s['slug']}"
        circles.append(
            f'<a href="{html.escape(href)}">'
            f'<g class="atlas-node" style="cursor:pointer">'
            f'<circle cx="{s["x"]}" cy="{s["y"]}" r="{r}" fill="{s["color"]}" opacity="0.88" stroke="#fff" stroke-width="3"/>'
            f'<text x="{s["x"]}" y="{s["y"]-2}" text-anchor="middle" fill="#fff" font-size="12" font-weight="700">{html.escape(nm.split()[0])}</text>'
            f'<text x="{s["x"]}" y="{s["y"]+14}" text-anchor="middle" fill="#f8fafc" font-size="11">{cnt}</text>'
            f'</g></a>'
        )
        cards.append(
            f'<div class="card"><b><a href="{html.escape(href)}">{html.escape(nm)}</a></b> '
            f'<span style="color:#0f766e">({cnt} concepts)</span><p style="margin:6px 0 0;font-size:14px">{html.escape(desc)}</p></div>'
        )

    svg = (
        '<svg viewBox="0 0 640 400" style="width:100%;max-width:720px;height:auto;background:#f1f5f9;border:1px solid #cbd5e1;border-radius:12px">'
        '<path d="M70,120 Q240,40 460,60 Q570,140 530,220 Q410,340 240,375 Q110,310 70,120 Z" fill="#e2e8f0" stroke="#94a3b8" stroke-dasharray="6,4"/>'
        f'{"".join(circles)}</svg>'
    )
    return f'<div style="text-align:center;margin:16px 0">{svg}</div>{"".join(cards)}'
