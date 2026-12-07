"""T-079: Interactive Carpet Loom Sandbox (`cps/loom_sandbox.py`).

Generates clean `<path>` vector carpet compositions live from parametric inputs
(school palette, aspect ratio, border thickness, stacked medallion count, motif style)
for interactive engagement on carpets.wiki (`/loom`, `/en/loom`, `/ru/loom`).
"""
from __future__ import annotations

import html
from typing import Dict, List

LOOM_PALETTES: Dict[str, Dict[str, object]] = {
    "karabakh": {
        "label": {"az": "Qarabağ koloritləri", "en": "Karabakh palette", "ru": "Карабахская палитра"},
        "field": "#a62c28",
        "border": "#211d21",
        "minor": "#efe6d2",
        "medallion": "#243d63",
        "accent": "#d4a23e",
    },
    "guba_indigo": {
        "label": {"az": "Quba-Şirvan indiqo", "en": "Guba-Shirvan indigo", "ru": "Губа-Ширван индиго"},
        "field": "#1f3152",
        "border": "#f1e8d4",
        "minor": "#b03229",
        "medallion": "#b03229",
        "accent": "#d6a746",
    },
    "gazakh_madder": {
        "label": {"az": "Qazax qırmızı", "en": "Gazakh madder", "ru": "Газахский красный"},
        "field": "#9e2924",
        "border": "#f0e7d5",
        "minor": "#233c61",
        "medallion": "#233c61",
        "accent": "#cfa03c",
    },
    "tabriz_ivory": {
        "label": {"az": "Təbriz fil sümüyü", "en": "Tabriz ivory", "ru": "Тебриз слоновая кость"},
        "field": "#f5efe2",
        "border": "#1e3a8a",
        "minor": "#991b1b",
        "medallion": "#991b1b",
        "accent": "#d4a23e",
    },
}


def generate_loom_svg(
    *,
    school: str = "karabakh",
    medallions: int = 3,
    border_pct: int = 18,
    motif_style: str = "stepped",
    width: int = 420,
    height: int = 620,
) -> str:
    """Generate a clean `<path>` parametric carpet SVG with 4-sided borders and künc corners."""
    pal = LOOM_PALETTES.get(school, LOOM_PALETTES["karabakh"])
    n_med = max(1, min(5, int(medallions)))
    bp = max(10, min(28, int(border_pct))) / 100.0
    w = max(240, min(1200, int(width)))
    h = max(240, min(1600, int(height)))

    outer_m = max(6, int(min(w, h) * 0.03))
    bw = int(min(w, h) * bp)
    guard = max(5, int(bw * 0.18))

    fx0, fy0 = bw, bw
    fx1, fy1 = w - bw, h - bw
    fw, fh = max(40, fx1 - fx0), max(40, fy1 - fy0)

    paths: List[str] = []
    # Outer selvedge & minor border
    paths.append(f'<g id="layer-kicik-hashiye"><path d="M0 0 H{w} V{h} H0 Z" fill="{pal["minor"]}"/></g>')
    # Main border (ana haşiyə)
    paths.append(
        f'<g id="layer-ana-hashiye">'
        f'<path d="M{outer_m} {outer_m} H{w-outer_m} V{h-outer_m} H{outer_m} Z" fill="{pal["border"]}"/>'
        f'</g>'
    )
    # Border 1D geometric rapport diamonds along all 4 sides
    step = max(18, int((bw - outer_m) * 0.8))
    b_mid = outer_m + (bw - outer_m - guard) / 2.0
    r_b = max(4, int((bw - outer_m - guard) * 0.28))
    b_pts = []
    for x in range(bw, w - bw + 1, step):
        for y in (b_mid, h - b_mid):
            b_pts.append(f"M{x} {y-r_b:.1f} L{x+r_b} {y:.1f} L{x} {y+r_b:.1f} L{x-r_b} {y:.1f} Z")
    for y in range(bw, h - bw + 1, step):
        for x in (b_mid, w - b_mid):
            b_pts.append(f"M{x} {y-r_b:.1f} L{x+r_b} {y:.1f} L{x} {y+r_b:.1f} L{x-r_b} {y:.1f} Z")
    if b_pts:
        paths.append(f'<g id="layer-border-rapport"><path d="{" ".join(b_pts)}" fill="{pal["accent"]}"/></g>')

    # Corner miters (künc)
    k_sz = max(12, bw - outer_m - guard)
    k_d = (
        f"M{outer_m} {outer_m} H{outer_m+k_sz} V{outer_m+k_sz} H{outer_m} Z "
        f"M{w-outer_m-k_sz} {outer_m} H{w-outer_m} V{outer_m+k_sz} H{w-outer_m-k_sz} Z "
        f"M{outer_m} {h-outer_m-k_sz} H{outer_m+k_sz} V{h-outer_m} H{outer_m} Z "
        f"M{w-outer_m-k_sz} {h-outer_m-k_sz} H{w-outer_m} V{h-outer_m} H{w-outer_m-k_sz} Z"
    )
    paths.append(f'<g id="layer-kunc"><path d="{k_d}" fill="{pal["accent"]}" opacity="0.88"/></g>')

    # Guard stripe (mədaxil) & Central field (orta sahə)
    paths.append(
        f'<g id="layer-medaxil">'
        f'<path d="M{fx0-guard} {fy0-guard} H{fx1+guard} V{fy1+guard} H{fx0-guard} Z" fill="{pal["minor"]}"/>'
        f'</g>'
    )
    paths.append(f'<g id="layer-orta-sahe"><path d="M{fx0} {fy0} H{fx1} V{fy1} H{fx0} Z" fill="{pal["field"]}"/></g>')

    # Medallions along vertical field axis
    cx = w / 2.0
    slot_h = fh / float(n_med)
    rx = min(fw * 0.34, slot_h * 0.38)
    ry = min(slot_h * 0.38, fw * 0.42)
    med_outer = []
    med_inner = []
    for k in range(n_med):
        cy = fy0 + slot_h * (k + 0.5)
        if motif_style == "octagon":
            dx, dy = rx * 0.55, ry * 0.55
            med_outer.append(
                f"M{cx-dx:.1f} {cy-ry:.1f} L{cx+dx:.1f} {cy-ry:.1f} L{cx+rx:.1f} {cy-dy:.1f} "
                f"L{cx+rx:.1f} {cy+dy:.1f} L{cx+dx:.1f} {cy+ry:.1f} L{cx-dx:.1f} {cy+ry:.1f} "
                f"L{cx-rx:.1f} {cy+dy:.1f} L{cx-rx:.1f} {cy-dy:.1f} Z"
            )
        else:
            # Stepped diamond (pilləli göl)
            med_outer.append(
                f"M{cx:.1f} {cy-ry:.1f} L{cx+rx:.1f} {cy:.1f} L{cx:.1f} {cy+ry:.1f} L{cx-rx:.1f} {cy:.1f} Z"
            )
        ix, iy = rx * 0.45, ry * 0.45
        med_inner.append(
            f"M{cx:.1f} {cy-iy:.1f} L{cx+ix:.1f} {cy:.1f} L{cx:.1f} {cy+iy:.1f} L{cx-ix:.1f} {cy:.1f} Z"
        )

    paths.append(f'<g id="layer-gol-medallions"><path d="{" ".join(med_outer)}" fill="{pal["medallion"]}" stroke="{pal["minor"]}" stroke-width="3"/></g>')
    paths.append(f'<g id="layer-gol-accents"><path d="{" ".join(med_inner)}" fill="{pal["accent"]}"/></g>')

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
        f'<desc>carpets.wiki Loom Sandbox — school={html.escape(school)}, medallions={n_med}, style={html.escape(motif_style)}</desc>'
        f'{"".join(paths)}</svg>'
    )


def render_loom_page_body(lang: str = "az") -> str:
    safe = lang if lang in ("az", "en", "ru") else "az"
    opts = "".join(
        f'<option value="{k}">{html.escape(str(v["label"][safe]))}</option>'
        for k, v in LOOM_PALETTES.items()
    )
    lbl = {
        "az": ("Məktəb palitrası", "Göl sayı", "Haşiyə eni (%)", "Forma", "SVG yüklə"),
        "en": ("School palette", "Medallions", "Border width (%)", "Motif style", "Download SVG"),
        "ru": ("Палитра школы", "Число гёлей", "Ширина каймы (%)", "Форма", "Скачать SVG"),
    }[safe]
    return f"""
<div class="card" style="display:grid;grid-template-columns:280px 1fr;gap:18px;align-items:start">
  <div style="display:grid;gap:10px">
    <label>{lbl[0]}:<br><select id="lm-sch" style="width:100%">{opts}</select></label>
    <label>{lbl[1]}: <span id="lm-mv">3</span><br><input id="lm-med" type="range" min="1" max="5" value="3" style="width:100%"></label>
    <label>{lbl[2]}: <span id="lm-bv">18</span>%<br><input id="lm-brd" type="range" min="12" max="26" value="18" style="width:100%"></label>
    <label>{lbl[3]}:<br><select id="lm-sty" style="width:100%"><option value="stepped">Pilləli romb / Stepped</option><option value="octagon">Səkkizbucaqlı / Octagon</option></select></label>
    <a id="lm-dl" href="/api/loom/generate.svg?school=karabakh&medallions=3&border_pct=18" download="carpevo_loom.svg" style="display:inline-block;text-align:center;padding:8px 12px;background:#0f766e;color:#fff;border-radius:6px;text-decoration:none">{lbl[4]}</a>
  </div>
  <div id="lm-preview" style="display:flex;justify-content:center;background:#fff;padding:12px;border:1px solid #cbd5e1;border-radius:8px"></div>
</div>
<script>
(function(){{
  function upd(){{
    var s=document.getElementById('lm-sch').value, m=document.getElementById('lm-med').value, b=document.getElementById('lm-brd').value, st=document.getElementById('lm-sty').value;
    document.getElementById('lm-mv').textContent=m; document.getElementById('lm-bv').textContent=b;
    var url='/api/loom/generate.svg?school='+encodeURIComponent(s)+'&medallions='+m+'&border_pct='+b+'&motif_style='+encodeURIComponent(st);
    document.getElementById('lm-dl').href=url;
    fetch(url).then(function(r){{return r.text();}}).then(function(svg){{document.getElementById('lm-preview').innerHTML=svg;}});
  }}
  ['lm-sch','lm-med','lm-brd','lm-sty'].forEach(function(id){{document.getElementById(id).addEventListener('input',upd);}});
  upd();
}})();
</script>
"""
