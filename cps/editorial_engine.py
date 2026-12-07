"""T-020: Editorial article engine & interactive SVG layer decoder for carpets.wiki.

Features:
- Structured multilingual ({az, en, ru}) editorial articles stored as JSON in `data/articles/`.
- Strict academic provenance validator (`validate_article`):
  * Every citation must exist in `data/sources.json`.
  * Book citations MUST specify a non-empty `locator` (page / table / figure).
  * No Cyrillic in `en` text; no Turkish stop-words (`halı`, `düğüm`) in `az` text.
  * Articles in `draft` or `review` emit `noindex,follow` and a review notice.
- Interactive SVG carpet/motif layer decoder:
  * Hover, click, and keyboard focus highlight `<g class="dec-layer">` layers.
  * Side panel shows localized term, structural role, color swatch, and motif link.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_TR_STOP_RE = re.compile(r"\b(halı|halılar|düğüm|düğümler)\b", re.IGNORECASE)

_UI_I18N: Dict[str, Dict[str, str]] = {
    "az": {
        "articles_title": "Redaksiya məqalələri və naxış deşifrəsi — carpets.wiki",
        "articles_h1": "Redaksiya məqalələri",
        "review_banner": "Redaksiya yoxlamasındadır (review) — mətn və mənbələr mütəxəssis tərəfindən təsdiqlənməlidir.",
        "decoder_title": "İnteraktiv SVG deşifrə (qatın üzərinə klikləyin)",
        "show_all": "Bütün qatlar",
        "isolate": "Yalnız seçili qat",
        "sources_h": "Mənbələr və istinadlar",
        "click_hint": "Xalça sxemində istənilən zonaya və ya naxışa klikləyin.",
        "open_motif": "Naxış kartını aç →",
    },
    "en": {
        "articles_title": "Editorial Articles & Interactive Carpet Decoder — carpets.wiki",
        "articles_h1": "Editorial Articles",
        "review_banner": "Under editorial review — text and citations await human editor verification.",
        "decoder_title": "Interactive SVG Layer Decoder (hover or click any layer)",
        "show_all": "All layers",
        "isolate": "Isolate selected",
        "sources_h": "Sources & Citations",
        "click_hint": "Hover or click any structural zone or motif layer in the diagram.",
        "open_motif": "Open motif page →",
    },
    "ru": {
        "articles_title": "Редакционные статьи и декодер ковров — carpets.wiki",
        "articles_h1": "Редакционные статьи",
        "review_banner": "На редакционной проверке (review) — текст и ссылки ждут подтверждения редактором.",
        "decoder_title": "Интерактивный SVG-декодер (наведите или кликните по слою)",
        "show_all": "Все слои",
        "isolate": "Изолировать слой",
        "sources_h": "Источники и ссылки",
        "click_hint": "Наведите курсор или кликните по любой зоне или узору на схеме.",
        "open_motif": "Открыть карточку узора →",
    },
}


def load_sources_map(sources_path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    p = sources_path or (Path(__file__).resolve().parent.parent / "data" / "sources.json")
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    sources = raw.get("sources", []) if isinstance(raw, dict) else raw
    return {str(s.get("id")): s for s in sources if isinstance(s, dict) and s.get("id")}


def validate_article(
    article: Dict[str, Any],
    sources_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[str]:
    """Validate multilingual fields, academic citations, and interactive decoder schema."""
    errs: List[str] = []
    smap = sources_map if sources_map is not None else load_sources_map()

    slug = str(article.get("slug") or "").strip()
    if not slug or not re.match(r"^[a-z0-9][a-z0-9_-]*$", slug):
        errs.append(f"invalid slug: {slug!r}")

    status = str(article.get("status") or "draft")
    if status not in ("draft", "review", "published"):
        errs.append(f"{slug}: invalid status {status!r}")
    if status == "published" and not str(article.get("verified_by") or "").strip():
        errs.append(f"{slug}: published article requires non-empty verified_by")

    for field in ("title", "summary"):
        obj = article.get(field)
        if not isinstance(obj, dict):
            errs.append(f"{slug}: missing {field} i18n dict")
            continue
        for lang in ("az", "en", "ru"):
            val = str(obj.get(lang) or "").strip()
            if not val:
                errs.append(f"{slug}: {field}.{lang} is empty")
            if lang == "en" and _CYRILLIC_RE.search(val):
                errs.append(f"{slug}: {field}.en contains Cyrillic")
            if lang == "az" and _TR_STOP_RE.search(val):
                errs.append(f"{slug}: {field}.az contains Turkish stop-word")

    sections = article.get("sections") or []
    if not sections:
        errs.append(f"{slug}: must contain at least 1 section")

    total_citations = 0
    for idx, sec in enumerate(sections):
        for field in ("heading", "body"):
            obj = sec.get(field) or {}
            for lang in ("az", "en", "ru"):
                val = str(obj.get(lang) or "").strip()
                if not val:
                    errs.append(f"{slug}: section[{idx}].{field}.{lang} is empty")
                if lang == "en" and _CYRILLIC_RE.search(val):
                    errs.append(f"{slug}: section[{idx}].{field}.en contains Cyrillic")
                if lang == "az" and _TR_STOP_RE.search(val):
                    errs.append(f"{slug}: section[{idx}].{field}.az contains Turkish stop-word")
        for cit in sec.get("citations") or []:
            total_citations += 1
            sid = str(cit.get("source_id") or "").strip()
            loc = str(cit.get("locator") or "").strip()
            if sid not in smap:
                errs.append(f"{slug}: section[{idx}] unknown source_id {sid!r}")
            else:
                stype = smap[sid].get("source_type")
                if stype == "book" and not loc:
                    errs.append(f"{slug}: section[{idx}] book citation {sid} missing page/table locator")

    if total_citations == 0:
        errs.append(f"{slug}: article has zero citations")

    decoder = article.get("decoder")
    if decoder:
        layers = decoder.get("layers") or []
        if not layers:
            errs.append(f"{slug}: decoder present but has no layers")
        seen_ids = set()
        for li, layer in enumerate(layers):
            lid = str(layer.get("id") or "").strip()
            if not lid or lid in seen_ids:
                errs.append(f"{slug}: duplicate or empty decoder layer id at {li}")
            seen_ids.add(lid)
            if not layer.get("svg_markup"):
                errs.append(f"{slug}: layer {lid} missing svg_markup")
            lbl = layer.get("label") or {}
            for lang in ("az", "en", "ru"):
                if not str(lbl.get(lang) or "").strip():
                    errs.append(f"{slug}: layer {lid} missing label.{lang}")

    return errs


def load_articles(articles_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    d = articles_dir or (Path(__file__).resolve().parent.parent / "data" / "articles")
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and obj.get("slug"):
                out.append(obj)
        except Exception:
            continue
    return out


def get_article(slug: str, articles_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    for a in load_articles(articles_dir):
        if a.get("slug") == slug:
            return a
    return None


def render_interactive_decoder_html(article: Dict[str, Any], lang: str = "az") -> str:
    """Render an interactive SVG carpet decoder with hover/click/keyboard layer inspection."""
    safe_lang = lang if lang in ("az", "en", "ru") else "az"
    ui = _UI_I18N[safe_lang]
    prefix = "" if safe_lang == "az" else f"/{safe_lang}"
    decoder = article.get("decoder") or {}
    layers = decoder.get("layers") or []
    if not layers:
        return ""

    vb = str(decoder.get("viewBox") or "0 0 400 560")
    svg_groups = []
    meta_map: Dict[str, Dict[str, str]] = {}
    chips = []
    for ly in layers:
        lid = str(ly["id"])
        lbl = str((ly.get("label") or {}).get(safe_lang) or lid)
        role = str((ly.get("role") or {}).get(safe_lang) or "")
        note = str((ly.get("note") or {}).get(safe_lang) or "")
        color = str(ly.get("color_hex") or "#991b1b")
        motif_slug = str(ly.get("motif_slug") or "").strip()
        meta_map[lid] = {
            "id": lid,
            "label": lbl,
            "role": role,
            "note": note,
            "color": color,
            "motif_url": f"{prefix}/naxis/{motif_slug}" if motif_slug else "",
        }
        svg_groups.append(
            f'<g class="dec-layer" data-layer="{html.escape(lid)}" tabindex="0" role="button" '
            f'aria-label="{html.escape(lbl)}">{ly["svg_markup"]}</g>'
        )
        chips.append(
            f'<button type="button" class="dec-chip" data-layer="{html.escape(lid)}" '
            f'style="display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border:1px solid #cbd5e1;'
            f'border-radius:14px;background:#fff;cursor:pointer;font-size:13px">'
            f'<span style="width:10px;height:10px;border-radius:50%;background:{html.escape(color)};display:inline-block"></span>'
            f'{html.escape(lbl)}</button>'
        )

    meta_json = json.dumps(meta_map, ensure_ascii=False)
    return f"""
<section class="card dec-wrap" id="svg-decoder" style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:16px;margin:20px 0">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px">
    <h2 style="margin:0;font-size:18px">{html.escape(ui["decoder_title"])}</h2>
    <div style="display:flex;gap:8px">
      <button type="button" id="dec-reset" style="font-size:12px">{html.escape(ui["show_all"])}</button>
      <label style="font-size:12px;display:inline-flex;align-items:center;gap:4px;cursor:pointer">
        <input type="checkbox" id="dec-isolate"> {html.escape(ui["isolate"])}
      </label>
    </div>
  </div>
  <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px">{"".join(chips)}</div>
  <div style="display:grid;grid-template-columns:minmax(240px,360px) 1fr;gap:16px;align-items:start">
    <svg id="dec-svg" viewBox="{html.escape(vb)}" style="width:100%;height:auto;border-radius:8px;background:#fff;border:1px solid #cbd5e1">
      {"".join(svg_groups)}
    </svg>
    <div id="dec-info" style="padding:14px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;min-height:140px">
      <p style="color:#475569;margin:0">{html.escape(ui["click_hint"])}</p>
    </div>
  </div>
</section>
<style>
  .dec-layer {{ cursor: pointer; transition: opacity .15s ease, filter .15s ease; }}
  .dec-layer.dim {{ opacity: 0.18; }}
  .dec-layer.active {{ filter: drop-shadow(0 0 4px rgba(15,23,42,.55)); }}
  .dec-chip.active {{ border-color: #0f172a !important; background: #e2e8f0 !important; font-weight: 600; }}
</style>
<script>
(function() {{
  var META = {meta_json};
  var OPEN_LABEL = {json.dumps(ui["open_motif"], ensure_ascii=False)};
  var activeId = "";
  var iso = document.getElementById("dec-isolate");
  function selectLayer(id) {{
    activeId = id || "";
    document.querySelectorAll(".dec-layer").forEach(function(g) {{
      var lid = g.getAttribute("data-layer");
      g.classList.toggle("active", lid === activeId);
      g.classList.toggle("dim", Boolean(activeId) && lid !== activeId && (iso && iso.checked ? true : true));
      if (iso && iso.checked && activeId && lid !== activeId) {{ g.style.opacity = "0.06"; }}
      else {{ g.style.opacity = ""; }}
    }});
    document.querySelectorAll(".dec-chip").forEach(function(b) {{
      b.classList.toggle("active", b.getAttribute("data-layer") === activeId);
    }});
    var box = document.getElementById("dec-info");
    if (!activeId || !META[activeId]) return;
    var m = META[activeId];
    var link = m.motif_url ? ('<p style="margin:10px 0 0"><a href="' + m.motif_url + '">' + OPEN_LABEL + '</a></p>') : '';
    box.innerHTML = '<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">' +
      '<span style="width:14px;height:14px;border-radius:4px;background:' + m.color + ';display:inline-block;border:1px solid #cbd5e1"></span>' +
      '<strong style="font-size:17px">' + m.label + '</strong></div>' +
      '<div style="font-size:13px;color:#0f766e;margin-bottom:8px">' + m.role + '</div>' +
      '<p style="margin:0;font-size:14px;color:#334155">' + m.note + '</p>' + link;
  }}
  document.querySelectorAll(".dec-layer, .dec-chip").forEach(function(el) {{
    var lid = el.getAttribute("data-layer");
    el.addEventListener("click", function() {{ selectLayer(lid); }});
    el.addEventListener("mouseenter", function() {{ if (!activeId) selectLayer(lid); }});
    el.addEventListener("keydown", function(e) {{ if (e.key === "Enter" || e.key === " ") {{ e.preventDefault(); selectLayer(lid); }} }});
  }});
  var rst = document.getElementById("dec-reset");
  if (rst) rst.onclick = function() {{ activeId = ""; document.querySelectorAll(".dec-layer").forEach(function(g) {{ g.classList.remove("active","dim"); g.style.opacity=""; }}); document.querySelectorAll(".dec-chip").forEach(function(b) {{ b.classList.remove("active"); }}); }};
  if (iso) iso.onchange = function() {{ if (activeId) selectLayer(activeId); }};
}})();
</script>
"""


def render_article_page(
    article: Dict[str, Any],
    lang: str = "az",
    sources_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[str, bool]:
    """Render full HTML for an editorial article. Returns (html_str, is_noindex)."""
    safe_lang = lang if lang in ("az", "en", "ru") else "az"
    ui = _UI_I18N[safe_lang]
    smap = sources_map if sources_map is not None else load_sources_map()
    is_noindex = article.get("status") != "published"

    title = str((article.get("title") or {}).get(safe_lang) or article.get("slug"))
    summary = str((article.get("summary") or {}).get(safe_lang) or "")
    banner = (
        f'<div style="background:#fef3c7;border:1px solid #f59e0b;color:#92400e;padding:10px 14px;border-radius:8px;margin-bottom:16px">'
        f'{html.escape(ui["review_banner"])}</div>'
        if is_noindex else ""
    )

    sec_html = []
    used_cits: List[Tuple[str, str]] = []
    for sec in article.get("sections") or []:
        h = str((sec.get("heading") or {}).get(safe_lang) or "")
        b = str((sec.get("body") or {}).get(safe_lang) or "")
        cits = sec.get("citations") or []
        cit_badges = []
        for c in cits:
            sid = str(c.get("source_id") or "")
            loc = str(c.get("locator") or "")
            used_cits.append((sid, loc))
            cit_badges.append(f"<code>[{html.escape(sid)}{(': ' + html.escape(loc)) if loc else ''}]</code>")
        sec_html.append(
            f"<section style='margin:18px 0'><h2>{html.escape(h)}</h2>"
            f"<p>{html.escape(b)} {' '.join(cit_badges)}</p></section>"
        )

    decoder_html = render_interactive_decoder_html(article, safe_lang)

    src_items = []
    seen = set()
    for sid, loc in used_cits:
        key = (sid, loc)
        if key in seen:
            continue
        seen.add(key)
        s = smap.get(sid) or {}
        stitle = str((s.get("title") or {}).get(safe_lang) or (s.get("title") or {}).get("en") or sid)
        url = str(s.get("url") or "")
        loc_part = f" — {html.escape(loc)}" if loc else ""
        if url:
            src_items.append(f'<li><a href="{html.escape(url)}" rel="noopener">{html.escape(stitle)}</a>{loc_part}</li>')
        else:
            src_items.append(f"<li>{html.escape(stitle)}{loc_part}</li>")

    robots_meta = '<meta name="robots" content="noindex,follow">' if is_noindex else '<meta name="robots" content="index,follow">'
    prefix = "" if safe_lang == "az" else f"/{safe_lang}"
    doc = (
        f'<!DOCTYPE html><html lang="{safe_lang}"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">{robots_meta}'
        f'<title>{html.escape(title)} — carpets.wiki</title>'
        f'<style>body{{margin:0;font-family:"Noto Sans",system-ui,sans-serif;color:#0f172a;background:#fff}}'
        f'main{{max-width:960px;margin:24px auto;padding:0 16px;line-height:1.65}}</style>'
        f'</head><body><nav style="padding:12px 20px;border-bottom:1px solid #e2e8f0;display:flex;gap:14px">'
        f'<a href="{prefix or "/"}">carpets.wiki</a>'
        f'<a href="{prefix}/meqale">{html.escape(ui["articles_h1"])}</a>'
        f'</nav><main>{banner}<h1>{html.escape(title)}</h1>'
        f'<p style="font-size:17px;color:#334155">{html.escape(summary)}</p>'
        f'{decoder_html}{"".join(sec_html)}'
        f'<section style="margin-top:28px;padding-top:16px;border-top:1px solid #e2e8f0">'
        f'<h2>{html.escape(ui["sources_h"])}</h2><ul>{"".join(src_items)}</ul></section>'
        f'</main></body></html>'
    )
    return doc, is_noindex
