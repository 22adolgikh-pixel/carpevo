"""T-021, T-022, T-032, T-059: Extensions for carpets.wiki (UGC, Quiz/Puzzle, Methodology/Pro, Facets)."""
from __future__ import annotations

import html
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response

from . import editorial_engine as EE
from . import latif_registry as LR
from . import loom_sandbox as LS
from . import school_atlas as SA

ALLOWED_UGC_LICENSES = {"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "PDM-1.0"}

_I18N: Dict[str, Dict[str, str]] = {
    "az": {
        "contribute_title": "Xalça fotosu və məlumat əlavə et — carpets.wiki",
        "contribute_h1": "İcma töhfəsi (premoderasiya ilə)",
        "quiz_title": "Viktorina: Məktəbi və naxışı tap — carpets.wiki",
        "quiz_h1": "Azərbaycan xalçaçılıq viktorinası",
        "puzzle_title": "Rapport konstruktoru (SVG) — carpets.wiki",
        "puzzle_h1": "İnteraktiv rapport konstruktoru",
        "method_title": "Metodologiya və Açıq Məlumatlar — carpets.wiki",
        "method_h1": "Akademik dürüstlük, lisenziya işıqforu və açıq API",
        "pro_title": "Carpet Studio Pro və Tərəfdaşlıq — carpets.wiki",
        "pro_h1": "Carpet Studio Pro: SVG, 8K və TouchDesigner",
        "facets_title": "Naxışların forma və məna filtri — carpets.wiki",
        "facets_h1": "Naxışlar: məna sinifləri və həndəsi formalar",
        "audit_title": "Düzəlişlərin audit jurnalı — carpets.wiki",
        "audit_h1": "Açıq audit jurnalı",
    },
    "en": {
        "contribute_title": "Contribute a Carpet Photo — carpets.wiki",
        "contribute_h1": "Community Contribution (Pre-moderated)",
        "quiz_title": "Quiz: Guess the School & Motif — carpets.wiki",
        "quiz_h1": "Carpet Heritage Quiz",
        "puzzle_title": "Rapport SVG Builder — carpets.wiki",
        "puzzle_h1": "Interactive Rapport Builder",
        "method_title": "Methodology & Open Data — carpets.wiki",
        "method_h1": "Academic Integrity, License Traffic Light & Open API",
        "pro_title": "Carpet Studio Pro & Grants — carpets.wiki",
        "pro_h1": "Carpet Studio Pro: Clean SVG, 8K & TouchDesigner",
        "facets_title": "Pattern Class & Shape Explorer — carpets.wiki",
        "facets_h1": "Motifs by Semantic Class and Geometric Shape",
        "audit_title": "Contribution Audit Log — carpets.wiki",
        "audit_h1": "Public Audit Log",
    },
    "ru": {
        "contribute_title": "Добавить фото ковра — carpets.wiki",
        "contribute_h1": "Загрузка от сообщества (премодерация)",
        "quiz_title": "Викторина: Угадай школу и узор — carpets.wiki",
        "quiz_h1": "Викторина по ковроткачеству",
        "puzzle_title": "Конструктор раппортов (SVG) — carpets.wiki",
        "puzzle_h1": "Интерактивный конструктор раппортов",
        "method_title": "Методология и открытые данные — carpets.wiki",
        "method_h1": "Академическая честность, светофор лицензий и Open API",
        "pro_title": "Carpet Studio Pro и гранты — carpets.wiki",
        "pro_h1": "Carpet Studio Pro: чистый SVG, 8K и TouchDesigner",
        "facets_title": "Фильтр узоров по классам и формам — carpets.wiki",
        "facets_h1": "Орнаменты по смысловым классам и формам",
        "audit_title": "Аудит-лог правок — carpets.wiki",
        "audit_h1": "Открытый аудит-лог правок",
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _page_shell(lang: str, title: str, h1: str, body_html: str) -> HTMLResponse:
    safe_lang = lang if lang in ("az", "en", "ru") else "az"
    prefix = "" if safe_lang == "az" else f"/{safe_lang}"
    nav = (
        f'<nav style="display:flex;gap:12px;flex-wrap:wrap;padding:12px 20px;border-bottom:1px solid #e2e8f0;font-family:Noto Sans,sans-serif">'
        f'<a href="{prefix or "/"}">carpets.wiki</a>'
        f'<a href="{prefix}/meqale">Articles</a>'
        f'<a href="{prefix}/atlas">Atlas</a>'
        f'<a href="{prefix}/loom">Loom</a>'
        f'<a href="{prefix}/latif">Latif AI</a>'
        f'<a href="{prefix}/quiz">Quiz</a>'
        f'<a href="{prefix}/puzzle">Puzzle</a>'
        f'<a href="{prefix}/contribute">Contribute</a>'
        f'<a href="{prefix}/methodology">Methodology</a>'
        f'<a href="{prefix}/pro">Studio Pro</a>'
        f'<a href="{prefix}/naxis/filter">Facets</a>'
        f'<a href="{prefix}/audit-log">Audit Log</a>'
        f'</nav>'
    )
    doc = (
        f'<!DOCTYPE html><html lang="{safe_lang}"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{html.escape(title)}</title>'
        f'<style>body{{margin:0;font-family:"Noto Sans",system-ui,sans-serif;color:#0f172a;background:#fff}}'
        f'main{{max-width:960px;margin:24px auto;padding:0 16px;line-height:1.6}}'
        f'.card{{border:1px solid #e2e8f0;border-radius:10px;padding:16px;margin:12px 0;background:#f8fafc}}'
        f'button,select,input{{font:inherit;padding:6px 10px;border:1px solid #cbd5e1;border-radius:6px}}</style>'
        f'</head><body>{nav}<main><h1>{html.escape(h1)}</h1>{body_html}</main></body></html>'
    )
    return HTMLResponse(content=doc)


def install_carpetpedia_extensions(app: Any, db: Any = None, data_dir: Optional[str] = None) -> APIRouter:
    """Attach T-021, T-022, T-032, T-059 routes to Carpetpedia FastAPI app."""
    router = APIRouter()
    base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parent.parent / "data")
    ugc_log_path = base_dir / "ugc_submissions.jsonl"
    models_dir = Path(__file__).resolve().parent / "models"

    def _read_ugc_log() -> List[Dict[str, Any]]:
        if not ugc_log_path.exists():
            return []
        out = []
        for line in ugc_log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except Exception:
                    continue
        return list(reversed(out[-100:]))

    # ---- T-021: UGC Photo Contribution + Audit Log ----
    @router.post("/api/ugc/photo")
    def api_ugc_photo(body: dict = Body(default={})):
        title = str(body.get("title") or "").strip()
        lic = str(body.get("license") or "").strip()
        source_note = str(body.get("source_note") or "").strip()
        image_url = str(body.get("image_url") or "").strip()
        school = str(body.get("school") or "unknown").strip()
        author = str(body.get("author") or "anonymous").strip()

        if not title or not source_note:
            return JSONResponse({"ok": False, "error": "title_and_source_required"}, status_code=400)
        if lic not in ALLOWED_UGC_LICENSES:
            return JSONResponse({"ok": False, "error": "open_license_required", "allowed": sorted(ALLOWED_UGC_LICENSES)}, status_code=400)

        rec = {
            "id": f"ugc_{int(datetime.now(timezone.utc).timestamp())}_{random.randint(100,999)}",
            "title": title,
            "school": school,
            "license": lic,
            "source_note": source_note,
            "image_url": image_url,
            "author": author,
            "status": "pending_review",  # T-013: never auto-published
            "created_at": _utc_now(),
        }
        ugc_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ugc_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return {"ok": True, "submission": rec}

    @router.get("/api/audit-log")
    def api_audit_log():
        entries = _read_ugc_log()
        return {"count": len(entries), "entries": entries}

    def _render_contribute(lang: str) -> HTMLResponse:
        tr = _I18N[lang]
        body = (
            '<div class="card">'
            '<form id="ugc-form" style="display:grid;gap:10px">'
            '<input name="title" placeholder="Title (az/en/ru)" required>'
            '<input name="school" placeholder="School (e.g. qarabag, quba, sirvan)">'
            '<select name="license">'
            '<option value="CC-BY-4.0">CC-BY-4.0</option>'
            '<option value="CC0-1.0">CC0-1.0</option>'
            '<option value="CC-BY-SA-4.0">CC-BY-SA-4.0</option>'
            '<option value="PDM-1.0">Public Domain</option>'
            '</select>'
            '<input name="source_note" placeholder="Origin / Museum / Book + page" required>'
            '<input name="image_url" placeholder="https://...">'
            '<button type="submit">Submit for pre-moderation</button>'
            '</form><p id="ugc-msg"></p></div>'
            '<script>document.getElementById("ugc-form").onsubmit=async function(e){e.preventDefault();'
            'const fd=new FormData(e.target);const body=Object.fromEntries(fd.entries());'
            'const r=await fetch("/api/ugc/photo",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});'
            'const d=await r.json();document.getElementById("ugc-msg").textContent=d.ok?("Queued: "+d.submission.id+" (pending_review)"):("Error: "+d.error);};</script>'
        )
        return _page_shell(lang, tr["contribute_title"], tr["contribute_h1"], body)

    def _render_audit_log(lang: str) -> HTMLResponse:
        tr = _I18N[lang]
        entries = _read_ugc_log()
        items_html = "".join(
            f"<li><code>{html.escape(e['created_at'])}</code> — <b>{html.escape(e['title'])}</b> "
            f"[{html.escape(e['license'])}] ({html.escape(e['status'])})</li>"
            for e in entries[:40]
        ) or "<li>No submissions yet.</li>"
        return _page_shell(lang, tr["audit_title"], tr["audit_h1"], f"<ul>{items_html}</ul>")

    # ---- T-022: Interactive Quiz & Rapport Puzzle ----
    @router.get("/api/quiz/question")
    def api_quiz_question(lang: str = "az"):
        dict_file = models_dir / "dictionary.json"
        items = []
        if dict_file.exists():
            try:
                raw_d = json.loads(dict_file.read_text(encoding="utf-8"))
                items = raw_d.get("items", []) if isinstance(raw_d, dict) else raw_d
            except Exception:
                items = []
        pool = [it for it in items if isinstance(it, dict) and (it.get("schools") or []) and it.get("az")]
        if len(pool) < 4:
            return {"prompt": "Buta", "options": ["Quba", "Şirvan", "Qarabağ", "Təbriz"], "answer": "Şirvan"}
        pick = random.choice(pool)
        all_schools = ["quba", "sirvan", "baki", "gence", "qazax", "qarabag", "tebriz", "naxcivan"]
        correct = str((pick.get("schools") or ["qarabag"])[0]).lower()
        distractors = [s for s in all_schools if s != correct]
        random.shuffle(distractors)
        opts = [correct] + distractors[:3]
        random.shuffle(opts)
        names = pick.get("names_i18n") or {}
        label = names.get(lang) or pick.get("az") or pick.get("id")
        return {"id": pick.get("id"), "prompt": label, "options": opts, "answer": correct}

    def _render_quiz(lang: str) -> HTMLResponse:
        tr = _I18N[lang]
        body = (
            '<div class="card"><div id="q-prompt" style="font-size:20px;font-weight:700;margin-bottom:12px">...</div>'
            '<div id="q-opts" style="display:flex;gap:8px;flex-wrap:wrap"></div>'
            '<p id="q-res"></p><button type="button" onclick="loadQ()">Next</button></div>'
            f'<script>async function loadQ(){{const r=await fetch("/api/quiz/question?lang={lang}");const q=await r.json();'
            'document.getElementById("q-prompt").textContent=q.prompt;document.getElementById("q-res").textContent="";'
            'const box=document.getElementById("q-opts");box.innerHTML="";'
            'q.options.forEach(o=>{const b=document.createElement("button");b.textContent=o;'
            'b.onclick=()=>{document.getElementById("q-res").textContent=(o===q.answer)?"✓ "+o:"✕ "+q.answer;};box.appendChild(b);});}}loadQ();</script>'
        )
        return _page_shell(lang, tr["quiz_title"], tr["quiz_h1"], body)

    def _render_puzzle(lang: str) -> HTMLResponse:
        tr = _I18N[lang]
        body = (
            '<div class="card"><label>Grid: <select id="pz-n" onchange="drawPz()">'
            '<option value="2">2×2</option><option value="3" selected>3×3</option><option value="4">4×4</option>'
            '</select></label> <label><input id="pz-m" type="checkbox" onchange="drawPz()" checked> Mirror symmetry</label>'
            '<div id="pz-svg" style="margin-top:14px"></div></div>'
            '<script>function drawPz(){const n=+document.getElementById("pz-n").value,mir=document.getElementById("pz-m").checked;'
            'const sz=80;let cells="";for(let r=0;r<n;r++)for(let c=0;c<n;c++){'
            'const sx=(mir&&c%2)?-1:1,sy=(mir&&r%2)?-1:1,tx=c*sz+(sx<0?sz:0),ty=r*sz+(sy<0?sz:0);'
            'cells+=`<g transform="translate(${tx},${ty}) scale(${sx},${sy})"><rect width="80" height="80" fill="#fef2f2" stroke="#cbd5e1"/>'
            '<polygon points="40,8 72,40 40,72 8,40" fill="#991b1b"/><circle cx="40" cy="40" r="10" fill="#1e3a8a"/></g>`;}'
            'document.getElementById("pz-svg").innerHTML=`<svg width="${n*sz}" height="${n*sz}" viewBox="0 0 ${n*sz} ${n*sz}">${cells}</svg>`;}drawPz();</script>'
        )
        return _page_shell(lang, tr["puzzle_title"], tr["puzzle_h1"], body)

    # ---- T-032: Methodology & Pro pages ----
    def _render_methodology(lang: str) -> HTMLResponse:
        tr = _I18N[lang]
        body = (
            '<div class="card"><h3>🟢 / 🟡 / 🔴 License Traffic Light</h3>'
            '<p>🟢 Open museum/Wikimedia records (published on carpets.wiki). '
            '🟡 Reference/study items (internal Studio/ML only). '
            '🔴 Restricted publications (never republished; only own derived vector diagrams with page citations).</p></div>'
            '<div class="card"><h3>Multi-Attribution & Provenance</h3>'
            '<p>Physical carpet metrics are strictly separated from scholarly attributions. Every book reference requires volume, page, or plate number.</p></div>'
            '<div class="card"><h3>Open Research API</h3>'
            '<code>/api/open/rugs</code> · <code>/api/open/card/{id}.json</code> · <code>/api/open/palette/{id}.json</code></div>'
        )
        return _page_shell(lang, tr["method_title"], tr["method_h1"], body)

    def _render_pro(lang: str) -> HTMLResponse:
        tr = _I18N[lang]
        body = (
            '<div class="card"><h3>Carpet Studio Pro</h3>'
            '<ul><li>Batch clean &lt;path&gt; SVG + structured JSON export</li>'
            '<li>8K PBR pile rendering pipeline</li>'
            '<li>TouchDesigner (.tox / real-time geometry) integration</li></ul></div>'
            '<div class="card"><h3>Cultural Heritage Grants & Museum Partnerships</h3>'
            '<p>Open CC0/CC-BY metadata and educational datasets for museums, universities, and weavers.</p></div>'
        )
        return _page_shell(lang, tr["pro_title"], tr["pro_h1"], body)

    # ---- T-059: Semantic Class & Geometric Shape Facets ----
    @router.get("/api/naxis/facets")
    def api_naxis_facets(cls: str = "", tag: str = "", limit: int = 60):
        classes_p = models_dir / "scheme_classes.json"
        kinship_p = models_dir / "scheme_kinship.json"
        classes_data = json.loads(classes_p.read_text(encoding="utf-8")) if classes_p.exists() else {}
        kinship_data = json.loads(kinship_p.read_text(encoding="utf-8")) if kinship_p.exists() else {}

        tags_by_id = kinship_data.get("tags_by_id") or {}
        kin_map = kinship_data.get("kinship") or kinship_data.get("schemes") or {}
        all_fids = sorted(set(tags_by_id.keys()) | set(kin_map.keys()))
        matched = []
        avail_tags = set()
        for fid in all_fids:
            info = kin_map.get(fid) if isinstance(kin_map.get(fid), dict) else {}
            tags = list(tags_by_id.get(fid) or info.get("tags") or [])
            avail_tags.update(tags)
            if tag and tag not in tags:
                continue
            matched.append({"id": fid, "tags": tags, "is_bw": bool(info.get("is_bw", False)), "family_id": info.get("family_id")})
        return {
            "total": len(matched),
            "classes_count": len(classes_data) if isinstance(classes_data, dict) else 0,
            "available_tags": sorted(avail_tags),
            "items": matched[:max(1, min(200, limit))],
        }

    def _render_facets(lang: str) -> HTMLResponse:
        tr = _I18N[lang]
        body = (
            '<div class="card"><select id="fc-tag" onchange="loadFacets()">'
            '<option value="">All shapes / tags</option>'
            '<option value="sym_mirror">sym_mirror</option>'
            '<option value="shape_diamond">shape_diamond</option>'
            '<option value="shape_square">shape_square</option>'
            '<option value="shape_circle">shape_circle</option>'
            '<option value="shape_octagon">shape_octagon</option>'
            '</select> <span id="fc-cnt"></span>'
            '<ul id="fc-list"></ul></div>'
            '<script>async function loadFacets(){const tag=document.getElementById("fc-tag").value;'
            'const r=await fetch("/api/naxis/facets?tag="+encodeURIComponent(tag));const d=await r.json();'
            'document.getElementById("fc-cnt").textContent="Total: "+d.total;'
            'document.getElementById("fc-list").innerHTML=(d.items||[]).slice(0,30).map(x=>`<li><code>${x.id}</code> (${(x.tags||[]).join(", ")})</li>`).join("");}'
            'loadFacets();</script>'
        )
        return _page_shell(lang, tr["facets_title"], tr["facets_h1"], body)

    # ---- T-020: Editorial Articles & Interactive SVG Decoder ----
    @router.get("/api/articles")
    def api_articles():
        arts = EE.load_articles()
        return {
            "count": len(arts),
            "articles": [
                {
                    "slug": a.get("slug"),
                    "status": a.get("status"),
                    "title": a.get("title"),
                    "summary": a.get("summary"),
                    "tags": a.get("tags") or [],
                    "has_decoder": bool(a.get("decoder")),
                }
                for a in arts
            ],
        }

    def _render_articles_index(lang: str) -> HTMLResponse:
        arts = EE.load_articles()
        prefix = "" if lang == "az" else f"/{lang}"
        art_base = f"{prefix}/meqale" if lang == "az" else f"{prefix}/articles"
        cards = []
        for a in arts:
            t = (a.get("title") or {}).get(lang) or a.get("slug")
            s = (a.get("summary") or {}).get(lang) or ""
            badge = " · 🧩 SVG Decoder" if a.get("decoder") else ""
            cards.append(
                f'<div class="card"><h2 style="margin:0 0 6px"><a href="{art_base}/{html.escape(a["slug"])}">{html.escape(t)}</a></h2>'
                f'<p style="margin:0;color:#475569">{html.escape(s)}</p>'
                f'<small style="color:#0f766e">status: {html.escape(str(a.get("status","review")))}{badge}</small></div>'
            )
        ui_h = {"az": "Redaksiya məqalələri", "en": "Editorial Articles", "ru": "Редакционные статьи"}[lang]
        return _page_shell(lang, f"{ui_h} — carpets.wiki", ui_h, "".join(cards) or "<p>No articles yet.</p>")

    def _render_article_detail(lang: str, slug: str) -> HTMLResponse:
        art = EE.get_article(slug)
        if not art:
            return HTMLResponse("<h1>Article not found</h1>", status_code=404)
        doc, _ = EE.render_article_page(art, lang=lang)
        return HTMLResponse(content=doc)

    # ---- T-069: Latif Neural Network Public Overview ----
    @router.get("/api/latif")
    def api_latif_public():
        return LR.get_latif_status()

    def _render_latif_page(lang: str) -> HTMLResponse:
        st = LR.get_latif_status()
        h1 = (st.get("title") or {}).get(lang) or "Latif AI"
        cards = []
        for comp in st.get("components") or []:
            nm = (comp.get("name") or {}).get(lang) or comp["id"]
            pr = (comp.get("purpose") or {}).get(lang) or ""
            badge = "🟢 Ready" if comp.get("weights_present") else "🟡 Pipeline"
            m_str = ", ".join(f"{k}={v}" for k, v in (comp.get("metrics") or {}).items() if v is not None)
            cards.append(
                f'<div class="card"><b>{html.escape(nm)}</b> <span style="float:right">{badge}</span>'
                f'<p style="margin:6px 0">{html.escape(pr)}</p>'
                f'<small style="color:#475569">{html.escape(m_str)}</small></div>'
            )
        return _page_shell(lang, f"{h1} — carpets.wiki", h1, "".join(cards))

    # ---- T-079: Interactive Carpet Loom Sandbox ----
    @router.get("/api/loom/generate.svg")
    def api_loom_generate_svg(
        school: str = "karabakh",
        medallions: int = 3,
        border_pct: int = 18,
        motif_style: str = "stepped",
    ):
        svg = LS.generate_loom_svg(
            school=school,
            medallions=medallions,
            border_pct=border_pct,
            motif_style=motif_style,
        )
        return Response(content=svg, media_type="image/svg+xml")

    def _render_loom(lang: str) -> HTMLResponse:
        h = {"az": "Xalça konstruktoru (Loom Sandbox)", "en": "Carpet Loom Sandbox", "ru": "Конструктор ковров (Loom Sandbox)"}[lang]
        return _page_shell(lang, f"{h} — carpets.wiki", h, LS.render_loom_page_body(lang))

    # ---- T-080: Interactive School & Motif Atlas ----
    @router.get("/api/atlas/schools")
    def api_atlas_schools():
        return SA.build_atlas_data()

    def _render_atlas(lang: str) -> HTMLResponse:
        h = {"az": "Azərbaycan xalçaçılıq məktəbləri atlası", "en": "Atlas of Carpet Weaving Schools", "ru": "Атлас школ ковроткачества"}[lang]
        return _page_shell(lang, f"{h} — carpets.wiki", h, SA.render_atlas_html(lang))

    # ---- T-085: Dynamic Sitemap (strictly excludes review/noindex articles) ----
    @router.get("/sitemap-dynamic.xml")
    def api_sitemap_dynamic():
        base = "https://carpets.wiki"
        urls = []
        for pref in ("", "/en", "/ru"):
            for path in ("", "/atlas", "/loom", "/latif", "/quiz", "/puzzle", "/methodology", "/pro", "/naxis/filter"):
                urls.append(f"{base}{pref}{path or '/'}")
        # Only include published editorial articles (never review/draft!)
        for art in EE.load_articles():
            if art.get("status") == "published" and art.get("verified_by"):
                slug = art["slug"]
                urls.append(f"{base}/meqale/{slug}")
                urls.append(f"{base}/en/articles/{slug}")
                urls.append(f"{base}/ru/articles/{slug}")
        body = "".join(f"<url><loc>{html.escape(u)}</loc></url>" for u in urls)
        xml = f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{body}</urlset>'
        return Response(content=xml, media_type="application/xml")

    # Register localized routes for az (default), en, ru
    for lang, prefix in (("az", ""), ("en", "/en"), ("ru", "/ru")):
        router.add_api_route(f"{prefix}/loom", (lambda l=lang: _render_loom(l)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/atlas", (lambda l=lang: _render_atlas(l)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/meqale", (lambda l=lang: _render_articles_index(l)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/meqale/{{slug}}", (lambda slug, l=lang: _render_article_detail(l, slug)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/articles", (lambda l=lang: _render_articles_index(l)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/articles/{{slug}}", (lambda slug, l=lang: _render_article_detail(l, slug)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/latif", (lambda l=lang: _render_latif_page(l)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/contribute", (lambda l=lang: _render_contribute(l)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/audit-log", (lambda l=lang: _render_audit_log(l)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/quiz", (lambda l=lang: _render_quiz(l)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/puzzle", (lambda l=lang: _render_puzzle(l)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/methodology", (lambda l=lang: _render_methodology(l)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/pro", (lambda l=lang: _render_pro(l)), methods=["GET"], response_class=HTMLResponse)
        router.add_api_route(f"{prefix}/naxis/filter", (lambda l=lang: _render_facets(l)), methods=["GET"], response_class=HTMLResponse)

    app.include_router(router)
    return router
