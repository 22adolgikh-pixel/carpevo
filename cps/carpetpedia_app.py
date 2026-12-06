"""T-042: Полноценный веб-сервис Карпетпедия («Ковровое ДНК» v1) — FastAPI + SSR + SQLite.

Маршруты:
  - /, /en/, /ru/                    — главная страница с поиском и статистикой
  - /axtar, /en/axtar, /ru/axtar     — кросс-язычный поиск (az_key без диакритики + ru/en)
  - /naxis/, /naxis/{slug}           — энциклопедия узоров и понятий (1 060 понятий + схемы SVG)
  - /xalca/, /xalca/{slug}           — 549 🟢 открытых ковров Золотого пула (физ. объект / атрибуции)
  - /mekteb/, /mekteb/{slug}         — школы и группы азербайджанского ковроткачества
  - /menbe/, /menbe/{slug}           — источники и библиография
  - /sxem/{id}.svg | .json           — чистый вектор <path> SVG + JSON (T-007/T-015)
  - /register, /login, /logout       — регистрация и сессии (user / editor / admin)
  - /profile, /moderation            — избранное и очередь премодерации UGC-правок
  - /sitemap.xml, /robots.txt        — SEO
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

from fastapi import Cookie, FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response

from cps.carpetpedia_db import CarpetpediaDB, DEFAULT_DB_PATH
from cps.vector_export import export_pattern_vector

BASE_URL = os.environ.get("CARPETPEDIA_BASE_URL", "https://carpets.wiki").rstrip("/")
COOKIE_NAME = "cp_session"

UI: Dict[str, Dict[str, str]] = {
    "az": {
        "brand": "carpets.wiki",
        "tagline": "Azərbaycan xalçaçılığının akademik ensiklopediyası — Xalça DNT",
        "nav_home": "Ana səhifə",
        "nav_patterns": "Naxışlar",
        "nav_carpets": "Xalçalar 🟢",
        "nav_schools": "Məktəblər",
        "nav_sources": "Mənbələr",
        "nav_mod": "Moderasiya",
        "nav_profile": "Profil",
        "nav_login": "Giriş",
        "nav_register": "Qeydiyyat",
        "search_ph": "Naxış, xalça və ya məktəb axtar (məs. buta, göl, Qarabağ)...",
        "search_btn": "Axtar",
        "stats_concepts": "Anlayış və naxış",
        "stats_schemes": "Vektor sxem (SVG)",
        "stats_carpets": "Açıq muzey xalçası (🟢)",
        "stats_schools": "Məktəb və qrup",
        "stats_sources": "Mənbə",
        "phys_block": "Fiziki obyekt",
        "attr_block": "Mənbələr və atribusiyalar",
        "review_note": "Bu səhifə redaktor yoxlamasından keçir (noindex).",
        "suggest_title": "Düzəliş / tərcümə / mənbə təklif et",
        "suggest_field": "Sahə",
        "suggest_val": "Təklif olunan mətn",
        "suggest_src": "Mənbə (kitab + səhifə və ya muzey URL-i, məcburidir)",
        "suggest_btn": "Moderasiyaya göndər",
        "fav_btn": "Seçilmişlərə əlavə et / çıxar",
        "login_req": "Düzəliş təklif etmək üçün daxil olun.",
        "schemes_title": "Əlaqəli vektor sxemlər",
        "attest_title": "Mənbələrdə qeydlər",
        "no_results": "Heç nə tapılmadı.",
    },
    "en": {
        "brand": "carpets.wiki",
        "tagline": "Academic Encyclopedia of Azerbaijani Carpets — Carpet DNA",
        "nav_home": "Home",
        "nav_patterns": "Patterns",
        "nav_carpets": "Carpets 🟢",
        "nav_schools": "Schools",
        "nav_sources": "Sources",
        "nav_mod": "Moderation",
        "nav_profile": "Profile",
        "nav_login": "Sign in",
        "nav_register": "Register",
        "search_ph": "Search patterns, carpets, or schools (e.g. buta, gol, Karabakh)...",
        "search_btn": "Search",
        "stats_concepts": "Concepts & motifs",
        "stats_schemes": "Vector schemes (SVG)",
        "stats_carpets": "Open museum carpets (🟢)",
        "stats_schools": "Schools & groups",
        "stats_sources": "Sources",
        "phys_block": "Physical object",
        "attr_block": "Sources & attributions",
        "review_note": "This page is under editorial review (noindex).",
        "suggest_title": "Propose edit / translation / source",
        "suggest_field": "Field",
        "suggest_val": "Proposed value",
        "suggest_src": "Source reference (book + page or museum URL, required)",
        "suggest_btn": "Submit to premoderation",
        "fav_btn": "Toggle favorite",
        "login_req": "Sign in to propose edits or save favorites.",
        "schemes_title": "Linked vector schemes",
        "attest_title": "Attestations in sources",
        "no_results": "Nothing found.",
    },
    "ru": {
        "brand": "carpets.wiki",
        "tagline": "Академическая энциклопедия азербайджанского ковроделия — Ковровое ДНК",
        "nav_home": "Главная",
        "nav_patterns": "Узоры",
        "nav_carpets": "Ковры 🟢",
        "nav_schools": "Школы",
        "nav_sources": "Источники",
        "nav_mod": "Модерация",
        "nav_profile": "Профиль",
        "nav_login": "Вход",
        "nav_register": "Регистрация",
        "search_ph": "Поиск узоров, ковров, школ (напр. buta, гёль, Карабах)...",
        "search_btn": "Найти",
        "stats_concepts": "Понятий и узоров",
        "stats_schemes": "Векторных схем (SVG)",
        "stats_carpets": "Открытых ковров (🟢)",
        "stats_schools": "Школ и групп",
        "stats_sources": "Источников",
        "phys_block": "Физический объект",
        "attr_block": "Источники и атрибуции",
        "review_note": "Страница на проверке редактора (noindex).",
        "suggest_title": "Предложить правку / перевод / источник",
        "suggest_field": "Поле",
        "suggest_val": "Предлагаемое значение",
        "suggest_src": "Источник (книга + страница или URL музея, обязательно)",
        "suggest_btn": "Отправить на премодерацию",
        "fav_btn": "В избранное / убрать",
        "login_req": "Войдите, чтобы предлагать правки и сохранять в избранное.",
        "schemes_title": "Связанные векторные схемы",
        "attest_title": "Упоминания в источниках",
        "no_results": "Ничего не найдено.",
    },
}

_CSS = """
:root{--bg:#fff;--alt:#f6f7f8;--card:#fff;--text:#151515;--soft:#5a6066;--line:#d8dce0;--accent:#8a3b12;--link:#0645ad;--warn:#fff4d6;--warnline:#e0b84d}
@media(prefers-color-scheme:dark){:root{--bg:#111315;--alt:#181b1e;--card:#16191c;--text:#eaecef;--soft:#a2a9b1;--line:#2d3238;--accent:#e39a6a;--link:#8ab4f8;--warn:#2d2512;--warnline:#8a6d1b}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.6 'Noto Sans','DejaVu Sans',system-ui,sans-serif}
a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}
header{display:flex;flex-wrap:wrap;gap:12px 18px;align-items:center;padding:12px 24px;border-bottom:1px solid var(--line);background:var(--alt)}
header .brand{font:700 20px 'Noto Serif',Georgia,serif;color:var(--text)}
header nav{display:flex;flex-wrap:wrap;gap:12px}
header nav a{color:var(--text);font-size:14px;font-weight:500}
.langs{margin-left:auto;display:flex;gap:6px;align-items:center}
.langs a,.pill{padding:3px 9px;border:1px solid var(--line);border-radius:5px;font-size:13px;color:var(--text)}
.langs a[aria-current]{background:var(--text);color:var(--bg)}
main{max-width:1100px;margin:24px auto;padding:0 20px 64px}
h1{font:700 28px/1.25 'Noto Serif',Georgia,serif;margin:0 0 6px}
h2{font:600 20px 'Noto Serif',Georgia,serif;margin:24px 0 10px;border-bottom:1px solid var(--line);padding-bottom:4px}
.sub{color:var(--soft);margin:0 0 18px}
.searchbar{display:flex;gap:8px;margin:16px 0 24px}
.searchbar input{flex:1;padding:10px 14px;font:inherit;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--text)}
.btn{padding:8px 16px;font:inherit;font-weight:600;border:1px solid var(--accent);background:var(--accent);color:#fff;border-radius:6px;cursor:pointer}
.btn.sec{background:var(--alt);color:var(--text);border-color:var(--line)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:18px 0 28px}
.stat{border:1px solid var(--line);border-radius:8px;padding:14px;background:var(--card)}
.stat b{display:block;font-size:24px;color:var(--accent)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}
.card{border:1px solid var(--line);border-radius:8px;padding:12px;background:var(--card);display:flex;flex-direction:column;gap:6px}
.card img,.card object{width:100%;height:170px;object-fit:contain;background:var(--alt);border-radius:4px}
.blocks{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:16px}@media(max-width:780px){.blocks{grid-template-columns:1fr}}
.block{border:1px solid var(--line);border-radius:8px;padding:16px;background:var(--card)}
.review{background:var(--warn);border:1px solid var(--warnline);border-radius:6px;padding:10px 14px;margin:0 0 16px;font-size:14px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:6px 14px;margin:0;font-size:14px}
dt{color:var(--soft)}dd{margin:0}
.tag{display:inline-block;font-size:12px;padding:1px 7px;border:1px solid var(--line);border-radius:4px;background:var(--alt);margin:2px 4px 2px 0}
form.box{border:1px solid var(--line);border-radius:8px;padding:16px;background:var(--alt);margin-top:24px;display:grid;gap:10px;max-width:620px}
form.box input,form.box select,form.box textarea{width:100%;padding:8px 10px;font:inherit;border:1px solid var(--line);border-radius:5px;background:var(--bg);color:var(--text)}
"""


def _lp(lang: str) -> str:
    return "" if lang == "az" else f"/{lang}"


def _e(s: Any) -> str:
    return html.escape(str(s or ""))


def _loc_json(raw: str, lang: str) -> str:
    try:
        d = json.loads(raw or "{}")
    except Exception:
        return ""
    if isinstance(d, dict):
        return d.get(lang) or d.get("az") or d.get("en") or d.get("ru") or ""
    return ""


def _render_page(
    lang: str,
    title: str,
    body_html: str,
    path_no_lang: str,
    user: Optional[Dict[str, Any]] = None,
    noindex: bool = False,
    jsonld: Optional[Dict[str, Any]] = None,
) -> HTMLResponse:
    u = UI[lang]
    lp = _lp(lang)
    canon = f"{BASE_URL}{lp}{path_no_lang}"
    hreflangs = (
        f'<link rel="canonical" href="{_e(canon)}">\n'
        f'<link rel="alternate" hreflang="az" href="{_e(BASE_URL + path_no_lang)}">\n'
        f'<link rel="alternate" hreflang="en" href="{_e(BASE_URL + "/en" + path_no_lang)}">\n'
        f'<link rel="alternate" hreflang="ru" href="{_e(BASE_URL + "/ru" + path_no_lang)}">\n'
        f'<link rel="alternate" hreflang="x-default" href="{_e(BASE_URL + path_no_lang)}">'
    )
    robots_meta = '<meta name="robots" content="noindex,follow">' if noindex else ""
    ld_tag = f'<script type="application/ld+json">{json.dumps(jsonld, ensure_ascii=False)}</script>' if jsonld else ""

    auth_links = ""
    if user:
        auth_links += f'<a class="pill" href="{lp}/profile">{_e(user["username"])}</a>'
        if user.get("role") in ("editor", "admin"):
            auth_links += f'<a class="pill" href="{lp}/moderation">{_e(u["nav_mod"])}</a>'
    else:
        auth_links += f'<a class="pill" href="{lp}/login">{_e(u["nav_login"])}</a>'
        auth_links += f'<a class="pill" href="{lp}/register">{_e(u["nav_register"])}</a>'

    lang_links = "".join(
        f'<a href="{_lp(l)}{path_no_lang}"' + (' aria-current="page"' if l == lang else "") + f'>{l.upper()}</a>'
        for l in ("az", "en", "ru")
    )

    doc = f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)} — {_e(u["brand"])}</title>
{robots_meta}
{hreflangs}
<meta property="og:title" content="{_e(title)}">
<meta property="og:type" content="website">
<meta property="og:url" content="{_e(canon)}">
{ld_tag}
<style>{_CSS}</style>
</head>
<body>
<header>
  <a class="brand" href="{lp}/">{_e(u["brand"])}</a>
  <nav>
    <a href="{lp}/naxis/">{_e(u["nav_patterns"])}</a>
    <a href="{lp}/xalca/">{_e(u["nav_carpets"])}</a>
    <a href="{lp}/mekteb/">{_e(u["nav_schools"])}</a>
    <a href="{lp}/menbe/">{_e(u["nav_sources"])}</a>
  </nav>
  <div class="langs">{auth_links}{lang_links}</div>
</header>
<main>{body_html}</main>
</body>
</html>"""
    return HTMLResponse(doc)


def create_carpetpedia_app(db_path: Path | str = DEFAULT_DB_PATH) -> FastAPI:
    db = CarpetpediaDB(db_path)
    db.bootstrap_from_repo(force=False)
    app = FastAPI(title="Carpetpedia (Ковровое ДНК v1)")
    app.state.db = db

    def _current_user(cp_session: Optional[str]) -> Optional[Dict[str, Any]]:
        return db.get_session_user(cp_session)

    @app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse({"ok": True, "counts": db.counts()})

    @app.get("/robots.txt", response_class=PlainTextResponse)
    def robots_txt() -> PlainTextResponse:
        return PlainTextResponse(f"User-agent: *\nAllow: /\nSitemap: {BASE_URL}/sitemap.xml\n")

    @app.get("/sitemap.xml")
    def sitemap_xml() -> Response:
        urls: List[str] = []
        for l in ("az", "en", "ru"):
            lp = _lp(l)
            for p in ("/", "/naxis/", "/xalca/", "/mekteb/", "/menbe/"):
                urls.append(f"{BASE_URL}{lp}{p}")
        for sc in db.list_schools():
            for l in ("az", "en", "ru"):
                urls.append(f"{BASE_URL}{_lp(l)}/mekteb/{sc['slug']}")
        for c in db.list_carpets(limit=200):
            if c["status"] == "published":
                for l in ("az", "en", "ru"):
                    urls.append(f"{BASE_URL}{_lp(l)}/xalca/{c['slug']}")
        body = "".join(f"<url><loc>{_e(u)}</loc></url>" for u in urls)
        xml = f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{body}</urlset>'
        return Response(content=xml, media_type="application/xml")

    # ---------- SVG / JSON Export (T-007 + T-015) ----------

    @app.get("/sxem/{fid}.svg")
    def scheme_svg(fid: str) -> Response:
        sch = db.get_scheme(fid)
        if not sch or not sch["publishable_svg"]:
            raise HTTPException(status_code=404, detail="Scheme not found or blocked")
        item = json.loads(sch["raw_json"])
        svg_str, _ = export_pattern_vector(item)
        return Response(content=svg_str, media_type="image/svg+xml")

    @app.get("/sxem/{fid}.json")
    def scheme_json(fid: str) -> JSONResponse:
        sch = db.get_scheme(fid)
        if not sch or not sch["publishable_svg"]:
            raise HTTPException(status_code=404, detail="Scheme not found or blocked")
        item = json.loads(sch["raw_json"])
        _, meta_json = export_pattern_vector(item)
        return JSONResponse(meta_json)

    # ---------- Home & Search ----------

    def _home(lang: str, cp_session: Optional[str]) -> HTMLResponse:
        u = UI[lang]
        lp = _lp(lang)
        cnt = db.counts()
        concepts = db.list_concepts(limit=8)
        carpets = db.list_carpets(limit=8)
        c_cards = "".join(
            f'<a class="card" href="{lp}/naxis/{_e(c["slug"])}"><b>{_e(c["headword"])}</b>'
            f'<span class="sub">{_e(c["meaning_ru"] if lang == "ru" else c["meaning_en"])}</span></a>'
            for c in concepts
        )
        r_cards = "".join(
            f'<a class="card" href="{lp}/xalca/{_e(r["slug"])}">'
            + (f'<img src="{_e(r["img"])}" loading="lazy" alt="">' if r["img"] else "") +
            f'<b>{_e(r[f"title_{lang}"] or r["title_en"])}</b>'
            f'<span class="tag">{_e(r["license"] or "open")}</span></a>'
            for r in carpets
        )
        body = f"""
        <h1>{_e(u["brand"])}</h1>
        <p class="sub">{_e(u["tagline"])}</p>
        <form class="searchbar" action="{lp}/axtar" method="get">
          <input name="q" placeholder="{_e(u["search_ph"])}" required>
          <button class="btn" type="submit">{_e(u["search_btn"])}</button>
        </form>
        <div class="stats">
          <div class="stat"><b>{cnt["concepts"]}</b>{_e(u["stats_concepts"])}</div>
          <div class="stat"><b>{cnt["schemes"]}</b>{_e(u["stats_schemes"])}</div>
          <div class="stat"><b>{cnt["carpets"]}</b>{_e(u["stats_carpets"])}</div>
          <div class="stat"><b>{cnt["schools"]}</b>{_e(u["stats_schools"])}</div>
          <div class="stat"><b>{cnt["sources"]}</b>{_e(u["stats_sources"])}</div>
        </div>
        <h2>{_e(u["nav_patterns"])}</h2>
        <div class="grid">{c_cards}</div>
        <h2>{_e(u["nav_carpets"])}</h2>
        <div class="grid">{r_cards}</div>
        """
        return _render_page(lang, u["brand"], body, "/", _current_user(cp_session))

    @app.get("/", response_class=HTMLResponse)
    def home_az(cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _home("az", cp_session)

    @app.get("/en/", response_class=HTMLResponse)
    @app.get("/en", response_class=HTMLResponse)
    def home_en(cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _home("en", cp_session)

    @app.get("/ru/", response_class=HTMLResponse)
    @app.get("/ru", response_class=HTMLResponse)
    def home_ru(cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _home("ru", cp_session)

    def _search_page(lang: str, q: str, cp_session: Optional[str]) -> HTMLResponse:
        u = UI[lang]
        lp = _lp(lang)
        res = db.search(q)
        c_html = "".join(
            f'<a class="card" href="{lp}/naxis/{_e(c["slug"])}"><b>{_e(c["headword"])}</b>'
            f'<span class="sub">{_e(c["meaning_ru"] if lang == "ru" else c["meaning_en"])}</span></a>'
            for c in res["concepts"]
        )
        r_html = "".join(
            f'<a class="card" href="{lp}/xalca/{_e(r["slug"])}"><b>{_e(r[f"title_{lang}"] or r["title_en"])}</b>'
            f'<span class="sub">{_e(r["institution"])}</span></a>'
            for r in res["carpets"]
        )
        s_html = "".join(
            f'<a class="card" href="{lp}/mekteb/{_e(s["slug"])}"><b>{_e(_loc_json(s["names_json"], lang))}</b></a>'
            for s in res["schools"]
        )
        empty = f'<p>{_e(u["no_results"])}</p>' if not (c_html or r_html or s_html) else ""
        body = f"""
        <h1>{_e(u["search_btn"])}: {_e(q)}</h1>
        <form class="searchbar" action="{lp}/axtar" method="get">
          <input name="q" value="{_e(q)}" placeholder="{_e(u["search_ph"])}">
          <button class="btn" type="submit">{_e(u["search_btn"])}</button>
        </form>
        {empty}
        {"<h2>" + _e(u["nav_patterns"]) + "</h2><div class='grid'>" + c_html + "</div>" if c_html else ""}
        {"<h2>" + _e(u["nav_carpets"]) + "</h2><div class='grid'>" + r_html + "</div>" if r_html else ""}
        {"<h2>" + _e(u["nav_schools"]) + "</h2><div class='grid'>" + s_html + "</div>" if s_html else ""}
        """
        return _render_page(lang, f"{u['search_btn']}: {q}", body, f"/axtar?q={quote_plus(q)}", _current_user(cp_session), noindex=True)

    @app.get("/axtar", response_class=HTMLResponse)
    def search_az(q: str = Query(""), cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _search_page("az", q, cp_session)

    @app.get("/en/axtar", response_class=HTMLResponse)
    def search_en(q: str = Query(""), cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _search_page("en", q, cp_session)

    @app.get("/ru/axtar", response_class=HTMLResponse)
    def search_ru(q: str = Query(""), cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _search_page("ru", q, cp_session)

    # ---------- Concepts / Patterns (/naxis/) ----------

    def _concept_list(lang: str, page: int, cp_session: Optional[str]) -> HTMLResponse:
        u = UI[lang]
        lp = _lp(lang)
        items = db.list_concepts(limit=60, offset=max(0, page) * 60)
        cards = "".join(
            f'<a class="card" href="{lp}/naxis/{_e(c["slug"])}"><b>{_e(c["headword"])}</b>'
            f'<span class="tag">{_e(c["ctype"])}</span>'
            f'<span class="sub">{_e(c["meaning_ru"] if lang == "ru" else c["meaning_en"])}</span></a>'
            for c in items
        )
        pager = f'<p style="margin-top:18px"><a class="pill" href="{lp}/naxis/?p={page+1}">Next →</a></p>'
        return _render_page(lang, u["nav_patterns"], f"<h1>{_e(u['nav_patterns'])}</h1><div class='grid'>{cards}</div>{pager}", "/naxis/", _current_user(cp_session))

    def _concept_detail(lang: str, slug: str, cp_session: Optional[str]) -> HTMLResponse:
        c = db.get_concept(slug)
        if not c:
            raise HTTPException(status_code=404, detail="Concept not found")
        u = UI[lang]
        lp = _lp(lang)
        user = _current_user(cp_session)
        names = json.loads(c["names_json"] or "[]")
        atts = json.loads(c["attestations_json"] or "[]")
        roles = list((json.loads(c["roles_json"] or "{}")).keys())
        schools = list((json.loads(c["schools_json"] or "{}")).keys())

        names_tags = "".join(f'<span class="tag">{_e(n.get("lang"))}: {_e(n.get("v"))}</span>' for n in names[:12])
        sch_html = "".join(
            f'<div class="card"><img src="/sxem/{_e(s["id"])}.svg" alt="{_e(s["az_name"] or s["id"])}" loading="lazy">'
            f'<b>{_e(s["az_name"] or s["ru_name"] or s["id"])}</b>'
            f'<span class="sub">{s["w"]}×{s["h"]} · <a href="/sxem/{_e(s["id"])}.svg">SVG</a> · <a href="/sxem/{_e(s["id"])}.json">JSON</a></span></div>'
            for s in c.get("schemes") or [] if s["publishable_svg"]
        )
        att_html = "".join(
            f'<div style="border-top:1px solid var(--line);padding:8px 0"><b>{_e(a.get("source_id"))}</b> — {_e(a.get("where"))}'
            f'{"<blockquote>" + _e(a["quote"]) + "</blockquote>" if a.get("quote") else ""}</div>'
            for a in atts[:20]
        )
        ugc_form = _ugc_block(lang, lp, user, "concept", c["id"], ["meaning_en", "meaning_ru", "attribution"])
        body = f"""
        <h1>{_e(c["headword"])}</h1>
        <p class="sub">{_e(c["meaning_ru"] if lang == "ru" else c["meaning_en"])}</p>
        <div>{names_tags}</div>
        <div style="margin-top:8px">{"".join(f'<span class="tag">{_e(r)}</span>' for r in roles + schools)}</div>
        {"<h2>" + _e(u["schemes_title"]) + "</h2><div class='grid'>" + sch_html + "</div>" if sch_html else ""}
        <h2>{_e(u["attest_title"])}</h2>
        <div>{att_html or "—"}</div>
        {ugc_form}
        """
        return _render_page(
            lang,
            c["headword"],
            body,
            f"/naxis/{c['slug']}",
            user,
            jsonld={"@context": "https://schema.org", "@type": "DefinedTerm", "name": c["headword"]},
        )

    for _l in ("az", "en", "ru"):
        _lpfx = _lp(_l)
        app.add_api_route(f"{_lpfx}/naxis/", lambda p=0, cp_session=None, _lg=_l: _concept_list(_lg, p, cp_session), methods=["GET"], response_class=HTMLResponse)
        app.add_api_route(f"{_lpfx}/naxis/{{slug}}", lambda slug, cp_session=None, _lg=_l: _concept_detail(_lg, slug, cp_session), methods=["GET"], response_class=HTMLResponse)

    # ---------- Carpets (/xalca/) ----------

    def _carpet_list(lang: str, page: int, cp_session: Optional[str]) -> HTMLResponse:
        u = UI[lang]
        lp = _lp(lang)
        items = db.list_carpets(limit=48, offset=max(0, page) * 48)
        cards = "".join(
            f'<a class="card" href="{lp}/xalca/{_e(r["slug"])}">'
            + (f'<img src="{_e(r["img"])}" loading="lazy" alt="">' if r["img"] else "") +
            f'<b>{_e(r[f"title_{lang}"] or r["title_en"])}</b>'
            f'<span class="sub">{_e(r["institution"])} · {_e(r["date_label"])}</span></a>'
            for r in items
        )
        pager = f'<p style="margin-top:18px"><a class="pill" href="{lp}/xalca/?p={page+1}">Next →</a></p>'
        return _render_page(lang, u["nav_carpets"], f"<h1>{_e(u['nav_carpets'])}</h1><div class='grid'>{cards}</div>{pager}", "/xalca/", _current_user(cp_session))

    def _carpet_detail(lang: str, slug: str, cp_session: Optional[str]) -> HTMLResponse:
        r = db.get_carpet(slug)
        if not r:
            raise HTTPException(status_code=404, detail="Carpet not found")
        u = UI[lang]
        lp = _lp(lang)
        user = _current_user(cp_session)
        title = r.get(f"title_{lang}") or r["title_en"]
        attrs = json.loads(r["attrs_json"] or "[]")
        is_pub = r["status"] == "published"
        review_banner = f'<div class="review">{_e(u["review_note"])}</div>' if not is_pub else ""
        attr_rows = "".join(
            f'<div style="border-top:1px solid var(--line);padding:8px 0">'
            f'<b>{_e(a.get("author"))}</b> ({_e(a.get("source_id"))}) · <span class="tag">{_e(a.get("status"))}</span>'
            + (f'<div><a href="{_e(a["source_url"])}" target="_blank" rel="noopener">{_e(a["source_url"])}</a></div>' if a.get("source_url") else "")
            + f'</div>'
            for a in attrs
        )
        img_tag = f'<img src="{_e(r["img"])}" style="max-width:100%;max-height:460px;border-radius:8px" alt="{_e(title)}">' if r["img"] else ""
        ugc_form = _ugc_block(lang, lp, user, "carpet", r["id"], ["title_az", "title_en", "title_ru", "attribution"])
        body = f"""
        {review_banner}
        <h1>{_e(title)}</h1>
        <p class="sub">{_e(r["institution"])} · {_e(r["date_label"])}</p>
        {img_tag}
        <div class="blocks">
          <section class="block" id="h-phys">
            <h2>{_e(u["phys_block"])}</h2>
            <dl>
              <dt>ID</dt><dd>{_e(r["id"])}</dd>
              <dt>Inv</dt><dd>{_e(r["inv"] or "—")}</dd>
              <dt>Dimensions</dt><dd>{_e(r["dims"] or "—")}</dd>
              <dt>License</dt><dd>{_e(r["license"] or "—")}</dd>
              <dt>URL</dt><dd>{'<a href="' + _e(r["url"]) + '" target="_blank" rel="noopener">Museum record</a>' if r["url"] else "—"}</dd>
            </dl>
          </section>
          <section class="block" id="h-attr">
            <h2>{_e(u["attr_block"])}</h2>
            {attr_rows or "—"}
          </section>
        </div>
        {ugc_form}
        """
        return _render_page(
            lang,
            title,
            body,
            f"/xalca/{r['slug']}",
            user,
            noindex=(not is_pub),
            jsonld={"@context": "https://schema.org", "@type": "VisualArtwork", "name": title},
        )

    for _l in ("az", "en", "ru"):
        _lpfx = _lp(_l)
        app.add_api_route(f"{_lpfx}/xalca/", lambda p=0, cp_session=None, _lg=_l: _carpet_list(_lg, p, cp_session), methods=["GET"], response_class=HTMLResponse)
        app.add_api_route(f"{_lpfx}/xalca/{{slug}}", lambda slug, cp_session=None, _lg=_l: _carpet_detail(_lg, slug, cp_session), methods=["GET"], response_class=HTMLResponse)

    # ---------- Schools (/mekteb/) & Sources (/menbe/) ----------

    def _school_list(lang: str, cp_session: Optional[str]) -> HTMLResponse:
        u = UI[lang]
        lp = _lp(lang)
        items = db.list_schools()
        cards = "".join(
            f'<a class="card" href="{lp}/mekteb/{_e(s["slug"])}"><b>{_e(_loc_json(s["names_json"], lang))}</b>'
            f'<span class="sub">{_e(_loc_json(s["desc_json"], lang)[:140])}</span></a>'
            for s in items
        )
        return _render_page(lang, u["nav_schools"], f"<h1>{_e(u['nav_schools'])}</h1><div class='grid'>{cards}</div>", "/mekteb/", _current_user(cp_session))

    def _school_detail(lang: str, slug: str, cp_session: Optional[str]) -> HTMLResponse:
        s = db.get_school(slug)
        if not s:
            raise HTTPException(status_code=404, detail="School not found")
        name = _loc_json(s["names_json"], lang)
        desc = _loc_json(s["desc_json"], lang)
        return _render_page(lang, name, f"<h1>{_e(name)}</h1><p>{_e(desc)}</p>", f"/mekteb/{s['slug']}", _current_user(cp_session))

    def _source_list(lang: str, cp_session: Optional[str]) -> HTMLResponse:
        u = UI[lang]
        lp = _lp(lang)
        items = db.list_sources()
        cards = "".join(
            f'<a class="card" href="{lp}/menbe/{_e(s["slug"])}"><b>{_e(_loc_json(s["title_json"], lang) or s["id"])}</b>'
            f'<span class="sub">{_e(s["author"])} ({_e(s["year"] or "")})</span></a>'
            for s in items
        )
        return _render_page(lang, u["nav_sources"], f"<h1>{_e(u['nav_sources'])}</h1><div class='grid'>{cards}</div>", "/menbe/", _current_user(cp_session))

    def _source_detail(lang: str, slug: str, cp_session: Optional[str]) -> HTMLResponse:
        s = db.get_source(slug)
        if not s:
            raise HTTPException(status_code=404, detail="Source not found")
        title = _loc_json(s["title_json"], lang) or s["id"]
        body = f"<h1>{_e(title)}</h1><dl><dt>Author</dt><dd>{_e(s['author'])}</dd><dt>Year</dt><dd>{_e(s['year'] or '—')}</dd><dt>Type</dt><dd>{_e(s['source_type'])}</dd></dl>"
        return _render_page(lang, title, body, f"/menbe/{s['slug']}", _current_user(cp_session))

    for _l in ("az", "en", "ru"):
        _lpfx = _lp(_l)
        app.add_api_route(f"{_lpfx}/mekteb/", lambda cp_session=None, _lg=_l: _school_list(_lg, cp_session), methods=["GET"], response_class=HTMLResponse)
        app.add_api_route(f"{_lpfx}/mekteb/{{slug}}", lambda slug, cp_session=None, _lg=_l: _school_detail(_lg, slug, cp_session), methods=["GET"], response_class=HTMLResponse)
        app.add_api_route(f"{_lpfx}/menbe/", lambda cp_session=None, _lg=_l: _source_list(_lg, cp_session), methods=["GET"], response_class=HTMLResponse)
        app.add_api_route(f"{_lpfx}/menbe/{{slug}}", lambda slug, cp_session=None, _lg=_l: _source_detail(_lg, slug, cp_session), methods=["GET"], response_class=HTMLResponse)

    # ---------- Auth, Profile & UGC Premoderation ----------

    def _ugc_block(lang: str, lp: str, user: Optional[Dict[str, Any]], etype: str, eid: str, fields: List[str]) -> str:
        u = UI[lang]
        if not user:
            return f'<p style="margin-top:20px"><a href="{lp}/login">{_e(u["login_req"])}</a></p>'
        opts = "".join(f'<option value="{_e(f)}">{_e(f)}</option>' for f in fields)
        return f"""
        <form class="box" method="post" action="/api/favorites/toggle">
          <input type="hidden" name="entity_type" value="{_e(etype)}">
          <input type="hidden" name="entity_id" value="{_e(eid)}">
          <input type="hidden" name="next" value="{lp}/{'naxis' if etype == 'concept' else 'xalca'}/{_e(eid)}">
          <button class="btn sec" type="submit">{_e(u["fav_btn"])}</button>
        </form>
        <form class="box" method="post" action="/api/proposals">
          <h3>{_e(u["suggest_title"])}</h3>
          <input type="hidden" name="entity_type" value="{_e(etype)}">
          <input type="hidden" name="entity_id" value="{_e(eid)}">
          <label>{_e(u["suggest_field"])}<select name="field">{opts}</select></label>
          <label>{_e(u["suggest_val"])}<textarea name="proposed_value" rows="2" required></textarea></label>
          <label>{_e(u["suggest_src"])}<input name="source_ref" required></label>
          <button class="btn" type="submit">{_e(u["suggest_btn"])}</button>
        </form>
        """

    @app.get("/register", response_class=HTMLResponse)
    @app.get("/en/register", response_class=HTMLResponse)
    @app.get("/ru/register", response_class=HTMLResponse)
    def register_page(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        lang = "en" if request.url.path.startswith("/en") else ("ru" if request.url.path.startswith("/ru") else "az")
        body = f"""
        <h1>{_e(UI[lang]["nav_register"])}</h1>
        <form class="box" method="post" action="/register">
          <label>Email<input type="email" name="email" required></label>
          <label>Username<input name="username" required minlength="2"></label>
          <label>Password<input type="password" name="password" required minlength="6"></label>
          <button class="btn" type="submit">{_e(UI[lang]["nav_register"])}</button>
        </form>
        """
        return _render_page(lang, UI[lang]["nav_register"], body, "/register", _current_user(cp_session), noindex=True)

    @app.post("/register")
    def register_post(email: str = Form(...), username: str = Form(...), password: str = Form(...)) -> RedirectResponse:
        try:
            u = db.create_user(email, username, password, role="user")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        tok = db.create_session(u["id"])
        resp = RedirectResponse("/profile", status_code=303)
        resp.set_cookie(COOKIE_NAME, tok, httponly=True, samesite="lax")
        return resp

    @app.get("/login", response_class=HTMLResponse)
    @app.get("/en/login", response_class=HTMLResponse)
    @app.get("/ru/login", response_class=HTMLResponse)
    def login_page(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        lang = "en" if request.url.path.startswith("/en") else ("ru" if request.url.path.startswith("/ru") else "az")
        body = f"""
        <h1>{_e(UI[lang]["nav_login"])}</h1>
        <form class="box" method="post" action="/login">
          <label>Email / Username<input name="login" required></label>
          <label>Password<input type="password" name="password" required></label>
          <button class="btn" type="submit">{_e(UI[lang]["nav_login"])}</button>
        </form>
        """
        return _render_page(lang, UI[lang]["nav_login"], body, "/login", _current_user(cp_session), noindex=True)

    @app.post("/login")
    def login_post(login: str = Form(...), password: str = Form(...)) -> RedirectResponse:
        u = db.authenticate(login, password)
        if not u:
            raise HTTPException(status_code=401, detail="Invalid credentials")
        tok = db.create_session(u["id"])
        resp = RedirectResponse("/profile", status_code=303)
        resp.set_cookie(COOKIE_NAME, tok, httponly=True, samesite="lax")
        return resp

    @app.post("/logout")
    def logout_post(cp_session: Optional[str] = Cookie(default=None)) -> RedirectResponse:
        if cp_session:
            db.delete_session(cp_session)
        resp = RedirectResponse("/", status_code=303)
        resp.delete_cookie(COOKIE_NAME)
        return resp

    @app.get("/profile", response_class=HTMLResponse)
    @app.get("/en/profile", response_class=HTMLResponse)
    @app.get("/ru/profile", response_class=HTMLResponse)
    def profile_page(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        user = _current_user(cp_session)
        if not user:
            return RedirectResponse("/login", status_code=303)
        lang = "en" if request.url.path.startswith("/en") else ("ru" if request.url.path.startswith("/ru") else "az")
        favs = db.list_favorites(user["id"])
        props = db.list_proposals(status=None, user_id=user["id"])
        fav_html = "".join(f"<li>{_e(f['entity_type'])}: {_e(f['entity_id'])}</li>" for f in favs)
        prop_html = "".join(
            f"<li><b>{_e(p['status'])}</b> · {_e(p['entity_type'])}/{_e(p['entity_id'])}.{_e(p['field'])} → {_e(p['proposed_value'])} ({_e(p['source_ref'])})</li>"
            for p in props
        )
        body = f"""
        <h1>{_e(user["username"])} ({_e(user["role"])})</h1>
        <form method="post" action="/logout"><button class="btn sec" type="submit">Logout</button></form>
        <h2>Favorites</h2><ul>{fav_html or "<li>—</li>"}</ul>
        <h2>My proposals</h2><ul>{prop_html or "<li>—</li>"}</ul>
        """
        return _render_page(lang, UI[lang]["nav_profile"], body, "/profile", user, noindex=True)

    @app.post("/api/favorites/toggle")
    def api_toggle_fav(
        entity_type: str = Form(...),
        entity_id: str = Form(...),
        next: str = Form("/profile"),
        cp_session: Optional[str] = Cookie(default=None),
    ) -> JSONResponse:
        user = _current_user(cp_session)
        if not user:
            raise HTTPException(status_code=401, detail="Authentication required")
        added = db.toggle_favorite(user["id"], entity_type, entity_id)
        return JSONResponse({"ok": True, "favorited": added, "next": next})

    @app.post("/api/proposals")
    def api_create_proposal(
        entity_type: str = Form(...),
        entity_id: str = Form(...),
        field: str = Form(...),
        proposed_value: str = Form(...),
        source_ref: str = Form(...),
        cp_session: Optional[str] = Cookie(default=None),
    ) -> JSONResponse:
        user = _current_user(cp_session)
        if not user:
            raise HTTPException(status_code=401, detail="Authentication required")
        try:
            pid = db.create_proposal(user["id"], entity_type, entity_id, field, proposed_value, source_ref)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return JSONResponse({"ok": True, "id": pid, "status": "pending"})

    @app.get("/moderation", response_class=HTMLResponse)
    @app.get("/en/moderation", response_class=HTMLResponse)
    @app.get("/ru/moderation", response_class=HTMLResponse)
    def moderation_page(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        user = _current_user(cp_session)
        if not user or user.get("role") not in ("editor", "admin"):
            raise HTTPException(status_code=403, detail="Editor role required")
        lang = "en" if request.url.path.startswith("/en") else ("ru" if request.url.path.startswith("/ru") else "az")
        pending = db.list_proposals(status="pending")
        rows = "".join(
            f'<div class="card"><b>#{p["id"]} · {_e(p["entity_type"])}/{_e(p["entity_id"])}.{_e(p["field"])}</b>'
            f'<div>{_e(p["proposed_value"])}</div>'
            f'<div class="sub">Source: {_e(p["source_ref"])} · By: {_e(p["author_name"])}</div>'
            f'<form method="post" action="/api/moderation/{p["id"]}/decide" style="display:flex;gap:8px">'
            f'<button class="btn" name="decision" value="approved" type="submit">Approve</button>'
            f'<button class="btn sec" name="decision" value="rejected" type="submit">Reject</button>'
            f'</form></div>'
            for p in pending
        )
        return _render_page(lang, UI[lang]["nav_mod"], f"<h1>{_e(UI[lang]['nav_mod'])}</h1><div class='grid'>{rows or '<p>No pending proposals.</p>'}</div>", "/moderation", user, noindex=True)

    @app.post("/api/moderation/{pid}/decide")
    def api_decide_proposal(
        pid: int,
        decision: str = Form(...),
        note: str = Form(""),
        cp_session: Optional[str] = Cookie(default=None),
    ) -> JSONResponse:
        user = _current_user(cp_session)
        if not user or user.get("role") not in ("editor", "admin"):
            raise HTTPException(status_code=403, detail="Editor role required")
        ok = db.decide_proposal(pid, user["id"], decision, note)
        if not ok:
            raise HTTPException(status_code=404, detail="Proposal not found or already decided")
        return JSONResponse({"ok": True, "id": pid, "decision": decision})

    return app


app = create_carpetpedia_app()
