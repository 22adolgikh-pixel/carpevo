"""T-042: Полноценный веб-сервис carpets.wiki («Ковровое ДНК» v1) — FastAPI + SSR + SQLite.

Маршруты:
  - /, /en/, /ru/                    — главная страница в вики-шаблоне с поиском и статистикой
  - /axtar, /en/axtar, /ru/axtar     — кросс-язычный поиск (az_key без диакритики + ru/en)
  - /naxis/, /naxis/{slug}           — энциклопедия узоров и понятий (1 060 понятий + схемы SVG + связи)
  - /xalca/, /xalca/{slug}           — открытые ковры Золотого пула (физ. объект / атрибуции + связи)
  - /mekteb/, /mekteb/{slug}         — школы и группы (ковры, узоры, подшколы)
  - /menbe/, /menbe/{slug}           — источники и библиография (связанные узоры, ковры, схемы)
  - /sxem/{id}.svg | .json           — чистый вектор <path> SVG + JSON (T-007/T-015)
  - /register, /login, /logout       — регистрация, вход и выход (user / editor / admin)
  - /invite-request                  — запрос на приглашение (для условно-публичного режима)
  - /profile, /moderation            — избранное, премодерация UGC-правок и заявок на инвайт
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
from cps.latif_growth import get_growth_summary, render_growth_html
from cps.vector_export import export_pattern_vector
from cps import wool_synth as WS

BASE_URL = os.environ.get("CARPETPEDIA_BASE_URL", "https://carpets.wiki").rstrip("/")
COOKIE_NAME = "cp_session"


def _gate_mode() -> str:
    return os.environ.get("CARPETPEDIA_GATE_MODE", "public").strip().lower()


def _req_prefix(request: Optional[Request]) -> str:
    if request is not None:
        raw = request.headers.get("x-forwarded-prefix") or ""
        if raw:
            p = "/" + raw.strip("/")
            return "" if p == "/" else p
    env_p = (os.environ.get("CARPETPEDIA_ROOT_PATH") or "").strip()
    if env_p:
        p = "/" + env_p.strip("/")
        return "" if p == "/" else p
    return ""


UI: Dict[str, Dict[str, str]] = {
    "az": {
        "brand": "carpets.wiki",
        "tagline": "Azərbaycan xalçaçılığının akademik ensiklopediyası",
        "nav_sections": "Bölmələr",
        "nav_home": "Ana səhifə",
        "nav_patterns": "Naxışlar",
        "nav_carpets": "Xalçalar 🟢",
        "nav_schools": "Məktəblər",
        "nav_sources": "Mənbələr",
        "nav_latif": "Latif AI",
        "nav_studio": "Carpet Studio",
        "nav_mod": "Moderasiya",
        "nav_profile": "Profil",
        "nav_login": "Giriş",
        "nav_register": "Qeydiyyat",
        "nav_invite": "Dəvət sorğusu",
        "theme_label": "Mövzu",
        "theme_toggle": "İşıqlı / Qaranlıq",
        "lang_label": "Dil",
        "stats_label": "Statistika",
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
        "related_carpets": "Əlaqəli xalçalar",
        "related_patterns": "Əlaqəli naxışlar və motivlər",
        "school_carpets": "Bu məktəbin xalçaları",
        "school_patterns": "Bu məktəbin naxışları",
        "sub_schools": "Alt məktəblər",
        "parent_school": "Əsas qrup",
        "infobox_title": "Məlumat",
        "gate_title": "carpets.wiki — Qapalı ön baxış",
        "gate_desc": "Hazırda akademik ensiklopediya və vektor arxivinə giriş dəvət əsasında açılır.",
        "invite_title": "Dəvət sorğusu göndər",
        "invite_name": "Ad və soyad",
        "invite_email": "E-poçt",
        "invite_affil": "Təşkilat / fəaliyyət (tədqiqatçı, muzey, toxucu...)",
        "invite_occ": "Fəaliyyət sahəsi",
        "invite_contact": "Əlaqə (Telegram, telefon, sayt)",
        "invite_sections": "Maraqlı bölmələr",
        "invite_note": "Qeyd",
        "invite_btn": "Dəvət istə",
        "invite_ok": "Sorğunuz qeydə alındı! Təsdiqləndikdən sonra dəvət kodu alacaqsınız.",
        "invite_code_lbl": "Dəvət kodu",
        "no_results": "Heç nə tapılmadı.",
    },
    "en": {
        "brand": "carpets.wiki",
        "tagline": "Academic Encyclopedia of Azerbaijani Carpets",
        "nav_sections": "Sections",
        "nav_home": "Home",
        "nav_patterns": "Patterns",
        "nav_carpets": "Carpets 🟢",
        "nav_schools": "Schools",
        "nav_sources": "Sources",
        "nav_latif": "Latif AI",
        "nav_studio": "Carpet Studio",
        "nav_mod": "Moderation",
        "nav_profile": "Profile",
        "nav_login": "Sign in",
        "nav_register": "Register",
        "nav_invite": "Request invite",
        "theme_label": "Theme",
        "theme_toggle": "Light / Dark",
        "lang_label": "Language",
        "stats_label": "Statistics",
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
        "related_carpets": "Related carpets",
        "related_patterns": "Related patterns & motifs",
        "school_carpets": "Carpets of this school",
        "school_patterns": "Patterns of this school",
        "sub_schools": "Sub-schools",
        "parent_school": "Parent group",
        "infobox_title": "Summary",
        "gate_title": "carpets.wiki — Private Preview",
        "gate_desc": "Access to the academic encyclopedia and vector archive is currently open by invitation.",
        "invite_title": "Request an invitation",
        "invite_name": "Full name",
        "invite_email": "Email",
        "invite_affil": "Affiliation / organization",
        "invite_occ": "Occupation / role",
        "invite_contact": "Contacts (Telegram, phone, website)",
        "invite_sections": "Sections of interest",
        "invite_note": "Note",
        "invite_btn": "Request invite",
        "invite_ok": "Your request has been saved! Once approved, you will receive an invite code.",
        "invite_code_lbl": "Invite code",
        "no_results": "Nothing found.",
    },
    "ru": {
        "brand": "carpets.wiki",
        "tagline": "Академическая энциклопедия азербайджанского ковроделия",
        "nav_sections": "Разделы",
        "nav_home": "Главная",
        "nav_patterns": "Узоры",
        "nav_carpets": "Ковры 🟢",
        "nav_schools": "Школы",
        "nav_sources": "Источники",
        "nav_latif": "Latif AI",
        "nav_studio": "Carpet Studio",
        "nav_mod": "Модерация",
        "nav_profile": "Профиль",
        "nav_login": "Вход",
        "nav_register": "Регистрация",
        "nav_invite": "Запрос приглашения",
        "theme_label": "Тема",
        "theme_toggle": "Светлая / Тёмная",
        "lang_label": "Язык",
        "stats_label": "Статистика",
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
        "related_carpets": "Связанные ковры",
        "related_patterns": "Связанные узоры и мотивы",
        "school_carpets": "Ковры этой школы",
        "school_patterns": "Узоры этой школы",
        "sub_schools": "Подшколы",
        "parent_school": "Основная группа",
        "infobox_title": "Справка",
        "gate_title": "carpets.wiki — Закрытое превью",
        "gate_desc": "Доступ к энциклопедии и векторному архиву сейчас открыт по приглашениям.",
        "invite_title": "Запросить приглашение",
        "invite_name": "Имя и фамилия",
        "invite_email": "E-mail",
        "invite_affil": "Организация / проект",
        "invite_occ": "Род деятельности",
        "invite_contact": "Контакты (Telegram, телефон, сайт)",
        "invite_sections": "Интересующие разделы",
        "invite_note": "Комментарий",
        "invite_btn": "Отправить запрос",
        "invite_ok": "Заявка принята! После одобрения мы пришлём код приглашения.",
        "invite_code_lbl": "Код приглашения",
        "no_results": "Ничего не найдено.",
    },
}

_CSS = """
:root {
  --font-sans: 'Noto Sans', 'IBM Plex Sans', 'DejaVu Sans', system-ui, -apple-system, sans-serif;
  --font-serif: 'Noto Serif', 'DejaVu Serif', Georgia, serif;
  --bg: #ffffff;
  --alt: #f8f9fa;
  --card: #ffffff;
  --text: #141414;
  --soft: #54595d;
  --line: #c8ccd1;
  --line-strong: #a2a9b1;
  --accent: #8a3b12;
  --link: #0645ad;
  --warn: #fff4d6;
  --warnline: #e0b84d;
  --ok-bg: #e8f5e9;
  --ok-line: #66bb6a;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #101112;
    --alt: #18191a;
    --card: #16181a;
    --text: #eaecef;
    --soft: #a2a9b1;
    --line: #36383a;
    --line-strong: #54595d;
    --accent: #e39a6a;
    --link: #8ab4f8;
    --warn: #2d2512;
    --warnline: #8a6d1b;
    --ok-bg: #152617;
    --ok-line: #3d7a42;
  }
}
:root[data-theme="dark"] {
  --bg: #101112;
  --alt: #18191a;
  --card: #16181a;
  --text: #eaecef;
  --soft: #a2a9b1;
  --line: #36383a;
  --line-strong: #54595d;
  --accent: #e39a6a;
  --link: #8ab4f8;
  --warn: #2d2512;
  --warnline: #8a6d1b;
  --ok-bg: #152617;
  --ok-line: #3d7a42;
}
* { box-sizing: border-box; }
html, body { min-height: 100%; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: 15px;
  line-height: 1.62;
}
a { color: var(--link); text-decoration: none; }
a:hover { text-decoration: underline; }

header.masthead {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 16px;
  align-items: center;
  padding: 10px 20px;
  border-bottom: 1px solid var(--line-strong);
  background: var(--alt);
}
header.masthead .brand {
  font-family: var(--font-serif);
  font-size: 20px;
  font-weight: 700;
  color: var(--text);
  white-space: nowrap;
}
header.masthead .brand small {
  display: block;
  font-family: var(--font-sans);
  font-size: 11px;
  font-weight: 400;
  color: var(--soft);
}
header.masthead form.top-search {
  display: flex;
  flex: 1;
  min-width: 200px;
  max-width: 420px;
  margin-left: auto;
}
header.masthead form.top-search input {
  flex: 1;
  padding: 6px 10px;
  font: inherit;
  font-size: 13.5px;
  border: 1px solid var(--line-strong);
  border-radius: 3px 0 0 3px;
  background: var(--bg);
  color: var(--text);
}
header.masthead form.top-search button {
  padding: 6px 12px;
  font: inherit;
  font-size: 13px;
  border: 1px solid var(--line-strong);
  border-left: none;
  border-radius: 0 3px 3px 0;
  background: var(--card);
  color: var(--text);
  cursor: pointer;
}
.controls {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.pill, .theme-btn {
  padding: 3px 9px;
  border: 1px solid var(--line);
  border-radius: 4px;
  font: inherit;
  font-size: 12.5px;
  color: var(--text);
  background: var(--card);
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.pill[aria-current="page"] {
  background: var(--text);
  color: var(--bg);
  border-color: var(--text);
  font-weight: 600;
}

.layout {
  display: flex;
  max-width: 1240px;
  margin: 0 auto;
  align-items: flex-start;
}
nav.side {
  width: 200px;
  flex-shrink: 0;
  padding: 18px 14px;
  border-right: 1px solid var(--line);
  font-size: 13px;
  position: sticky;
  top: 0;
}
nav.side h5 {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--soft);
  margin: 0 0 6px;
  font-weight: 600;
}
nav.side ul { list-style: none; margin: 0 0 18px; padding: 0; }
nav.side li { margin-bottom: 4px; }
nav.side li a { color: var(--link); }
nav.side li a.active { font-weight: 700; color: var(--text); }
nav.side .stat-line { color: var(--soft); font-size: 12px; margin-bottom: 3px; }
@media (max-width: 820px) {
  .layout { flex-direction: column; }
  nav.side { width: 100%; position: static; border-right: none; border-bottom: 1px solid var(--line); display: flex; flex-wrap: wrap; gap: 14px 24px; }
  nav.side ul { margin-bottom: 0; }
}

main {
  flex: 1;
  min-width: 0;
  padding: 22px 26px 72px;
}
h1 {
  font-family: var(--font-serif);
  font-weight: 600;
  font-size: 29px;
  line-height: 1.25;
  margin: 0 0 6px;
  border-bottom: 1px solid var(--line);
  padding-bottom: 6px;
}
h2 {
  font-family: var(--font-serif);
  font-weight: 600;
  font-size: 20px;
  margin: 26px 0 10px;
  border-bottom: 1px solid var(--line);
  padding-bottom: 4px;
}
.sub { color: var(--soft); margin: 0 0 14px; font-size: 14px; }
.searchbar { display: flex; gap: 8px; margin: 14px 0 22px; }
.searchbar input {
  flex: 1;
  padding: 9px 13px;
  font: inherit;
  border: 1px solid var(--line-strong);
  border-radius: 5px;
  background: var(--bg);
  color: var(--text);
}
.btn {
  padding: 8px 16px;
  font: inherit;
  font-weight: 600;
  border: 1px solid var(--accent);
  background: var(--accent);
  color: #fff;
  border-radius: 5px;
  cursor: pointer;
}
.btn.sec {
  background: var(--alt);
  color: var(--text);
  border-color: var(--line-strong);
}
.stats {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 10px;
  margin: 16px 0 24px;
}
.stat {
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 12px 14px;
  background: var(--alt);
  display: block;
  color: var(--text);
}
.stat:hover { border-color: var(--accent); text-decoration: none; }
.stat b { display: block; font-size: 23px; color: var(--accent); font-family: var(--font-serif); }

.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: 12px;
}
.card {
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 12px;
  background: var(--card);
  display: flex;
  flex-direction: column;
  gap: 6px;
  color: var(--text);
}
.card:hover { border-color: var(--line-strong); }
.card img, .card object {
  width: 100%;
  height: 160px;
  object-fit: contain;
  background: var(--alt);
  border-radius: 4px;
}
.scheme-img { background: #fff !important; padding: 4px; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) .scheme-img { filter: invert(1) hue-rotate(180deg); background: #000 !important; }
}
:root[data-theme="dark"] .scheme-img { filter: invert(1) hue-rotate(180deg); background: #000 !important; }

.article-wrap { display: flex; gap: 26px; align-items: flex-start; flex-wrap: wrap; }
.article-body { flex: 1; min-width: 280px; }
.infobox {
  width: 270px;
  flex-shrink: 0;
  border: 1px solid var(--line-strong);
  font-size: 13px;
  background: var(--alt);
  border-radius: 4px;
  overflow: hidden;
}
.infobox .ib-title {
  font-family: var(--font-serif);
  font-size: 16px;
  text-align: center;
  padding: 8px 10px;
  border-bottom: 1px solid var(--line-strong);
  font-weight: 700;
  background: var(--card);
}
.infobox .ib-img { padding: 8px; text-align: center; background: var(--card); border-bottom: 1px solid var(--line); }
.infobox .ib-img img { max-width: 100%; max-height: 220px; object-fit: contain; }
.infobox table { width: 100%; border-collapse: collapse; }
.infobox th, .infobox td { padding: 6px 9px; text-align: left; vertical-align: top; border-top: 1px solid var(--line); }
.infobox th { font-weight: 600; width: 38%; color: var(--soft); }
@media (max-width: 720px) { .infobox { width: 100%; } }

.blocks { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 16px; }
@media (max-width: 780px) { .blocks { grid-template-columns: 1fr; } }
.block { border: 1px solid var(--line); border-radius: 6px; padding: 14px 16px; background: var(--card); }
.review { background: var(--warn); border: 1px solid var(--warnline); border-radius: 6px; padding: 10px 14px; margin: 0 0 16px; font-size: 14px; }
.notice-ok { background: var(--ok-bg); border: 1px solid var(--ok-line); border-radius: 6px; padding: 10px 14px; margin: 0 0 16px; font-size: 14px; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 6px 14px; margin: 0; font-size: 14px; }
dt { color: var(--soft); }
dd { margin: 0; }
.tag {
  display: inline-block;
  font-size: 12px;
  padding: 2px 8px;
  border: 1px solid var(--line);
  border-radius: 4px;
  background: var(--alt);
  margin: 2px 4px 2px 0;
  color: var(--text);
}
a.tag:hover { border-color: var(--accent); text-decoration: none; }
form.box {
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 16px;
  background: var(--alt);
  margin-top: 16px;
  display: grid;
  gap: 10px;
  max-width: 540px;
}
form.box h3 { margin: 0 0 4px; font-family: var(--font-serif); }
form.box label { display: grid; gap: 4px; font-size: 13.5px; }
form.box input, form.box select, form.box textarea {
  width: 100%;
  padding: 8px 10px;
  font: inherit;
  border: 1px solid var(--line-strong);
  border-radius: 4px;
  background: var(--bg);
  color: var(--text);
}
.gate-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 16px; }
@media (max-width: 780px) { .gate-grid { grid-template-columns: 1fr; } }
"""

_THEME_INIT_JS = """<script>(function(){try{var t=localStorage.getItem('cp_theme');if(t==='light'||t==='dark'){document.documentElement.setAttribute('data-theme',t);}}catch(e){}})();</script>"""
_THEME_TOGGLE_JS = """<script>
function cpToggleTheme(){
  var r=document.documentElement;
  var cur=r.getAttribute('data-theme');
  var isDark=cur==='dark'||(!cur&&window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches);
  var nxt=isDark?'light':'dark';
  r.setAttribute('data-theme',nxt);
  try{localStorage.setItem('cp_theme',nxt);}catch(e){}
}
</script>"""


def _lp(lang: str) -> str:
    return "" if lang == "az" else f"/{lang}"


def _url(px: str, path: str) -> str:
    if not path.startswith("/"):
        path = "/" + path
    return f"{px}{path}"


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
    px: str = "",
    counts: Optional[Dict[str, int]] = None,
    active_nav: str = "",
    hide_sidebar: bool = False,
) -> HTMLResponse:
    u = UI[lang]
    lp = _lp(lang)
    base_with_px = f"{BASE_URL}{px}"
    canon = f"{base_with_px}{lp}{path_no_lang}"
    hreflangs = (
        f'<link rel="canonical" href="{_e(canon)}">\n'
        f'<link rel="alternate" hreflang="az" href="{_e(base_with_px + path_no_lang)}">\n'
        f'<link rel="alternate" hreflang="en" href="{_e(base_with_px + "/en" + path_no_lang)}">\n'
        f'<link rel="alternate" hreflang="ru" href="{_e(base_with_px + "/ru" + path_no_lang)}">\n'
        f'<link rel="alternate" hreflang="x-default" href="{_e(base_with_px + path_no_lang)}">'
    )
    robots_meta = '<meta name="robots" content="noindex,nofollow">' if noindex else ""
    ld_tag = f'<script type="application/ld+json">{json.dumps(jsonld, ensure_ascii=False)}</script>' if jsonld else ""

    auth_links = ""
    if user:
        auth_links += f'<a class="pill" href="{_url(px, lp + "/profile")}">{_e(user["username"])}</a>'
        if user.get("role") in ("editor", "admin"):
            auth_links += f'<a class="pill" href="{_url(px, lp + "/moderation")}">{_e(u["nav_mod"])}</a>'
    else:
        auth_links += f'<a class="pill" href="{_url(px, lp + "/login")}">{_e(u["nav_login"])}</a>'
        auth_links += f'<a class="pill" href="{_url(px, lp + "/invite-request")}">{_e(u["nav_invite"])}</a>'

    lang_links = "".join(
        f'<a class="pill" href="{_url(px, _lp(l) + path_no_lang)}"' + (' aria-current="page"' if l == lang else "") + f'>{l.upper()}</a>'
        for l in ("az", "en", "ru")
    )

    def _nav_cls(k: str) -> str:
        return ' class="active"' if active_nav == k else ""

    stats_html = ""
    if counts:
        stats_html = f"""
        <h5>{_e(u["stats_label"])}</h5>
        <div class="stat-line">{_e(u["stats_concepts"])}: <b>{counts.get("concepts", 0)}</b></div>
        <div class="stat-line">{_e(u["stats_schemes"])}: <b>{counts.get("schemes", 0)}</b></div>
        <div class="stat-line">{_e(u["stats_carpets"])}: <b>{counts.get("carpets", 0)}</b></div>
        <div class="stat-line">{_e(u["stats_schools"])}: <b>{counts.get("schools", 0)}</b></div>
        <div class="stat-line">{_e(u["stats_sources"])}: <b>{counts.get("sources", 0)}</b></div>
        """

    sidebar_html = "" if hide_sidebar else f"""
    <nav class="side" aria-label="Sidebar">
      <div>
        <h5>{_e(u["nav_sections"])}</h5>
        <ul>
          <li><a href="{_url(px, lp + "/")}"{_nav_cls("home")}>{_e(u["nav_home"])}</a></li>
          <li><a href="{_url(px, lp + "/naxis/")}"{_nav_cls("naxis")}>{_e(u["nav_patterns"])}</a></li>
          <li><a href="{_url(px, lp + "/xalca/")}"{_nav_cls("xalca")}>{_e(u["nav_carpets"])}</a></li>
          <li><a href="{_url(px, lp + "/mekteb/")}"{_nav_cls("mekteb")}>{_e(u["nav_schools"])}</a></li>
          <li><a href="{_url(px, lp + "/menbe/")}"{_nav_cls("menbe")}>{_e(u["nav_sources"])}</a></li>
          <li><a href="{_url(px, lp + "/latif-ai")}"{_nav_cls("latif")}>{_e(u["nav_latif"])}</a></li>
        </ul>
      </div>
      <div>{stats_html}</div>
      <div style="margin-top:14px">
        <h5>{_e(u["theme_label"])}</h5>
        <button type="button" class="theme-btn" onclick="cpToggleTheme()">☀ / ☾ {_e(u["theme_toggle"])}</button>
      </div>
    </nav>
    """

    top_search = "" if hide_sidebar else f"""
    <form class="top-search" action="{_url(px, lp + "/axtar")}" method="get">
      <input type="search" name="q" placeholder="{_e(u["search_ph"])}" aria-label="{_e(u["search_btn"])}">
      <button type="submit">{_e(u["search_btn"])}</button>
    </form>
    """

    doc = f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>{_e(title)} — {_e(u["brand"])}</title>
{robots_meta}
{hreflangs}
<meta property="og:title" content="{_e(title)}">
<meta property="og:type" content="website">
<meta property="og:url" content="{_e(canon)}">
{ld_tag}
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&family=Noto+Serif:ital,wght@0,400;0,600;0,700;1,400&display=swap" rel="stylesheet">
{_THEME_INIT_JS}
<style>{_CSS}</style>
</head>
<body>
<header class="masthead">
  <a class="brand" href="{_url(px, lp + "/")}">{_e(u["brand"])}<small>{_e(u["tagline"])}</small></a>
  {top_search}
  <div class="controls">
    <button type="button" class="theme-btn" onclick="cpToggleTheme()" title="{_e(u["theme_toggle"])}">☀ / ☾</button>
    {auth_links}
    {lang_links}
  </div>
</header>
<div class="layout">
  {sidebar_html}
  <main>{body_html}</main>
</div>
{_THEME_TOGGLE_JS}
</body>
</html>"""
    return HTMLResponse(doc)


def create_carpetpedia_app(db_path: Path | str = DEFAULT_DB_PATH) -> FastAPI:
    db = CarpetpediaDB(db_path)
    db.bootstrap_from_repo(force=False)
    from cps.showcase_preview import load_preview
    preview = load_preview(db, os.getenv("CARPETPEDIA_LOCAL_PREVIEW_RIDS", ""))
    admin_user = (os.environ.get("CARPETPEDIA_ADMIN_USER") or "admin").strip()
    admin_pass = (os.environ.get("CARPETPEDIA_ADMIN_PASSWORD") or "").strip()
    if admin_pass:
        db.ensure_admin_user(admin_user, admin_pass)

    app = FastAPI(title="carpets.wiki")
    app.state.db = db

    def _current_user(cp_session: Optional[str]) -> Optional[Dict[str, Any]]:
        return db.get_session_user(cp_session)

    def _school_name_map(lang: str) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for sc in db.list_schools():
            out[sc["slug"]] = _loc_json(sc["names_json"], lang) or sc["slug"]
        return out

    def _invite_form_html(lang: str, px: str) -> str:
        u = UI[lang]
        occ_opts = {
            "az": ["Tədqiqatçı / sənətşünas", "Muzey əməkdaşı", "Xalçaçı / usta", "Dizayner / memar", "Kolleksiyaçı / qalereya", "Digər"],
            "en": ["Researcher / Art Historian", "Museum Curator", "Master Weaver", "Designer / Architect", "Collector / Gallery", "Developer / Other"],
            "ru": ["Исследователь / искусствовед", "Сотрудник музея", "Мастер-ткач", "Дизайнер / архитектор", "Коллекционер / галерист", "Разработчик / другое"],
        }[lang]
        opts_h = "".join(f'<option value="{_e(o)}">{_e(o)}</option>' for o in occ_opts)
        return f"""
          <form class="box" method="post" action="{_url(px, "/invite-request")}" style="border-top:3px solid var(--text)">
            <h3>{_e(u["invite_title"])}</h3>
            <input type="hidden" name="lang" value="{lang}">
            <label>{_e(u["invite_name"])}<input name="name" required minlength="2"></label>
            <label>{_e(u["invite_occ"])}<select name="occupation">{opts_h}</select></label>
            <label>{_e(u["invite_affil"])}<input name="affiliation"></label>
            <label>{_e(u["invite_email"])}<input type="email" name="email" required></label>
            <label>{_e(u["invite_contact"])}<input name="contact" placeholder="@telegram / +994..."></label>
            <div style="margin:6px 0"><span style="font-size:13px;color:var(--soft)">{_e(u["invite_sections"])}</span>
              <div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:4px;font-size:13px">
                <label style="display:inline-flex;align-items:center;gap:5px"><input type="checkbox" name="sections" value="Wiki" checked> Wiki</label>
                <label style="display:inline-flex;align-items:center;gap:5px"><input type="checkbox" name="sections" value="Carpet Studio" checked> Carpet Studio</label>
                <label style="display:inline-flex;align-items:center;gap:5px"><input type="checkbox" name="sections" value="Latif AI"> Latif AI</label>
              </div>
            </div>
            <label>{_e(u["invite_note"])}<textarea name="note" rows="2"></textarea></label>
            <button class="btn sec" type="submit">{_e(u["invite_btn"])}</button>
          </form>
        """

    def _public_landing_response(lang: str, px: str, path_no_lang: str, invite_ok: bool = False) -> HTMLResponse:
        u = UI[lang]
        lp = _lp(lang)
        cnt = db.counts()
        ok_banner = f'<div class="notice-ok">{_e(u["invite_ok"])}</div>' if invite_ok else ""
        copy = {
            "az": {
                "lead": "Əl toxuması Azərbaycan xalçalarının akademik ensiklopediyası, vektor sxem arxivi və tədqiqat alətləri.",
                "wiki_t": "Viki və Ensiklopediya",
                "wiki_d": "Naxışlar, açıq muzey xalçaları, məktəblər və yoxlanılmış kitab mənbələri. Giriş şifrə / dəvət ilədir.",
                "latif_t": "Latif AI (təsvir)",
                "latif_d": "Künclər, sahə, haşiyə, dublikatlar və Kərimov sxemləri üçün kompüter görməsi ansamblı və həftəlik inkişaf qrafiki.",
                "studio_t": "Carpet Studio (alətlər)",
                "studio_d": "Mənbələrin qəbulu, vərəqlərin kəsimi, 3-addımlı xalça redaktoru, 2.5D xov və SVG ixracı.",
                "open_lbl": "Açıq səhifə",
                "lock_lbl": "Şifrə / dəvət ilə",
                "h_access": "Giriş və dəvət sorğusu",
            },
            "en": {
                "lead": "Academic encyclopedia of handmade Azerbaijani carpets, clean vector weave archive, and computer-vision research tools.",
                "wiki_t": "Wiki & Encyclopedia",
                "wiki_d": "Motifs, open museum carpets, weaving schools, and source-backed attributions. Protected by password / invite.",
                "latif_t": "Latif AI (overview)",
                "latif_d": "Computer-vision ensemble for corners, field/borders, duplicates, and Kerimov schemes with weekly growth charts.",
                "studio_t": "Carpet Studio (tools)",
                "studio_d": "Sources intake, sheet digitization, 3-step carpet editor, 2.5D wool pile rendering, and clean SVG export.",
                "open_lbl": "Open overview",
                "lock_lbl": "Password / invite",
                "h_access": "Sign in & Request Access",
            },
            "ru": {
                "lead": "Академическая энциклопедия азербайджанского ковроделия, векторный архив схем и инструменты компьютерного зрения.",
                "wiki_t": "Вики и Энциклопедия",
                "wiki_d": "Узоры, открытые музейные ковры, школы и проверенные книжные источники. Вход по паролю / приглашению.",
                "latif_t": "Latif AI (описание)",
                "latif_d": "Ансамбль нейросетей для углов, поля, двойников и схем Керимова + еженедельный график роста.",
                "studio_t": "Carpet Studio (инструменты)",
                "studio_d": "Раздел «Источники», оцифровка листов, 3-шаговый редактор ковров, 2.5D-ворс и чистый SVG-экспорт.",
                "open_lbl": "Открытое описание",
                "lock_lbl": "Под паролем",
                "h_access": "Вход в энциклопедию и запрос доступа",
            },
        }[lang]
        body = f"""
        <div style="border-bottom:2px solid var(--text);padding-bottom:14px;margin-bottom:18px">
          <h1 style="margin:0">{_e(u["brand"])}</h1>
          <p class="sub" style="margin:6px 0 0">{_e(copy["lead"])}</p>
        </div>
        {ok_banner}
        <div class="stats">
          <div class="stat"><b>{cnt["concepts"]}</b>{_e(u["stats_concepts"])}</div>
          <div class="stat"><b>{cnt["schemes"]}</b>{_e(u["stats_schemes"])}</div>
          <div class="stat"><b>{cnt["carpets"]}</b>{_e(u["stats_carpets"])}</div>
          <div class="stat"><b>{cnt["schools"]}</b>{_e(u["stats_schools"])}</div>
          <div class="stat"><b>{cnt["sources"]}</b>{_e(u["stats_sources"])}</div>
        </div>
        <div class="grid" style="margin-top:18px">
          <div class="card" style="border-top:3px solid var(--text)">
            <b>{_e(copy["wiki_t"])}</b>
            <span class="tag">{_e(copy["lock_lbl"])}</span>
            <p class="sub" style="margin:8px 0">{_e(copy["wiki_d"])}</p>
            <div style="font-size:13px"><a href="#access">{_e(u["nav_login"])}</a> · <a href="{_url(px, lp + "/naxis/")}">{_e(u["nav_patterns"])}</a> · <a href="{_url(px, lp + "/xalca/")}">{_e(u["nav_carpets"])}</a> · <a href="{_url(px, lp + "/mekteb/")}">{_e(u["nav_schools"])}</a> · <a href="{_url(px, lp + "/menbe/")}">{_e(u["nav_sources"])}</a></div>
          </div>
          <div class="card" style="border-top:3px solid var(--text)">
            <b>{_e(copy["latif_t"])}</b>
            <span class="tag">{_e(copy["open_lbl"])}</span>
            <p class="sub" style="margin:8px 0">{_e(copy["latif_d"])}</p>
            <div style="font-size:13px"><a href="{_url(px, lp + "/latif-ai")}">{_e(u["nav_latif"])} →</a></div>
          </div>
          <div class="card" style="border-top:3px solid var(--text)">
            <b>{_e(copy["studio_t"])}</b>
            <span class="tag">{_e(copy["open_lbl"])}</span>
            <p class="sub" style="margin:8px 0">{_e(copy["studio_d"])}</p>
            <div style="font-size:13px"><a href="{_url(px, lp + "/studio")}">{_e(u["nav_studio"])} →</a> · <a href="https://studio.carpets.wiki/" target="_blank" rel="noopener">studio.carpets.wiki ↗</a></div>
          </div>
        </div>
        <h2 id="access" style="margin-top:28px">{_e(copy["h_access"])}</h2>
        <div class="gate-grid">
          <form class="box" method="post" action="{_url(px, "/login")}" style="border-top:3px solid var(--text)">
            <h3>{_e(u["nav_login"])}</h3>
            <label>Email / Username<input name="login" required></label>
            <label>Password<input type="password" name="password" required></label>
            <button class="btn" type="submit">{_e(u["nav_login"])}</button>
            <p class="sub" style="margin:6px 0 0"><a href="{_url(px, lp + "/register")}">{_e(u["nav_register"])}</a></p>
          </form>
          {_invite_form_html(lang, px)}
        </div>
        """
        return _render_page(lang, u["brand"], body, path_no_lang, user=None, noindex=False, px=px, counts=cnt, hide_sidebar=True)

    def _gate_response(lang: str, px: str, path_no_lang: str, invite_ok: bool = False) -> HTMLResponse:
        u = UI[lang]
        lp = _lp(lang)
        cnt = db.counts()
        ok_banner = f'<div class="notice-ok">{_e(u["invite_ok"])}</div>' if invite_ok else ""
        body = f"""
        <h1>{_e(u["gate_title"])}</h1>
        <p class="sub">{_e(u["gate_desc"])} <a href="{_url(px, lp + "/")}">← {_e(u["nav_home"])}</a></p>
        {ok_banner}
        <div class="gate-grid">
          <form class="box" method="post" action="{_url(px, "/login")}" style="border-top:3px solid var(--text)">
            <h3>{_e(u["nav_login"])}</h3>
            <label>Email / Username<input name="login" required></label>
            <label>Password<input type="password" name="password" required></label>
            <button class="btn" type="submit">{_e(u["nav_login"])}</button>
            <p class="sub" style="margin:4px 0 0"><a href="{_url(px, lp + "/register")}">{_e(u["nav_register"])}</a></p>
          </form>
          {_invite_form_html(lang, px)}
        </div>
        """
        return _render_page(lang, u["gate_title"], body, path_no_lang, user=None, noindex=True, px=px, counts=cnt, hide_sidebar=True)

    @app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse({"ok": True, "counts": db.counts(), "gate_mode": _gate_mode()})

    @app.get("/robots.txt", response_class=PlainTextResponse)
    def robots_txt(request: Request) -> PlainTextResponse:
        px = _req_prefix(request)
        if _gate_mode() == "invite":
            return PlainTextResponse("User-agent: *\nDisallow: /\n")
        return PlainTextResponse(f"User-agent: *\nAllow: /\nSitemap: {BASE_URL}{px}/sitemap.xml\n")

    @app.get("/sitemap.xml")
    def sitemap_xml(request: Request) -> Response:
        px = _req_prefix(request)
        urls: List[str] = []
        if _gate_mode() != "invite":
            for l in ("az", "en", "ru"):
                lp = _lp(l)
                for p in ("/", "/naxis/", "/xalca/", "/mekteb/", "/menbe/", "/latif-ai"):
                    urls.append(f"{BASE_URL}{px}{lp}{p}")
            for sc in db.list_schools():
                for l in ("az", "en", "ru"):
                    urls.append(f"{BASE_URL}{px}{_lp(l)}/mekteb/{sc['slug']}")
            for c in db.list_carpets(limit=200):
                if c["status"] == "published":
                    for l in ("az", "en", "ru"):
                        urls.append(f"{BASE_URL}{px}{_lp(l)}/xalca/{c['slug']}")
        body = "".join(f"<url><loc>{_e(u)}</loc></url>" for u in urls)
        xml = f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{body}</urlset>'
        return Response(content=xml, media_type="application/xml")

    # ---------- SVG / JSON Export (T-007 + T-015) ----------

    @app.get("/sxem/{fid}.svg")
    def scheme_svg(fid: str, cp_session: Optional[str] = Cookie(default=None)) -> Response:
        if _gate_mode() == "invite" and not _current_user(cp_session):
            raise HTTPException(status_code=401, detail="Invitation or login required")
        sch = db.get_scheme(fid)
        if not sch or not sch["publishable_svg"]:
            raise HTTPException(status_code=404, detail="Scheme not found or blocked")
        item = json.loads(sch["raw_json"])
        svg_str, _ = export_pattern_vector(item)
        return Response(content=svg_str, media_type="image/svg+xml")

    @app.get("/sxem/{fid}.json")
    def scheme_json(fid: str, cp_session: Optional[str] = Cookie(default=None)) -> JSONResponse:
        if _gate_mode() == "invite" and not _current_user(cp_session):
            raise HTTPException(status_code=401, detail="Invitation or login required")
        sch = db.get_scheme(fid)
        if not sch or not sch["publishable_svg"]:
            raise HTTPException(status_code=404, detail="Scheme not found or blocked")
        item = json.loads(sch["raw_json"])
        _, meta_json = export_pattern_vector(item)
        return JSONResponse(meta_json)

    @app.get("/sxem/{fid}/wool.png")
    def scheme_wool_png(
        fid: str,
        palette: str = Query(default="guba_indigo"),
        age: float = Query(default=0.15, ge=0.0, le=1.0),
        cp_session: Optional[str] = Cookie(default=None),
    ) -> Response:
        import io as _io
        from PIL import Image as _Image
        if _gate_mode() == "invite" and not _current_user(cp_session):
            raise HTTPException(status_code=401, detail="Invitation or login required")
        sch = db.get_scheme(fid)
        if not sch or not sch["publishable_svg"]:
            raise HTTPException(status_code=404, detail="Scheme not found or blocked")
        item = json.loads(sch["raw_json"])
        rows = item.get("rows") or (item.get("matrix") or {}).get("rows") or []
        if not rows:
            raise HTTPException(status_code=422, detail="Scheme has no knot matrix")
        mat = WS.rows_to_matrix(rows, w=item.get("w"), h=item.get("h"))
        pal_key = palette if palette in WS.SCHOOL_PALETTES else "guba_indigo"
        orig_pal = item.get("palette") or []
        if int(mat.max()) <= 2 and len(orig_pal) <= 3:
            mat_c, pal_c = WS.colorize_bw_scheme(mat, palette_name=pal_key, seed=7)
        elif palette == "original" and orig_pal:
            mat_c, pal_c = mat, list(orig_pal)
        else:
            mat_c, pal_c = mat, list(WS.SCHOOL_PALETTES[pal_key])
        px_k = max(4, min(10, int(round(360 / max(1, max(mat_c.shape))))))
        rgb = WS.render_wool_pile(mat_c, pal_c, px_per_knot=px_k, age=float(age), seed=42)
        buf = _io.BytesIO()
        _Image.fromarray(rgb).save(buf, format="PNG")
        return Response(
            content=buf.getvalue(),
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    # ---------- Home & Search ----------

    def _home(lang: str, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if _gate_mode() == "invite" and not user:
            return _public_landing_response(lang, px, "/")
        u = UI[lang]
        lp = _lp(lang)
        cnt = db.counts()
        concepts = db.list_concepts(limit=8)
        carpets = db.list_carpets(limit=8)
        schools = db.list_schools()
        sc_counts = db.get_school_counts()

        sc_cards = "".join(
            f'<a class="card" href="{_url(px, lp + "/mekteb/" + _e(s["slug"]))}">'
            f'<b>{_e(_loc_json(s["names_json"], lang))}</b>'
            f'<span class="sub">{sc_counts.get(s["slug"], {}).get("carpets", 0)} {_e(u["nav_carpets"].lower())} · '
            f'{sc_counts.get(s["slug"], {}).get("concepts", 0)} {_e(u["nav_patterns"].lower())}</span></a>'
            for s in schools
        )
        c_cards = "".join(
            f'<a class="card" href="{_url(px, lp + "/naxis/" + _e(c["slug"]))}"><b>{_e(c["headword"])}</b>'
            f'<span class="tag">{_e(c["ctype"])}</span>'
            f'<span class="sub">{_e(c["meaning_ru"] if lang == "ru" else c["meaning_en"])}</span></a>'
            for c in concepts
        )
        r_cards = "".join(
            f'<a class="card" href="{_url(px, lp + "/xalca/" + _e(r["slug"]))}">'
            + (f'<img src="{_e(r["img"])}" loading="lazy" alt="">' if r["img"] else "") +
            f'<b>{_e(r[f"title_{lang}"] or r["title_en"])}</b>'
            f'<span class="tag">{_e(r["license"] or "open")}</span></a>'
            for r in carpets
        )
        body = f"""
        <h1>{_e(u["brand"])}</h1>
        <p class="sub">{_e(u["tagline"])}</p>
        <form class="searchbar" action="{_url(px, lp + "/axtar")}" method="get">
          <input name="q" placeholder="{_e(u["search_ph"])}" required>
          <button class="btn" type="submit">{_e(u["search_btn"])}</button>
        </form>
        <div class="stats">
          <a class="stat" href="{_url(px, lp + "/naxis/")}"><b>{cnt["concepts"]}</b>{_e(u["stats_concepts"])}</a>
          <a class="stat" href="{_url(px, lp + "/naxis/")}"><b>{cnt["schemes"]}</b>{_e(u["stats_schemes"])}</a>
          <a class="stat" href="{_url(px, lp + "/xalca/")}"><b>{cnt["carpets"]}</b>{_e(u["stats_carpets"])}</a>
          <a class="stat" href="{_url(px, lp + "/mekteb/")}"><b>{cnt["schools"]}</b>{_e(u["stats_schools"])}</a>
          <a class="stat" href="{_url(px, lp + "/menbe/")}"><b>{cnt["sources"]}</b>{_e(u["stats_sources"])}</a>
        </div>
        <h2>{_e(u["nav_schools"])}</h2>
        <div class="grid">{sc_cards}</div>
        <h2>{_e(u["nav_patterns"])}</h2>
        <div class="grid">{c_cards}</div>
        <h2>{_e(u["nav_carpets"])}</h2>
        <div class="grid">{r_cards}</div>
        """
        return _render_page(lang, u["brand"], body, "/", user, px=px, counts=cnt, active_nav="home")

    @app.get("/", response_class=HTMLResponse)
    def home_az(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _home("az", request, cp_session)

    @app.get("/en/", response_class=HTMLResponse)
    @app.get("/en", response_class=HTMLResponse)
    def home_en(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _home("en", request, cp_session)

    @app.get("/ru/", response_class=HTMLResponse)
    @app.get("/ru", response_class=HTMLResponse)
    def home_ru(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _home("ru", request, cp_session)

    # ---------- Latif AI methodology page ----------

    def _latif_ai_page(lang: str, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        cnt = db.counts()

        copy = {
            "az": {
                "title": "Latif AI — Xalça analizi üçün kompüter görməsi sistemi",
                "lead": "Latif AI — carpets.wiki və Carpet Studio platformaları üçün yaradılmış xüsusi neyroşəbəkə və ML modelləri ansamblıdır. Sistem görkəmli Azərbaycan xalçaşünası Lətif Kərimovun (1906–1991) şərəfinə adlandırılmışdır.",
                "h_pipe": "1. Latif AI konveyerinin modulları",
                "modules": [
                    ("Kadr təsnifatı (frame_v2)", "DINOv3-B və kadr əlamətləri əsasında şəklin növünü (bütöv xalça, fraqment, detal, yararsız kadr) müəyyən edir. Avtomatik qəbul yalnız ≥ 98% dəqiqlik və kor auditlə aparılır."),
                    ("Künclər və perspektiv (corner_refine_v7)", "MobileNetV3-Large bazasında qurulmuş şəbəkə (1 524 xalça / 2 019 nişan üzərində öyrədilib) xalçanın 4 küncünü tapır və perspektivi düzəldir (200 yoxlamadan 189-da xəta ≤ 0.20%)."),
                    ("Mərkəzi sahə və haşiyə (field_net_v2)", "ResNet34 + 1D X/Y profilləri arxitekturası Teacher–Student üsulu ilə (335 əl nişanı + 1 760 etalon) öyrədilib; xalçanın mərkəzi sahəsini haşiyədən ayırır (739/740 nəticə)."),
                    ("Naxışlar və Kərimov sxemləri (kerimov_matcher)", "DINOv3-S + DomainAdapterHead (kerimov_adapter_v2) 112×112 oval kəsimlərlə real xalça fraqmentlərini L. Kərimovun vektor sxemləri ilə əlaqələndirir."),
                    ("Dublikatlar və sxem xanaları (twins, learn.py)", "Müxtəlif muzey və kataloqlardakı eyni xalçaları (DINOv3 + SIFT, xəta ≤ 1%) aşkarlayır və ağ-qara toxuma sxemlərinin xanalarını rəqəmsallaşdırır."),
                ],
                "h_honesty": "2. Akademik dürüstlük və insan nəzarəti",
                "h_retrain": "2a. Son yenidən öyrətmə və nəticə dinamikası (09–11.12.2026)",
                "retrain": [
                    ("Kataloq paketi (rug_catalog_colab)", "3 766 foto (1 596 MB) və 238 dublikat qrupu (557 foto) yeniləndi."),
                    ("Künclər (corner_refine_v7)", "Median xəta 0.0008 → 0.0007 yaxşılaşdı (1 524 train / 381 test; ≤1% künc payı 0.927, saçaq çıxışı 9; v6-da 0.92 və 15 idi)."),
                    ("Dublikatlar (twin_embed_colab)", "4 141 / 4 399 foto üçün DINOv2 izləri hesablandı (top12 = 35.8%, rank_median = 41.0; photos.json dəyişmədiyi üçün stabil)."),
                    ("Element axtarışı (element_embed_v2)", "Öyrətmə bazası 7× böyüdü: 44 → 321 xalça (704 qrup). Təkliflərin yoxlanmasında (n=1 560) AUC = 0.829 (köhnə maşın qiyməti 0.449 idi)."),
                ],
                "honesty": [
                    "Latif AI elmi mənbələri əvəz etmir: modelin bütün avtomatik fərziyyələri fiziki ölçülərdən və təsdiqlənmiş muzey/kitab atribusiyalarından sərt şəkildə ayrılır.",
                    "Ekspertlərin və moderatorların hər bir cavabı müvafiq modulları yenidən öyrədir — sistem fasiləsiz olaraq insan rəyi əsasında təkmilləşir.",
                ],
                "h_ip": "3. Açıq baza modelləri və intellektual mülkiyyət",
                "ip": "Latif AI arxitekturasında təməl vizual kodlaşdırıcılar kimi açıq modellərdən (DINOv3, ResNet34, MobileNetV3) istifadə olunur. Bu baza üzərində öyrədilmiş bütün xüsusi çəkilər, adapterlər, ekspert nişanlama bazası və vektorizasiya konveyeri layihənin öz məhsuludur.",
            },
            "en": {
                "title": "Latif AI — Computer Vision System for Carpet Analysis",
                "lead": "Latif AI is a dedicated ensemble of neural networks and ML models powering carpets.wiki and Carpet Studio. It is named in honor of the renowned Azerbaijani carpet scholar Latif Kerimov (1906–1991).",
                "h_pipe": "1. Latif AI Pipeline Modules",
                "modules": [
                    ("Frame classification (frame_v2)", "Identifies photo type (whole carpet, fragment, detail, non-carpet) using DINOv3-B embeddings and geometric features. Auto-acceptance is restricted to ≥ 98% precision with blind audits."),
                    ("Corner refinement (corner_refine_v7)", "MobileNetV3-Large based network (trained on 1,524 carpets / 2,019 labels) localizes the four corners for perspective rectification (189/200 within ≤ 0.20% error)."),
                    ("Field & border segmentation (field_net_v2)", "ResNet34 + 1D X/Y profile network trained via Teacher–Student distillation (335 manual + 1,760 pseudo-labels) to separate the central field from borders (739/740 validation score)."),
                    ("Motifs & Kerimov schemes (kerimov_matcher)", "DINOv3-S + DomainAdapterHead (kerimov_adapter_v2) using standardized 112×112 oval crops to bridge real carpet photos and Latif Kerimov's vector schemes."),
                    ("Museum duplicates & grid cells (twins, learn.py)", "Matches identical carpets across museum collections (DINOv3 + SIFT with ≤ 1% error bound) and classifies cells in black-and-white weave charts."),
                ],
                "h_honesty": "2. Academic Integrity & Human-in-the-Loop",
                "h_retrain": "2a. Latest Retraining & Progress (Dec 9–11, 2026)",
                "retrain": [
                    ("Catalog bundle (rug_catalog_colab)", "Rebuilt 3,766 photos (1,596 MB) and 238 duplicate groups (557 photos)."),
                    ("Corner refinement (corner_refine_v7)", "Median error improved 0.0008 → 0.0007 (1,524 train / 381 test; worst_corner ≤ 1%: 0.927, fringe_out: 9, vs 0.92 and 15 in v6)."),
                    ("Twin embeddings (twin_embed_colab)", "Fingerprinted 4,141 / 4,399 photos with DINOv2 (top12 = 35.8%, rank_median = 41.0; unchanged vs Nov 17 as photos.json is unchanged)."),
                    ("Element search (element_embed_v2)", "Training pool grew 7×: 44 → 321 carpets (704 groups). Proposal verification (n=1,560) reached AUC = 0.829 vs 0.449 machine baseline."),
                ],
                "honesty": [
                    "Latif AI never replaces scholarly citations: automated hypotheses are strictly separated from physical measurements and source-backed attributions.",
                    "Every verification by domain experts continuously feeds back into model retraining and threshold calibration.",
                ],
                "h_ip": "3. Open Backbones & Proprietary Assets",
                "ip": "Latif AI builds on open visual backbones (DINOv3, ResNet34, MobileNetV3) while all fine-tuned weights, domain adapters, expert-annotated datasets, and decomposition pipelines are proprietary assets of carpets.wiki & Carpet Studio.",
            },
            "ru": {
                "title": "Latif AI — система компьютерного зрения для анализа ковров",
                "lead": "Latif AI — собственный ансамбль нейросетей и ML-моделей, лежащий в основе carpets.wiki и Carpet Studio. Система названа в честь выдающегося исследователя азербайджанских ковров Лятифа Керимова (1906–1991).",
                "h_pipe": "1. Модули конвейера Latif AI",
                "modules": [
                    ("Классификация кадра (frame_v2)", "Определяет тип снимка (целый ковёр, фрагмент, деталь, брак) на базе DINOv3-B и геометрических признаков. Автоприём разрешён только при точности ≥ 98% со слепым аудитом."),
                    ("Уточнение углов (corner_refine_v7)", "Нейросеть на базе MobileNetV3-Large (обучена на 1 524 коврах / 2 019 метках) находит 4 угла для выпрямления перспективы (189/200 с ошибкой ≤ 0.20%)."),
                    ("Центральное поле и кайма (field_net_v2)", "Архитектура ResNet34 + 1D-профили X/Y, обученная по схеме Teacher–Student (335 ручных + 1 760 псевдо-эталонов), отделяет поле от каймы (739/740 на проверке)."),
                    ("Орнаменты и схемы Керимова (kerimov_matcher)", "DINOv3-S + DomainAdapterHead (kerimov_adapter_v2) со стандартной овальной вырезкой 112×112 связывает реальные фото ковров с векторными схемами Л. Керимова."),
                    ("Двойники и клетки схем (twins, learn.py)", "Находит одинаковые ковры в разных музеях (DINOv3 + SIFT, ошибка ≤ 1%) и распознаёт клетки в чёрно-белых схемах плетения."),
                ],
                "h_honesty": "2. Академическая честность и роль экспертов",
                "h_retrain": "2a. Последнее переобучение и динамика (09–11.12.2026)",
                "retrain": [
                    ("Пакет каталога (rug_catalog_colab)", "Собрано 3 766 фото (1 596 МБ) и 238 групп двойников (557 фото)."),
                    ("Уточнение углов (corner_refine_v7)", "Медиана ошибки улучшилась: 0.0008 → 0.0007 (1 524 train / 381 test; доля ≤1% 0.927, бахрома 9, против 0.92 и 15 у v6)."),
                    ("Отпечатки двойников (twin_embed_colab)", "Пересчитано 4 141 / 4 399 фото на DINOv2 (top12 = 35.8%, rank_median = 41.0; стабильно к 17.11, так как photos.json не менялся)."),
                    ("Поиск элементов (element_embed_v2)", "Выборка выросла в 7 раз: 44 → 321 ковёр (704 группы). На проверке предложений (n=1 560) AUC = 0.829 против 0.449 у старой оценки машины."),
                ],
                "honesty": [
                    "Latif AI не подменяет научные источники: все автоматические гипотезы жёстко отделены от физических характеристик и подтверждённых музейных/книжных атрибуций.",
                    "Каждый ответ экспертов и модераторов пополняет обучающую выборку и дообучает соответствующие модули Latif.",
                ],
                "h_ip": "3. Базовые компоненты и интеллектуальная собственность",
                "ip": "В основе зрения Latif AI используются открытые визуальные энкодеры (DINOv3, ResNet34, MobileNetV3). Все дообученные веса, доменные адаптеры, экспертная разметка и алгоритмы декомпозиции являются собственной разработкой carpets.wiki и Carpet Studio.",
            },
        }[lang]

        cards_html = "".join(
            f'<div class="card"><b>{_e(m_title)}</b><span class="sub">{_e(m_desc)}</span></div>'
            for m_title, m_desc in copy["modules"]
        )
        retrain_html = "".join(
            f'<div class="card"><b>{_e(r_title)}</b><span class="sub">{_e(r_desc)}</span></div>'
            for r_title, r_desc in copy["retrain"]
        )
        growth_html = render_growth_html(get_growth_summary(), lang=lang)
        honesty_html = "".join(f"<li>{_e(item)}</li>" for item in copy["honesty"])
        body = f"""
        <h1>{_e(copy["title"])}</h1>
        <p class="lead">{_e(copy["lead"])}</p>
        <h2>{_e(copy["h_pipe"])}</h2>
        <div class="grid">{cards_html}</div>
        <h2>{_e(copy["h_retrain"])}</h2>
        <div class="grid">{retrain_html}</div>
        {growth_html}
        <h2>{_e(copy["h_honesty"])}</h2>
        <ul>{honesty_html}</ul>
        <h2>{_e(copy["h_ip"])}</h2>
        <p>{_e(copy["ip"])}</p>
        """
        jsonld = {
            "@context": "https://schema.org",
            "@type": "TechArticle",
            "headline": copy["title"],
            "description": copy["lead"],
            "inLanguage": lang,
            "url": f"{BASE_URL}{px}{_lp(lang)}/latif-ai",
        }
        return _render_page(lang, copy["title"], body, "/latif-ai", user, jsonld=jsonld, px=px, counts=cnt, active_nav="latif", hide_sidebar=(_gate_mode() == "invite" and not user))

    @app.get("/latif-ai", response_class=HTMLResponse)
    def latif_ai_az(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _latif_ai_page("az", request, cp_session)

    @app.get("/en/latif-ai", response_class=HTMLResponse)
    def latif_ai_en(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _latif_ai_page("en", request, cp_session)

    @app.get("/ru/latif-ai", response_class=HTMLResponse)
    def latif_ai_ru(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _latif_ai_page("ru", request, cp_session)

    # ---------- Carpet Studio overview page ----------

    def _studio_page(lang: str, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        cnt = db.counts()
        lp = _lp(lang)
        copy = {
            "az": {
                "title": "Carpet Studio — Xalça və naxış rəqəmsallaşdırma alətləri",
                "lead": "Tədqiqatçılar, muzeylər və ustalar üçün peşəkar iş mühiti: mənbələrin qəbulundan vektor SVG və 2.5D xov ixracına qədər.",
                "modules": [
                    ("Mənbələr", "Kitabların, jurnalların, PDF-lərin və muzey kataloqlarının ilkin qəbulu və çeşidlənməsi."),
                    ("Vərəqlər və Naxışlar", "Skanların xanalara bölünməsi, rəng/boya palitrası, simmetriya yoxlaması, təmiz SVG və 2.5D xov ixracı."),
                    ("3-addımlı Xalça Redaktoru", "1) Künclərin düzəldilməsi · 2) Orta sahə və haşiyə zolaqları · 3) Elementlərin axtarışı, 2D şəbəkə və Kərimov sxemləri ilə uyğunlaşdırma."),
                    ("Boyalar və /m Mikro-nişanlama", "Təbii boya palitrası, dublikatların tapılması və mobil cihazda sürətli ekspert təsdiqi."),
                ],
                "cta_open": "Studio-ya keç (studio.carpets.wiki)",
                "cta_req": "Giriş sorğusu göndər",
            },
            "en": {
                "title": "Carpet Studio — Digitization & Cataloguing Toolkit",
                "lead": "Research workspace for scholars, curators, and weavers: from source intake to clean vector SVG and 2.5D wool pile synthesis.",
                "modules": [
                    ("Sources", "Intake and triage of books, journals, PDFs, and museum catalogs separated from editing tools."),
                    ("Sheets & Patterns", "Scan-to-grid digitization, natural dye palette mapping, symmetry checks, clean <path> SVG, and 2.5D pile renders."),
                    ("3-Step Carpet Editor", "1) Corner rectification · 2) Field & border bands · 3) Motif detection, 2D lattice repeats, and Kerimov scheme fitting."),
                    ("Dyes & /m Micro-Triage", "Unified historical dye palette, cross-museum duplicate matching, and mobile expert verification."),
                ],
                "cta_open": "Open Studio (studio.carpets.wiki)",
                "cta_req": "Request access",
            },
            "ru": {
                "title": "Carpet Studio — Инструментарий оцифровки и каталогизации",
                "lead": "Рабочая среда для исследователей, музеев и мастеров: от приёма книжных/музейных источников до чистого SVG и 2.5D-ворса.",
                "modules": [
                    ("Источники", "Отдельный раздел приёма и первичной сортировки PDF, журналов, книг и музейных каталогов."),
                    ("Листы и Узоры", "Оцифровка сканов в матрицы узлов, палитра красителей, контроль симметрии, векторный <path> SVG и рендер 2.5D-ворса."),
                    ("3-шаговый редактор ковров", "1) Выпрямление по 4 углам · 2) Границы поля и кайм · 3) Разметка элементов, 2D-решётка повторов и совмещение со схемами Керимова."),
                    ("Красители и /m-разметка", "Единая палитра исторических красителей, поиск музейных двойников и быстрая мобильная проверка."),
                ],
                "cta_open": "Перейти в Студию (studio.carpets.wiki)",
                "cta_req": "Запросить доступ",
            },
        }[lang]
        cards = "".join(f'<div class="card" style="border-top:3px solid var(--text)"><b>{_e(t)}</b><span class="sub">{_e(d)}</span></div>' for t, d in copy["modules"])
        body = f"""
        <h1>{_e(copy["title"])}</h1>
        <p class="lead">{_e(copy["lead"])}</p>
        <div class="grid">{cards}</div>
        <div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:20px">
          <a class="btn" href="https://studio.carpets.wiki/" target="_blank" rel="noopener">{_e(copy["cta_open"])} ↗</a>
          <a class="btn sec" href="{_url(px, lp + "/#access")}">{_e(copy["cta_req"])}</a>
        </div>
        """
        return _render_page(lang, copy["title"], body, "/studio", user, px=px, counts=cnt, hide_sidebar=(_gate_mode() == "invite" and not user))

    @app.get("/studio", response_class=HTMLResponse)
    def studio_az(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _studio_page("az", request, cp_session)

    @app.get("/en/studio", response_class=HTMLResponse)
    def studio_en(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _studio_page("en", request, cp_session)

    @app.get("/ru/studio", response_class=HTMLResponse)
    def studio_ru(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _studio_page("ru", request, cp_session)

    def _search_page(lang: str, q: str, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if _gate_mode() == "invite" and not user:
            return _gate_response(lang, px, "/axtar")
        u = UI[lang]
        lp = _lp(lang)
        res = db.search(q)
        c_html = "".join(
            f'<a class="card" href="{_url(px, lp + "/naxis/" + _e(c["slug"]))}"><b>{_e(c["headword"])}</b>'
            f'<span class="sub">{_e(c["meaning_ru"] if lang == "ru" else c["meaning_en"])}</span></a>'
            for c in res["concepts"]
        )
        r_html = "".join(
            f'<a class="card" href="{_url(px, lp + "/xalca/" + _e(r["slug"]))}"><b>{_e(r[f"title_{lang}"] or r["title_en"])}</b>'
            f'<span class="sub">{_e(r["institution"])}</span></a>'
            for r in res["carpets"]
        )
        s_html = "".join(
            f'<a class="card" href="{_url(px, lp + "/mekteb/" + _e(s["slug"]))}"><b>{_e(_loc_json(s["names_json"], lang))}</b></a>'
            for s in res["schools"]
        )
        empty = f'<p>{_e(u["no_results"])}</p>' if not (c_html or r_html or s_html) else ""
        body = f"""
        <h1>{_e(u["search_btn"])}: {_e(q)}</h1>
        <form class="searchbar" action="{_url(px, lp + "/axtar")}" method="get">
          <input name="q" value="{_e(q)}" placeholder="{_e(u["search_ph"])}">
          <button class="btn" type="submit">{_e(u["search_btn"])}</button>
        </form>
        {empty}
        {"<h2>" + _e(u["nav_patterns"]) + "</h2><div class='grid'>" + c_html + "</div>" if c_html else ""}
        {"<h2>" + _e(u["nav_carpets"]) + "</h2><div class='grid'>" + r_html + "</div>" if r_html else ""}
        {"<h2>" + _e(u["nav_schools"]) + "</h2><div class='grid'>" + s_html + "</div>" if s_html else ""}
        """
        return _render_page(lang, f"{u['search_btn']}: {q}", body, f"/axtar?q={quote_plus(q)}", user, noindex=True, px=px, counts=db.counts())

    @app.get("/axtar", response_class=HTMLResponse)
    def search_az(request: Request, q: str = Query(""), cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _search_page("az", q, request, cp_session)

    @app.get("/en/axtar", response_class=HTMLResponse)
    def search_en(request: Request, q: str = Query(""), cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _search_page("en", q, request, cp_session)

    @app.get("/ru/axtar", response_class=HTMLResponse)
    def search_ru(request: Request, q: str = Query(""), cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        return _search_page("ru", q, request, cp_session)

    # ---------- Concepts / Patterns (/naxis/) ----------

    def _concept_list(lang: str, page: int, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if _gate_mode() == "invite" and not user:
            return _gate_response(lang, px, "/naxis/")
        u = UI[lang]
        lp = _lp(lang)
        items = db.list_concepts(limit=60, offset=max(0, page) * 60)
        cards = "".join(
            f'<a class="card" href="{_url(px, lp + "/naxis/" + _e(c["slug"]))}"><b>{_e(c["headword"])}</b>'
            f'<span class="tag">{_e(c["ctype"])}</span>'
            f'<span class="sub">{_e(c["meaning_ru"] if lang == "ru" else c["meaning_en"])}</span></a>'
            for c in items
        )
        pager = f'<p style="margin-top:18px"><a class="pill" href="{_url(px, lp + "/naxis/?p=" + str(page + 1))}">Next →</a></p>'
        return _render_page(lang, u["nav_patterns"], f"<h1>{_e(u['nav_patterns'])}</h1><div class='grid'>{cards}</div>{pager}", "/naxis/", user, px=px, counts=db.counts(), active_nav="naxis")

    def _concept_detail(lang: str, slug: str, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if _gate_mode() == "invite" and not user:
            return _gate_response(lang, px, f"/naxis/{slug}")
        c = db.get_concept(slug)
        if not c:
            raise HTTPException(status_code=404, detail="Concept not found")
        u = UI[lang]
        lp = _lp(lang)
        sc_names = _school_name_map(lang)
        names = json.loads(c["names_json"] or "[]")
        atts = json.loads(c["attestations_json"] or "[]")
        roles = list((json.loads(c["roles_json"] or "{}")).keys())
        schools_raw = list((json.loads(c["schools_json"] or "{}")).keys())
        pub_schemes = [s for s in (c.get("schemes") or []) if s["publishable_svg"]]
        rel_carpets = db.list_related_carpets_for_concept(c, limit=8)

        names_tags = "".join(f'<span class="tag">{_e(n.get("lang"))}: {_e(n.get("v"))}</span>' for n in names[:12])
        school_links = "".join(
            f'<a class="tag" href="{_url(px, lp + "/mekteb/" + _e(db.normalize_school_slug(sc)))}">'
            f'{_e(sc_names.get(db.normalize_school_slug(sc), sc))}</a>'
            for sc in schools_raw
        )
        role_tags = "".join(f'<span class="tag">{_e(r)}</span>' for r in roles)

        first_svg = pub_schemes[0] if pub_schemes else None
        if first_svg:
            fid0 = _e(first_svg["id"])
            svg_u = _url(px, f"/sxem/{fid0}.svg")
            wool_btns = {
                "az": [("svg", "Sxem"), ("guba_indigo", "Quba"), ("karabakh", "Qarabağ"), ("gazakh_madder", "Qazax"), ("shirvan_ivory", "Şirvan"), ("tabriz_silk", "Təbriz")],
                "en": [("svg", "Chart"), ("guba_indigo", "Guba"), ("karabakh", "Karabakh"), ("gazakh_madder", "Gazakh"), ("shirvan_ivory", "Shirvan"), ("tabriz_silk", "Tabriz")],
                "ru": [("svg", "Схема"), ("guba_indigo", "Губа"), ("karabakh", "Карабах"), ("gazakh_madder", "Газах"), ("shirvan_ivory", "Ширван"), ("tabriz_silk", "Тебриз")],
            }[lang]
            sw_html = "".join(
                f'<button type="button" class="tag" style="cursor:pointer;border:1px solid var(--bd)" onclick="document.getElementById(\'ibMainImg\').src=\'{svg_u if k == "svg" else _url(px, f"/sxem/{fid0}/wool.png?palette=" + k)}\'">{_e(lbl)}</button>'
                for k, lbl in wool_btns
            )
            ib_img = (
                f'<div class="ib-img"><img id="ibMainImg" class="scheme-img" src="{svg_u}" alt="{_e(c["headword"])}">'
                f'<div style="display:flex;flex-wrap:wrap;gap:4px;justify-content:center;margin-top:8px">{sw_html}</div></div>'
            )
        else:
            ib_img = ""
        infobox = f"""
        <aside class="infobox">
          <div class="ib-title">{_e(c["headword"])}</div>
          {ib_img}
          <table>
            <tr><th>Type</th><td>{_e(c["ctype"])}</td></tr>
            <tr><th>{_e(u["nav_schools"])}</th><td>{school_links or "—"}</td></tr>
            <tr><th>Roles</th><td>{role_tags or "—"}</td></tr>
            <tr><th>{_e(u["stats_schemes"])}</th><td>{len(pub_schemes)}</td></tr>
          </table>
        </aside>
        """

        sch_html = "".join(
            f'<div class="card"><img class="scheme-img" src="{_url(px, "/sxem/" + _e(s["id"]) + ".svg")}" alt="{_e(s["az_name"] or s["id"])}" loading="lazy">'
            f'<b>{_e(s["az_name"] or s["ru_name"] or s["id"])}</b>'
            f'<span class="sub">{s["w"]}×{s["h"]} · <a href="{_url(px, "/sxem/" + _e(s["id"]) + ".svg")}">SVG</a> · <a href="{_url(px, "/sxem/" + _e(s["id"]) + ".json")}">JSON</a> · <a href="{_url(px, "/sxem/" + _e(s["id"]) + "/wool.png")}">Wool</a></span></div>'
            for s in pub_schemes
        )
        rc_html = "".join(
            f'<a class="card" href="{_url(px, lp + "/xalca/" + _e(r["slug"]))}">'
            + (f'<img src="{_e(r["img"])}" loading="lazy" alt="">' if r["img"] else "") +
            f'<b>{_e(r[f"title_{lang}"] or r["title_en"])}</b>'
            f'<span class="sub">{_e(r["institution"])}</span></a>'
            for r in rel_carpets
        )
        att_html = "".join(
            f'<div style="border-top:1px solid var(--line);padding:8px 0">'
            f'<a href="{_url(px, lp + "/menbe/" + _e(a.get("source_id")))}"><b>{_e(a.get("source_id"))}</b></a> — {_e(a.get("where"))}'
            f'{"<blockquote>" + _e(a["quote"]) + "</blockquote>" if a.get("quote") else ""}</div>'
            for a in atts[:20]
        )
        ugc_form = _ugc_block(lang, lp, px, user, "concept", c["id"], ["meaning_en", "meaning_ru", "attribution"])
        body = f"""
        <h1>{_e(c["headword"])}</h1>
        <p class="sub">{_e(c["meaning_ru"] if lang == "ru" else c["meaning_en"])}</p>
        <div class="article-wrap">
          <div class="article-body">
            <div>{names_tags}</div>
            <div style="margin-top:8px">{school_links} {role_tags}</div>
            {"<h2>" + _e(u["schemes_title"]) + "</h2><div class='grid'>" + sch_html + "</div>" if sch_html else ""}
            {"<h2>" + _e(u["related_carpets"]) + "</h2><div class='grid'>" + rc_html + "</div>" if rc_html else ""}
            <h2>{_e(u["attest_title"])}</h2>
            <div>{att_html or "—"}</div>
            {ugc_form}
          </div>
          {infobox}
        </div>
        """
        return _render_page(
            lang,
            c["headword"],
            body,
            f"/naxis/{c['slug']}",
            user,
            jsonld={"@context": "https://schema.org", "@type": "DefinedTerm", "name": c["headword"]},
            px=px,
            counts=db.counts(),
            active_nav="naxis",
        )

    for _l in ("az", "en", "ru"):
        _lpfx = _lp(_l)

        def _mk_clist(_lg: str = _l):
            def _h(request: Request, p: int = 0, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
                return _concept_list(_lg, p, request, cp_session)
            return _h

        def _mk_cdetail(_lg: str = _l):
            def _h(slug: str, request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
                return _concept_detail(_lg, slug, request, cp_session)
            return _h

        app.add_api_route(f"{_lpfx}/naxis/", _mk_clist(), methods=["GET"], response_class=HTMLResponse)
        app.add_api_route(f"{_lpfx}/naxis/{{slug}}", _mk_cdetail(), methods=["GET"], response_class=HTMLResponse)

    # ---------- Carpets (/xalca/) ----------

    def _carpet_list(lang: str, page: int, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if _gate_mode() == "invite" and not user:
            return _gate_response(lang, px, "/xalca/")
        u = UI[lang]
        lp = _lp(lang)
        items = db.list_carpets(limit=48, offset=max(0, page) * 48)
        cards = "".join(
            f'<a class="card" href="{_url(px, lp + "/xalca/" + _e(r["slug"]))}">'
            + (f'<img src="{_e(r["img"])}" loading="lazy" alt="">' if r["img"] else "") +
            f'<b>{_e(r[f"title_{lang}"] or r["title_en"])}</b>'
            f'<span class="sub">{_e(r["institution"])} · {_e(r["date_label"])}</span></a>'
            for r in items
        )
        pager = f'<p style="margin-top:18px"><a class="pill" href="{_url(px, lp + "/xalca/?p=" + str(page + 1))}">Next →</a></p>'
        return _render_page(lang, u["nav_carpets"], f"<h1>{_e(u['nav_carpets'])}</h1><div class='grid'>{cards}</div>{pager}", "/xalca/", user, px=px, counts=db.counts(), active_nav="xalca")

    def _carpet_detail(lang: str, slug: str, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if _gate_mode() == "invite" and not user:
            return _gate_response(lang, px, f"/xalca/{slug}")
        r = db.get_carpet(slug)
        if not r:
            raise HTTPException(status_code=404, detail="Carpet not found")
        u = UI[lang]
        lp = _lp(lang)
        sc_names = _school_name_map(lang)
        title = r.get(f"title_{lang}") or r["title_en"]
        attrs = json.loads(r["attrs_json"] or "[]")
        is_pub = r["status"] == "published"
        preview_url, translations = preview.get(r["id"], (None, {}))
        draft = ""
        if r["status"] == "review" and preview_url == r["url"] and lang in translations:
            draft = f'<p class="showcase-draft">{_e(translations[lang])}</p>'
        review_banner = f'<div class="review">{_e(u["review_note"])}</div>' if not is_pub else ""

        norm_school = db.normalize_school_slug(r["school_slug"] or "")
        school_link = (
            f'<a class="tag" href="{_url(px, lp + "/mekteb/" + _e(norm_school))}">{_e(sc_names.get(norm_school, norm_school))}</a>'
            if norm_school else "—"
        )
        rel_concepts = db.list_related_concepts_for_carpet(r, limit=14)
        rel_concepts_html = "".join(
            f'<a class="tag" href="{_url(px, lp + "/naxis/" + _e(c["slug"]))}">{_e(c["headword"])}</a>'
            for c in rel_concepts
        )
        peer_carpets = [x for x in (db.list_carpets_for_school(norm_school, limit=7) if norm_school else []) if x["id"] != r["id"]][:6]
        peer_html = "".join(
            f'<a class="card" href="{_url(px, lp + "/xalca/" + _e(x["slug"]))}">'
            + (f'<img src="{_e(x["img"])}" loading="lazy" alt="">' if x["img"] else "") +
            f'<b>{_e(x[f"title_{lang}"] or x["title_en"])}</b></a>'
            for x in peer_carpets
        )

        attr_rows = "".join(
            f'<div style="border-top:1px solid var(--line);padding:8px 0">'
            f'<b>{_e(a.get("author"))}</b> (<a href="{_url(px, lp + "/menbe/" + _e(a.get("source_id")))}">{_e(a.get("source_id"))}</a>) · <span class="tag">{_e(a.get("status"))}</span>'
            + (f'<div><a href="{_e(a["source_url"])}" target="_blank" rel="noopener">{_e(a["source_url"])}</a></div>' if a.get("source_url") else "")
            + f'</div>'
            for a in attrs
        )
        ib_img = f'<div class="ib-img"><img src="{_e(r["img"])}" alt="{_e(title)}"></div>' if r["img"] else ""
        infobox = f"""
        <aside class="infobox">
          <div class="ib-title">{_e(u["infobox_title"])}</div>
          {ib_img}
          <table>
            <tr><th>{_e(u["nav_schools"])}</th><td>{school_link}</td></tr>
            <tr><th>Institution</th><td>{_e(r["institution"] or "—")}</td></tr>
            <tr><th>Date</th><td>{_e(r["date_label"] or "—")}</td></tr>
            <tr><th>Inv</th><td>{_e(r["inv"] or "—")}</td></tr>
            <tr><th>Dimensions</th><td>{_e(r["dims"] or "—")}</td></tr>
            <tr><th>License</th><td>{_e(r["license"] or "—")}</td></tr>
          </table>
        </aside>
        """
        ugc_form = _ugc_block(lang, lp, px, user, "carpet", r["id"], ["title_az", "title_en", "title_ru", "attribution"])
        body = f"""
        {review_banner}
        <h1>{_e(title)}</h1>
        {draft}
        <p class="sub">{_e(r["institution"])} · {_e(r["date_label"])} · {school_link}</p>
        <div class="article-wrap">
          <div class="article-body">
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
            {"<h2>" + _e(u["related_patterns"]) + "</h2><div>" + rel_concepts_html + "</div>" if rel_concepts_html else ""}
            {"<h2>" + _e(u["school_carpets"]) + "</h2><div class='grid'>" + peer_html + "</div>" if peer_html else ""}
            {ugc_form}
          </div>
          {infobox}
        </div>
        """
        return _render_page(
            lang,
            title,
            body,
            f"/xalca/{r['slug']}",
            user,
            noindex=(not is_pub),
            jsonld={"@context": "https://schema.org", "@type": "VisualArtwork", "name": title},
            px=px,
            counts=db.counts(),
            active_nav="xalca",
        )

    for _l in ("az", "en", "ru"):
        _lpfx = _lp(_l)

        def _mk_rlist(_lg: str = _l):
            def _h(request: Request, p: int = 0, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
                return _carpet_list(_lg, p, request, cp_session)
            return _h

        def _mk_rdetail(_lg: str = _l):
            def _h(slug: str, request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
                return _carpet_detail(_lg, slug, request, cp_session)
            return _h

        app.add_api_route(f"{_lpfx}/xalca/", _mk_rlist(), methods=["GET"], response_class=HTMLResponse)
        app.add_api_route(f"{_lpfx}/xalca/{{slug}}", _mk_rdetail(), methods=["GET"], response_class=HTMLResponse)

    # ---------- Schools (/mekteb/) & Sources (/menbe/) ----------

    def _school_list(lang: str, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if _gate_mode() == "invite" and not user:
            return _gate_response(lang, px, "/mekteb/")
        u = UI[lang]
        lp = _lp(lang)
        items = db.list_schools()
        sc_counts = db.get_school_counts()
        cards = "".join(
            f'<a class="card" href="{_url(px, lp + "/mekteb/" + _e(s["slug"]))}"><b>{_e(_loc_json(s["names_json"], lang))}</b>'
            f'<span class="tag">{sc_counts.get(s["slug"], {}).get("carpets", 0)} {_e(u["nav_carpets"].lower())} · '
            f'{sc_counts.get(s["slug"], {}).get("concepts", 0)} {_e(u["nav_patterns"].lower())}</span>'
            f'<span class="sub">{_e(_loc_json(s["desc_json"], lang)[:140])}</span></a>'
            for s in items
        )
        return _render_page(lang, u["nav_schools"], f"<h1>{_e(u['nav_schools'])}</h1><div class='grid'>{cards}</div>", "/mekteb/", user, px=px, counts=db.counts(), active_nav="mekteb")

    def _school_detail(lang: str, slug: str, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if _gate_mode() == "invite" and not user:
            return _gate_response(lang, px, f"/mekteb/{slug}")
        s = db.get_school(slug)
        if not s:
            raise HTTPException(status_code=404, detail="School not found")
        u = UI[lang]
        lp = _lp(lang)
        name = _loc_json(s["names_json"], lang)
        desc = _loc_json(s["desc_json"], lang)
        all_schools = db.list_schools()
        sc_names = {x["slug"]: (_loc_json(x["names_json"], lang) or x["slug"]) for x in all_schools}
        parent_slug = db.normalize_school_slug(s.get("parent_id") or "")
        parent_html = (
            f'<a class="tag" href="{_url(px, lp + "/mekteb/" + _e(parent_slug))}">{_e(sc_names.get(parent_slug, parent_slug))}</a>'
            if parent_slug and parent_slug in sc_names else "—"
        )
        children = [x for x in all_schools if db.normalize_school_slug(x.get("parent_id") or "") == s["slug"]]
        children_html = "".join(
            f'<a class="tag" href="{_url(px, lp + "/mekteb/" + _e(ch["slug"]))}">{_e(_loc_json(ch["names_json"], lang))}</a>'
            for ch in children
        )
        carpets = db.list_carpets_for_school(s["slug"], limit=24)
        concepts = db.list_concepts_for_school(s["slug"], limit=40)

        c_html = "".join(
            f'<a class="card" href="{_url(px, lp + "/xalca/" + _e(r["slug"]))}">'
            + (f'<img src="{_e(r["img"])}" loading="lazy" alt="">' if r["img"] else "") +
            f'<b>{_e(r[f"title_{lang}"] or r["title_en"])}</b>'
            f'<span class="sub">{_e(r["institution"])} · {_e(r["date_label"])}</span></a>'
            for r in carpets
        )
        p_html = "".join(
            f'<a class="tag" href="{_url(px, lp + "/naxis/" + _e(c["slug"]))}">{_e(c["headword"])}</a>'
            for c in concepts
        )
        infobox = f"""
        <aside class="infobox">
          <div class="ib-title">{_e(name)}</div>
          <table>
            <tr><th>{_e(u["parent_school"])}</th><td>{parent_html}</td></tr>
            {"<tr><th>" + _e(u["sub_schools"]) + "</th><td>" + children_html + "</td></tr>" if children_html else ""}
            <tr><th>{_e(u["nav_carpets"])}</th><td>{len(carpets)}</td></tr>
            <tr><th>{_e(u["nav_patterns"])}</th><td>{len(concepts)}</td></tr>
          </table>
        </aside>
        """
        body = f"""
        <h1>{_e(name)}</h1>
        <div class="article-wrap">
          <div class="article-body">
            <p>{_e(desc)}</p>
            {"<h2>" + _e(u["school_patterns"]) + "</h2><div>" + p_html + "</div>" if p_html else ""}
            {"<h2>" + _e(u["school_carpets"]) + "</h2><div class='grid'>" + c_html + "</div>" if c_html else ""}
          </div>
          {infobox}
        </div>
        """
        return _render_page(lang, name, body, f"/mekteb/{s['slug']}", user, px=px, counts=db.counts(), active_nav="mekteb")

    def _source_list(lang: str, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if _gate_mode() == "invite" and not user:
            return _gate_response(lang, px, "/menbe/")
        u = UI[lang]
        lp = _lp(lang)
        items = db.list_sources()
        cards = "".join(
            f'<a class="card" href="{_url(px, lp + "/menbe/" + _e(s["slug"]))}"><b>{_e(_loc_json(s["title_json"], lang) or s["id"])}</b>'
            f'<span class="sub">{_e(s["author"])} ({_e(s["year"] or "")})</span></a>'
            for s in items
        )
        return _render_page(lang, u["nav_sources"], f"<h1>{_e(u['nav_sources'])}</h1><div class='grid'>{cards}</div>", "/menbe/", user, px=px, counts=db.counts(), active_nav="menbe")

    def _source_detail(lang: str, slug: str, request: Request, cp_session: Optional[str]) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if _gate_mode() == "invite" and not user:
            return _gate_response(lang, px, f"/menbe/{slug}")
        s = db.get_source(slug)
        if not s:
            raise HTTPException(status_code=404, detail="Source not found")
        u = UI[lang]
        lp = _lp(lang)
        title = _loc_json(s["title_json"], lang) or s["id"]
        links = db.get_source_links(s["id"], limit=24)
        c_tags = "".join(
            f'<a class="tag" href="{_url(px, lp + "/naxis/" + _e(c["slug"]))}">{_e(c["headword"])}</a>'
            for c in links["concepts"]
        )
        r_cards = "".join(
            f'<a class="card" href="{_url(px, lp + "/xalca/" + _e(r["slug"]))}">'
            + (f'<img src="{_e(r["img"])}" loading="lazy" alt="">' if r["img"] else "") +
            f'<b>{_e(r[f"title_{lang}"] or r["title_en"])}</b></a>'
            for r in links["carpets"]
        )
        s_cards = "".join(
            f'<div class="card"><img class="scheme-img" src="{_url(px, "/sxem/" + _e(sc["id"]) + ".svg")}" loading="lazy" alt="">'
            f'<b>{_e(sc["az_name"] or sc["ru_name"] or sc["id"])}</b></div>'
            for sc in links["schemes"]
        )
        body = f"""
        <h1>{_e(title)}</h1>
        <dl>
          <dt>ID</dt><dd>{_e(s['id'])}</dd>
          <dt>Author</dt><dd>{_e(s['author'])}</dd>
          <dt>Year</dt><dd>{_e(s['year'] or '—')}</dd>
          <dt>Type</dt><dd>{_e(s['source_type'])}</dd>
          {"<dt>URL</dt><dd><a href='" + _e(s['url']) + "' target='_blank' rel='noopener'>" + _e(s['url']) + "</a></dd>" if s.get("url") else ""}
        </dl>
        {"<h2>" + _e(u["nav_patterns"]) + "</h2><div>" + c_tags + "</div>" if c_tags else ""}
        {"<h2>" + _e(u["nav_carpets"]) + "</h2><div class='grid'>" + r_cards + "</div>" if r_cards else ""}
        {"<h2>" + _e(u["schemes_title"]) + "</h2><div class='grid'>" + s_cards + "</div>" if s_cards else ""}
        """
        return _render_page(lang, title, body, f"/menbe/{s['slug']}", user, px=px, counts=db.counts(), active_nav="menbe")

    for _l in ("az", "en", "ru"):
        _lpfx = _lp(_l)

        def _mk_slist(_lg: str = _l):
            def _h(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
                return _school_list(_lg, request, cp_session)
            return _h

        def _mk_sdetail(_lg: str = _l):
            def _h(slug: str, request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
                return _school_detail(_lg, slug, request, cp_session)
            return _h

        def _mk_srclist(_lg: str = _l):
            def _h(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
                return _source_list(_lg, request, cp_session)
            return _h

        def _mk_srcdetail(_lg: str = _l):
            def _h(slug: str, request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
                return _source_detail(_lg, slug, request, cp_session)
            return _h

        app.add_api_route(f"{_lpfx}/mekteb/", _mk_slist(), methods=["GET"], response_class=HTMLResponse)
        app.add_api_route(f"{_lpfx}/mekteb/{{slug}}", _mk_sdetail(), methods=["GET"], response_class=HTMLResponse)
        app.add_api_route(f"{_lpfx}/menbe/", _mk_srclist(), methods=["GET"], response_class=HTMLResponse)
        app.add_api_route(f"{_lpfx}/menbe/{{slug}}", _mk_srcdetail(), methods=["GET"], response_class=HTMLResponse)

    # ---------- Auth, Invite Requests, Profile & UGC Premoderation ----------

    def _ugc_block(lang: str, lp: str, px: str, user: Optional[Dict[str, Any]], etype: str, eid: str, fields: List[str]) -> str:
        u = UI[lang]
        if not user:
            return f'<p style="margin-top:20px"><a href="{_url(px, lp + "/login")}">{_e(u["login_req"])}</a></p>'
        opts = "".join(f'<option value="{_e(f)}">{_e(f)}</option>' for f in fields)
        return f"""
        <form class="box" method="post" action="{_url(px, "/api/favorites/toggle")}">
          <input type="hidden" name="entity_type" value="{_e(etype)}">
          <input type="hidden" name="entity_id" value="{_e(eid)}">
          <input type="hidden" name="next" value="{_url(px, lp + "/" + ("naxis" if etype == "concept" else "xalca") + "/" + _e(eid))}">
          <button class="btn sec" type="submit">{_e(u["fav_btn"])}</button>
        </form>
        <form class="box" method="post" action="{_url(px, "/api/proposals")}">
          <h3>{_e(u["suggest_title"])}</h3>
          <input type="hidden" name="entity_type" value="{_e(etype)}">
          <input type="hidden" name="entity_id" value="{_e(eid)}">
          <label>{_e(u["suggest_field"])}<select name="field">{opts}</select></label>
          <label>{_e(u["suggest_val"])}<textarea name="proposed_value" rows="2" required></textarea></label>
          <label>{_e(u["suggest_src"])}<input name="source_ref" required></label>
          <button class="btn" type="submit">{_e(u["suggest_btn"])}</button>
        </form>
        """

    @app.get("/invite-request", response_class=HTMLResponse)
    @app.get("/en/invite-request", response_class=HTMLResponse)
    @app.get("/ru/invite-request", response_class=HTMLResponse)
    def invite_request_page(request: Request, ok: int = 0, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        px = _req_prefix(request)
        lang = "en" if request.url.path.startswith("/en") else ("ru" if request.url.path.startswith("/ru") else "az")
        u = UI[lang]
        ok_banner = f'<div class="notice-ok">{_e(u["invite_ok"])}</div>' if ok else ""
        body = f"""
        <h1>{_e(u["invite_title"])}</h1>
        {ok_banner}
        {_invite_form_html(lang, px)}
        """
        return _render_page(lang, u["invite_title"], body, "/invite-request", _current_user(cp_session), noindex=True, px=px, counts=db.counts(), hide_sidebar=(_gate_mode() == "invite"))

    @app.post("/invite-request")
    def invite_request_post(
        request: Request,
        name: str = Form(...),
        email: str = Form(...),
        affiliation: str = Form(""),
        occupation: str = Form(""),
        contact: str = Form(""),
        sections: List[str] = Form(default=[]),
        note: str = Form(""),
        lang: str = Form("az"),
    ) -> RedirectResponse:
        px = _req_prefix(request)
        if lang not in ("az", "en", "ru"):
            lang = "az"
        affil_full = " | ".join(p for p in (occupation.strip(), affiliation.strip()) if p)
        meta_parts = []
        if contact.strip():
            meta_parts.append(f"Contacts: {contact.strip()}")
        if sections:
            meta_parts.append(f"Sections: {', '.join(sections)}")
        if note.strip():
            meta_parts.append(note.strip())
        note_full = "\n".join(meta_parts)
        try:
            db.create_invite_request(name, email, affil_full, note_full)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return RedirectResponse(_url(px, _lp(lang) + "/invite-request?ok=1"), status_code=303)

    @app.get("/register", response_class=HTMLResponse)
    @app.get("/en/register", response_class=HTMLResponse)
    @app.get("/ru/register", response_class=HTMLResponse)
    def register_page(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        px = _req_prefix(request)
        lang = "en" if request.url.path.startswith("/en") else ("ru" if request.url.path.startswith("/ru") else "az")
        u = UI[lang]
        invite_field = (
            f'<label>{_e(u["invite_code_lbl"])}<input name="invite_code" required placeholder="CP-XXXXXX"></label>'
            if _gate_mode() == "invite"
            else f'<label>{_e(u["invite_code_lbl"])} (optional)<input name="invite_code" placeholder="CP-XXXXXX"></label>'
        )
        body = f"""
        <h1>{_e(u["nav_register"])}</h1>
        <form class="box" method="post" action="{_url(px, "/register")}">
          <label>Email<input type="email" name="email" required></label>
          <label>Username<input name="username" required minlength="2"></label>
          <label>Password<input type="password" name="password" required minlength="6"></label>
          {invite_field}
          <button class="btn" type="submit">{_e(u["nav_register"])}</button>
        </form>
        """
        return _render_page(lang, u["nav_register"], body, "/register", _current_user(cp_session), noindex=True, px=px, counts=db.counts(), hide_sidebar=(_gate_mode() == "invite"))

    @app.post("/register")
    def register_post(
        request: Request,
        email: str = Form(...),
        username: str = Form(...),
        password: str = Form(...),
        invite_code: str = Form(""),
    ) -> RedirectResponse:
        px = _req_prefix(request)
        if _gate_mode() == "invite" and not db.verify_invite_code(invite_code):
            raise HTTPException(status_code=403, detail="Valid invite code required")
        try:
            u = db.create_user(email, username, password, role="user")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        tok = db.create_session(u["id"])
        resp = RedirectResponse(_url(px, "/profile"), status_code=303)
        resp.set_cookie(COOKIE_NAME, tok, httponly=True, samesite="lax")
        return resp

    @app.get("/login", response_class=HTMLResponse)
    @app.get("/en/login", response_class=HTMLResponse)
    @app.get("/ru/login", response_class=HTMLResponse)
    def login_page(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        px = _req_prefix(request)
        lang = "en" if request.url.path.startswith("/en") else ("ru" if request.url.path.startswith("/ru") else "az")
        u = UI[lang]
        lp = _lp(lang)
        body = f"""
        <h1>{_e(u["nav_login"])}</h1>
        <div class="gate-grid">
          <form class="box" method="post" action="{_url(px, "/login")}">
            <label>Email / Username<input name="login" required></label>
            <label>Password<input type="password" name="password" required></label>
            <button class="btn" type="submit">{_e(u["nav_login"])}</button>
            <p class="sub" style="margin:4px 0 0"><a href="{_url(px, lp + "/register")}">{_e(u["nav_register"])}</a></p>
          </form>
          <form class="box" method="post" action="{_url(px, "/invite-request")}">
            <h3>{_e(u["invite_title"])}</h3>
            <input type="hidden" name="lang" value="{lang}">
            <label>{_e(u["invite_name"])}<input name="name" required minlength="2"></label>
            <label>{_e(u["invite_email"])}<input type="email" name="email" required></label>
            <label>{_e(u["invite_affil"])}<input name="affiliation"></label>
            <button class="btn sec" type="submit">{_e(u["invite_btn"])}</button>
          </form>
        </div>
        """
        return _render_page(lang, u["nav_login"], body, "/login", _current_user(cp_session), noindex=True, px=px, counts=db.counts(), hide_sidebar=(_gate_mode() == "invite"))

    @app.post("/login")
    def login_post(request: Request, login: str = Form(...), password: str = Form(...)) -> RedirectResponse:
        px = _req_prefix(request)
        u = db.authenticate(login, password)
        if not u:
            raise HTTPException(status_code=401, detail="Invalid credentials")
        tok = db.create_session(u["id"])
        resp = RedirectResponse(_url(px, "/profile"), status_code=303)
        resp.set_cookie(COOKIE_NAME, tok, httponly=True, samesite="lax")
        return resp

    @app.post("/logout")
    def logout_post(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> RedirectResponse:
        px = _req_prefix(request)
        if cp_session:
            db.delete_session(cp_session)
        resp = RedirectResponse(_url(px, "/"), status_code=303)
        resp.delete_cookie(COOKIE_NAME)
        return resp

    @app.get("/profile", response_class=HTMLResponse)
    @app.get("/en/profile", response_class=HTMLResponse)
    @app.get("/ru/profile", response_class=HTMLResponse)
    def profile_page(request: Request, cp_session: Optional[str] = Cookie(default=None)) -> HTMLResponse:
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if not user:
            return RedirectResponse(_url(px, "/login"), status_code=303)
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
        <form method="post" action="{_url(px, "/logout")}"><button class="btn sec" type="submit">Logout</button></form>
        <h2>Favorites</h2><ul>{fav_html or "<li>—</li>"}</ul>
        <h2>My proposals</h2><ul>{prop_html or "<li>—</li>"}</ul>
        """
        return _render_page(lang, UI[lang]["nav_profile"], body, "/profile", user, noindex=True, px=px, counts=db.counts())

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
        px = _req_prefix(request)
        user = _current_user(cp_session)
        if not user or user.get("role") not in ("editor", "admin"):
            raise HTTPException(status_code=403, detail="Editor role required")
        lang = "en" if request.url.path.startswith("/en") else ("ru" if request.url.path.startswith("/ru") else "az")
        pending = db.list_proposals(status="pending")
        invites = db.list_invite_requests(status="pending")
        rows = "".join(
            f'<div class="card"><b>#{p["id"]} · {_e(p["entity_type"])}/{_e(p["entity_id"])}.{_e(p["field"])}</b>'
            f'<div>{_e(p["proposed_value"])}</div>'
            f'<div class="sub">Source: {_e(p["source_ref"])} · By: {_e(p["author_name"])}</div>'
            f'<form method="post" action="{_url(px, "/api/moderation/" + str(p["id"]) + "/decide")}" style="display:flex;gap:8px">'
            f'<button class="btn" name="decision" value="approved" type="submit">Approve</button>'
            f'<button class="btn sec" name="decision" value="rejected" type="submit">Reject</button>'
            f'</form></div>'
            for p in pending
        )
        inv_rows = "".join(
            f'<div class="card"><b>#{inv["id"]} · {_e(inv["name"])}</b>'
            f'<div class="sub">{_e(inv["email"])} · {_e(inv["affiliation"])}</div>'
            f'<div>{_e(inv["note"])}</div>'
            f'<form method="post" action="{_url(px, "/api/moderation/invites/" + str(inv["id"]) + "/decide")}" style="display:flex;gap:8px">'
            f'<button class="btn" name="decision" value="approved" type="submit">Approve</button>'
            f'<button class="btn sec" name="decision" value="rejected" type="submit">Reject</button>'
            f'</form></div>'
            for inv in invites
        )
        body = f"""
        <h1>{_e(UI[lang]['nav_mod'])}</h1>
        <h2>Proposals</h2>
        <div class="grid">{rows or '<p>No pending proposals.</p>'}</div>
        <h2>Invite requests</h2>
        <div class="grid">{inv_rows or '<p>No pending invite requests.</p>'}</div>
        """
        return _render_page(lang, UI[lang]["nav_mod"], body, "/moderation", user, noindex=True, px=px, counts=db.counts())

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

    @app.post("/api/moderation/invites/{iid}/decide")
    def api_decide_invite(
        iid: int,
        decision: str = Form(...),
        cp_session: Optional[str] = Cookie(default=None),
    ) -> JSONResponse:
        user = _current_user(cp_session)
        if not user or user.get("role") not in ("editor", "admin"):
            raise HTTPException(status_code=403, detail="Editor role required")
        code = db.decide_invite_request(iid, user["id"], decision)
        if code is None:
            raise HTTPException(status_code=404, detail="Invite request not found or already decided")
        return JSONResponse({"ok": True, "id": iid, "decision": decision, "invite_code": code})

    from . import carpetpedia_extensions as _ce
    _ce.install_carpetpedia_extensions(app, db=db)

    return app


app = create_carpetpedia_app(os.environ.get("CARPETPEDIA_DB_PATH") or DEFAULT_DB_PATH)
