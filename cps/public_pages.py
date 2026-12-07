"""Public Carpetpedia entity pages: carpets, patterns, schools, sources in az / en / ru (`T-010`).

Server-side rendering (FastAPI router) and static export (SSG) from the same functions:

    URL (az default)        en                       ru
    /xalca/{slug}           /en/xalca/{slug}         /ru/xalca/{slug}
    /naxis/{slug}           /en/naxis/{slug}         /ru/naxis/{slug}
    /mekteb/{slug}          /en/mekteb/{slug}        /ru/mekteb/{slug}
    /menbe/{slug}           /en/menbe/{slug}         /ru/menbe/{slug}
    + list pages /xalca/, /naxis/, /mekteb/, /menbe/ and /naxis/{slug}.svg|.json

Every entity page has hreflang (az, en, ru, x-default), canonical, OpenGraph, JSON-LD and two
separate blocks: «Physical object» and «Sources & attributions».

Honesty rules: a page that an editor has not approved (carpet `status != published`, motif
without verified attributions) gets `noindex` and a visible «under review» note; motifs in
`publication_blocked` are not served at all. UI words come from `i18n/{lang}.json`.

Static export:  python3 -m cps.public_pages build <out_dir>
"""
from __future__ import annotations

import html
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.i18n import DEFAULT_LANG, SUPPORTED_LANGS, lang_prefix, t  # noqa: E402

BASE_URL = "https://carpets.wiki"
SHOWCASE_PATH = REPO_ROOT / "data" / "showcase_30.json"
SCHOOLS_PATH = REPO_ROOT / "data" / "schools_catalog.json"
SOURCES_PATH = REPO_ROOT / "data" / "sources.json"

SECTIONS = {"carpet": "xalca", "motif": "naxis", "school": "mekteb", "source": "menbe"}
LIST_TITLE = {"carpet": "page.all_carpets", "motif": "page.all_patterns", "school": "page.all_schools", "source": "page.all_sources"}

_CSS = """
:root{--sans:'Noto Sans','DejaVu Sans',system-ui,sans-serif;--serif:'Noto Serif','DejaVu Serif',serif;
--bg:#fff;--alt:#f8f9fa;--text:#141414;--soft:#54595d;--line:#c8ccd1;--warn:#fff4d6;--warnline:#e0b84d}
*{box-sizing:border-box}
.skip{position:absolute;left:-9999px;top:0;background:#fff;color:#141414;padding:8px 12px;border:2px solid #0645ad;z-index:10}
.skip:focus{left:8px;top:8px}
a:focus-visible{outline:3px solid #0645ad;outline-offset:2px}
body{margin:0;font-family:var(--sans);color:var(--text);background:var(--bg);line-height:1.6}
header{display:flex;flex-wrap:wrap;gap:16px;align-items:center;padding:12px 24px;border-bottom:1px solid var(--line);background:var(--alt)}
header .brand{font-family:var(--serif);font-weight:700;font-size:19px;color:var(--text);text-decoration:none}
header nav{display:flex;flex-wrap:wrap;gap:14px}header nav a{color:var(--text);text-decoration:none;font-size:14px;font-weight:500}
.langs{margin-left:auto;display:flex;gap:6px}.langs a{padding:2px 8px;border:1px solid var(--line);border-radius:4px;color:var(--text);text-decoration:none;font-size:13px}
.langs a[aria-current]{background:var(--text);color:var(--bg);border-color:var(--text)}
main{max-width:1000px;margin:24px auto;padding:0 20px}h1{font-family:var(--serif);font-size:28px;line-height:1.25;margin:0 0 6px}
.sub{color:var(--soft);margin:0 0 18px}.review{background:var(--warn);border:1px solid var(--warnline);border-radius:6px;padding:10px 14px;margin:0 0 20px;font-size:14px}
.blocks{display:grid;grid-template-columns:1fr 1fr;gap:20px}@media(max-width:760px){.blocks{grid-template-columns:1fr}}
section.block{border:1px solid var(--line);border-radius:8px;padding:16px}section.block h2{font-family:var(--serif);font-size:18px;margin:0 0 12px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 14px;margin:0;font-size:14px}dt{color:var(--soft)}dd{margin:0}
figure{margin:0 0 14px}figure img,figure object{max-width:100%;height:auto;border:1px solid var(--line);border-radius:4px;background:var(--alt)}
figcaption{font-size:12px;color:var(--soft)}.attr{border-top:1px solid var(--line);padding-top:10px;margin-top:10px;font-size:14px}.attr:first-of-type{border-top:0;margin-top:0;padding-top:0}
.tag{display:inline-block;font-size:12px;padding:1px 7px;border:1px solid var(--line);border-radius:4px;background:var(--alt);margin-right:6px}
ul.list{list-style:none;padding:0;columns:2;column-gap:28px}@media(max-width:760px){ul.list{columns:1}}ul.list li{margin:0 0 8px;break-inside:avoid}
a{color:#0645ad}
"""


# ---------------------------------------------------------------- data

@lru_cache(maxsize=1)
def load_site_data() -> Dict[str, Any]:
    bundle = json.loads(SHOWCASE_PATH.read_text(encoding="utf-8")) if SHOWCASE_PATH.exists() else {}
    blocked = set((bundle.get("publication_blocked") or {}).get("motifs") or [])
    all_sources = {s["id"]: s for s in json.loads(SOURCES_PATH.read_text(encoding="utf-8"))["sources"]}
    carpets = list(bundle.get("carpets") or [])
    motifs = [m for m in bundle.get("motifs") or [] if m["id"] not in blocked]
    schools_by_slug = {e["slug"]: e for e in bundle.get("schools") or []}
    if SCHOOLS_PATH.exists():
        cat = json.loads(SCHOOLS_PATH.read_text(encoding="utf-8"))
        for sc in cat.get("schools") or []:
            schools_by_slug[sc["slug"]] = sc
    schools = list(schools_by_slug.values())
    cited: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for kind, ents in (("carpet", carpets), ("motif", motifs), ("school", schools)):
        for e in ents:
            for a in e.get("attributions") or []:
                cited.setdefault(a["source_id"], []).append((kind, e))
    sources = [all_sources[s] for s in sorted(cited) if s in all_sources]
    return {
        "carpet": {e["slug"]: e for e in carpets},
        "motif": {e["slug"]: e for e in motifs},
        "school": {e["slug"]: e for e in schools},
        "source": {_source_slug(s): s for s in sources},
        "sources_by_id": all_sources,
        "cited": cited,
        "blocked": blocked,
    }


def _source_slug(src: Dict[str, Any]) -> str:
    return src["id"].split(":", 1)[1].replace(".", "-").replace("_", "-").lower()


def _loc(d: Optional[Dict[str, str]], lang: str) -> str:
    if not isinstance(d, dict):
        return ""
    return d.get(lang) or d.get("az") or d.get("en") or ""


def is_indexable(kind: str, ent: Dict[str, Any]) -> bool:
    """Only editor-approved entities are indexable (same rule as the sitemap)."""
    if kind == "carpet":
        return ent.get("status") == "published"
    if kind == "motif":
        attrs = ent.get("attributions") or []
        return bool(attrs) and all(a.get("status") == "verified" for a in attrs)
    if kind == "school":
        return True
    if kind == "source":
        return True
    return False


# ---------------------------------------------------------------- urls

def path_for(kind: Optional[str], slug: Optional[str], lang: str) -> str:
    prefix = "/" if lang == DEFAULT_LANG else f"/{lang}/"
    if kind is None:
        return prefix
    p = f"{prefix}{SECTIONS[kind]}/"
    return p + slug if slug else p


def url_for(kind: Optional[str], slug: Optional[str], lang: str) -> str:
    return BASE_URL + path_for(kind, slug, lang)


# ---------------------------------------------------------------- rendering

def _e(s: Any) -> str:
    return html.escape("" if s is None else str(s), quote=True)


def _head(lang: str, title: str, desc: str, kind: Optional[str], slug: Optional[str],
          indexable: bool, jsonld: Optional[Dict[str, Any]], image: str = "", og_type: str = "article") -> str:
    alts = "".join(
        f'<link rel="alternate" hreflang="{lc}" href="{_e(url_for(kind, slug, lc))}">' for lc in SUPPORTED_LANGS
    ) + f'<link rel="alternate" hreflang="x-default" href="{_e(url_for(kind, slug, DEFAULT_LANG))}">'
    og_img = f'<meta property="og:image" content="{_e(image)}">' if image else ""
    ld = ""
    if jsonld:
        ld = '<script type="application/ld+json">' + json.dumps(jsonld, ensure_ascii=False).replace("</", "<\\/") + "</script>"
    robots = "index,follow" if indexable else "noindex,follow"
    short_desc = desc.strip()
    if len(short_desc) > 155:
        cut = short_desc[:154].rsplit(" ", 1)[0].rstrip(".,;:- ")
        short_desc = (cut or short_desc[:154]) + "…"
    return (
        f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{_e(title)}" + ("" if t('nav.encyclopedia', lang) in title else f" · {_e(t('nav.encyclopedia', lang))}") + "</title>"
        f'<meta name="description" content="{_e(short_desc)}">'
        f'<meta name="robots" content="{robots}">'
        f'<link rel="canonical" href="{_e(url_for(kind, slug, lang))}">{alts}'
        f'<meta property="og:type" content="{og_type}"><meta property="og:title" content="{_e(title)}">'
        f'<meta property="og:description" content="{_e(short_desc)}"><meta property="og:url" content="{_e(url_for(kind, slug, lang))}">'
        f'<meta property="og:locale" content="{ {"az": "az_AZ", "en": "en_US", "ru": "ru_RU"}[lang] }">{og_img}'
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Noto+Sans:wght@400;500;700&family=Noto+Serif:wght@600;700&display=swap" rel="stylesheet">'
        f"<style>{_CSS}</style>{ld}</head>"
    )


def _header(lang: str, kind: Optional[str], slug: Optional[str]) -> str:
    nav = "".join(
        f'<a href="{path_for(k, None, lang)}">{_e(t(key, lang))}</a>'
        for k, key in (("carpet", "nav.carpets"), ("motif", "nav.patterns"), ("school", "nav.schools"), ("source", "nav.sources"))
    )
    langs = "".join(
        f'<a href="{path_for(kind, slug, lc)}" hreflang="{lc}"' + (' aria-current="true"' if lc == lang else "") + f">{lc.upper()}</a>"
        for lc in SUPPORTED_LANGS
    )
    return (f'<body><a class="skip" href="#main">{_e(t("a11y.skip", lang))}</a><header><a class="brand" href="{path_for(None, None, lang)}">{_e(t("nav.encyclopedia", lang))}</a>'
            f'<nav aria-label="{_e(t("nav.encyclopedia", lang))}">{nav}</nav><div class="langs" aria-label="{_e(t("lang.label", lang))}">{langs}</div></header><main id="main">')


def _footer() -> str:
    return "</main></body></html>"


def _review_note(lang: str) -> str:
    return f'<p class="review" role="note"><b>{_e(t("page.under_review", lang))}.</b> {_e(t("page.under_review_note", lang))}</p>'


def _dl(rows: Iterable[Tuple[str, str]]) -> str:
    body = "".join(f"<dt>{_e(k)}</dt><dd>{v}</dd>" for k, v in rows if v)
    return f"<dl>{body}</dl>" if body else ""


def _attributions_block(ent: Dict[str, Any], lang: str, data: Dict[str, Any]) -> str:
    parts = []
    for a in ent.get("attributions") or []:
        src = data["sources_by_id"].get(a["source_id"], {})
        src_title = _loc(src.get("title"), lang) or a["source_id"]
        src_link = f'<a href="{path_for("source", _source_slug(src), lang)}">{_e(src_title)}</a>' if src else _e(src_title)
        ref = a.get("page_or_inv") or ""
        ref_html = f'<a href="{_e(ref)}" rel="nofollow noopener">{_e(t("field.record", lang))}</a>' if ref.startswith("http") else _e(ref)
        school = data["school"].get(a.get("school_slug") or "")
        school_html = f'<a href="{path_for("school", school["slug"], lang)}">{_e(_loc(school["names"], lang))}</a>' if school else ""
        status = a.get("status") or ""
        parts.append(
            '<div class="attr">'
            + f'<span class="tag">{_e(t("status." + status, lang))}</span>'
            + _dl([
                (t("field.source", lang), src_link),
                (t("field.authors", lang), _e(a.get("author"))),
                (t("field.reference", lang), ref_html),
                (t("field.school", lang), school_html),
                (t("field.date", lang), _e(a.get("date_range"))),
                (t("field.confidence", lang), _e(t("conf." + (a.get("confidence") or ""), lang))),
            ])
            + (f"<p>{_e(_loc(a.get('interpretation'), lang))}</p>" if a.get("interpretation") else "")
            + "</div>"
        )
    inner = "".join(parts) or f"<p>{_e(t('page.empty', lang))}</p>"
    return f'<section class="block" aria-labelledby="h-attr"><h2 id="h-attr">{_e(t("card.attributions", lang))}</h2>{inner}</section>'


def render_carpet(slug: str, lang: str) -> Optional[str]:
    data = load_site_data()
    c = data["carpet"].get(slug)
    if not c:
        return None
    title = _loc(c["title"], lang)
    phys = c.get("physical") or {}
    media = (phys.get("media") or [{}])[0]
    primary = next((a for a in c.get("attributions") or [] if a.get("is_primary")), (c.get("attributions") or [{}])[0])
    desc = " · ".join(x for x in (title, primary.get("date_range"), phys.get("holding_institution")) if x)
    img = media.get("url") if media.get("publishable") else ""
    fig = (f'<figure><img src="{_e(img)}" alt="{_e(title)}" loading="lazy" decoding="async">'
           f'<figcaption>{_e(t("field.image_credit", lang))}: {_e(media.get("credit"))}, {_e(media.get("license"))}</figcaption></figure>') if img else ""
    physical = (
        f'<section class="block" aria-labelledby="h-phys"><h2 id="h-phys">{_e(t("card.physical", lang))}</h2>{fig}'
        + _dl([
            (t("field.institution", lang), _e(phys.get("holding_institution"))),
            (t("field.inventory", lang), _e(phys.get("inventory_number"))),
            (t("meta.technique", lang), _e(t("tech." + (phys.get("technique") or "unknown"), lang))),
            (t("meta.license", lang), _e(media.get("license"))),
        ])
        + "</section>"
    )
    src_names = [_loc(data["sources_by_id"].get(a["source_id"], {}).get("title"), "en") for a in c.get("attributions") or []]
    jsonld = {
        "@context": "https://schema.org", "@type": "VisualArtwork", "name": title, "url": url_for("carpet", slug, lang),
        "inLanguage": lang, "artform": "Carpet", "artMedium": phys.get("technique"),
        "temporalCoverage": primary.get("date_range"), "image": img or None,
        "license": media.get("license"), "creditText": media.get("credit"),
        "isPartOf": {"@type": "Collection", "name": phys.get("holding_institution")},
        "identifier": phys.get("inventory_number"), "citation": [s for s in src_names if s],
    }
    jsonld = {k: v for k, v in jsonld.items() if v}
    idx = is_indexable("carpet", c)
    return (
        _head(lang, f"{title} ({phys.get('inventory_number')})" if phys.get("inventory_number") else title,
              desc, "carpet", slug, idx, jsonld, image=img)
        + _header(lang, "carpet", slug)
        + f"<h1>{_e(title)}</h1><p class=\"sub\">{_e(desc)}</p>"
        + ("" if idx else _review_note(lang))
        + f'<div class="blocks">{physical}{_attributions_block(c, lang, data)}</div>'
        + _footer()
    )


def render_motif(slug: str, lang: str) -> Optional[str]:
    data = load_site_data()
    m = data["motif"].get(slug)
    if not m:
        return None
    name = _loc(m["names"], lang)
    desc = _loc(m.get("description"), lang)
    svg_url = path_for("motif", slug, lang).rstrip("/") + ".svg"
    json_url = path_for("motif", slug, lang).rstrip("/") + ".json"
    has_svg = bool(m.get("svg_path")) and (REPO_ROOT / m["svg_path"]).exists()
    physical = (
        f'<section class="block" aria-labelledby="h-phys"><h2 id="h-phys">{_e(t("card.physical", lang))}</h2>'
        + (f'<figure><img src="{svg_url}" alt="{_e(name)}" width="320" loading="lazy">'
           f'<figcaption>{_e(t("field.scheme", lang))}</figcaption></figure>'
           f'<p><a href="{svg_url}" download>{_e(t("action.export_svg", lang))}</a> · '
           f'<a href="{json_url}" download>{_e(t("action.export_json", lang))}</a></p>' if has_svg else "")
        + _dl([(t("field.names", lang), _e(" / ".join(dict.fromkeys(v for v in (m["names"].get("az"), m["names"].get("en"), m["names"].get("ru")) if v))))])
        + "</section>"
    )
    jsonld = {
        "@context": "https://schema.org", "@type": "DefinedTerm", "name": name, "url": url_for("motif", slug, lang),
        "inLanguage": lang, "description": desc,
        "alternateName": [v for k, v in m["names"].items() if v and v != name],
        "inDefinedTermSet": {"@type": "DefinedTermSet", "name": "Carpets.wiki — " + t("nav.patterns", "en"), "url": url_for("motif", None, lang)},
        "image": BASE_URL + svg_url if has_svg else None,
    }
    jsonld = {k: v for k, v in jsonld.items() if v}
    idx = is_indexable("motif", m)
    return (
        _head(lang, f"{name} ({slug})", desc or name, "motif", slug, idx, jsonld, image=(BASE_URL + svg_url if has_svg else ""))
        + _header(lang, "motif", slug)
        + f"<h1>{_e(name)}</h1><p class=\"sub\">{_e(desc)}</p>"
        + ("" if idx else _review_note(lang))
        + f'<div class="blocks">{physical}{_attributions_block(m, lang, data)}</div>'
        + _footer()
    )


def render_school(slug: str, lang: str) -> Optional[str]:
    data = load_site_data()
    s = data["school"].get(slug)
    if not s:
        return None
    name = _loc(s["names"], lang)
    desc = _loc(s.get("description"), lang) or name
    child_schools = [sc for sc in data["school"].values() if sc.get("parent_id") == s["id"]]
    match_slugs = {slug} | {sc["slug"] for sc in child_schools}
    carpets = [c for c in data["carpet"].values()
               if any(a.get("school_slug") in match_slugs for a in c.get("attributions") or [])]
    items = "".join(f'<li><a href="{path_for("carpet", c["slug"], lang)}">{_e(_loc(c["title"], lang))}</a></li>' for c in carpets)

    parent_html = ""
    if s.get("parent_id"):
        pslug = s["parent_id"].split(":", 1)[-1]
        p = data["school"].get(pslug)
        if p:
            parent_html = f'<p><strong>{_e(t("field.parent_group", lang))}:</strong> <a href="{path_for("school", p["slug"], lang)}">{_e(_loc(p["names"], lang))}</a></p>'

    sub_html = ""
    if child_schools:
        sub_items = "".join(
            f'<li><a href="{path_for("school", sc["slug"], lang)}">{_e(_loc(sc["names"], lang))}</a></li>'
            for sc in sorted(child_schools, key=lambda x: _loc(x["names"], lang))
        )
        sub_html = f'<h3>{_e(t("field.subschools", lang))}</h3><ul class="list">{sub_items}</ul>'

    physical = (f'<section class="block" aria-labelledby="h-sch"><h2 id="h-sch">{_e(t("field.carpets_of_school", lang))}</h2>'
                + parent_html + sub_html
                + (f'<ul class="list">{items}</ul>' if items else f"<p>{_e(t('page.empty', lang))}</p>") + "</section>")
    jsonld = {"@context": "https://schema.org", "@type": "DefinedTerm", "name": name, "url": url_for("school", slug, lang),
              "inLanguage": lang, "description": desc,
              "alternateName": [v for v in s.get("aliases") or [] if v != name],
              "inDefinedTermSet": {"@type": "DefinedTermSet", "name": "Carpets.wiki — " + t("nav.schools", "en")}}
    return (_head(lang, name, desc, "school", slug, True, jsonld) + _header(lang, "school", slug)
            + f"<h1>{_e(name)}</h1><p class=\"sub\">{_e(desc)}</p>"
            + f'<div class="blocks">{physical}{_attributions_block(s, lang, data)}</div>' + _footer())


_LD_SOURCE_TYPE = {"book": "Book", "museum_catalog": "Dataset", "archive": "ArchiveComponent", "paper": "ScholarlyArticle",
                   "fieldwork": "CreativeWork", "auction": "CreativeWork", "website": "WebSite"}


def render_source(slug: str, lang: str) -> Optional[str]:
    data = load_site_data()
    s = data["source"].get(slug)
    if not s:
        return None
    title = _loc(s.get("title"), lang)
    url = s.get("url") or ""
    info = (f'<section class="block"><h2>{_e(t("field.citation", lang))}</h2>'
            + _dl([
                (t("field.authors", lang), _e(", ".join(s.get("authors") or []))),
                (t("field.year", lang), _e(s.get("year"))),
                (t("field.type", lang), _e(t("srctype." + s.get("source_type", ""), lang))),
                ("ISBN / DOI", _e(s.get("isbn_or_doi"))),
                ("URL", f'<a href="{_e(url)}" rel="nofollow noopener">{_e(url)}</a>' if url else ""),
                (t("meta.license", lang), _e(s.get("license"))),
            ]) + "</section>")
    uses = "".join(
        f'<li><a href="{path_for(kind, e["slug"], lang)}">{_e(_loc(e.get("title") or e.get("names"), lang))}</a></li>'
        for kind, e in data["cited"].get(s["id"], []) if kind in ("carpet", "motif", "school")
    )
    used = (f'<section class="block"><h2>{_e(t("field.used_in", lang))}</h2>'
            + (f'<ul class="list">{uses}</ul>' if uses else f"<p>{_e(t('page.empty', lang))}</p>") + "</section>")
    jsonld = {"@context": "https://schema.org", "@type": _LD_SOURCE_TYPE.get(s.get("source_type"), "CreativeWork"),
              "name": title, "url": url or None, "inLanguage": s.get("language"),
              "author": [{"@type": "Person" if s.get("source_type") == "book" else "Organization", "name": a} for a in s.get("authors") or []] or None,
              "datePublished": str(s["year"]) if s.get("year") else None, "isbn": s.get("isbn_or_doi") or None}
    jsonld = {k: v for k, v in jsonld.items() if v}
    return (_head(lang, title, title, "source", slug, True, jsonld) + _header(lang, "source", slug)
            + f"<h1>{_e(title)}</h1>" + f'<div class="blocks">{info}{used}</div>' + _footer())


def render_list(kind: str, lang: str) -> str:
    data = load_site_data()
    ents = list(data[kind].values())

    def label(e: Dict[str, Any]) -> str:
        return _loc(e.get("title") or e.get("names"), lang)

    if kind == "school":
        roots = [sc for sc in ents if not sc.get("parent_id")]
        blocks = []
        for rt in sorted(roots, key=label):
            kids = [sc for sc in ents if sc.get("parent_id") == rt["id"]]
            kid_html = "".join(
                f'<li><a href="{path_for("school", k["slug"], lang)}">{_e(label(k))}</a></li>'
                for k in sorted(kids, key=label)
            )
            rdesc = _loc(rt.get("description"), lang)
            blocks.append(
                f'<section class="block" style="margin-bottom:16px"><h2><a href="{path_for("school", rt["slug"], lang)}">{_e(label(rt))}</a></h2>'
                + (f'<p class="sub">{_e(rdesc)}</p>' if rdesc else "")
                + (f'<ul class="list">{kid_html}</ul>' if kid_html else "")
                + "</section>"
            )
        title = t(LIST_TITLE[kind], lang)
        jsonld = {"@context": "https://schema.org", "@type": "CollectionPage", "name": title, "url": url_for(kind, None, lang), "inLanguage": lang}
        return (_head(lang, title, title, kind, None, True, jsonld, og_type="website") + _header(lang, kind, None)
                + f"<h1>{_e(title)}</h1><p class=\"sub\">{_e(t('field.classification', lang))}</p>"
                + "".join(blocks) + _footer())

    items = "".join(
        f'<li><a href="{path_for(kind, (_source_slug(e) if kind == "source" else e["slug"]), lang)}">{_e(label(e))}</a>'
        + ("" if is_indexable(kind, e) else f' <span class="tag">{_e(t("page.under_review", lang))}</span>') + "</li>"
        for e in sorted(ents, key=label)
    )
    title = t(LIST_TITLE[kind], lang)
    jsonld = {"@context": "https://schema.org", "@type": "CollectionPage", "name": title, "url": url_for(kind, None, lang), "inLanguage": lang}
    return (_head(lang, title, title, kind, None, True, jsonld, og_type="website") + _header(lang, kind, None)
            + f"<h1>{_e(title)}</h1>" + (f'<ul class="list">{items}</ul>' if items else f"<p>{_e(t('page.empty', lang))}</p>")
            + _footer())


def render_home(lang: str) -> str:
    """Language home: what the site is, and links to the four sections (counts are real, from the data)."""
    data = load_site_data()
    title, sub = t("site.title", lang), t("site.subtitle", lang)
    items = "".join(
        f'<li><a href="{path_for(kind, None, lang)}">{_e(t(LIST_TITLE[kind], lang))}</a> '
        f'<span class="tag">{len(data[kind])}</span></li>'
        for kind in SECTIONS
    )
    roots = [sc for sc in data["school"].values() if not sc.get("parent_id")]
    school_cards = "".join(
        f'<li><a href="{path_for("school", sc["slug"], lang)}">{_e(_loc(sc["names"], lang))}</a></li>'
        for sc in sorted(roots, key=lambda x: _loc(x["names"], lang))
    )
    schools_sec = (
        f'<section class="block" style="margin-top:20px" aria-labelledby="h-cls">'
        f'<h2 id="h-cls">{_e(t("field.classification", lang))}</h2>'
        f'<ul class="list">{school_cards}</ul></section>'
    ) if school_cards else ""
    jsonld = {"@context": "https://schema.org", "@type": "WebSite", "name": title, "url": url_for(None, None, lang),
              "inLanguage": lang, "description": sub}
    return (_head(lang, title, sub, None, None, True, jsonld, og_type="website") + _header(lang, None, None)
            + f"<h1>{_e(title)}</h1><p class=\"sub\">{_e(sub)}</p>"
            + f'<ul class="list">{items}</ul>{schools_sec}' + _footer())


RENDERERS = {"carpet": render_carpet, "motif": render_motif, "school": render_school, "source": render_source}


def all_pages() -> Iterable[Tuple[str, str]]:
    """Yield (path, html) for every list and entity page in every language."""
    data = load_site_data()
    for lang in SUPPORTED_LANGS:
        for kind in SECTIONS:
            yield path_for(kind, None, lang), render_list(kind, lang)
            for slug in data[kind]:
                yield path_for(kind, slug, lang), RENDERERS[kind](slug, lang)


def motif_file(slug: str, ext: str) -> Optional[Path]:
    m = load_site_data()["motif"].get(slug)
    if not m:
        return None
    rel = m.get("svg_path" if ext == "svg" else "json_path")
    p = REPO_ROOT / rel if rel else None
    return p if p and p.exists() else None


def build_static(out_dir: Path, with_root: bool = False) -> int:
    """SSG: write every page as <out>/<path>/index.html plus pattern files, language homes, sitemap.xml, robots.txt.

    The Azerbaijani home ("/") is NOT written unless `with_root` is set: on carpets.wiki "/" is the owner's landing page
    (cps/deploy/site/index.html) and replacing it is a brand decision, not a build side effect. Returns page count."""
    from cps.i18n import build_robots_txt, build_sitemap_xml
    n = 0
    homes = [lc for lc in SUPPORTED_LANGS if lc != DEFAULT_LANG] + ([DEFAULT_LANG] if with_root else [])
    for lc in homes:
        target = out_dir / lang_prefix(lc).strip("/") / "index.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_home(lc), encoding="utf-8")
        n += 1
    (out_dir / "sitemap.xml").write_text(build_sitemap_xml(BASE_URL), encoding="utf-8")
    (out_dir / "robots.txt").write_text(build_robots_txt(BASE_URL), encoding="utf-8")
    for path, page in all_pages():
        target = out_dir / path.strip("/") / "index.html" if path.endswith("/") else out_dir / path.strip("/") / "index.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page, encoding="utf-8")
        n += 1
    for lang in SUPPORTED_LANGS:
        for slug in load_site_data()["motif"]:
            for ext in ("svg", "json"):
                src = motif_file(slug, ext)
                if src:
                    dst = out_dir / path_for("motif", slug, lang).strip("/")
                    dst = dst.with_name(dst.name + "." + ext)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(src.read_bytes())
    # Static companion hubs linked from carpets.wiki landing (Atlas, Loom, Latif, Articles, Roadmap)
    def _wrap_hub(lc: str, rel: str, ttl: str, dsc: str, body: str) -> str:
        can = f"{BASE_URL}/{rel.strip('/')}/"
        pfx = "/" if lc == DEFAULT_LANG else f"/{lc}/"
        has_h1 = "<h1" in body.lower()
        h1_tag = "" if has_h1 else f"<h1>{html.escape(ttl)}</h1>"
        return (
            f'<!doctype html><html lang="{html.escape(lc)}"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
            f'<title>{html.escape(ttl)}</title>'
            f'<meta name="description" content="{html.escape(dsc[:155])}">'
            f'<link rel="canonical" href="{html.escape(can)}">'
            f'<meta property="og:title" content="{html.escape(ttl)}">'
            f'<link rel="preconnect" href="https://fonts.googleapis.com">'
            f'<link href="https://fonts.googleapis.com/css2?family=Noto+Sans:wght@400;500;600;700&family=Noto+Serif:wght@400;600;700&display=swap" rel="stylesheet">'
            f'<style>:root{{--font-sans:"Noto Sans",system-ui,sans-serif;--font-serif:"Noto Serif",Georgia,serif;--bg:#fff;--bg-alt:#f8f9fa;--text:#141414;--text-soft:#54595d;--border:#c8ccd1;--madder:#8c2f24}}*{{box-sizing:border-box}}body{{margin:0;font-family:var(--font-sans);background:var(--bg);color:var(--text);line-height:1.6}}header.masthead{{display:flex;align-items:center;gap:16px;padding:12px 24px;border-bottom:1px solid var(--border);background:var(--bg-alt);flex-wrap:wrap}}.brand{{font-family:var(--font-serif);font-size:20px;font-weight:700;text-decoration:none;color:var(--madder)}}nav.primary{{display:flex;gap:14px;flex-wrap:wrap}}nav.primary a{{color:var(--text);text-decoration:none;font-weight:500;font-size:14px}}nav.primary a:hover{{text-decoration:underline}}.lang-switcher{{margin-left:auto;display:flex;gap:6px;font-size:13px}}.lang-link{{padding:3px 8px;border:1px solid var(--border);border-radius:4px;text-decoration:none;color:var(--text)}}.lang-link.active{{background:var(--text);color:var(--bg);border-color:var(--text);font-weight:600}}main{{max-width:1100px;margin:24px auto;padding:0 20px}}h1,h2{{font-family:var(--font-serif)}}table{{border-collapse:collapse;width:100%;margin:16px 0}}th,td{{border:1px solid var(--border);padding:8px 10px;text-align:left}}th{{background:var(--bg-alt)}}</style>'
            f'</head><body>'
            f'<header class="masthead"><a class="brand" href="{pfx}">carpets.wiki</a>'
            f'<nav class="primary"><a href="{pfx}">{html.escape(t("nav.home", lc))}</a>'
            f'<a href="{pfx}xalca/">{html.escape(t("nav.carpets", lc))}</a>'
            f'<a href="{pfx}naxis/">{html.escape(t("nav.patterns", lc))}</a>'
            f'<a href="{pfx}mekteb/">{html.escape(t("nav.schools", lc))}</a>'
            f'<a href="/atlas/">Atlas</a><a href="/latif/">Latif AI</a><a href="/roadmap/">Roadmap</a></nav>'
            f'<div class="lang-switcher">'
            f'<a class="lang-link {"active" if lc=="az" else ""}" href="/">AZ</a>'
            f'<a class="lang-link {"active" if lc=="en" else ""}" href="/en/">EN</a>'
            f'<a class="lang-link {"active" if lc=="ru" else ""}" href="/ru/">RU</a></div></header>'
            f'<main>{h1_tag}{body}</main></body></html>'
        )

    try:
        from cps.school_atlas import render_atlas_html
        for lc in SUPPORTED_LANGS:
            rel = f"{lc}/atlas" if lc != DEFAULT_LANG else "atlas"
            p = out_dir / rel / "index.html"
            p.parent.mkdir(parents=True, exist_ok=True)
            raw = render_atlas_html(lc)
            if "<html" not in raw.lower():
                raw = _wrap_hub(lc, rel, f"Atlas — carpets.wiki ({lc.upper()})", "Azerbaijani carpet schools and motif atlas on carpets.wiki.", raw)
            p.write_text(raw, encoding="utf-8")
            n += 1
    except Exception:
        pass
    try:
        from cps.loom_sandbox import render_loom_page_body
        for lc in SUPPORTED_LANGS:
            rel = f"{lc}/loom" if lc != DEFAULT_LANG else "loom"
            p = out_dir / rel / "index.html"
            p.parent.mkdir(parents=True, exist_ok=True)
            raw = render_loom_page_body(lc)
            if "<html" not in raw.lower():
                raw = _wrap_hub(lc, rel, f"Loom Sandbox — carpets.wiki ({lc.upper()})", "Interactive carpet pattern composer and SVG export.", raw)
            p.write_text(raw, encoding="utf-8")
            n += 1
    except Exception:
        pass
    try:
        from cps.editorial_engine import load_articles, render_article_page
        arts = load_articles()
        for lc in SUPPORTED_LANGS:
            sec = "meqale" if lc == DEFAULT_LANG else "articles"
            pre = "" if lc == DEFAULT_LANG else f"{lc}/"
            rel = f"{pre}{sec}"
            idx_p = out_dir / rel / "index.html"
            idx_p.parent.mkdir(parents=True, exist_ok=True)
            cards = "".join(
                f'<li style="margin:8px 0"><a href="/{rel}/{a["slug"]}/">{(a.get("title") or {}).get(lc) or (a.get("title") or {}).get("az") or a["slug"]}</a></li>'
                for a in arts
            )
            idx_p.write_text(
                _wrap_hub(lc, rel, f"Articles ({lc.upper()}) — carpets.wiki", "Editorial research articles with interactive SVG decoders.", f"<ul>{cards}</ul>"),
                encoding="utf-8",
            )
            n += 1
            for a in arts:
                ap = out_dir / rel / a["slug"] / "index.html"
                ap.parent.mkdir(parents=True, exist_ok=True)
                ap.write_text(render_article_page(a, lang=lc), encoding="utf-8")
                n += 1
    except Exception:
        pass
    try:
        from cps.latif_registry import get_latif_status
        st = get_latif_status()
        rows = "".join(
            f"<tr><td><b>{html.escape((c.get('name') or {}).get('az') or c.get('id'))}</b></td>"
            f"<td><code>{html.escape(c.get('id') or '')}</code></td>"
            f"<td>{html.escape((c.get('description') or {}).get('az') or '')}</td></tr>"
            for c in st.get("components", [])
        )
        lp = out_dir / "latif" / "index.html"
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(
            _wrap_hub(
                "az", "latif",
                f"Latif AI ({st['components_count']} modules) — carpets.wiki",
                "Latif neural network ensemble modules for Azerbaijani carpet analysis.",
                f'<p><a href="/roadmap/">Roadmap</a></p><table border="1" cellpadding="8" cellspacing="0" style="border-collapse:collapse;width:100%">{rows}</table>',
            ),
            encoding="utf-8",
        )
        n += 1
    except Exception:
        pass
    try:
        from cps.roadmap_page import render_roadmap_html
        rp = out_dir / "roadmap" / "index.html"
        rp.parent.mkdir(parents=True, exist_ok=True)
        raw_rm = render_roadmap_html().replace(
            '<title>carpets.wiki — Visual Roadmap</title>',
            '<title>carpets.wiki — Visual Roadmap</title><meta name="description" content="Interactive visual roadmap and progress of carpets.wiki and Carpet Studio."><link rel="canonical" href="https://carpets.wiki/roadmap/"><meta property="og:title" content="carpets.wiki — Visual Roadmap">',
        )
        rp.write_text(raw_rm, encoding="utf-8")
        n += 1
    except Exception:
        pass
    return n


# ---------------------------------------------------------------- FastAPI router

def make_router():
    from fastapi import APIRouter, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse

    router = APIRouter()
    cache = {"Cache-Control": "public, max-age=300"}

    def _page(kind: str, slug: Optional[str], lang: str):
        page = render_list(kind, lang) if slug is None else RENDERERS[kind](slug, lang)
        if page is None:
            raise HTTPException(status_code=404)
        return HTMLResponse(page, headers=cache)

    for kind, sec in SECTIONS.items():
        for lang in SUPPORTED_LANGS:
            pre = "" if lang == DEFAULT_LANG else f"/{lang}"

            def list_view(kind=kind, lang=lang):
                return _page(kind, None, lang)

            def entity_view(slug: str, kind=kind, lang=lang):
                if kind == "motif" and (slug.endswith(".svg") or slug.endswith(".json")):
                    base, ext = slug.rsplit(".", 1)
                    p = motif_file(base, ext)
                    if not p:
                        raise HTTPException(status_code=404)
                    mt = "image/svg+xml" if ext == "svg" else "application/json"
                    return FileResponse(p, media_type=mt, headers=cache)
                return _page(kind, slug, lang)

            router.add_api_route(f"{pre}/{sec}/", list_view, methods=["GET"], response_class=HTMLResponse)
            router.add_api_route(f"{pre}/{sec}/{{slug}}", entity_view, methods=["GET"])
    return router


if __name__ == "__main__":
    if len(sys.argv) in (3, 4) and sys.argv[1] == "build" and (len(sys.argv) == 3 or sys.argv[3] == "--with-root"):
        print("pages:", build_static(Path(sys.argv[2]), with_root=len(sys.argv) == 4))
    else:
        print("usage: python3 -m cps.public_pages build <out_dir> [--with-root]")
