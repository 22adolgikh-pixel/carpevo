"""Lightweight i18n engine (`az` default / `en` / `ru`) and public template linter (`T-006`)."""
from __future__ import annotations

import html
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
I18N_DIR = REPO_ROOT / "i18n"
PUBLIC_TEMPLATE_PATH = REPO_ROOT / "site" / "public_template.html"

SUPPORTED_LANGS = ("az", "en", "ru")
DEFAULT_LANG = "az"

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]+")
_TOKEN_RE = re.compile(r"\{\{t:([a-z0-9_.]+)\}\}")


@lru_cache(maxsize=4)
def load_i18n(lang: str = DEFAULT_LANG) -> Dict[str, str]:
    code = lang if lang in SUPPORTED_LANGS else DEFAULT_LANG
    path = I18N_DIR / f"{code}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def t(key: str, lang: str = DEFAULT_LANG) -> str:
    bundle = load_i18n(lang)
    if key in bundle:
        return bundle[key]
    fallback = load_i18n(DEFAULT_LANG)
    return fallback.get(key, key)


def lang_prefix(lang: str) -> str:
    return "/" if lang == DEFAULT_LANG else f"/{lang}/"


def render_public_page(
    lang: str = DEFAULT_LANG,
    template_path: Path = PUBLIC_TEMPLATE_PATH,
    extra: Dict[str, Any] | None = None,
) -> str:
    code = lang if lang in SUPPORTED_LANGS else DEFAULT_LANG
    raw = template_path.read_text(encoding="utf-8")

    # Replace {{t:some.key}} with HTML-escaped localized string
    rendered = _TOKEN_RE.sub(lambda m: html.escape(t(m.group(1), code)), raw)
    rendered = rendered.replace("{{lang}}", code)
    rendered = rendered.replace("{{canonical_prefix}}", lang_prefix(code))

    # Language switcher links
    switcher_parts = []
    for lc in SUPPORTED_LANGS:
        href = lang_prefix(lc)
        cls = "lang-link active" if lc == code else "lang-link"
        switcher_parts.append(
            f'<a href="{href}" class="{cls}" hreflang="{lc}">{lc.upper()}</a>'
        )
    rendered = rendered.replace("{{lang_switcher}}", " ".join(switcher_parts))

    if extra:
        for k, v in extra.items():
            rendered = rendered.replace(f"{{{{{k}}}}}", str(v))
    return rendered


def lint_public_template(template_path: Path = PUBLIC_TEMPLATE_PATH) -> List[str]:
    """Return list of lines containing hardcoded Cyrillic in a public HTML template."""
    issues: List[str] = []
    for idx, line in enumerate(template_path.read_text(encoding="utf-8").splitlines(), start=1):
        m = _CYRILLIC_RE.search(line)
        if m:
            issues.append(f"{template_path.name}:{idx}: hardcoded Cyrillic {m.group(0)!r}")
    return issues


def build_robots_txt(base_url: str = "https://carpets.wiki") -> str:
    return (
        "User-agent: *\n"
        "Allow: /\n"
        f"Sitemap: {base_url.rstrip('/')}/sitemap.xml\n"
    )


def build_sitemap_xml(base_url: str = "https://carpets.wiki") -> str:
    base = base_url.rstrip("/")
    urls = [f"{base}/", f"{base}/en/", f"{base}/ru/"]
    # T-010 pages: list pages, schools and sources are indexable; carpets and patterns only when
    # editor-approved (`public_pages.is_indexable`). Unapproved pages exist but carry `noindex`
    # and are not listed here; rights-blocked patterns are not served at all.
    try:
        from cps import public_pages as pp
    except ImportError:  # pragma: no cover
        import public_pages as pp  # type: ignore
    data = pp.load_site_data()
    for lc in SUPPORTED_LANGS:
        for kind in pp.SECTIONS:
            urls.append(pp.url_for(kind, None, lc))
            for slug, ent in data[kind].items():
                if pp.is_indexable(kind, ent):
                    urls.append(pp.url_for(kind, slug, lc))
    urls = list(dict.fromkeys(urls))
    body = "".join(f"  <url><loc>{u}</loc></url>\n" for u in urls)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{body}"
        "</urlset>\n"
    )
