"""Lightweight FastAPI router/app for public Carpetpedia i18n routes (`/`, `/en/`, `/ru/`, `/sitemap.xml`, `/robots.txt`) (`T-006`, `T-012`)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response

from cps.i18n import SUPPORTED_LANGS, load_i18n, render_public_page

REPO_ROOT = Path(__file__).resolve().parents[1]
SHOWCASE_30_PATH = REPO_ROOT / "data" / "showcase_30.json"

router = APIRouter()


def build_robots_txt(base_url: str = "https://carpets.wiki") -> str:
    return (
        "User-agent: *\n"
        "Allow: /\n"
        f"Sitemap: {base_url.rstrip('/')}/sitemap.xml\n"
    )


def build_sitemap_xml(base_url: str = "https://carpets.wiki") -> str:
    base = base_url.rstrip("/")
    urls = [f"{base}/", f"{base}/en/", f"{base}/ru/"]
    if SHOWCASE_30_PATH.exists():
        bundle = json.loads(SHOWCASE_30_PATH.read_text(encoding="utf-8"))
        for c in bundle.get("carpets") or []:
            slug = c.get("slug")
            if slug:
                urls.extend([
                    f"{base}/xalca/{slug}",
                    f"{base}/en/xalca/{slug}",
                    f"{base}/ru/xalca/{slug}",
                ])
        for m in bundle.get("motifs") or []:
            slug = m.get("slug")
            if slug:
                urls.extend([
                    f"{base}/naxis/{slug}",
                    f"{base}/en/naxis/{slug}",
                    f"{base}/ru/naxis/{slug}",
                ])
    body = "".join(f"  <url><loc>{u}</loc></url>\n" for u in urls)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{body}"
        "</urlset>\n"
    )


@router.get("/", response_class=HTMLResponse)
def public_home_az() -> HTMLResponse:
    return HTMLResponse(render_public_page("az"))


@router.get("/en/", response_class=HTMLResponse)
@router.get("/en", response_class=HTMLResponse)
def public_home_en() -> HTMLResponse:
    return HTMLResponse(render_public_page("en"))


@router.get("/ru/", response_class=HTMLResponse)
@router.get("/ru", response_class=HTMLResponse)
def public_home_ru() -> HTMLResponse:
    return HTMLResponse(render_public_page("ru"))


@router.get("/sitemap.xml")
def sitemap_xml() -> Response:
    return Response(content=build_sitemap_xml(), media_type="application/xml")


@router.get("/robots.txt", response_class=PlainTextResponse)
def robots_txt() -> PlainTextResponse:
    return PlainTextResponse(build_robots_txt())


@router.get("/i18n/{lang}.json")
def get_i18n_bundle(lang: str) -> JSONResponse:
    code = lang if lang in SUPPORTED_LANGS else "az"
    return JSONResponse(load_i18n(code))


@router.get("/api/open/showcase30.json")
def get_showcase_30() -> JSONResponse:
    if not SHOWCASE_30_PATH.exists():
        return JSONResponse({"error": "showcase_30.json not found"}, status_code=404)
    return JSONResponse(json.loads(SHOWCASE_30_PATH.read_text(encoding="utf-8")))


def create_public_app() -> FastAPI:
    app = FastAPI(title="Carpetpedia Public")
    app.include_router(router)
    return app


app = create_public_app()
