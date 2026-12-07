"""Lightweight FastAPI router/app for public carpets.wiki i18n routes (`/`, `/en/`, `/ru/`, `/sitemap.xml`, `/robots.txt`) (`T-006`, `T-012`)."""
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
    from cps.i18n import build_sitemap_xml as _build  # single implementation

    return _build(base_url)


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
    bundle = json.loads(SHOWCASE_30_PATH.read_text(encoding="utf-8"))
    blocked = set((bundle.get("publication_blocked") or {}).get("motifs") or [])
    bundle["motifs"] = [m for m in bundle.get("motifs") or [] if m.get("id") not in blocked]
    return JSONResponse(bundle)


def create_public_app() -> FastAPI:
    from cps.public_pages import make_router  # T-010: /xalca, /naxis, /mekteb, /menbe in az/en/ru

    app = FastAPI(title="carpets.wiki Public")
    app.include_router(router)
    app.include_router(make_router())
    return app


app = create_public_app()
