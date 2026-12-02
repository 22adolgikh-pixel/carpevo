"""Lightweight FastAPI router/app for public Carpetpedia i18n routes (`/`, `/en/`, `/ru/`) (`T-006`)."""
from __future__ import annotations

from fastapi import APIRouter, FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from cps.i18n import SUPPORTED_LANGS, load_i18n, render_public_page

router = APIRouter()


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


@router.get("/i18n/{lang}.json")
def get_i18n_bundle(lang: str) -> JSONResponse:
    code = lang if lang in SUPPORTED_LANGS else "az"
    return JSONResponse(load_i18n(code))


def create_public_app() -> FastAPI:
    app = FastAPI(title="Carpetpedia Public")
    app.include_router(router)
    return app


app = create_public_app()
