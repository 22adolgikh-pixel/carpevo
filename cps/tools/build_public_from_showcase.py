"""T-152: Export bridge from Studio Showcase Pool (`data/showcase_pool.json`) to `carpets.wiki/v2` public bundle.

Strictly enforces `T-013` anti-fabrication guardrails:
  - Scripts NEVER set `status="published"` or attribution `status="verified"`.
  - Closed-license originals without an open `same_ok` twin export as `derived_reconstruction`
    (own vector SVG + 2.5D pile reference, zero external protected photo URLs).
  - Open-license carpets (or carpets linked to an open `same_ok` twin) export with explicit license.
  - All `en` fields are checked for absence of Cyrillic via `cps/provenance_check.py`.
"""
from __future__ import annotations

import json
import re
import sys
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps import provenance_check as PC
from cps import showcase_pool as SP

_CYR = re.compile(r"[Ѐ-ӿ]")

SCHOOL_TO_SLUG = {
    "guba": "quba",
    "shirvan": "sirvan",
    "baku": "baki",
    "ganja": "gence",
    "gazakh": "qazax",
    "ganja-gazakh": "gence_qazax",
    "guba-shirvan": "quba_sirvan",
    "karabakh": "qarabag",
    "tabriz": "tebriz",
    "nakhchivan": "naxcivan",
}


def _slugify(raw: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(raw or "").strip().lower()).strip("-")
    return s or "carpet"


def _normalize_open_license(raw: str) -> str:
    return PC.media_license(raw)


def _pick_source(rug: Dict[str, Any], sources_by_id: Dict[str, Dict[str, Any]]) -> tuple[str, str]:
    """Never infer an academic source from registry order or an internal id."""
    url = str(rug.get("url") or "").strip()
    inv = str(rug.get("inv") or "").strip()
    sid = str(rug.get("source_id") or "").strip()
    if sid:
        return (sid, url or inv) if sid in sources_by_id and (url or inv) else ("", "")
    source = PC.catalog_source(url)
    if source and source in sources_by_id:
        return source, url
    if (rug.get("source") == "каталог: kerimov_vol2" and "src:kerimov_vol2" in sources_by_id
            and "стр." in str(rug.get("title", ""))):
        return "src:kerimov_vol2", rug["title"]
    return "", ""


def _safe_en_text(val: str, fallback: str) -> str:
    txt = str(val or "").strip()
    if not txt or _CYR.search(txt):
        return fallback
    return txt


def build_showcase_public_bundle(
    *,
    data_dir: Optional[Path] = None,
    rugs_dir: Optional[Path] = None,
    sources_path: Optional[Path] = None,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
) -> Dict[str, Any]:
    dd = data_dir or (REPO_ROOT / "cps" / "data")
    rd = rugs_dir or (dd / "rugs")
    sp_path = sources_path or (REPO_ROOT / "data" / "sources.json")

    raw_sources: List[Dict[str, Any]] = []
    if sp_path.exists():
        sd = json.loads(sp_path.read_text(encoding="utf-8"))
        raw_sources = sd if isinstance(sd, list) else sd.get("sources") or []
    sources_by_id = {str(s["id"]): s for s in raw_sources if isinstance(s, dict) and s.get("id")}
    issues = []
    view = SP.get_showcase_pool_view(data_dir=dd, rugs_dir=rd, repo_root=REPO_ROOT)
    if not view.get("items"):
        issues.append("empty showcase pool")
    carpets: List[Dict[str, Any]] = []
    used_sources: set[str] = set()
    mode_counts: Dict[str, int] = {"open_photo": 0, "open_twin": 0, "reconstruction_2_5d": 0}

    for item in view.get("items") or []:
        rid = str(item.get("rid") or "").strip()
        rp = rd / f"{rid}.json"
        if not rp.exists():
            issues.append(f"{rid}: missing rug JSON")
            continue
        rug = json.loads(rp.read_text(encoding="utf-8"))
        school_raw = str(item.get("school") or rug.get("school") or "").strip().lower()
        school_slug = SCHOOL_TO_SLUG.get(school_raw, school_raw or "unspecified")
        mode = str(item.get("publish_mode") or "reconstruction_2_5d")
        mode_counts[mode] = mode_counts.get(mode, 0) + 1

        desc = rug.get("showcase_desc") if isinstance(rug.get("showcase_desc"), dict) else {}
        title_raw = str(rug.get("title") or rid).strip()
        title_en = _safe_en_text(title_raw, f"Carpet {_slugify(rid)} ({school_raw or 'Azerbaijan'})")

        src_id, ref = _pick_source(rug, sources_by_id)
        if src_id:
            used_sources.add(src_id)
        else:
            issues.append(f"{rid}: unresolved source")
        title_az = str(desc.get("title_az") or title_raw).strip()
        if not title_az or _CYR.search(title_az):
            title_az = ""
            issues.append(f"{rid}: missing Latin AZ title")

        media: List[Dict[str, Any]] = []
        if mode == "open_photo":
            lic = _normalize_open_license(str(rug.get("license") or ""))
            url = str(rug.get("url") or "").strip()
            media.append({
                "kind": "photo",
                "url": url,
                "license": lic,
                "credit": str(rug.get("license") or "").partition(" · ")[2],
                "publishable": bool(lic and url),
            })
        elif mode == "open_twin" and item.get("open_twin_ids"):
            twin_id = item["open_twin_ids"][0]
            tp = rd / f"{twin_id}.json"
            td = {}
            t_lic, t_url = "", ""
            if tp.exists():
                td = json.loads(tp.read_text(encoding="utf-8"))
                t_lic = _normalize_open_license(str(td.get("license") or ""))
                t_url = str(td.get("url") or "").strip()
            media.append({
                "kind": "open_twin_photo",
                "twin_rid": twin_id,
                "url": t_url,
                "license": t_lic,
                "credit": str(td.get("license") or "").partition(" · ")[2],
                "publishable": bool(t_lic and t_url),
            })
        else:
            media.append({
                "kind": "derived_reconstruction",
                "derived_reconstruction": True,
                "svg_path": f"data/showcase/reconstructions/{_slugify(rid)}.svg",
                "asset_path": f"data/showcase/reconstructions/{_slugify(rid)}_pile.png",
                "license": "",  # rights must be recorded for the actual asset
                "publishable": False,
                "note": "Own vector + 2.5D pile reconstruction; original museum/book photo is not republished.",
            })

        if mode in ("open_twin", "open_photo") and not media[0].get("publishable"):
            issues.append(f"{rid}: missing photo URL or unrecognized license")
        conf_marks = [m for m in (rug.get("marks") or []) if isinstance(m, dict) and m.get("status") == "confirmed"]
        scheme_ids = sorted({str(m.get("scheme")).strip() for m in conf_marks if m.get("scheme")})
        motif_ids = sorted({str(m.get("motif")).strip() for m in conf_marks if m.get("motif")})

        carpets.append({
            "id": f"showcase:{_slugify(rid)}",
            "slug": _slugify(rid),
            "rid": rid,
            "status": "review",  # T-013: scripts never set "published"
            "pilot": bool(item.get("pilot")),
            "readiness_pct": int(item.get("readiness_pct") or 0),
            "publish_mode": mode,
            "school_slug": school_slug,
            "title": {
                "az": title_az,
                "en": _safe_en_text(str(desc.get("title_en") or ""), title_en),
                "ru": str(desc.get("title_ru") or title_raw),
            },
            "description": {
                "az": str(desc.get("az") or "").strip(),
                "en": _safe_en_text(str(desc.get("en") or ""), ""),
                "ru": str(desc.get("ru") or "").strip(),
            },
            "physical": {
                "holding_institution": str(rug.get("museum") or "").strip(),
                "inventory_number": str(rug.get("inv") or "").strip(),
                "dimensions_raw": str(rug.get("size") or "").strip(),
                "technique": str(rug.get("technique") or "").strip(),
                "date_raw": str(rug.get("date") or "").strip(),
                "confirmed_marks": len(conf_marks),
                "scheme_ids": scheme_ids,
                "motif_ids": motif_ids,
                "media": media,
            },
            "attributions": [
                {
                    "source_id": src_id,
                    "page_or_inv": ref,
                    "school_slug": school_slug,
                    "status": "review",  # T-013: scripts never set "verified"
                    "is_primary": True,
                }
            ] if src_id else [],
        })

    bundle = {
        "schema": "carpets.wiki/v2",
        "entity_type": "showcase_export",
        "editorial_note": "Generated by T-152 bridge from Studio showcase_pool.json; all records stay in status=review until human editor approval (T-013).",
        "publication_blocked": {"motifs": []},
        "sources": [sources_by_id[sid] for sid in sorted(used_sources)],
        "motifs": [],
        "carpets": carpets,
        "summary": {
            "total": len(carpets),
            "ready_7_of_7": int(view.get("ready_count") or 0),
            "avg_readiness_pct": int(view.get("avg_readiness_pct") or 0),
            "by_publish_mode": mode_counts,
        },
    }

    bundle["publication_blocked"]["carpets"] = [
        c["id"] for c in carpets if not c["attributions"] or not c["title"]["az"]
        or not all(c["description"].values()) or not c["physical"]["media"][0].get("credit")
    ]
    errors = issues + PC.check_bundle(bundle)
    bundle["provenance_errors"] = errors

    out_j = out_json or (REPO_ROOT / "data" / "showcase_public_v2.json")
    if errors:
        # Preserve the last successful export for downstream readers.
        out_j = out_j.with_suffix(".rejected.json")
    out_j.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=out_j.parent, delete=False) as tmp:
        json.dump(bundle, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
    pending = Path(tmp.name)
    pending.chmod(out_j.stat().st_mode & 0o777 if out_j.exists() else 0o644)
    pending.replace(out_j)

    out_r = out_md or (REPO_ROOT / "eval_out" / "t152_showcase_export_report.md")
    out_r.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# T-152: Экспорт-мост «Витрина Studio → `carpets.wiki/v2`»",
        "",
        f"- Экспортировано карточек: **{len(carpets)}** (готовых `7/7`: **{bundle['summary']['ready_7_of_7']}**, средняя готовность: **{bundle['summary']['avg_readiness_pct']}%**)",
        f"- Режимы публикации: `open_photo={mode_counts['open_photo']}` · `open_twin={mode_counts['open_twin']}` · `reconstruction_2_5d={mode_counts['reconstruction_2_5d']}`",
        f"- Проверка `T-013` (`provenance_check`): **{len(errors)} ошибок**",
        f"- Файл: `{out_j.name}`",
        f"- Все статусы строго `review` (до подтверждения человеком-редактором).",
        "",
    ]
    if errors:
        lines.append("## Ошибки проверки происхождения")
        for e in errors:
            lines.append(f"- `{e}`")
        lines.append("")
    out_r.write_text("\n".join(lines), encoding="utf-8")

    return {"ok": len(errors) == 0, "total": len(carpets), "errors": errors, "out_json": str(out_j), "out_md": str(out_r)}


if __name__ == "__main__":
    res = build_showcase_public_bundle()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if not res["ok"]:
        sys.exit(1)
