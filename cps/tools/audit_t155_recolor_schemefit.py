"""T-155: Reproducible audit of existing recolors, etalons, SchemeFit calibration, and pilot carpet readiness.

Read-only with respect to user data (`cps/data/rugs/`, `data/showcase_pool.json`, etc.).
Produces `eval_out/t155_recolor_schemefit_audit.md` and `eval_out/t155_recolor_schemefit_audit.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

CPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CPS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))

from cps import revision_center as RC  # noqa: E402
from cps import scheme_fit as SF  # noqa: E402
from cps import showcase_pool as SP  # noqa: E402


def _resolve_local_img(rid: str, rect_dir: Path, img_dir: Path) -> Optional[str]:
    for d in (rect_dir, img_dir):
        p = d / f"{rid}.jpg"
        if p.exists():
            return str(p)
    return None


def _audit_recolors(data_dir: Path, rugs_dir: Path, work_dir: Path, repo_root: Path, bundle_path: Path) -> Dict[str, Any]:
    etalon_files = [
        repo_root / "data" / "recolor_etalons.jsonl",
        data_dir / "recolor_etalons.jsonl",
    ]
    variant_files = [
        repo_root / "data" / "scheme_variants.jsonl",
        data_dir / "scheme_variants.jsonl",
    ]

    etalon_records = 0
    etalon_file_stats: List[Dict[str, Any]] = []
    for p in etalon_files:
        n = 0
        if p.exists():
            n = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        etalon_records += n
        etalon_file_stats.append({"path": str(p.relative_to(repo_root)), "exists": p.exists(), "records": n})

    variant_records = 0
    variant_file_stats: List[Dict[str, Any]] = []
    for p in variant_files:
        n = 0
        if p.exists():
            n = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        variant_records += n
        variant_file_stats.append({"path": str(p.relative_to(repo_root)), "exists": p.exists(), "records": n})

    rug_files = sorted(rugs_dir.glob("*.json")) if rugs_dir.exists() else []
    recolor_marks = 0
    by_counter: Counter[str] = Counter()
    micro_recolor_rugs = 0
    micro_recolor_votes = 0

    for p in rug_files:
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        mr = (r.get("micro") or {}).get("recolor") or {}
        if mr:
            micro_recolor_rugs += 1
            micro_recolor_votes += sum(len(v) if isinstance(v, dict) else 1 for v in mr.values())
        for m in (r.get("marks") or []):
            if not isinstance(m, dict):
                continue
            rc = m.get("recolor")
            if isinstance(rc, dict) and rc.get("rows") and rc.get("palette"):
                recolor_marks += 1
                by_counter[str(rc.get("by") or "unknown")] += 1

    rc_pending = RC.build_recolor_items(
        data_dir=data_dir,
        rugs_dir=rugs_dir,
        work_dir=work_dir,
        repo_root=repo_root,
        bundle_path=bundle_path,
        rect_hires=False,
        status="pending",
        limit=1,
        fit_limit=0,
    )

    return {
        "total_rug_files": len(rug_files),
        "etalon_files": etalon_file_stats,
        "etalon_records": etalon_records,
        "variant_files": variant_file_stats,
        "variant_records": variant_records,
        "rug_mark_recolors": recolor_marks,
        "rug_mark_recolors_by": dict(sorted(by_counter.items())),
        "micro_recolor_rugs": micro_recolor_rugs,
        "micro_recolor_votes": micro_recolor_votes,
        "revision_center_counts": rc_pending.get("counts") or {},
    }


def _audit_schemefit(
    data_dir: Path,
    rugs_dir: Path,
    work_dir: Path,
    rect_dir: Path,
    img_dir: Path,
    repo_root: Path,
    bundle_path: Path,
    dry_run_rids: List[str],
    fit_limit: int,
) -> Dict[str, Any]:
    calib_model_path = repo_root / "cps" / "models" / "schemefit_calib_v1.json"
    calib_report_path = repo_root / "eval_out" / "t130_schemefit_calib.md"
    calib_payload = None
    if calib_model_path.exists():
        try:
            calib_payload = json.loads(calib_model_path.read_text(encoding="utf-8"))
        except Exception:
            calib_payload = {"error": "unreadable"}

    dry_runs: List[Dict[str, Any]] = []
    if fit_limit > 0:
        for rid in dry_run_rids:
            t0 = time.monotonic()
            res = RC.build_recolor_items(
                data_dir=data_dir,
                rugs_dir=rugs_dir,
                work_dir=work_dir,
                repo_root=repo_root,
                bundle_path=bundle_path,
                img_path_fn=lambda x: _resolve_local_img(x, rect_dir, img_dir),
                rect_hires=False,
                status="pending",
                q=rid,
                limit=fit_limit,
                fit_limit=fit_limit,
            )
            dt = round(time.monotonic() - t0, 3)
            items = res.get("items") or []
            previews = []
            for it in items:
                pv = it.get("preview") or {}
                previews.append({
                    "mark_id": it.get("mark_id"),
                    "scheme": it.get("scheme"),
                    "ok": pv.get("source") == "schemefit",
                    "source": pv.get("source"),
                    "r2": pv.get("r2"),
                    "palette_len": len(pv.get("palette") or []),
                })
            dry_runs.append({
                "rid": rid,
                "pending_total": int(res.get("total") or 0),
                "tested": len(items),
                "fit_ok_count": sum(1 for p in previews if p["ok"]),
                "elapsed_s": dt,
                "samples": previews,
            })

    return {
        "calib_model_path": str(calib_model_path.relative_to(repo_root)),
        "calib_model_exists": calib_model_path.exists(),
        "calib_model_payload": calib_payload,
        "calib_report_exists": calib_report_path.exists(),
        "active_params": SF.load_calibration(calib_model_path),
        "default_params": dict(SF.DEFAULT_CALIB),
        "dry_runs": dry_runs,
    }


def _audit_pilots_and_showcase(
    data_dir: Path,
    rugs_dir: Path,
    rect_dir: Path,
    img_dir: Path,
    repo_root: Path,
) -> Dict[str, Any]:
    pool_path = SP.resolve_pool_path(data_dir, repo_root)
    pool_raw = SP.load_pool(pool_path)
    view = SP.get_showcase_pool_view(data_dir=data_dir, rugs_dir=rugs_dir, repo_root=repo_root)

    pilots: List[Dict[str, Any]] = []
    all_items: List[Dict[str, Any]] = []
    for it in view.get("items") or []:
        rid = str(it.get("rid") or "")
        rp = rugs_dir / f"{rid}.json"
        r = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
        marks = [m for m in (r.get("marks") or []) if isinstance(m, dict)]
        conf = [m for m in marks if m.get("status") == "confirmed"]
        prop = [m for m in marks if m.get("status") not in ("confirmed", "rejected")]
        rej = [m for m in marks if m.get("status") == "rejected"]
        conf_sch = [m for m in conf if str(m.get("scheme") or "").strip()]
        conf_full = [
            m for m in conf_sch
            if str(m.get("motif") or "").strip() or str(m.get("motif_text") or "").strip()
        ]
        missing = [c["key"] for c in (it.get("checklist") or []) if not c.get("done")]
        rec = {
            "rid": rid,
            "pilot": bool(it.get("pilot")),
            "school": it.get("school"),
            "readiness_pct": it.get("readiness_pct"),
            "done_steps": it.get("done_steps"),
            "total_steps": it.get("total_steps"),
            "publish_mode": it.get("publish_mode"),
            "open_twin_ids": it.get("open_twin_ids") or [],
            "rect_img_exists": (rect_dir / f"{rid}.jpg").exists(),
            "raw_img_exists": (img_dir / f"{rid}.jpg").exists(),
            "marks": {
                "confirmed": len(conf),
                "confirmed_scheme": len(conf_sch),
                "confirmed_full": len(conf_full),
                "proposed": len(prop),
                "rejected": len(rej),
            },
            "missing_steps": missing,
        }
        all_items.append(rec)
        if rec["pilot"]:
            pilots.append(rec)

    return {
        "pool_path": str(view.get("pool_path")),
        "header_pilot_ids": list(pool_raw.get("pilot_ids") or []),
        "total": view.get("total"),
        "ready_count": view.get("ready_count"),
        "pilot_count": view.get("pilot_count"),
        "avg_readiness_pct": view.get("avg_readiness_pct"),
        "school_counts": view.get("school_counts") or {},
        "pilots": pilots,
        "items": all_items,
    }


def render_markdown(audit: Dict[str, Any]) -> str:
    rec = audit["recolors"]
    sf = audit["schemefit"]
    sh = audit["showcase"]
    rc_cnt = rec["revision_center_counts"]

    lines: List[str] = [
        "# T-155 Audit: Recolors, Etalons, SchemeFit Calibration & Pilot Carpets",
        "",
        "## 1. Documentation & Scope Check",
        "- `ops/ASSIGNMENTS.md`, `ops/QA.md`, `ops/MODELS.md` and task `T-155` are **not present** in `ops/` on `cps-v5` (present files: `GLOSSARY.md`, `JOURNAL.md`, `ROADMAP.md`, `STATE.md`, `VISION.md`; roadmap covers `T-001..T-154`).",
        "- Audit executed read-only against local repository state without deploying, modifying user data, or calling paid APIs.",
        "",
        "## 2. Existing Recolors & Etalons",
        f"- Scanned rug cards (`cps/data/rugs/*.json`): `{rec['total_rug_files']}`",
        f"- Saved `marks[].recolor` across all rug cards: `{rec['rug_mark_recolors']}`",
        f"- Saved `micro.recolor` votes across all rug cards: `{rec['micro_recolor_votes']}` (rugs: `{rec['micro_recolor_rugs']}`)",
    ]
    for ef in rec["etalon_files"]:
        lines.append(f"- Etalon log `{ef['path']}`: exists=`{ef['exists']}`, records=`{ef['records']}`")
    for vf in rec["variant_files"]:
        lines.append(f"- Scheme variants `{vf['path']}`: exists=`{vf['exists']}`, records=`{vf['records']}`")
    lines.extend([
        f"- Revision Center recolor queue (`RC.build_recolor_items`): `all_unfiltered={rc_cnt.get('all_unfiltered', 0)}`, `rect_hires={rc_cnt.get('rect_hires', 0)}`, `pending={rc_cnt.get('pending', 0)}`, `etalon={rc_cnt.get('etalon', 0)}`, `bad={rc_cnt.get('bad', 0)}`",
        "",
        "## 3. SchemeFit Calibration (`T-130`)",
        f"- Model file `{sf['calib_model_path']}` exists: `{sf['calib_model_exists']}`",
        f"- Active parameters (`DEFAULT_CALIB` fallback): `{json.dumps(sf['active_params'], ensure_ascii=False)}`",
        "- Known wiring discrepancies:",
        "  - `cps/tools/calibrate_schemefit.py` CLI defaults point to `data/work`, `data/rug_img`, `data/rect` instead of `cps/data/work`, `cps/data/rug_img`, `cps/data/rug_rect`.",
        "  - `cps/studio_extensions.py` (`POST /api/latif/calibrate_schemefit`) passes `rect_dir=Path(DATA) / 'rect'` instead of `Path(DATA) / 'rug_rect'`.",
        "",
        "### SchemeFit Dry-Run on Pilot Carpets (Read-Only)",
        "| Rug ID | Pending Marks | Tested | Fit OK | Time (s) | Sample `R²` |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for dr in sf["dry_runs"]:
        r2s = ", ".join(str(round(float(s["r2"]), 3)) if s.get("r2") is not None else "—" for s in dr["samples"])
        lines.append(
            f"| `{dr['rid']}` | {dr['pending_total']} | {dr['tested']} | {dr['fit_ok_count']} | {dr['elapsed_s']:.2f} | {r2s or '—'} |"
        )

    lines.extend([
        "",
        "## 4. Showcase Pool & Pilot Carpets Readiness (`T-139`, `T-148`, `T-149`, `T-150`)",
        f"- Pool (`{sh['pool_path']}`): `{sh['total']}` items, `ready_count={sh['ready_count']}/{sh['total']}`, `avg_readiness_pct={sh['avg_readiness_pct']}%`",
        f"- `pilot_ids` header count: `{len(sh['header_pilot_ids'])}` ({', '.join(f'`{x}`' for x in sh['header_pilot_ids'])})",
        f"- Items with `pilot=True`: `{sh['pilot_count']}`",
        "",
        "| Pilot Rug ID | School | Readiness | Mode (Twins) | Local Img (`rect`/`raw`) | Marks (`conf`/`sch`/`full`/`prop`) | Missing Steps |",
        "|---|---|---:|---|---|---|---|",
    ])
    for p in sh["pilots"]:
        mk = p["marks"]
        tw = f" ({len(p['open_twin_ids'])} twins)" if p["open_twin_ids"] else ""
        imgs = f"{'Y' if p['rect_img_exists'] else 'N'}/{'Y' if p['raw_img_exists'] else 'N'}"
        m_str = f"{mk['confirmed']}/{mk['confirmed_scheme']}/{mk['confirmed_full']}/{mk['proposed']}"
        miss = ", ".join(p["missing_steps"])
        lines.append(
            f"| `{p['rid']}` | {p['school']} | {p['readiness_pct']}% ({p['done_steps']}/{p['total_steps']}) | `{p['publish_mode']}`{tw} | {imgs} | {m_str} | {miss} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_audit(
    *,
    repo_root: Path = REPO_ROOT,
    data_dir: Optional[Path] = None,
    out_md: Optional[Path] = None,
    out_json: Optional[Path] = None,
    fit_limit: int = 3,
) -> Dict[str, Any]:
    d_dir = data_dir or (repo_root / "cps" / "data")
    rugs_dir = d_dir / "rugs"
    work_dir = d_dir / "work"
    rect_dir = d_dir / "rug_rect"
    img_dir = d_dir / "rug_img"
    bundle_path = repo_root / "cps" / "pixel_schemes_bundle_v2.json"

    recolors = _audit_recolors(d_dir, rugs_dir, work_dir, repo_root, bundle_path)
    showcase = _audit_pilots_and_showcase(d_dir, rugs_dir, rect_dir, img_dir, repo_root)

    dry_run_rids = [
        p["rid"] for p in showcase["pilots"]
        if (p["rect_img_exists"] or p["raw_img_exists"]) and p["marks"]["confirmed_scheme"] > 0
    ]
    schemefit = _audit_schemefit(
        d_dir, rugs_dir, work_dir, rect_dir, img_dir, repo_root, bundle_path, dry_run_rids, fit_limit
    )

    audit: Dict[str, Any] = {
        "schema": "carpets.wiki/t155_audit/v1",
        "recolors": recolors,
        "schemefit": schemefit,
        "showcase": showcase,
    }

    md_text = render_markdown(audit)
    md_path = out_md or (repo_root / "eval_out" / "t155_recolor_schemefit_audit.md")
    json_path = out_json or (repo_root / "eval_out" / "t155_recolor_schemefit_audit.json")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="T-155 reproducible audit of recolors, SchemeFit, and pilot carpets")
    ap.add_argument("--data-dir", default=str(CPS_DIR / "data"))
    ap.add_argument("--out-md", default=str(REPO_ROOT / "eval_out" / "t155_recolor_schemefit_audit.md"))
    ap.add_argument("--out-json", default=str(REPO_ROOT / "eval_out" / "t155_recolor_schemefit_audit.json"))
    ap.add_argument("--fit-limit", type=int, default=3)
    args = ap.parse_args()

    res = run_audit(
        repo_root=REPO_ROOT,
        data_dir=Path(args.data_dir),
        out_md=Path(args.out_md),
        out_json=Path(args.out_json),
        fit_limit=args.fit_limit,
    )
    print(json.dumps({
        "ok": True,
        "rug_files": res["recolors"]["total_rug_files"],
        "etalon_records": res["recolors"]["etalon_records"],
        "rug_mark_recolors": res["recolors"]["rug_mark_recolors"],
        "calib_model_exists": res["schemefit"]["calib_model_exists"],
        "showcase_total": res["showcase"]["total"],
        "showcase_ready": res["showcase"]["ready_count"],
        "pilot_count": res["showcase"]["pilot_count"],
        "out_md": args.out_md,
        "out_json": args.out_json,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
