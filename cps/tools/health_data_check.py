"""T-083: Comprehensive pre-release health & data integrity validator (`cps/tools/health_data_check.py`).

Checks:
  1. JSON parse validity of all files in `cps/models/*.json`, `data/*.json`, `data/articles/*.json`, `cps/i18n/*.json`.
  2. Strict academic validation of all editorial articles (`cps/editorial_engine.py`).
  3. Provenance check on `data/showcase_30.json` (`cps/provenance_check.py`).
  4. SVG purity audit (`cps/tools/validate_all_svg.py`).
  5. Secret/token leak scan across `cps/*.py`, `cps/static/*.js`, `cps/i18n/*.json`, `data/articles/*.json`.
  6. `#appVer` integrity check in `cps/index.html`.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

from cps import editorial_engine as EE
from cps.provenance_check import check_bundle
from cps.tools.validate_all_svg import run_audit as run_svg_audit

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"sk-or-v1-[0-9a-f]{32,}"),
    re.compile(r"ghp_[0-9A-Za-z]{30,}"),
    re.compile(r"BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY"),
]


def run_health_check(
    repo_root: Path | None = None,
    report_path: str = "eval_out/t083_prerelease_health.md",
) -> Dict[str, Any]:
    root = repo_root or Path(__file__).resolve().parent.parent.parent
    errors: List[str] = []

    # 1. JSON files integrity
    json_globs = [
        root / "cps" / "models",
        root / "cps" / "i18n",
        root / "data",
        root / "data" / "articles",
    ]
    json_checked = 0
    for d in json_globs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.json")):
            json_checked += 1
            try:
                json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                errors.append(f"invalid JSON {p.relative_to(root)}: {e}")

    # 2. Editorial articles validation
    arts = EE.load_articles(root / "data" / "articles")
    smap = EE.load_sources_map(root / "data" / "sources.json")
    for a in arts:
        for e in EE.validate_article(a, smap):
            errors.append(f"article:{e}")

    # 3. Provenance check on showcase_30.json
    sc_path = root / "data" / "showcase_30.json"
    if sc_path.exists():
        p_errs = check_bundle(json.loads(sc_path.read_text(encoding="utf-8")))
        errors.extend(f"provenance:{e}" for e in p_errs)

    # 4. SVG purity audit
    svg_res = run_svg_audit(
        site_dir=str(root / "cps" / "deploy" / "site"),
        bundle_path=str(root / "cps" / "pixel_schemes_bundle_v2.json"),
        report_path=str(root / "eval_out" / "t065_svg_audit.md"),
    )
    errors.extend(f"svg:{e}" for e in svg_res["errors"])

    # 5. Secret leak scan
    scan_files: List[Path] = []
    for folder, pat in (
        (root / "cps", "*.py"),
        (root / "cps" / "static", "*.js"),
        (root / "cps" / "i18n", "*.json"),
        (root / "data" / "articles", "*.json"),
    ):
        if folder.exists():
            scan_files.extend(folder.glob(pat))
    for p in scan_files:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for rx in _SECRET_PATTERNS:
            if rx.search(txt):
                errors.append(f"secret_leak_suspected:{p.relative_to(root)}")

    # 6. #appVer present in cps/index.html
    idx_p = root / "cps" / "index.html"
    app_ver = ""
    if idx_p.exists():
        m = re.search(r'id="appVer"[^>]*>(v[0-9.]+)<', idx_p.read_text(encoding="utf-8", errors="ignore"))
        if m:
            app_ver = m.group(1)
        else:
            errors.append("appVer missing in cps/index.html")

    lines = [
        "# T-083 — Pre-Release Health & Data Integrity Report",
        "",
        f"- **JSON files validated:** {json_checked}",
        f"- **Editorial articles validated (`T-020`/`T-077`):** {len(arts)}",
        f"- **SVG diagrams audited (`T-065`):** {svg_res['checked_site']} site + {svg_res['checked_bundle']} bundle",
        f"- **Files scanned for secret leaks:** {len(scan_files)}",
        f"- **Studio `#appVer`:** `{app_ver}`",
        f"- **Total errors:** **{len(errors)}**",
        "",
    ]
    if errors:
        lines.append("## Errors")
        lines.extend(f"- {e}" for e in errors[:50])
    else:
        lines.append("All pre-release checks passed with **0 errors**.")

    rep_p = root / report_path
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "json_checked": json_checked,
        "articles_checked": len(arts),
        "svg_checked": svg_res["checked_site"] + svg_res["checked_bundle"],
        "files_scanned": len(scan_files),
        "app_ver": app_ver,
        "errors": errors,
    }


if __name__ == "__main__":
    res = run_health_check()
    print(json.dumps({k: (len(v) if k == "errors" else v) for k, v in res.items()}, ensure_ascii=False))
    sys.exit(1 if res["errors"] else 0)
