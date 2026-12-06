"""T-065: Validator for clean <path> SVG exports and public SVG assets."""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

FORBIDDEN_DYE_CLAIMS = ("iron-tannin", "madder", "cochineal", "indigo")


def validate_svg_text(svg_text: str, name: str = "") -> List[str]:
    errors: List[str] = []
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as e:
        return [f"{name}: invalid XML ({e})"]

    paths = [el for el in root.iter() if el.tag.endswith("path")]
    rects = [el for el in root.iter() if el.tag.endswith("rect")]
    if not paths:
        errors.append(f"{name}: no <path> elements found")
    if len(rects) > 2:
        errors.append(f"{name}: too many <rect> elements ({len(rects)}), possible pixel-rect export")

    low = svg_text.lower()
    for term in FORBIDDEN_DYE_CLAIMS:
        if term in low:
            errors.append(f"{name}: unverified dye chemistry claim '{term}'")
    return errors


def run_audit(
    site_dir: str = "cps/deploy/site",
    bundle_path: str = "cps/pixel_schemes_bundle_v2.json",
    report_path: str = "eval_out/t065_svg_audit.md",
) -> Dict[str, Any]:
    site_svgs = sorted(Path(site_dir).rglob("*.svg")) if Path(site_dir).exists() else []
    errors: List[str] = []
    checked_site = 0
    for p in site_svgs:
        checked_site += 1
        errors.extend(validate_svg_text(p.read_text(encoding="utf-8", errors="ignore"), str(p)))

    checked_bundle = 0
    if Path(bundle_path).exists():
        try:
            from cps.vector_export import export_pattern_vector
            raw = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
            schemes = raw.get("items") if isinstance(raw, dict) and "items" in raw else (
                raw.get("schemes", raw) if isinstance(raw, dict) else raw
            )
            if isinstance(schemes, dict):
                items = list(schemes.items())[:100]
            elif isinstance(schemes, list):
                items = [(str(x.get("id") or i), x) for i, x in enumerate(schemes[:100])]
            else:
                items = []
            for sid, sch in items:
                if not isinstance(sch, dict):
                    continue
                mat = sch.get("matrix") or sch
                if not mat.get("rows"):
                    continue
                svg, _ = export_pattern_vector({**mat, "id": sid, "slug": sid})
                checked_bundle += 1
                errors.extend(validate_svg_text(svg, f"bundle:{sid}"))
        except Exception as e:
            errors.append(f"bundle_check_skipped: {e}")

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# T-065 — Аудит чистоты SVG-схем",
        "",
        f"- Проверено SVG на сайте (`{site_dir}`): **{checked_site}**",
        f"- Проверено SVG из бандла (`{bundle_path}`): **{checked_bundle}**",
        f"- Ошибок: **{len(errors)}**",
        "",
    ]
    if errors:
        lines.append("## Ошибки")
        lines.extend(f"- {e}" for e in errors[:50])
    else:
        lines.append("Все проверенные SVG валидны, используют `<path>` и не содержат неподтверждённых утверждений о красителе.")
    Path(report_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"checked_site": checked_site, "checked_bundle": checked_bundle, "errors": errors}


if __name__ == "__main__":
    res = run_audit()
    print(json.dumps({"checked_site": res["checked_site"], "checked_bundle": res["checked_bundle"], "errors": len(res["errors"])}))
    sys.exit(1 if res["errors"] else 0)
