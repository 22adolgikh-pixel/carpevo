"""T-029: compare a fresh `/api/bundle` export with `cps/pixel_schemes_bundle_v2.json`.

Usage (from the repo root):
    python3 cps/tools/t029_compare_bundle.py ~/Downloads/pixel_schemes_bundle.json          # report only
    python3 cps/tools/t029_compare_bundle.py ~/Downloads/pixel_schemes_bundle.json --apply  # + replace and rebuild showcase

The fresh file is downloaded by the owner while logged in to studio.carpets.wiki
(`/api/bundle` requires auth; credentials are never stored in the repo).
Report: eval_out/t029_bundle_diff.md (scheme-by-scheme; the 15 showcase patterns first).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[2]
OLD = REPO / "cps" / "pixel_schemes_bundle_v2.json"
SHOWCASE = REPO / "data" / "showcase_30.json"
REPORT = REPO / "eval_out" / "t029_bundle_diff.md"
KERIMOV_RECHECK = "2026-10-31"
FIELDS = ("table", "fig", "name", "name_az", "name_book", "translation", "carpet", "type", "source")


def _load(p: Path) -> Dict[str, Dict[str, Any]]:
    b = json.loads(Path(p).expanduser().read_text(encoding="utf-8"))
    return b, {str(it["id"]): it for it in b.get("items", [])}


def _h(it: Dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps([it.get("rows"), it.get("palette")], ensure_ascii=False).encode()).hexdigest()[:10]


def _diff(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:
    out = [f"{k}: `{a.get(k)}` → `{b.get(k)}`" for k in FIELDS
           if k in b and str(a.get(k) or "") != str(b.get(k) or "")]
    if _h(a) != _h(b):
        out.append("matrix/palette changed")
    return out


def compare(new_path: Path) -> Dict[str, Any]:
    nb, new = _load(new_path)
    _, old = _load(OLD)
    exported = str(nb.get("exported", ""))
    if nb.get("kind") != "carpet_pixel_schemes":
        raise SystemExit(f"Not a /api/bundle export: kind={nb.get('kind')!r}")
    if exported[:10] < KERIMOV_RECHECK:
        raise SystemExit(f"Export {exported} is older than the Kerimov recheck {KERIMOV_RECHECK}")
    show = []
    if SHOWCASE.exists():
        sb = json.loads(SHOWCASE.read_text(encoding="utf-8"))
        show = [m.get("legacy_studio_id") or m["slug"] for m in sb.get("motifs", [])]
    lines = [f"# T-029 — bundle diff", "", f"- old: `{OLD.name}` ({len(old)} schemes)",
             f"- new: exported {exported} ({len(new)} schemes)", ""]
    lines += ["## 15 showcase patterns", ""]
    n_show_changed = 0
    for sid in show:
        if sid not in new:
            lines.append(f"- **{sid}** — missing in new export (dropped or renamed)")
            n_show_changed += 1
        elif sid in old and (d := _diff(old[sid], new[sid])):
            lines.append(f"- **{sid}** — " + "; ".join(d))
            n_show_changed += 1
        else:
            lines.append(f"- {sid} — no change")
    changed = {i: _diff(old[i], new[i]) for i in old if i in new}
    changed = {i: d for i, d in changed.items() if d}
    gone = sorted(set(old) - set(new))
    added = sorted(set(new) - set(old))
    lines += ["", f"## All schemes: changed {len(changed)}, removed {len(gone)}, added {len(added)}", ""]
    lines += [f"- {i}: " + "; ".join(d) for i, d in sorted(changed.items())]
    if gone:
        lines += ["", "Removed: " + ", ".join(gone)]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"exported": exported, "new": len(new), "old": len(old), "changed": len(changed),
            "removed": len(gone), "added": len(added), "showcase_changed": n_show_changed, "report": str(REPORT)}


def main(argv: List[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    res = compare(Path(argv[0]))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if "--apply" in argv:
        shutil.copyfile(Path(argv[0]).expanduser(), OLD)
        sys.path.insert(0, str(REPO))
        from cps.tools import build_showcase_30
        print(build_showcase_30.build_and_audit(write=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
