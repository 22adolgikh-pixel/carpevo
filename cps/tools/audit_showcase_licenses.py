"""T-149: Audit license & publication modes across `data/showcase_pool.json`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps import showcase_pool as SP


def run_audit(
    *,
    data_dir: Path | None = None,
    rugs_dir: Path | None = None,
    out_md: Path | None = None,
) -> dict:
    dd = data_dir or (REPO_ROOT / "cps" / "data")
    rd = rugs_dir or (dd / "rugs")
    view = SP.get_showcase_pool_view(data_dir=dd, rugs_dir=rd, repo_root=REPO_ROOT)
    items = view.get("items") or []

    counts = {"open_photo": 0, "open_twin": 0, "reconstruction_2_5d": 0}
    lines = [
        "# T-149: Аудит лицензий и режимов публикации Витрины (`data/showcase_pool.json`)",
        "",
        f"- Всего ковров в пуле: **{len(items)}**",
    ]
    for it in items:
        mode = str(it.get("publish_mode") or "reconstruction_2_5d")
        counts[mode] = counts.get(mode, 0) + 1

    lines.extend([
        f"- `open_photo` (открытое фото Wikimedia/музея): **{counts['open_photo']}**",
        f"- `open_twin` (закрытый оригинал + открытый `same_ok`-двойник): **{counts['open_twin']}**",
        f"- `reconstruction_2_5d` (`derived_reconstruction`: свой вектор + 2.5D-ворс без чужого фото): **{counts['reconstruction_2_5d']}**",
        "",
        "| Ковёр | Школа | Пилот | Готовность | Режим публикации | Открытый двойник (`same_ok`) |",
        "|---|---|---:|---:|---|---|",
    ])
    for it in items:
        pil = "⭐" if it.get("pilot") else ""
        twins = ", ".join(it.get("open_twin_ids") or []) or "—"
        lines.append(
            f"| `{it['rid']}` | `{it.get('school') or '—'}` | {pil} | {it.get('readiness_pct', 0)}% | `{it.get('publish_mode')}` | {twins} |"
        )
    lines.append("")

    report_p = out_md or (REPO_ROOT / "eval_out" / "t149_showcase_licenses.md")
    report_p.parent.mkdir(parents=True, exist_ok=True)
    report_p.write_text("\n".join(lines), encoding="utf-8")
    return {"counts": counts, "total": len(items), "report": str(report_p)}


if __name__ == "__main__":
    print(json.dumps(run_audit(), ensure_ascii=False, indent=2))
