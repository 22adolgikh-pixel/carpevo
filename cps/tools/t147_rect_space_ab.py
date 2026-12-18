"""T-147 A/B geometric & coordinate audit: raw_box vs rect_box across local catalog."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from cps import rug_rect

REPO_ROOT = Path(__file__).resolve().parents[2]
RECT_OK = {"confirmed", "auto", "manual", "ok"}


def _iou(b1: List[float], b2: List[float]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def run_ab(data_dir: Path, out_md: Path) -> Dict[str, Any]:
    rugs_dir = data_dir / "rugs"
    files = sorted(rugs_dir.glob("*.json")) if rugs_dir.exists() else []
    n_rugs = 0
    n_rect = 0
    n_marks = 0
    n_skewed_aspect = 0
    n_shifted_box = 0
    ious: List[float] = []
    aspect_diffs: List[float] = []

    for f in files:
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        n_rugs += 1
        lay = c.get("layout") or {}
        quad = lay.get("quad")
        if not (isinstance(quad, list) and len(quad) == 4 and lay.get("quad_status") in RECT_OK):
            continue
        n_rect += 1
        for m in c.get("marks") or []:
            if m.get("status") == "rejected":
                continue
            box = m.get("box")
            if not (isinstance(box, list) and len(box) == 4 and box[2] > 0 and box[3] > 0):
                continue
            n_marks += 1
            rbox = rug_rect.raw_box_to_rect_box(box, quad)
            iou = _iou(box, rbox)
            ious.append(iou)
            if iou < 0.70:
                n_shifted_box += 1
            ar_raw = float(box[2]) / max(float(box[3]), 1e-6)
            ar_rect = float(rbox[2]) / max(float(rbox[3]), 1e-6)
            rel_ar = abs(ar_raw - ar_rect) / max(ar_rect, 1e-6)
            aspect_diffs.append(rel_ar)
            if rel_ar > 0.10:
                n_skewed_aspect += 1

    mean_iou = sum(ious) / len(ious) if ious else 0.0
    mean_ar_diff = sum(aspect_diffs) / len(aspect_diffs) if aspect_diffs else 0.0
    lines = [
        "# T-147: Аудит единого выпрямленного пространства (`raw_box` vs `rect_box`)",
        "",
        f"- Каталог: `{data_dir}`",
        f"- Карточек всего: **{n_rugs}** · с подтверждённым/валидным `quad`: **{n_rect}**",
        f"- Размеченных рамок (`marks`): **{n_marks}**",
        f"- Средний IoU (`raw_box` vs `rect_box`): **{mean_iou:.3f}**",
        f"- Рамки со сдвигом `IoU < 0.70` (где `raw` и `rect` сильно расходятся): **{n_shifted_box} / {n_marks}** ({(100 * n_shifted_box / n_marks) if n_marks else 0:.1f}%)",
        f"- Рамки с искажением пропорций >10% (важно для наложения схем и `T-108` aspect-фильтра): **{n_skewed_aspect} / {n_marks}** ({(100 * n_skewed_aspect / n_marks) if n_marks else 0:.1f}%)",
        f"- Среднее отклонение aspect ratio: **{mean_ar_diff * 100:.1f}%**",
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return {
        "n_rugs": n_rugs,
        "n_rect": n_rect,
        "n_marks": n_marks,
        "mean_iou": round(mean_iou, 4),
        "n_shifted_box": n_shifted_box,
        "n_skewed_aspect": n_skewed_aspect,
        "out_md": str(out_md),
    }


def main() -> None:
    data_dir = REPO_ROOT / "data"
    if not (data_dir / "rugs").exists():
        data_dir = REPO_ROOT / "cps" / "data"
    res = run_ab(data_dir, REPO_ROOT / "eval_out" / "t147_rect_space_ab.md")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
