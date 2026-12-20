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


def _load_scheme_aspects(repo_root: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    bp = repo_root / "cps" / "pixel_schemes_bundle_v2.json"
    if not bp.exists():
        return out
    try:
        doc = json.loads(bp.read_text(encoding="utf-8"))
        items = doc.get("schemes") or doc.get("items") or (doc if isinstance(doc, list) else [])
        if isinstance(items, dict):
            items = list(items.values())
        for it in items:
            if not isinstance(it, dict):
                continue
            sid = str(it.get("id") or "").strip()
            mat = it.get("matrix") or {}
            mw = int(mat.get("w") or it.get("w") or 0)
            mh = int(mat.get("h") or it.get("h") or 0)
            if not (mw and mh) and isinstance(mat.get("rows"), list) and mat["rows"]:
                mh = len(mat["rows"])
                mw = len(str(mat["rows"][0]))
            if sid and mw > 0 and mh > 0:
                out[sid] = float(mw) / float(mh)
    except Exception:
        pass
    return out


def _min_rot_ar_err(ar_obs: float, ar_true: float) -> float:
    e0 = abs(ar_obs - ar_true) / max(ar_true, 1e-6)
    inv = 1.0 / max(ar_true, 1e-6)
    e90 = abs(ar_obs - inv) / max(inv, 1e-6)
    return min(e0, e90)


def run_ab(data_dir: Path, out_md: Path) -> Dict[str, Any]:
    rugs_dir = data_dir / "rugs"
    files = sorted(rugs_dir.glob("*.json")) if rugs_dir.exists() else []
    scheme_ars = _load_scheme_aspects(REPO_ROOT)
    n_rugs = 0
    n_rect = 0
    n_marks = 0
    n_skewed_aspect = 0
    n_shifted_box = 0
    ious: List[float] = []
    aspect_diffs: List[float] = []
    raw_sch_errs: List[float] = []
    rect_sch_errs: List[float] = []
    raw_pass_25 = 0
    rect_pass_25 = 0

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
        w_img = int(c.get("w") or 1000)
        h_img = int(c.get("h") or 1400)
        q_px = [[float(p[0]) * w_img, float(p[1]) * h_img] for p in quad]
        rw_px, rh_px = rug_rect.rect_size(q_px, 1000, (w_img, h_img))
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
            sid = str(m.get("scheme") or "").strip()
            if m.get("status") == "confirmed" and sid in scheme_ars and not m.get("partial"):
                ar_raw_px = (float(box[2]) * w_img) / max(float(box[3]) * h_img, 1e-6)
                ar_rect_px = (float(rbox[2]) * rw_px) / max(float(rbox[3]) * rh_px, 1e-6)
                e_raw = _min_rot_ar_err(ar_raw_px, scheme_ars[sid])
                e_rect = _min_rot_ar_err(ar_rect_px, scheme_ars[sid])
                raw_sch_errs.append(e_raw)
                rect_sch_errs.append(e_rect)
                if e_raw <= 0.25:
                    raw_pass_25 += 1
                if e_rect <= 0.25:
                    rect_pass_25 += 1

    mean_iou = sum(ious) / len(ious) if ious else 0.0
    mean_ar_diff = sum(aspect_diffs) / len(aspect_diffs) if aspect_diffs else 0.0
    n_sch = len(raw_sch_errs)
    med_raw_err = sorted(raw_sch_errs)[n_sch // 2] if n_sch else 0.0
    med_rect_err = sorted(rect_sch_errs)[n_sch // 2] if n_sch else 0.0
    lines = [
        "# T-147: Аудит и A/B единого выпрямленного пространства (`raw_box` vs `rect_box`)",
        "",
        f"- Каталог: `{data_dir}`",
        f"- Карточек всего: **{n_rugs}** · с подтверждённым/валидным `quad`: **{n_rect}**",
        f"- Размеченных рамок (`marks`): **{n_marks}**",
        f"- Средний IoU (`raw_box` vs `rect_box`): **{mean_iou:.3f}**",
        f"- Рамки со сдвигом `IoU < 0.70` (где `raw` и `rect` сильно расходятся): **{n_shifted_box} / {n_marks}** ({(100 * n_shifted_box / n_marks) if n_marks else 0:.1f}%)",
        f"- Рамки с искажением пропорций >10% (важно для наложения схем и `T-108` aspect-фильтра): **{n_skewed_aspect} / {n_marks}** ({(100 * n_skewed_aspect / n_marks) if n_marks else 0:.1f}%)",
        f"- Среднее отклонение aspect ratio: **{mean_ar_diff * 100:.1f}%**",
    ]
    if n_sch:
        lines.extend([
            "",
            "## A/B совпадения физических пропорций кропа со схемой Керимова (`T-108` aspect gate)",
            f"- Подтверждённых связок «рамка ↔ схема Керимова» (`n`): **{n_sch}**",
            f"- Медианная ошибка пропорций в `raw`-кадре: **{med_raw_err * 100:.2f}%** → в `rect`-пространстве: **{med_rect_err * 100:.2f}%**",
            f"- Проходят фильтр пропорций `≤25%` (`T-108`/`knot_scale`): `raw` **{raw_pass_25}/{n_sch}** ({100 * raw_pass_25 / n_sch:.1f}%) → `rect` **{rect_pass_25}/{n_sch}** ({100 * rect_pass_25 / n_sch:.1f}%)",
        ])
    lines.append("")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return {
        "n_rugs": n_rugs,
        "n_rect": n_rect,
        "n_marks": n_marks,
        "mean_iou": round(mean_iou, 4),
        "n_shifted_box": n_shifted_box,
        "n_skewed_aspect": n_skewed_aspect,
        "n_scheme_pairs": n_sch,
        "med_raw_ar_err": round(med_raw_err, 4),
        "med_rect_ar_err": round(med_rect_err, 4),
        "raw_pass_25": raw_pass_25,
        "rect_pass_25": rect_pass_25,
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
