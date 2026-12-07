"""Gold Pool diagnostic benchmark for Straightening / Fringe-Guard & Inside-Out Geometry.

Analyzes Gold Pool carpets with `quad` and `field` (`t043_field_net_gold_preds.json` + confirmed cards):
  1. Measures top/bottom border asymmetry (a physical indicator of corners drifting onto fringe/kilim end).
  2. Measures left/right border asymmetry and internal field tilt (how skewed the inner field remains after outer quad rectification).
  3. Compares flagged carpets vs TTA `smax_pct` to see how many potential fringe/skew issues TTA alone misses.

Run:
    python3 -m cps.tools.eval_rectify_fringe_gold
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from cps.gold_pool import is_gold_row

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    cards_dir = ROOT / "eval_out/_frame_retrain/cards/rugs"
    fpreds_path = ROOT / "eval_out/t043_field_net_gold_preds.json"
    cpreds_path = ROOT / "eval_out/t043_corner_v7_gold_preds.json"

    fpreds = {}
    if fpreds_path.exists():
        raw = json.loads(fpreds_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            fpreds = {it["id"]: it for it in raw if isinstance(it, dict) and "id" in it}
        elif isinstance(raw, dict):
            fpreds = raw.get("preds") or raw.get("items") or raw

    # Load Gold Pool cards
    gold_cards = {}
    for cf in cards_dir.glob("*.json"):
        r = json.loads(cf.read_text(encoding="utf-8"))
        if is_gold_row(r):
            gold_cards[r["id"]] = r

    rows = []
    for rid, r in sorted(gold_cards.items()):
        fp = fpreds.get(rid)
        if not isinstance(fp, dict) or not fp.get("has_border"):
            continue
        box = fp.get("box")  # [x0, y0, x1, y1] or [x, y, w, h]? Check values
        if not box or len(box) != 4:
            continue
        b0, b1, b2, b3 = [float(v) for v in box]
        # field_net_v2 format is always [x0, y0, x1, y1] in normalized [0..1]
        left_b, top_b, right_b, bot_b = b0, b1, 1.0 - b2, 1.0 - b3

        if min(left_b, top_b, right_b, bot_b) < 0.01:
            continue

        # 1. Top vs Bottom border asymmetry (fringe/kilim drift indicator!)
        tb_mean = 0.5 * (top_b + bot_b)
        tb_asym_pct = 100.0 * abs(top_b - bot_b) / max(tb_mean, 1e-4)
        # 2. Left vs Right border asymmetry
        lr_mean = 0.5 * (left_b + right_b)
        lr_asym_pct = 100.0 * abs(left_b - right_b) / max(lr_mean, 1e-4)
        # 3. Aspect of outer quad vs inner field (skew/perspective residual)
        quad = (r.get("layout") or {}).get("quad")
        quad_skew_deg = 0.0
        if quad and len(quad) == 4:
            # Angle between top edge and bottom edge of quad in image space
            q = np.array(quad, dtype=np.float32)
            v_top = q[1] - q[0]
            v_bot = q[2] - q[3]
            a_top = math.degrees(math.atan2(v_top[1], v_top[0]))
            a_bot = math.degrees(math.atan2(v_bot[1], v_bot[0]))
            quad_skew_deg = abs(a_top - a_bot)

        smax = float(fp.get("smax_pct") or 0.0)
        rows.append({
            "rid": rid,
            "school": r.get("school") or "",
            "res": f"{r.get('w')}x{r.get('h')}",
            "smax": smax,
            "top_b": round(top_b * 100, 2),
            "bot_b": round(bot_b * 100, 2),
            "tb_asym_pct": round(tb_asym_pct, 1),
            "lr_asym_pct": round(lr_asym_pct, 1),
            "quad_skew_deg": round(quad_skew_deg, 2),
        })

    n = len(rows)
    high_tb = [x for x in rows if x["tb_asym_pct"] >= 20.0]
    high_lr = [x for x in rows if x["lr_asym_pct"] >= 20.0]
    hidden_tta = [x for x in high_tb if x["smax"] <= 1.0]
    rows_sorted = sorted(rows, key=lambda x: -x["tb_asym_pct"])

    lines = [
        "# Диагностика выпрямления и бахромы на Золотом пуле (`eval_rectify_fringe_gold`)",
        "",
        f"- **Проанализировано ковров Золотого пула с `quad` и каймой (`field_net_v2`):** **{n}**",
        f"- **Асимметрия торцевых кайм `|top - bot| / mean ≥ 20%` (индикатор ухода на бахрому / обрезанного торца):** **{len(high_tb)}** ({100.0 * len(high_tb) / max(1, n):.1f}%)",
        f"- **Из них прошли TTA с высокой уверенностью (`smax ≤ 1.0%`, т. е. «скрытые» для TTA):** **{len(hidden_tta)}** ({100.0 * len(hidden_tta) / max(1, len(high_tb)):.1f}% от асимметричных)",
        f"- **Асимметрия боковых кайм `|left - right| / mean ≥ 20%`:** **{len(high_lr)}** ({100.0 * len(high_lr) / max(1, n):.1f}%)",
        f"- **Медиана `tb_asym_pct`:** {np.median([x['tb_asym_pct'] for x in rows]):.1f}% | **p90:** {np.percentile([x['tb_asym_pct'] for x in rows], 90):.1f}%",
        f"- **Медиана `lr_asym_pct`:** {np.median([x['lr_asym_pct'] for x in rows]):.1f}% | **p90:** {np.percentile([x['lr_asym_pct'] for x in rows], 90):.1f}%",
        "",
        "## Топ-15 ковров Золотого пула с наибольшей асимметрией торцов (кандидаты на уход угла на бахрому / `Inside-Out` выпрямление)",
        "",
        "| Ковёр | Школа | Разрешение | Верх. кайма % | Нижн. кайма % | Асимметрия торцов | Асимметрия боков | TTA smax % |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for x in rows_sorted[:15]:
        lines.append(
            f"| `{x['rid']}` | {x['school'] or '—'} | {x['res']} | {x['top_b']}% | {x['bot_b']}% | **{x['tb_asym_pct']}%** | {x['lr_asym_pct']}% | {x['smax']:.2f}% |"
        )

    out_md = ROOT / "eval_out/gold_rectify_fringe_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
