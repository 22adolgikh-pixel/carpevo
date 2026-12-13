"""T-119: Дашборд «Рост Latif» по неделям из eval_out/latif_growth.jsonl."""
from __future__ import annotations

import html
import json
import os
from typing import Any, Dict, List, Optional

BENCH_SPECS: List[Dict[str, Any]] = [
    {"task": "T1", "metric": "f1", "label": {"ru": "Т1 · Повторы (F1)", "en": "T1 · Repeats (F1)", "az": "T1 · Təkrarlar (F1)"}, "base": 0.72, "pct": True},
    {"task": "T2", "metric": "top1", "label": {"ru": "Т2 · Имя узора (top-1)", "en": "T2 · Motif name (top-1)", "az": "T2 · Naxış adı (top-1)"}, "base": 0.81, "pct": True},
    {"task": "T2", "metric": "top3", "label": {"ru": "Т2 · Имя узора (top-3)", "en": "T2 · Motif name (top-3)", "az": "T2 · Naxış adı (top-3)"}, "base": None, "pct": True},
    {"task": "T3", "metric": "hit1", "label": {"ru": "Т3 · Поиск по коврам (Hit@1)", "en": "T3 · Cross-rug search (Hit@1)", "az": "T3 · Xalçalar üzrə axtarış (Hit@1)"}, "base": 0.28, "pct": True},
    {"task": "T3", "metric": "hit5", "label": {"ru": "Т3 · Поиск по коврам (Hit@5)", "en": "T3 · Cross-rug search (Hit@5)", "az": "T3 · Xalçalar üzrə axtarış (Hit@5)"}, "base": 0.56, "pct": True},
    {"task": "T4", "metric": "auc", "label": {"ru": "Т4 · Качество рамки (AUC)", "en": "T4 · Box quality (AUC)", "az": "T4 · Çərçivə keyfiyyəti (AUC)"}, "base": 0.948, "pct": False},
    {"task": "T5", "metric": "le1", "label": {"ru": "Т5 · Край ≤ 1 %", "en": "T5 · Edge ≤ 1%", "az": "T5 · Kənar ≤ 1%"}, "base": 0.83, "pct": True},
    {"task": "T5", "metric": "le2", "label": {"ru": "Т5 · Край ≤ 2 %", "en": "T5 · Edge ≤ 2%", "az": "T5 · Kənar ≤ 2%"}, "base": 0.90, "pct": True},
    {"task": "T6", "metric": "acc", "label": {"ru": "Т6 · Школа ковра (acc)", "en": "T6 · Carpet school (acc)", "az": "T6 · Xalça məktəbi (acc)"}, "base": 0.23, "pct": True},
]

OPS_SPECS: List[Dict[str, Any]] = [
    {"key": "accepted_no_edit", "label": {"ru": "Принято без правки", "en": "Accepted without edit", "az": "Düzəlişsiz qəbul"}, "base": "перенос 98 % · образец 71 % · симм. 61 %", "pct": True},
    {"key": "auto_accept_coverage", "label": {"ru": "Покрытие автоприёма (≤ 2 %)", "en": "Auto-accept coverage (≤ 2%)", "az": "Avtoqəbul əhatəsi (≤ 2%)"}, "base": "0 %", "pct": True},
    {"key": "audit_error", "label": {"ru": "Ошибка в аудите", "en": "Audit error rate", "az": "Audit xətası"}, "base": "≤ 2 %", "pct": True},
    {"key": "expert_minutes", "label": {"ru": "Минут эксперта на ковёр (Т7)", "en": "Expert minutes / carpet (T7)", "az": "Ekspert dəqiqəsi / xalça (T7)"}, "base": "—", "pct": False},
    {"key": "kerimov_5plus", "label": {"ru": "Имён Керимова с ≥ 5 примерами", "en": "Kerimov names with ≥ 5 examples", "az": "≥ 5 nümunəli Kərimov adları"}, "base": "27–37 / 779", "pct": False},
    {"key": "full_rugs", "label": {"ru": "Ковров с полной разметкой", "en": "Fully annotated carpets", "az": "Tam nişanlanmış xalçalar"}, "base": "234", "pct": False},
]


def _default_growth_path(repo_root: Optional[str] = None) -> str:
    root = repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "eval_out", "latif_growth.jsonl")


def load_growth_rows(path: Optional[str] = None, repo_root: Optional[str] = None) -> List[Dict[str, Any]]:
    p = path or _default_growth_path(repo_root)
    if not os.path.exists(p):
        return []
    rows: List[Dict[str, Any]] = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def get_growth_summary(path: Optional[str] = None, repo_root: Optional[str] = None) -> Dict[str, Any]:
    rows = load_growth_rows(path=path, repo_root=repo_root)
    return {
        "rows": rows,
        "count": len(rows),
        "latest": rows[-1] if rows else None,
        "bench_specs": BENCH_SPECS,
        "ops_specs": OPS_SPECS,
    }


def _fmt_val(val: Any, pct: bool) -> str:
    if val is None:
        return "—"
    if isinstance(val, (list, tuple)) and val:
        pt = float(val[0])
        lo = float(val[1]) if len(val) > 1 else pt
        hi = float(val[2]) if len(val) > 2 else pt
        if pct:
            return f"{pt * 100:.1f}% [{lo * 100:.1f}–{hi * 100:.1f}%]"
        return f"{pt:.3f} [{lo:.3f}–{hi:.3f}]"
    if isinstance(val, (int, float)):
        return f"{float(val) * 100:.1f}%" if pct else f"{float(val):.3f}"
    return str(val)


def _svg_ci_chart(rows: List[Dict[str, Any]], task: str, metric: str, base: Optional[float]) -> str:
    """Build a compact inline SVG chart with 95% CI error bars across weeks."""
    pts = []
    for i, r in enumerate(rows):
        v = (r.get("bench") or {}).get(task, {}).get(metric)
        if isinstance(v, (list, tuple)) and v:
            pts.append((i, r.get("date", ""), float(v[0]), float(v[1]) if len(v) > 1 else float(v[0]), float(v[2]) if len(v) > 2 else float(v[0])))
    if not pts:
        return ""
    w, h, pad_x, pad_y = 260, 68, 16, 10
    n = len(pts)
    x_pos = lambda idx: pad_x + (w - 2 * pad_x) * (0.5 if n == 1 else idx / max(1, n - 1))
    y_pos = lambda val: h - pad_y - (h - 2 * pad_y) * max(0.0, min(1.0, val))

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" style="display:block;overflow:visible" aria-hidden="true">']
    if base is not None:
        yb = y_pos(base)
        parts.append(f'<line x1="{pad_x}" y1="{yb:.1f}" x2="{w - pad_x}" y2="{yb:.1f}" stroke="currentColor" stroke-opacity="0.28" stroke-dasharray="3 3" stroke-width="1"/>')
    if n > 1:
        poly = " ".join(f"{x_pos(i):.1f},{y_pos(pt):.1f}" for i, _, pt, _, _ in pts)
        parts.append(f'<polyline fill="none" stroke="#3b82f6" stroke-width="2" points="{poly}"/>')
    for i, dt_s, pt, lo, hi in pts:
        x = x_pos(i)
        yp, yl, yh = y_pos(pt), y_pos(lo), y_pos(hi)
        parts.append(f'<line x1="{x:.1f}" y1="{yl:.1f}" x2="{x:.1f}" y2="{yh:.1f}" stroke="#60a5fa" stroke-width="2" stroke-opacity="0.65"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="{yp:.1f}" r="3.5" fill="#3b82f6"><title>{html.escape(dt_s)}: {pt:.3f} [{lo:.3f}–{hi:.3f}]</title></circle>')
    parts.append("</svg>")
    return "".join(parts)


def render_growth_html(summary: Dict[str, Any], lang: str = "ru") -> str:
    """Render T-119 weekly growth dashboard HTML for /latif-ai."""
    rows = summary.get("rows") or []
    latest = summary.get("latest")
    loc = lang if lang in ("ru", "en", "az") else "ru"
    titles = {
        "ru": ("2b. Рост Latif по неделям (бенчмарк T-104)", "Нет записей в eval_out/latif_growth.jsonl.", "База", "Недель в журнале", "Операционные показатели"),
        "en": ("2b. Latif Weekly Growth (Benchmark T-104)", "No records in eval_out/latif_growth.jsonl yet.", "Baseline", "Weeks logged", "Operational metrics"),
        "az": ("2b. Latif AI həftəlik inkişafı (T-104 etalonu)", "eval_out/latif_growth.jsonl faylında hələ qeyd yoxdur.", "Baza", "Həftə sayı", "Əməliyyat göstəriciləri"),
    }[loc]
    if not latest:
        return f"<h2>{html.escape(titles[0])}</h2><p class=\"sub\">{html.escape(titles[1])}</p>"

    cards = []
    for sp in BENCH_SPECS:
        t, m = sp["task"], sp["metric"]
        val = (latest.get("bench") or {}).get(t, {}).get(m)
        if val is None and sp["base"] is None:
            continue
        lbl = sp["label"][loc]
        base_str = _fmt_val(sp["base"], sp["pct"]) if sp["base"] is not None else "—"
        cur_str = _fmt_val(val, sp["pct"])
        svg = _svg_ci_chart(rows, t, m, sp["base"])
        cards.append(
            f'<div class="card"><b>{html.escape(lbl)}</b>'
            f'<div style="font-size:1.15em;font-weight:600;margin:4px 0">{html.escape(cur_str)}</div>'
            f'<span class="sub">{html.escape(titles[2])}: {html.escape(base_str)}</span>{svg}</div>'
        )

    ops = latest.get("ops") or {}
    ops_items = []
    for sp in OPS_SPECS:
        v = ops.get(sp["key"])
        v_str = _fmt_val(v, sp["pct"]) if v is not None else "—"
        ops_items.append(
            f'<div class="card"><b>{html.escape(sp["label"][loc])}</b>'
            f'<div style="font-size:1.05em;font-weight:600;margin:4px 0">{html.escape(v_str)}</div>'
            f'<span class="sub">{html.escape(titles[2])}: {html.escape(sp["base"])}</span></div>'
        )

    meta = f"{html.escape(titles[3])}: {len(rows)} · {html.escape(str(latest.get('date', '')))} · {html.escape(str(latest.get('label', '')))}"
    return (
        f"<h2>{html.escape(titles[0])}</h2>"
        f"<p class=\"sub\">{meta}</p>"
        f"<div class=\"grid\">{''.join(cards)}</div>"
        f"<h3>{html.escape(titles[4])}</h3>"
        f"<div class=\"grid\">{''.join(ops_items)}</div>"
    )
