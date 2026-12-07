"""Live Visual Roadmap page renderer (`cps/roadmap_page.py`) for Studio & carpets.wiki."""
from __future__ import annotations

import html
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def parse_roadmap_tasks(repo_root: Optional[Path] = None) -> Tuple[List[Dict[str, str]], Counter]:
    root = repo_root or Path(__file__).resolve().parents[1]
    rm_path = root / "ops" / "ROADMAP.md"
    if not rm_path.exists():
        return [], Counter()
    txt = rm_path.read_text(encoding="utf-8")
    tasks: List[Dict[str, str]] = []
    seen = set()
    for m in re.finditer(r"-\s+(?:\*\*)?`(T-\d+)`(?:\*\*)?\s+\[([^\]]+)\]\s+`([^`]+)`\s+—\s+([^\n]+)", txt):
        tid, model, st, title = m.group(1), m.group(2), m.group(3), m.group(4).strip()
        if tid in seen:
            continue
        seen.add(tid)
        tasks.append({"id": tid, "model": model, "status": st, "title": re.sub(r"\*\*|`", "", title)})
    counts = Counter(t["status"] for t in tasks)
    return tasks, counts


def render_roadmap_html(repo_root: Optional[Path] = None) -> str:
    root = repo_root or Path(__file__).resolve().parents[1]
    tasks, counts = parse_roadmap_tasks(root)
    total = max(1, len(tasks))
    done_n = counts.get("done", 0)
    rev_n = counts.get("review", 0)
    inp_n = counts.get("in_progress", 0)
    todo_n = counts.get("todo", 0)
    pct = round(100.0 * (done_n + 0.65 * rev_n + 0.3 * inp_n) / total)

    wave3 = [t for t in tasks if int(t["id"][2:]) >= 97]
    open_tasks = [t for t in tasks if t["status"] in ("in_progress", "todo", "review") and int(t["id"][2:]) < 97]

    def _badge(st: str) -> str:
        cols = {"done": "#22c55e", "review": "#f59e0b", "in_progress": "#3b82f6", "todo": "#64748b"}
        return f'<span style="background:{cols.get(st,"#64748b")};color:#fff;padding:2px 7px;border-radius:999px;font-size:11px;font-family:monospace">{html.escape(st)}</span>'

    w3_html = "".join(
        f'<div class="card"><div>{_badge(t["status"])} <b>{html.escape(t["id"])}</b></div><div class="t">{html.escape(t["title"])}</div></div>'
        for t in wave3
    )
    open_html = "".join(
        f'<tr><td><code>{html.escape(t["id"])}</code></td><td>{_badge(t["status"])}</td><td>{html.escape(t["title"])}</td></tr>'
        for t in open_tasks
    )
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>carpets.wiki — Visual Roadmap</title>
<style>
  body{{font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:#111318;color:#eceef2;margin:0;padding:24px}}
  .wrap{{max-width:980px;margin:0 auto}}
  a{{color:#6cb6ff;text-decoration:none}}
  .bar{{height:16px;border-radius:999px;background:#222631;overflow:hidden;display:flex;margin:10px 0}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:14px 0}}
  .card{{background:#1b1e26;border:1px solid #2e3340;border-radius:10px;padding:12px}}
  .card .t{{margin-top:6px;font-size:13.5px;color:#cbd5e1}}
  table{{width:100%;border-collapse:collapse;font-size:13px;background:#1b1e26;border-radius:10px;overflow:hidden}}
  th,td{{padding:8px 10px;border-bottom:1px solid #2e3340;text-align:left}}
</style></head><body><div class="wrap">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">
    <div><h1 style="margin:0;font-size:22px">carpets.wiki · Visual Roadmap</h1>
      <div style="color:#9aa0ab;font-size:13px">Всего задач: {len(tasks)} · Done: {done_n} · Review: {rev_n} · In Progress: {inp_n} · Todo: {todo_n}</div></div>
    <div style="display:flex;gap:10px;font-size:13px"><a href="/">Главная</a> · <a href="/xalca/">Энциклопедия</a> · <a href="/atlas/">Атлас</a> · <a href="/latif/">Latif AI</a></div>
  </div>
  <div style="margin-top:14px;font-size:14px">Общий прогресс к цели MVP: <b>{pct}%</b></div>
  <div class="bar">
    <div style="width:{100*done_n/total:.1f}%;background:#22c55e"></div>
    <div style="width:{100*rev_n/total:.1f}%;background:#f59e0b"></div>
    <div style="width:{100*inp_n/total:.1f}%;background:#3b82f6"></div>
  </div>
  <h2 style="font-size:17px;margin-top:22px">Волна 3 — Прорывные гипотезы (T-097..T-101)</h2>
  <div class="grid">{w3_html}</div>
  <h2 style="font-size:17px;margin-top:22px">Открытые и на проверке из базы (T-001..T-096)</h2>
  <table><thead><tr><th>ID</th><th>Статус</th><th>Задача</th></tr></thead><tbody>{open_html}</tbody></table>
</div></body></html>"""
