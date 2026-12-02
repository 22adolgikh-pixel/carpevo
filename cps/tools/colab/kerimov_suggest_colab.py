#!/usr/bin/env python3
"""Run KerimovMatcher on all unnamed confirmed element marks from /api/open/cards.zip.

Produces:
  - `eval_out/kerimov_unnamed_suggestions.json`
  - `eval_out/kerimov_unnamed_suggestions_report.md`
Strictly read-only against production API (`AGENTS.md` compliant).
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3] if "__file__" in globals() else Path("/content/carpevo")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.kerimov_matcher import KerimovMatcher, OVAL_SIZE, crop_oval_bgr

URL = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
KEY = os.environ.get("CPS_KEY", "").strip()
OUT_DIR = Path(os.environ.get("OUT_DIR", str(REPO_ROOT / "eval_out")))
SCHEMES_PATH = Path(os.environ.get("SCHEMES_PATH", str(REPO_ROOT / "site" / "proto" / "inputs" / "schemes_db_full.json.gz")))
ADAPTER_PATH = Path(os.environ.get("ADAPTER_PATH", "/content/kerimov_adapter_v2.pt"))
MAX_MARKS = int(os.environ.get("MAX_SUGGEST_MARKS", "400"))
T0 = time.time()


def log(*a: Any) -> None:
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def api_get(path: str, timeout: int = 600) -> bytes:
    assert KEY, "Задайте CPS_KEY"
    sep = "&" if "?" in path else "?"
    url = f"{URL}{path}{sep}key={urllib.parse.quote(KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def main() -> int:
    wf = Path("/content/dinov3_s.safetensors")
    if not wf.exists():
        log("Скачиваю /api/open/wfile/dinov3_s …")
        wf.write_bytes(api_get("/api/open/wfile/dinov3_s"))

    matcher = KerimovMatcher(
        dinov3_weights=wf,
        adapter_weights=ADAPTER_PATH,
        schemes_path=SCHEMES_PATH,
    )
    log(f"KerimovMatcher готов ({len(matcher.schemes)} схем, device={matcher.device})")

    log("Загружаю /api/open/cards.zip?live=1 …")
    zb = api_get("/api/open/cards.zip?live=1")
    z = zipfile.ZipFile(io.BytesIO(zb))

    unnamed: List[Dict[str, Any]] = []
    for fn in sorted(z.namelist()):
        if not fn.endswith(".json"):
            continue
        c = json.loads(z.read(fn))
        rid = c.get("id") or Path(fn).stem
        for m in c.get("marks") or []:
            if m.get("status") != "confirmed" or not isinstance(m.get("box"), list) or len(m["box"]) != 4:
                continue
            has_label = bool((m.get("motif") or "").strip() or (m.get("scheme") or "").strip() or (m.get("motif_text") or "").strip())
            if not has_label:
                unnamed.append({"rid": rid, "mark_id": m.get("id", ""), "school": c.get("school", ""), "box": m["box"]})

    log(f"Найдено безымянных подтверждённых элементов: {len(unnamed)} (беру первые {min(MAX_MARKS, len(unnamed))})")
    batch_items = unnamed[:MAX_MARKS]

    needed_rids = sorted({it["rid"] for it in batch_items})
    img_cache: Dict[str, np.ndarray] = {}
    for rid in needed_rids:
        try:
            raw = api_get(f"/api/open/file/rect/{urllib.parse.quote(rid, safe='')}.jpg", timeout=60)
            arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if arr is not None:
                img_cache[rid] = arr
        except Exception:
            pass

    valid_items = []
    ovals = []
    for it in batch_items:
        if it["rid"] in img_cache:
            ovals.append(crop_oval_bgr(img_cache[it["rid"]], it["box"], size=OVAL_SIZE, ctx=0.15))
            valid_items.append(it)

    log(f"Ищу схемы Керимова (rot8 TTA) для {len(valid_items)} элементов…")
    matches = matcher.match_crops(ovals, topk=3, use_rot8=True)

    suggestions = []
    high_conf = 0
    med_conf = 0
    top_schemes = Counter()
    for it, top3 in zip(valid_items, matches):
        best = top3[0]
        if best["score"] >= 0.72:
            high_conf += 1
        elif best["score"] >= 0.60:
            med_conf += 1
        top_schemes[f"{best['scheme_id']} ({best['name']})"] += 1
        suggestions.append({**it, "top1_score": best["score"], "top3": top3})

    suggestions.sort(key=lambda x: x["top1_score"], reverse=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "kerimov_unnamed_suggestions.json").write_text(
        json.dumps(
            {
                "total_unnamed_in_catalog": len(unnamed),
                "processed": len(suggestions),
                "high_conf_ge_072": high_conf,
                "med_conf_060_072": med_conf,
                "suggestions": suggestions,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Подсказки схем Керимова для безымянных элементов каталога",
        "",
        f"- Всего безымянных подтверждённых рамок в каталоге: **{len(unnamed)}**",
        f"- Проверено в этом прогоне: **{len(suggestions)}** (через `kerimov_adapter_v2.pt` + `rot8` TTA)",
        f"- Высокая уверенность (`score >= 0.72`): **{high_conf}** ({high_conf / max(1, len(suggestions)):.1%})",
        f"- Средняя уверенность (`0.60 .. 0.72`): **{med_conf}** ({med_conf / max(1, len(suggestions)):.1%})",
        "",
        "## Топ-15 самых уверенных находок",
        "| Ковёр | Школа | Скор | Топ-1 схема | Название | Топ-2 |",
        "|---|---|---:|---|---|---|",
    ]
    for s in suggestions[:15]:
        t1 = s["top3"][0]
        t2 = s["top3"][1] if len(s["top3"]) > 1 else {"scheme_id": "—", "name": ""}
        lines.append(
            f"| `{s['rid']}` | {s['school'] or '—'} | **{t1['score']:.3f}** | `{t1['scheme_id']}` | {t1['name']} ({t1['ru']}) | `{t2['scheme_id']}` {t2['name']} |"
        )

    lines.extend(["", "## Самые частые распознанные мотивы", ""])
    for name, cnt in top_schemes.most_common(12):
        lines.append(f"- **{name}**: {cnt}")

    (OUT_DIR / "kerimov_unnamed_suggestions_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Готово! high_conf={high_conf}, med_conf={med_conf}, отчёт в {OUT_DIR / 'kerimov_unnamed_suggestions_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
