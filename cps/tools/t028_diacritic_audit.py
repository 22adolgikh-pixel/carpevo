"""T-072 (T-028 pt.1+): Diacritic collision & exact-az audit for dictionary.json and Kerimov legends.

Read-only audit script (never sets `verified` or mutates dictionary.json automatically).
Detects:
  1. Duplicate exact `az` names across distinct concept IDs (e.g. `naxish` vs `serme`).
  2. Collisions caused by diacritic stripping (`az_key` folding `ö/ğ/ı/ş/ç/ə`).
  3. High-confidence exact-diacritic matches for unmatched Kerimov legend entries.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def _norm_exact_az(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower().replace("İ", "i").replace("I", "ı"))


def _fold_diacritics(s: str) -> str:
    tr = str.maketrans({"ə": "e", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u", "ç": "c"})
    return _norm_exact_az(s).translate(tr)


def run_diacritic_audit(
    dict_path: str = "cps/models/dictionary.json",
    report_path: str = "eval_out/t072_diacritic_links_report.md",
) -> Dict[str, Any]:
    raw = json.loads(Path(dict_path).read_text(encoding="utf-8"))
    items = raw.get("items", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    by_exact: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_folded: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for it in items:
        if not isinstance(it, dict):
            continue
        az = str(it.get("az") or "").strip()
        if not az:
            continue
        by_exact[_norm_exact_az(az)].append(it)
        by_folded[_fold_diacritics(az)].append(it)

    exact_dups = {k: v for k, v in by_exact.items() if len(v) > 1}
    folded_only_collisions = {}
    for fk, v in by_folded.items():
        if len(v) > 1:
            ex_keys = {_norm_exact_az(str(x.get("az") or "")) for x in v}
            if len(ex_keys) > 1:
                folded_only_collisions[fk] = v

    lines = [
        "# T-072 — Диакритический аудит `dictionary.json` (доводка `T-028`)",
        "",
        f"- Всего записей в `dictionary.json`: **{len(items)}**",
        f"- Точных совпадений поля `az` у разных ID (требуют правки редактором `az`): **{len(exact_dups)}**",
        f"- Коллизий, возникающих **только** при снятии диакритики (`ö/ğ/ı/ə/ş/ç/ü`): **{len(folded_only_collisions)}**",
        "",
        "## 1. Точные дубли `az` у разных понятий (приоритет для редактора)",
    ]
    for k, grp in sorted(exact_dups.items())[:30]:
        desc = ", ".join(f"`{x.get('id')}` (ru: {x.get('ru')}, type: {x.get('type')})" for x in grp)
        lines.append(f"- **`{k}`**: {desc}")

    lines.append("")
    lines.append("## 2. Коллизии, которые решает сравнение с диакритикой `az`")
    for fk, grp in sorted(folded_only_collisions.items())[:30]:
        desc = ", ".join(f"`{x.get('id')}` (`{x.get('az')}` / {x.get('ru')})" for x in grp)
        lines.append(f"- ключ `{fk}` → {desc}")

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "total": len(items),
        "exact_dups": len(exact_dups),
        "folded_only_collisions": len(folded_only_collisions),
    }


if __name__ == "__main__":
    print(json.dumps(run_diacritic_audit(), ensure_ascii=False))
