#!/usr/bin/env python3
"""T-156: подготовить данные к откату на код до T-156.

Старый код не знает поля `purpose`: палитры проекта он счёл бы эталонами, а отозванные
эталоны вернул бы в отбор. Инструмент приводит данные к виду, который старый код читает верно.

    python cps/tools/recolor_rollback.py --data cps/data            # только отчёт, ничего не пишет
    python cps/tools/recolor_rollback.py --data cps/data --apply    # с копиями всех изменяемых файлов

Останавливайте Studio на время --apply. Копии и удалённые палитры проекта лежат в
<data>/recolor_rollback_<время>/ — из неё можно вернуться на новый код без потерь.
Оценки (recolor_reviews.jsonl) не трогаются: старый код их не читает.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recolor_etalons as RE  # noqa: E402


def old_coloring(rc, revoked: bool):
    """Что должно остаться в mark.recolor для старого кода (None — убрать)."""
    if isinstance(rc, dict) and rc.get("purpose") == "style":
        rc = rc.get("base")
    if revoked or not isinstance(rc, dict):
        return None
    return {k: v for k, v in rc.items() if k not in ("purpose", "base")}


def _write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def rollback(data: Path, apply: bool = False) -> dict:
    log = data / "recolor_etalons.jsonl"
    state = RE.load_state([log])
    backup = data / f"recolor_rollback_{time.strftime('%Y%m%d_%H%M%S')}"
    changes, cards = [], []
    for p in sorted((data / "rugs").glob("*.json")):
        rug = json.loads(p.read_text(encoding="utf-8"))
        rid = str(rug.get("id") or p.stem)
        touched = False
        for m in rug.get("marks") or []:
            rc = m.get("recolor") if isinstance(m, dict) else None
            if not isinstance(rc, dict):
                continue
            revoked = (rid, str(m.get("id") or "")) in state.revoked
            if not revoked and not rc.get("purpose"):
                continue
            changes.append({"rid": rid, "mark_id": m.get("id"), "removed": rc, "revoked": revoked})
            new = old_coloring(rc, revoked)
            if new:
                m["recolor"] = new
            else:
                del m["recolor"]
            touched = True
        if touched:
            cards.append((p, rug))
    lines_now = len(RE.read_jsonl([log]))
    report = {"cards": len(cards), "marks": len(changes), "jsonl_before": lines_now,
              "jsonl_after": len(state.records), "applied": bool(apply), "backup": str(backup) if apply else None}
    if apply:
        (backup / "rugs").mkdir(parents=True)
        for p, rug in cards:
            shutil.copy2(p, backup / "rugs" / p.name)
            _write(p, json.dumps(rug, ensure_ascii=False, indent=1))
        if log.exists():
            shutil.copy2(log, backup / log.name)
            _write(log, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in state.records))
        (backup / "changes.json").write_text(json.dumps(changes, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    print(json.dumps(rollback(a.data, a.apply), ensure_ascii=False, indent=1))
