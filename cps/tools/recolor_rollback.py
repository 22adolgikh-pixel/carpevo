#!/usr/bin/env python3
"""T-156/T-169: подготовить данные к откату на код до T-156.

Старый код не знает `purpose` и `space`, объединяет оба журнала эталонов и берёт
выпрямленную картинку, если она есть. Инструмент приводит данные к виду, в котором старый
загрузчик получает ту же выборку; что прочитать верно он не может — убирает и перечисляет.

    python cps/tools/recolor_rollback.py --data cps/data                     # отчёт, без записи
    python cps/tools/recolor_rollback.py --data cps/data --apply             # с приватной копией
    ... --apply --allow-excluded          # если отчёт перечислил эталоны, которые придётся убрать
    ... --apply --backup-dir <папка вне репозитория>

Остановите Studio. Прерванный --apply продолжается повторным запуском той же команды;
до его завершения не запускайте ни старый, ни новый код.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recolor_backup as BK  # noqa: E402
import recolor_etalons as RE  # noqa: E402

PENDING = "recolor_rollback_pending.json"
_EXT = (".jpg", ".jpeg", ".png", ".webp")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


def _old_cannot_read(rec: Dict[str, Any], data: Path, card: Optional[dict]) -> str:
    """'' если старый код вырежет по этой рамке тот же кроп."""
    space = rec.get("space")
    if space not in ("raw", "rect"):
        return ""  # записи до T-156 читаются так же, как раньше
    rid = str(rec.get("rid") or "")
    has_rect = any((data / "rug_rect" / f"{rid}{e}").is_file() for e in _EXT)
    if space == "rect":
        return "" if has_rect else "rect_missing"
    quad = ((card or {}).get("layout") or {}).get("quad")
    identity = quad in (None, []) or all(abs(a - b) < 1e-6 for p, q in zip(quad, ((0, 0), (1, 0), (1, 1), (0, 1)))
                                         for a, b in zip(p, q))
    # старый код возьмёт выпрямленный ковёр (или построит его) — рамка исходного фото укажет не туда
    return "" if identity and not has_rect else "raw_box_would_use_rect"


def plan(data: Path) -> Tuple[Dict[Path, str], Dict[str, Any]]:
    """Новое содержимое только изменяемых файлов и отчёт. Ничего не пишет."""
    data = Path(data).resolve()
    logs = RE.log_paths(data / BK.LOG)
    state = RE.load_state(logs)
    cards: Dict[str, Tuple[Path, dict]] = {}
    for p in sorted((data / "rugs").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        cards[str(r.get("id") or p.stem)] = (p, r)

    excluded: List[Dict[str, Any]] = []
    gone = set(state.revoked)
    keep: List[Dict[str, Any]] = []
    ref_scheme: Dict[Tuple[str, str], str] = {}
    for rec in state.records:
        rid, mid = str(rec.get("rid") or ""), str(rec.get("mark_id") or "")
        why = _old_cannot_read(rec, data, cards.get(rid, (None, None))[1])
        if why:
            excluded.append({"rid": rid, "mark_id": mid, "scheme_id": rec.get("scheme_id"), "why": why})
            gone.add((rid, mid))
            continue
        keep.append(rec)
        if rec.get("purpose") == "reference":
            ref_scheme[(rid, mid)] = str(rec.get("scheme_id") or "")

    new: Dict[Path, str] = {}
    for log in logs:
        if not log.exists():
            continue
        text = log.read_text(encoding="utf-8")
        lines = []
        for line in text.split("\n"):  # строки сохраняются байт в байт
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec in keep:
                lines.append(line)
        out = "".join(x + "\n" for x in lines)
        if out != text:
            new[log] = out

    changes: List[Dict[str, Any]] = []
    for rid, (path, card) in cards.items():
        touched = False
        for m in card.get("marks") or []:
            rc = m.get("recolor") if isinstance(m, dict) else None
            if not isinstance(rc, dict):
                continue
            pair = (rid, str(m.get("id") or ""))
            # эталон по другой схеме в карточке дал бы старому коду второй пример
            other = pair in ref_scheme and ref_scheme[pair] != str(m.get("scheme") or "")
            drop = pair in gone or other
            if not drop and not rc.get("purpose"):
                continue
            changes.append({"rid": rid, "mark_id": pair[1], "removed": rc})
            base = rc.get("base") if rc.get("purpose") == "style" else rc
            if drop or not isinstance(base, dict):
                del m["recolor"]
            else:
                m["recolor"] = {k: v for k, v in base.items() if k not in ("purpose", "base")}
            touched = True
        if touched:
            new[path] = json.dumps(card, ensure_ascii=False, indent=1)

    report = {"files": len(new), "marks": len(changes), "jsonl_before": len(RE.read_jsonl(logs)),
              "jsonl_after": len(keep), "logs": [str(p) for p in logs], "excluded": excluded}
    return new, report


def _default_backup(data: Path) -> Path:
    name = f"recolor_rollback_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    return (Path.home() / "cps_private_backups" / name) if BK.in_git(data) else data / name


def _apply(data: Path) -> str:
    """Применить сохранённый план. Повторный вызов после обрыва безопасен."""
    marker = data / PENDING
    info = json.loads(marker.read_text(encoding="utf-8"))
    backup = Path(info["backup"])
    for step in info["steps"]:
        target = Path(step["target"])
        now = BK.sha(target)
        if now == step["after"]:
            continue
        if now != step["before"]:
            raise RuntimeError(f"файл изменился после начала отката: {target}. Восстановите из {backup}")
        _write(target, (backup / step["new"]).read_bytes().decode("utf-8"))
    marker.unlink()
    return str(backup)


def rollback(data: Path, apply: bool = False, backup_dir: Optional[Path] = None,
             allow_excluded: bool = False) -> Dict[str, Any]:
    data = Path(data).resolve()
    if (data / PENDING).exists():
        if not apply:
            return {"pending": True, "applied": False, "backup": None}
        return {"applied": True, "resumed": True, "backup": _apply(data)}
    new, report = plan(data)
    report.update(applied=False, backup=None)
    if not apply:
        return report
    if report["excluded"] and not allow_excluded:
        raise RuntimeError("старый код не прочитает эти эталоны верно; они останутся только в копии. "
                           "Подтвердите --allow-excluded: " + json.dumps(report["excluded"], ensure_ascii=False))
    report["applied"] = True
    if not new:
        return report
    backup = Path(backup_dir).expanduser() if backup_dir else _default_backup(data)
    if backup.resolve() == data:
        raise ValueError("папка копии совпадает с папкой данных")
    BK.snapshot(data, backup)
    BK.verify(backup)
    steps = []
    for i, (target, text) in enumerate(new.items()):
        rel = f"_plan/{i}"
        _write(backup / rel, text)
        steps.append({"target": str(target), "new": rel, "before": BK.sha(target), "after": BK.sha(backup / rel)})
    _write(data / PENDING, json.dumps({"backup": str(backup.resolve()), "steps": steps}, ensure_ascii=False))
    report["backup"] = _apply(data)
    return report


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--backup-dir", type=Path)
    ap.add_argument("--allow-excluded", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(rollback(a.data, a.apply, a.backup_dir, a.allow_excluded), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
