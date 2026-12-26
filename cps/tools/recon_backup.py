#!/usr/bin/env python3
"""T-174: приватная копия проектов реконструкции и восстановление из неё. Сеть не нужна.

    python cps/tools/recon_backup.py snapshot --data cps/data --out ~/private/recon_2026-12-23
    python cps/tools/recon_backup.py verify   --from ~/private/recon_2026-12-23
    python cps/tools/recon_backup.py restore  --from ~/private/recon_2026-12-23 --root /пустая/папка

В копии: все проекты data/recon (с ревизиями и историей), карточки их ковров, исходные и выпрямленные
изображения — без них проект не к чему привязать. В проектах и карточках есть имена пользователей:
внутрь git-репозитория инструмент копию не пишет. Останавливайте Studio на время копии.
Формат манифеста тот же, что у recolor_backup.py (T-169).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional

MANIFEST = "manifest.json"
IMAGES = (".jpg", ".jpeg", ".png", ".webp", ".q.json")


def in_git(path: Path) -> bool:
    p = Path(path).resolve()
    return any((d / ".git").exists() for d in (p, *p.parents))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_project(path: Path) -> None:
    """Проект читается и пригоден: свой id, номер ревизии, история для отмены."""
    try:
        p = json.loads(path.read_text(encoding="utf-8"))
        ok = (p["rid"] == path.stem and isinstance(p["rev"], int) and p["rev"] >= 1
              and isinstance(p["history"], list)
              and all({"rect", "frame", "scale"} <= set(s) for s in [p, *p["history"]])
              # v2–v5: тот же список, что recon.STATE_KEYS; более новые версии копируем как есть
              and (p.get("v") not in (2, 3, 4, 5) or (isinstance(p["next_band"], int) and all(
                  {"guides", "candidates", "retired"} <= set(s) for s in [p, *p["history"]])))
              and (p.get("v") not in (3, 4, 5) or (isinstance(p["next_repeat"], int) and all(
                  "repeats" in s for s in [p, *p["history"]])))
              and (p.get("v") not in (4, 5) or (isinstance(p["next_link"], int) and all(
                  "links" in s for s in [p, *p["history"]])))
              and (p.get("v") != 5 or (isinstance(p["next_field"], int) and all(
                  {"field_items", "field_sets"} <= set(s) and
                  {x["source"] for x in s["field_items"]} <= {x["id"] for x in p["field_sources"]}
                  for s in [p, *p["history"]]))))
    except (OSError, ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        raise RuntimeError(f"повреждённый проект: {path.name}")


def sources(data: Path) -> Dict[str, Path]:
    """{путь в копии: файл} относительно папки данных."""
    data = Path(data).resolve()
    out: Dict[str, Path] = {}
    for proj in sorted((data / "recon").glob("*.json")):
        check_project(proj)
        rid = proj.stem
        for rel in [f"recon/{rid}.json", f"rugs/{rid}.json",
                    *(f"{d}/{rid}{ext}" for d in ("rug_img", "rug_rect") for ext in IMAGES)]:
            if (data / rel).is_file():
                out[rel] = data / rel
        # Match rugs.img_path: imported rugs often only have a library original.
        card = data / "rugs" / f"{rid}.json"
        if not card.is_file() or f"rug_img/{rid}.jpg" in out:
            continue
        name = json.loads(card.read_text(encoding="utf-8")).get("lib_img") or f"img/{rid}.jpg"
        if not isinstance(name, str):
            raise ValueError(f"неверное имя изображения в карточке {rid}")
        rel = Path(name)
        image = data / "rug_lib" / rel
        if (rel.is_absolute() or ".." in rel.parts or rel.suffix.lower() not in IMAGES[:-1]
                or image.resolve() != image):
            raise ValueError(f"недопустимый путь изображения в карточке {rid}")
        if image.is_file():
            out[image.relative_to(data).as_posix()] = image
    return out


def require_free(dest: Path, what: str) -> None:
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError(f"{what}: {dest}")


@contextmanager
def staging(dest: Path) -> Iterator[Path]:
    """Новая временная папка рядом с назначением; при успехе становится им.

    Удаляется только то, что создал этот запуск: чужие `*.part` и прежние попытки не трогаем.
    После `kill -9` или отключения питания остаётся `.<имя>.part-*` с личными данными — удалить вручную.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = Path(tempfile.mkdtemp(prefix=f".{dest.name}.part-", dir=dest.parent))
    try:
        yield part
        if dest.exists():
            dest.rmdir()          # только пустую: появились файлы — ошибка, а не удаление
        os.replace(part, dest)
    finally:
        if part.exists():
            shutil.rmtree(part, ignore_errors=True)


def snapshot(data: Path, out: Path) -> Dict[str, object]:
    """Пишет во временную папку и переименовывает: прерванная копия не выглядит готовой."""
    out = Path(out).expanduser().resolve()
    if in_git(out):
        raise ValueError(f"копия с именами пользователей не должна лежать в git-репозитории: {out}")
    require_free(out, "папка копии не пуста")
    files = sources(data)
    if not files:
        raise ValueError(f"нет проектов реконструкции в {data}")
    with staging(out) as part:
        manifest = {}
        for rel, src in files.items():
            dst = part / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            manifest[rel] = sha(dst)
            if manifest[rel] != sha(src):
                raise RuntimeError(f"файл изменился во время копии, остановите Studio: {src}")
        (part / MANIFEST).write_text(json.dumps({"v": 1, "ts": int(time.time()), "files": manifest},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    return {"backup": str(out), "files": len(manifest),
            "projects": sum(r.startswith("recon/") for r in manifest)}


def verify(backup: Path) -> Dict[str, str]:
    backup = Path(backup).expanduser()
    files = json.loads((backup / MANIFEST).read_text(encoding="utf-8"))["files"]
    for rel in files:
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise RuntimeError(f"недопустимый путь в манифесте: {rel}")
    bad = [rel for rel, digest in files.items() if not (backup / rel).is_file() or sha(backup / rel) != digest]
    if bad:
        raise RuntimeError("копия повреждена: " + ", ".join(bad[:5]))
    for rel in files:
        if rel.startswith("recon/"):
            check_project(backup / rel)
    return files


def restore(backup: Path, root: Path) -> Dict[str, object]:
    """Только в новую или пустую папку: <root>/cps/data."""
    backup, root = Path(backup).expanduser(), Path(root).expanduser().resolve()
    require_free(root, "восстановление только в пустую папку")
    files = verify(backup)
    with staging(root) as part:
        for rel, digest in files.items():
            dst = part / "cps" / "data" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup / rel, dst)
            if sha(dst) != digest:
                raise RuntimeError(f"не совпала контрольная сумма: {rel}")
    return {"root": str(root), "data": str(root / "cps" / "data"), "files": len(files)}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("--data", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    v = sub.add_parser("verify")
    v.add_argument("--from", dest="src", required=True, type=Path)
    r = sub.add_parser("restore")
    r.add_argument("--from", dest="src", required=True, type=Path)
    r.add_argument("--root", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "snapshot":
            res = snapshot(a.data, a.out)
        elif a.cmd == "verify":
            res = {"ok": True, "files": len(verify(a.src))}
        else:
            res = restore(a.src, a.root)
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        sys.exit(f"ошибка: {e}")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
