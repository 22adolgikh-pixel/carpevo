#!/usr/bin/env python3
"""T-169: приватная копия всего, что определяет выборку раскрасок, и восстановление из неё.

    python cps/tools/recolor_backup.py snapshot --data cps/data --out ~/private/recolor_2026-12-22
    python cps/tools/recolor_backup.py verify   --from ~/private/recolor_2026-12-22
    python cps/tools/recolor_backup.py restore  --from ~/private/recolor_2026-12-22 --root /пустая/папка

В копии: оба журнала эталонов, журнал оценок, карточки, схемы, красители, модель калибровки,
исходные и выпрямленные проекты реконструкции (data/recon), изображения ковров из раскрасок и проектов. В копии есть имена
пользователей: внутрь git-репозитория инструмент её не пишет. Останавливайте Studio на время копии.

Раскладка: пути от папки данных; `_repo_data/` — второй журнал (<repo>/data), `_models/` — cps/models.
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
from typing import Dict, Iterator, Iterable, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recolor_etalons as RE  # noqa: E402

LOG = "recolor_etalons.jsonl"
MANIFEST = "manifest.json"
FILES = (LOG, "recolor_reviews.jsonl", "dyes.json", "rugs_settings.json")


def in_git(path: Path) -> bool:
    p = Path(path).resolve()
    return any((d / ".git").exists() for d in (p, *p.parents))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _cards(data: Path) -> Iterable[dict]:
    for p in sorted((data / "rugs").glob("*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(r, dict):
            r.setdefault("id", p.stem)
            yield r


def sources(data: Path) -> Dict[str, Path]:
    """{путь в копии: файл}. Только существующие файлы."""
    data = Path(data).resolve()
    out: Dict[str, Path] = {}

    def add(rel: str, p: Path) -> None:
        if p.is_file():
            out[rel] = p

    for name in FILES:
        add(name, data / name)
    logs = RE.log_paths(data / LOG)
    if len(logs) > 1:
        add("_repo_data/" + LOG, logs[1])
    if data.name == "data" and data.parent.name == "cps":
        add("_models/schemefit_calib_v1.json", data.parent / "models" / "schemefit_calib_v1.json")
    for sub in ("rugs", "work", "recon"):
        for p in sorted((data / sub).glob("*.json")):
            add(f"{sub}/{p.name}", p)
    used = {str(r.get("rid") or "") for r in RE.read_jsonl(logs + [data / "recolor_reviews.jsonl"])}
    used |= {p.stem for p in (data / "recon").glob("*.json")}   # T-174: проект реконструкции без своего фото бесполезен
    lib = {}
    for card in _cards(data):
        rid = str(card["id"])
        lib[rid] = str(card.get("lib_img") or f"img/{rid}.jpg")
        if any(isinstance(m, dict) and m.get("recolor") for m in card.get("marks") or []):
            used.add(rid)
    for rid in sorted(os.path.basename(x) for x in used if x):
        for sub in ("rug_img", "rug_rect"):
            for ext in (".jpg", ".jpeg", ".png", ".webp", ".q.json"):
                add(f"{sub}/{rid}{ext}", data / sub / f"{rid}{ext}")
        rel = os.path.normpath("rug_lib/" + lib.get(rid, f"img/{rid}.jpg"))
        if rel.startswith("rug_lib" + os.sep):
            add(rel.replace(os.sep, "/"), data / rel)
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
    with staging(out) as part:
        manifest = {}
        for rel, src in sources(data).items():
            dst = part / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            digest = sha(dst)
            if digest != sha(src):
                raise RuntimeError(f"файл изменился во время копии, остановите Studio: {src}")
            manifest[rel] = digest
        (part / MANIFEST).write_text(json.dumps({"v": 1, "ts": int(time.time()), "files": manifest},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    return {"backup": str(out), "files": len(manifest)}


def verify(backup: Path) -> Dict[str, str]:
    backup = Path(backup).expanduser()
    files = json.loads((backup / MANIFEST).read_text(encoding="utf-8"))["files"]
    for rel in files:
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise RuntimeError(f"недопустимый путь в манифесте: {rel}")
    bad = [rel for rel, digest in files.items() if not (backup / rel).is_file() or sha(backup / rel) != digest]
    if bad:
        raise RuntimeError("копия повреждена: " + ", ".join(bad[:5]))
    return files


def target_for(rel: str, root: Path) -> Path:
    if rel.startswith("_repo_data/"):
        return root / "data" / rel[len("_repo_data/"):]
    if rel.startswith("_models/"):
        return root / "cps" / "models" / rel[len("_models/"):]
    return root / "cps" / "data" / rel


def restore(backup: Path, root: Path) -> Dict[str, object]:
    """Только в новую или пустую папку: <root>/cps/data, <root>/data, <root>/cps/models."""
    backup, root = Path(backup).expanduser(), Path(root).expanduser().resolve()
    require_free(root, "восстановление только в пустую папку")
    files = verify(backup)
    with staging(root) as part:
        for rel, digest in files.items():
            dst = target_for(rel, part)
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
    if a.cmd == "snapshot":
        res = snapshot(a.data, a.out)
    elif a.cmd == "verify":
        res = {"ok": True, "files": len(verify(a.src))}
    else:
        res = restore(a.src, a.root)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
