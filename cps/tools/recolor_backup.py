#!/usr/bin/env python3
"""T-169: приватная копия всего, что определяет выборку раскрасок, и восстановление из неё.

    python cps/tools/recolor_backup.py snapshot --data cps/data --out ~/private/recolor_2026-12-22
    python cps/tools/recolor_backup.py verify   --from ~/private/recolor_2026-12-22
    python cps/tools/recolor_backup.py restore  --from ~/private/recolor_2026-12-22 --root /пустая/папка

В копии: оба журнала эталонов, журнал оценок, карточки, схемы, красители, модель калибровки,
исходные и выпрямленные изображения ковров, участвующих в раскрасках. В ней есть имена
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
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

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
    for sub in ("rugs", "work"):
        for p in sorted((data / sub).glob("*.json")):
            add(f"{sub}/{p.name}", p)
    used = {str(r.get("rid") or "") for r in RE.read_jsonl(logs + [data / "recolor_reviews.jsonl"])}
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


def snapshot(data: Path, out: Path) -> Dict[str, object]:
    """Пишет во временную папку и переименовывает: прерванная копия не выглядит готовой."""
    out = Path(out).expanduser().resolve()
    if in_git(out):
        raise ValueError(f"копия с именами пользователей не должна лежать в git-репозитории: {out}")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"папка копии не пуста: {out}")
    part = out.with_name(out.name + ".part")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True, mode=0o700)
    manifest = {}
    for rel, src in sources(data).items():
        dst = part / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        digest = sha(dst)
        if digest != sha(src):
            shutil.rmtree(part)
            raise RuntimeError(f"файл изменился во время копии, остановите Studio: {src}")
        manifest[rel] = digest
    (part / MANIFEST).write_text(json.dumps({"v": 1, "ts": int(time.time()), "files": manifest},
                                            ensure_ascii=False, indent=1), encoding="utf-8")
    if out.exists():
        out.rmdir()
    os.replace(part, out)
    return {"backup": str(out), "files": len(manifest)}


def verify(backup: Path) -> Dict[str, str]:
    backup = Path(backup).expanduser()
    files = json.loads((backup / MANIFEST).read_text(encoding="utf-8"))["files"]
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
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"восстановление только в пустую папку: {root}")
    files = verify(backup)
    part = root.with_name(root.name + ".part")
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True, mode=0o700)
    for rel, digest in files.items():
        dst = target_for(rel, part)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(backup / rel, dst)
        if sha(dst) != digest:
            raise RuntimeError(f"не совпала контрольная сумма: {rel}")
    if root.exists():
        root.rmdir()
    os.replace(part, root)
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
