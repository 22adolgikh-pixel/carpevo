"""T-156: единый отбор эталонов раскраски (калибратор, счётчики, очередь, витрина).

Назначение записи (`purpose`):
  reference — явно проверенный эталон; действует на пару (rid, mark_id) и заменяет прежние записи;
  revoked   — отзыв эталона для пары; история остаётся в файле;
  style     — палитра проекта (только в mark.recolor), эталоном не является;
  нет поля  — старая запись (legacy): считается как раньше, не переклассифицируется.
Контракт: cps/RECOLOR_REVIEW.md.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

CONTRACT = 1
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
_CH = "0123456789abcdefghijklmnopqrstuvwxyz"


def read_jsonl(paths: Sequence[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: Set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            continue
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            continue
        # split("\n"), а не splitlines(): U+2028 внутри JSON-строки не конец записи
        for line in text.split("\n"):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


def log_paths(primary: Path) -> List[Path]:
    """Журнал и, для рабочей раскладки <repo>/cps/data, второй журнал <repo>/data."""
    primary = Path(primary)
    paths = [primary]
    data = primary.resolve().parent
    if data.name == "data" and data.parent.name == "cps":
        second = data.parent.parent / "data" / primary.name
        if second.resolve() != primary.resolve():
            paths.append(second)
    return paths


def _s(rec: Dict[str, Any], key: str) -> str:
    return str(rec.get(key) or "")


def _ts(rec: Dict[str, Any]) -> float:
    try:
        return float(rec.get("ts") or 0)
    except (TypeError, ValueError):
        return 0.0


def has_payload(rec: Dict[str, Any]) -> bool:
    """Эталонная запись должна содержать непустые rows и palette."""
    return bool(rec.get("rows") and rec.get("palette"))


class State:
    """Действующие эталоны + пары, по которым принято яное решение."""

    def __init__(self, records: Iterable[Dict[str, Any]]):
        legacy: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        anon: List[Dict[str, Any]] = []
        explicit: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for rec in records:
            purpose = rec.get("purpose")
            if purpose in ("reference", "revoked"):
                pair = (_s(rec, "rid"), _s(rec, "mark_id"))
                if not all(pair):
                    continue
                if pair not in explicit or _ts(rec) >= _ts(explicit[pair]):
                    explicit[pair] = rec
            elif not purpose:
                key = (_s(rec, "rid"), _s(rec, "mark_id"), _s(rec, "scheme_id"))
                if key == ("", "", ""):
                    anon.append(rec)
                elif key not in legacy or _ts(rec) >= _ts(legacy[key]):
                    legacy[key] = rec
        self.decided: Set[Tuple[str, str]] = set(explicit)
        self.revoked: Set[Tuple[str, str]] = {k for k, r in explicit.items() if r["purpose"] == "revoked"}
        self.revoked_records: List[Dict[str, Any]] = [r for r in explicit.values() if r["purpose"] == "revoked"]
        self.legacy = [r for k, r in legacy.items() if (k[0], k[1]) not in explicit and has_payload(r)] + [
            r for r in anon if has_payload(r)
        ]
        self.verified = [r for r in explicit.values() if r["purpose"] == "reference" and has_payload(r)]

    @property
    def records(self) -> List[Dict[str, Any]]:
        return self.legacy + self.verified

    def pair_kind(self) -> Dict[Tuple[str, str], str]:
        """(rid, mark_id | scheme_id) → 'legacy' | 'reference'."""
        out: Dict[Tuple[str, str], str] = {}
        for r in self.legacy:
            rid = _s(r, "rid")
            if rid:
                out[(rid, _s(r, "mark_id") or _s(r, "scheme_id"))] = "legacy"
        for r in self.verified:
            out[(_s(r, "rid"), _s(r, "mark_id"))] = "reference"
        return out

    def rids(self) -> Set[str]:
        return {_s(r, "rid") for r in self.records if _s(r, "rid")}


def load_state(paths: Sequence[Any]) -> State:
    return State(read_jsonl(paths))


# ---------- mark.recolor ----------

def mark_coloring(mark: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Старая (legacy) раскраска метки, пригодная как эталон по прежним правилам."""
    rc = mark.get("recolor")
    if not isinstance(rc, dict):
        return None
    if rc.get("purpose") == "style":
        rc = rc.get("base")
    if not isinstance(rc, dict) or rc.get("purpose") or not rc.get("rows") or not rc.get("palette"):
        return None
    return rc


def _same(a: Dict[str, Any], palette: Sequence[str], rows: Sequence[str]) -> bool:
    return ([str(c).lower() for c in a.get("palette") or []] == [str(c).lower() for c in palette]
            and [str(r) for r in a.get("rows") or []] == [str(r) for r in rows])


def style_coloring(old: Any, palette: Sequence[str], rows: Sequence[str]) -> Dict[str, Any]:
    """Новая палитра проекта поверх прежней раскраски; прежняя лежит в `base`."""
    old = old if isinstance(old, dict) else None
    if old and _same(old, palette, rows):
        return old
    base = old.get("base") if old and old.get("purpose") == "style" else old
    new: Dict[str, Any] = {"palette": [str(c) for c in palette], "rows": [str(r) for r in rows], "purpose": "style"}
    if base:
        new["base"] = base
    return new


def reference_coloring(old: Any, palette: Sequence[str], rows: Sequence[str], who: str, now: int) -> Dict[str, Any]:
    """Что записать в mark.recolor при сохранении эталона. Палитру проекта не трогаем."""
    old = old if isinstance(old, dict) else None
    new: Dict[str, Any] = {"palette": list(palette), "rows": list(rows), "purpose": "reference", "by": who, "t": now}
    if old and old.get("purpose") == "style":
        return {**old, "base": new}
    if old and not old.get("purpose"):
        new["base"] = old
    elif old and old.get("base"):
        new["base"] = old["base"]
    return new


# ---------- проверка пригодности ----------

def check_variant(palette: Any, rows: Any) -> str:
    """'' если раскраска пригодна, иначе код причины."""
    if not isinstance(palette, list) or not palette or not all(isinstance(c, str) and _HEX.match(c) for c in palette):
        return "bad_palette"
    if not isinstance(rows, list) or not rows or not all(isinstance(r, str) and r for r in rows):
        return "bad_rows"
    if len({len(r) for r in rows}) != 1:
        return "bad_rows"
    for r in rows:
        for ch in r.lower():
            i = 0 if ch == "." else _CH.find(ch)  # '.' — фон в выводе SchemeFit
            if i < 0 or i >= len(palette):
                return "bad_rows"
    return ""


def check_reference(*, palette: Any, rows: Any, box: Any, image_path: Optional[str], has_scheme: bool) -> str:
    """Те же условия, без которых калибратор не сможет использовать пример."""
    err = check_variant(palette, rows)
    if err:
        return err
    if not has_scheme:
        return "no_scheme"
    try:
        bx, by, bw, bh = [float(v) for v in box]
    except (TypeError, ValueError):
        return "bad_crop"
    if not all(math.isfinite(v) for v in (bx, by, bw, bh)) or bw <= 0 or bh <= 0:
        return "bad_crop"
    if not image_path or not Path(image_path).exists():
        return "no_image"
    try:
        from PIL import Image
        with Image.open(image_path) as im:
            W, H = im.size
    except Exception:
        return "no_image"
    x0, y0 = max(0, int(round(bx * W))), max(0, int(round(by * H)))
    x1 = min(W, max(x0 + 4, int(round((bx + bw) * W))))
    y1 = min(H, max(y0 + 4, int(round((by + bh) * H))))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return "bad_crop"
    return ""


def reference_record(*, rid: str, mark_id: str, scheme_id: str, box: Any, angle: Any, flip: Any,
                     palette: Sequence[str], rows: Sequence[str], who: str, now: float, source: str,
                     space: str = "raw") -> Dict[str, Any]:
    """`space` — в координатах какой картинки задана box: исходной ('raw') или выпрямленной ('rect')."""
    return {"rid": rid, "mark_id": mark_id, "scheme_id": scheme_id, "box": list(box or []),
            "angle": int(angle or 0), "flip": int(flip or 0), "palette": list(palette), "rows": list(rows),
            "who": who, "ts": now, "source": source, "space": space, "purpose": "reference", "contract": CONTRACT}


def append_jsonl(path: Any, rec: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
