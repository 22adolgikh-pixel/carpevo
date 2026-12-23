"""T-159: каталог пиксельных схем бордюров для реконструкции. Только чтение: матрицы не меняются.

Источник матрицы — data/work/<id>.json (локальная копия), иначе pixel_schemes_bundle_v2.json.
`local` в ответе показывает, есть ли матрица именно в локальной копии.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

BORDER_RATIO = 2.2          # длиннее этого по одной оси — считаем полосой (для списка без поиска)


def _text(v: Any) -> str:
    if isinstance(v, dict):
        return " ".join(_text(x) for x in v.values())
    return "" if v is None else str(v)


class Catalog:
    def __init__(self, work_dir: str, bundle_path: str):
        self.work_dir, self.bundle_path = work_dir, bundle_path
        self._bundle: Optional[Dict[str, dict]] = None
        self._work: Dict[str, tuple] = {}

    def _bundled(self) -> Dict[str, dict]:
        if self._bundle is None:
            try:
                with open(self.bundle_path, encoding="utf-8") as f:
                    self._bundle = {str(x["id"]): x for x in json.load(f)["items"] if x.get("id")}
            except (OSError, ValueError, KeyError, TypeError):
                self._bundle = {}
        return self._bundle

    def _local(self, fid: str) -> Optional[dict]:
        path = os.path.join(self.work_dir, fid + ".json")
        try:
            stamp = os.path.getmtime(path)
        except OSError:
            return None
        if self._work.get(fid, (None,))[0] != stamp:
            try:
                with open(path, encoding="utf-8") as f:
                    self._work[fid] = (stamp, json.load(f))
            except (OSError, ValueError):
                self._work[fid] = (stamp, None)
        return self._work[fid][1]

    def ids(self) -> List[str]:
        try:
            local = {n[:-5] for n in os.listdir(self.work_dir) if n.endswith(".json")}
        except OSError:
            local = set()
        return sorted(local | set(self._bundled()))

    def get(self, fid: Any) -> Optional[Dict[str, Any]]:
        fid = os.path.basename(str(fid or ""))
        w, b = self._local(fid) or {}, self._bundled().get(fid) or {}
        mat = w.get("matrix") or {}
        local = bool(mat.get("rows"))
        rows = mat.get("rows") if local else b.get("rows")
        if not rows:
            return None
        meta = w.get("meta") or {}
        return {"id": fid, "rows": [str(r) for r in rows], "w": max(len(r) for r in rows), "h": len(rows),
                "local": local, "rapport": w.get("rapport") if local else None,
                "palette": (w.get("palette") if local else None) or b.get("palette") or ["#f5f0e6", "#1a1a1a"],
                "name": meta.get("name") or b.get("name_book") or b.get("name") or "",
                "source": meta.get("source") or _text((b.get("source_i18n") or {}).get("ru")),
                "carpet": meta.get("carpet") or b.get("carpet") or "",
                "_hay": " ".join(_text(v) for v in (fid, meta.get("name"), meta.get("name_az"), meta.get("source"),
                                                    meta.get("translation"), meta.get("carpet"), b.get("names"),
                                                    b.get("name_book"), b.get("source_i18n"),
                                                    b.get("translation"), b.get("carpet"))).lower()}

    def search(self, q: str = "", offset: int = 0, limit: int = 24) -> Dict[str, Any]:
        q = str(q or "").strip().lower()
        hits: List[dict] = []
        for fid in self.ids():
            x = self.get(fid)
            if not x:
                continue
            if q:
                if q not in x["_hay"]:
                    continue
            elif max(x["w"], x["h"]) < BORDER_RATIO * min(x["w"], x["h"]):
                continue
            hits.append(x)
        hits.sort(key=lambda x: (x["id"].lower() != q, q not in x["id"].lower(), x["id"]))
        offset = max(0, int(offset))
        items = [dict({k: v for k, v in x.items() if k not in ("_hay", "rapport", "rows")}, tile=tile(x))
                 for x in hits[offset:offset + limit]]
        # точный ID без матрицы — сказать об этом прямо, а не вернуть пустой список
        missing = bool(q) and not hits and (self._local(q) is not None or q in self._bundled())
        return {"ok": True, "total": len(hits), "offset": offset, "items": items, "missing_matrix": missing}


def _period(lines: List[str]) -> int:
    """Наименьший повтор вдоль длинной оси: ≥97 % совпавших клеток. Нет — вся длина."""
    n = len(lines)
    for p in range(2, n // 2 + 1):
        same = total = 0
        for i in range(n - p):
            a, b = lines[i], lines[i + p]
            total += max(len(a), len(b))
            same += sum(x == y for x, y in zip(a, b))
        if total and same >= 0.97 * total:
            return p
    return n


def tile(x: Dict[str, Any]) -> Dict[str, Any]:
    """Один раппорт схемы в координатах полосы: строка 0 — внешний край, столбец — вдоль по часовой стрелке.

    Вертикальная схема читается как левая кайма (левый столбец наружу, низ → верх),
    горизонтальная — как верхняя (верхняя строка наружу, слева направо).
    """
    rows = [r.ljust(x["w"], ".") for r in x["rows"]]
    vertical = x["h"] >= x["w"]
    lines = rows if vertical else ["".join(r[i] for r in rows) for i in range(x["w"])]
    rap = x.get("rapport") or {}
    period, offset = rap.get("period"), rap.get("offset") or 0
    if not (rap.get("found") and rap.get("axis") == ("v" if vertical else "h")
            and isinstance(period, int) and 2 <= period <= len(lines) - offset >= 0):
        period, offset = _period(lines), 0
    unit = lines[offset:offset + period]
    if vertical:
        unit = unit[::-1]
    depth = len(unit[0])
    return {"rows": ["".join(line[d] for line in unit) for d in range(depth)], "depth": depth, "period": period}
