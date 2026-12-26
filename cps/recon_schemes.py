"""T-159: каталог пиксельных схем бордюров для реконструкции. Только чтение: матрицы не меняются.

Источник матрицы — data/work/<id>.json (локальная копия), иначе pixel_schemes_bundle_v2.json.
`local` в ответе показывает, есть ли матрица именно в локальной копии.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

def _text(v: Any) -> str:
    if isinstance(v, dict):
        return " ".join(_text(x) for x in v.values())
    return "" if v is None else str(v)


class Catalog:
    def __init__(self, work_dir: str, bundle_path: str):
        self.work_dir, self.bundle_path = work_dir, bundle_path
        self._bundle: Optional[Dict[str, dict]] = None
        self._work: Dict[str, tuple] = {}
        self._tiles: Dict[tuple, dict] = {}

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
        # номера Studio (table/fig) и лист нужны классификатору Керимова: по ним он берёт номер таблицы в книге
        kerimov = bool(re.fullmatch(r"t\d+_f\d+", fid))
        num = lambda key, alt: w.get(key) if w.get(key) is not None else _int(b.get(alt))
        return {"id": fid, "rows": [str(r) for r in rows], "w": max(len(r) for r in rows), "h": len(rows),
                "local": local, "rapport": w.get("rapport") if local else None,
                "palette": (w.get("palette") if local else None) or b.get("palette") or ["#f5f0e6", "#1a1a1a"],
                "sheet": w.get("sheet") or ("kerimov_vol1_patterns" if kerimov else ""),
                "table": num("table", "cps_table"), "fig": num("fig", "cps_fig"),
                "kt": w.get("kt"), "kg": w.get("kg"),
                "name": meta.get("name") or b.get("name_book") or "",
                "name_az": meta.get("name_az") or b.get("name_az") or b.get("name") or "",
                "translation": meta.get("translation") or _text(b.get("translation")),
                "site_id": meta.get("site_id") or "",
                "source": meta.get("source") or _text((b.get("source_i18n") or {}).get("ru")),
                "carpet": meta.get("carpet") or _text(b.get("carpet"))}

    def _tile(self, x: Dict[str, Any]) -> Dict[str, Any]:
        key = (x["id"], x["local"], self._work.get(x["id"], (None,))[0])
        if key not in self._tiles:
            self._tiles[key] = tile(x)
        return self._tiles[key]

    def index(self) -> Dict[str, Any]:
        """Все схемы с матрицей без самих матриц: по этому списку редактор ищет и фильтрует."""
        items, missing = [], []
        for fid in self.ids():
            x = self.get(fid)
            if not x:
                missing.append(fid)
                continue
            t = self._tile(x)
            items.append(dict({k: v for k, v in x.items() if k not in ("rows", "rapport", "palette")},
                              depth=t["depth"], period=t["period"], repeats=t["period"] < max(x["w"], x["h"])))
        return {"ok": True, "items": items, "no_matrix": missing}

    def items(self, ids: List[str], full: bool = False) -> Dict[str, Any]:
        """Матрицы-раппорты для показа выбранной страницы списка; full — матрица целиком (поле, T-160)."""
        out = []
        for fid in ids[:48]:
            x = self.get(fid)
            if x:
                body = {"rows": x["rows"], "w": x["w"], "h": x["h"]} if full else {"tile": self._tile(x)}
                out.append({"id": x["id"], "palette": x["palette"], "local": x["local"],
                            "name": x["name"], "source": x["source"], **body})
        return {"ok": True, "items": out}


def _int(v: Any) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _period(lines: List[str]) -> int:
    """Наименьший повтор вдоль длинной оси: ≥97 % совпавших клеток. Нет — вся длина."""
    n = len(lines)
    width = len(lines[0]) if lines else 0
    for p in range(2, n // 2 + 1):
        allowed, wrong = 0.03 * (n - p) * width, 0
        for i in range(n - p):
            a, b = lines[i], lines[i + p]
            if a != b:
                wrong += sum(x != y for x, y in zip(a, b))
                if wrong > allowed:
                    break
        else:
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
