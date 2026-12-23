"""T-156: журнал быстрых оценок раскраски (`data/recolor_reviews.jsonl`, только дозапись).

Эти записи не участвуют в калибровке, счётчиках эталонов и готовности и не меняют карточки ковров.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from .recolor_etalons import append_jsonl, read_jsonl
except ImportError:
    from recolor_etalons import append_jsonl, read_jsonl

ACTIONS = ("quick.accept", "quick.fix", "skip", "shape")
REASONS = ("", "form", "outline", "background", "color", "scheme")
STATUS = {"quick.accept": "accepted", "quick.fix": "fix", "skip": "skipped", "shape": "shape"}
ALGO_TAG = "schemefit-v3"
_LOCK = threading.Lock()
_IMG_HASH: Dict[Tuple[str, int, int], str] = {}


def _digest(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def image_hash(path: Optional[str]) -> str:
    if not path:
        return ""
    try:
        st = Path(path).stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        if key not in _IMG_HASH:
            _IMG_HASH[key] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return _IMG_HASH[key]
    except OSError:
        return ""


def algo_version(calib: Any, dyes: Any) -> str:
    return _digest([ALGO_TAG, calib, dyes])


def versions(*, rid: str, mark: Dict[str, Any], scheme_id: str, scheme: Optional[Dict[str, Any]],
             img_path: Optional[str], algo_ver: str) -> Dict[str, str]:
    box = [round(float(v), 5) for v in (mark.get("box") or [])]
    inp = _digest([image_hash(img_path), box, int(mark.get("angle") or 0), int(mark.get("flip") or 0),
                   (scheme or {}).get("rows"), (scheme or {}).get("palette")])
    mid = str(mark.get("id") or "")
    return {"input_ver": inp, "algo_ver": algo_ver,
            "ver": "q1-" + _digest([rid, mid, scheme_id, inp, algo_ver])}


def log_path(data_dir: Any) -> Path:
    return Path(data_dir) / "recolor_reviews.jsonl"


class Log:
    def __init__(self, data_dir: Any):
        events = read_jsonl([log_path(data_dir)])
        undone = {e.get("target") for e in events if e.get("event") == "undo"}
        self.all = [e for e in events if e.get("event") == "review"]
        self.live = [e for e in self.all if e.get("id") not in undone]
        self.active: Dict[str, Dict[str, Any]] = {e["ver"]: e for e in self.live}
        self.pairs = {(e.get("rid"), e.get("mark_id")) for e in self.live}

    def last_batch(self, who: str) -> Optional[Dict[str, Any]]:
        """Последняя партия автора, которую ещё можно отменить (переживает F5)."""
        for e in reversed(self.live):
            if e.get("who") != who or self.active.get(e["ver"]) is not e:
                continue
            batch = e.get("batch")
            n = sum(1 for x in self.live if x.get("batch") == batch and x.get("who") == who
                    and self.active.get(x["ver"]) is x)
            return {"batch": batch, "n": n}
        return None


def apply_batch(data_dir: Any, *, batch: str, action: str, reason: str, items: List[Dict[str, Any]], who: str,
                resolve: Callable[[Dict[str, Any]], Tuple[str, Optional[Dict[str, Any]]]]) -> Dict[str, Any]:
    """`resolve(item)` → ('', pair) или (код ошибки, None). Ошибка одного элемента не трогает остальные."""
    resolved: List[Tuple[Dict[str, Any], str, Optional[Dict[str, Any]]]] = []
    for it in items:  # расчёт предсказаний — вне блокировки
        it = it if isinstance(it, dict) else {}
        try:
            err, pair = resolve(it)
        except Exception as e:  # noqa: BLE001 — сбой одного элемента не роняет партию
            err, pair = f"failed:{type(e).__name__}", None
        resolved.append((it, err, pair))

    results: List[Dict[str, Any]] = []
    saved = dup = failed = 0
    with _LOCK:
        log = Log(data_dir)
        for it, err, pair in resolved:
            res: Dict[str, Any] = {"rid": str(it.get("rid") or ""), "mark_id": str(it.get("mark_id") or "")}
            if not err and it.get("ver") != pair["ver"]:
                err = "stale_version"
            if not err:
                # повтор того же запроса (в том числе пришедший после отмены) ничего не добавляет
                prior = next((e for e in log.all if e.get("batch") == batch and e.get("ver") == pair["ver"]
                              and e.get("action") == action and e.get("who") == who), None)
                cur = log.active.get(pair["ver"])
                same = cur and cur["action"] == action and cur.get("reason", "") == reason
                if prior or same:
                    res.update(ok=True, duplicate=True, id=(prior or cur)["id"])
                    dup += 1
                    results.append(res)
                    continue
                if (cur["id"] if cur else None) != (it.get("prev") or None):
                    err = "conflict"
            if err:
                res.update(ok=False, error=err)
                failed += 1
                results.append(res)
                continue
            rec = {"v": 1, "event": "review", "id": "rv_" + uuid.uuid4().hex[:12], "batch": batch,
                   "action": action, "reason": reason, "rid": pair["rid"], "mark_id": pair["mark_id"],
                   "scheme_id": pair["scheme_id"], "ver": pair["ver"], "input_ver": pair["input_ver"],
                   "algo_ver": pair["algo_ver"], "variant": pair["variant"], "who": who,
                   "ts": int(time.time()), "prev": it.get("prev") or None}
            append_jsonl(log_path(data_dir), rec)
            log.all.append(rec)
            log.active[rec["ver"]] = rec
            res.update(ok=True, id=rec["id"])
            saved += 1
            results.append(res)
    return {"ok": True, "batch": batch, "saved": saved, "duplicates": dup, "failed": failed, "results": results}


def undo_batch(data_dir: Any, *, batch: str, who: str) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    with _LOCK:
        log = Log(data_dir)
        for e in [x for x in log.live if x.get("batch") == batch and x.get("who") == who]:
            res = {"rid": e["rid"], "mark_id": e["mark_id"], "id": e["id"]}
            if log.active.get(e["ver"]) is not e:
                res.update(ok=False, error="superseded")
            else:
                append_jsonl(log_path(data_dir), {"v": 1, "event": "undo", "id": "un_" + uuid.uuid4().hex[:12],
                                                  "target": e["id"], "batch": batch, "who": who,
                                                  "ts": int(time.time())})
                res["ok"] = True
            results.append(res)
    return {"ok": True, "undone": sum(1 for r in results if r["ok"]), "results": results}
