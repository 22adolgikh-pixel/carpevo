"""v12.73 (T-009): дополнения ночного поиска «на других коврах» без раздувания rugs.py.

1. merge_items(): режим append для POST /api/open/xfind_upload — новые группы дописываются к очереди,
   а не заменяют её (раньше загрузка стирала текущую ночную очередь). Ключ группы — образец
   (ковёр|группа рамок) или схема Керимова (sc:<код>); находки одной группы сливаются без повторов.
2. rect_to_raw_box(): находки в координатах выпрямленного ковра (rect_box) пересчитываются в координаты
   исходного фото по углам ковра (quad), как в tools/xfind_full_gemini_batch.py.
3. scheme_fid(): образцом может быть схема из книги Керимова т. I (book_table/book_fig) — ищется работа
   студии с этими книжными номерами; картинка образца — /out/<fid>_x12.png.
"""
import json
import os

import numpy as np


def item_key(q):
    sc = q.get("sc") if isinstance(q, dict) else None
    if isinstance(sc, dict) and sc.get("code"):
        return "sc:" + str(sc["code"])
    return f"{(q or {}).get('rid')}|{(q or {}).get('g')}"


def _ck(c):
    b = c.get("box") or c.get("rect_box") or [0, 0, 0, 0]
    return str(c.get("rid")) + "|" + ",".join("%.3f" % float(v) for v in b)


def merge_items(old_items, new_items):
    """Старые группы остаются как есть; новые дописываются; у совпавших групп добавляются только новые находки."""
    out, pos = [], {}
    for it in list(old_items or []) + list(new_items or []):
        k = item_key(it.get("q") or {})
        if k not in pos:
            pos[k] = len(out); out.append({**it, "c": list(it.get("c") or [])}); continue
        cur = out[pos[k]]; seen = {_ck(c) for c in cur["c"]}
        for c in it.get("c") or []:
            if _ck(c) not in seen:
                cur["c"].append(c); seen.add(_ck(c))
    return out


def _homography_4pt(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.array(A, np.float64), np.array(b, np.float64))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], np.float64)


def rect_to_raw_box(box, quad):
    """box [x, y, w, h] в долях выпрямленного ковра → [x, y, w, h] в долях исходного фото; quad — 4 угла (доли фото)."""
    H = _homography_4pt([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], [[float(p[0]), float(p[1])] for p in quad[:4]])
    x, y, w, h = [float(v) for v in box]
    pts = np.array([[x, y, 1], [x + w, y, 1], [x + w, y + h, 1], [x, y + h, 1]], np.float64).T
    t = H @ pts; t = t[:2] / np.clip(t[2:3], 1e-9, None)
    x0, y0 = float(np.clip(t[0].min(), 0, 1)), float(np.clip(t[1].min(), 0, 1))
    x1, y1 = float(np.clip(t[0].max(), 0, 1)), float(np.clip(t[1].max(), 0, 1))
    return [round(x0, 5), round(y0, 5), round(x1 - x0, 5), round(y1 - y0, 5)]


def fix_boxes(items, quad_of):
    """Находкам без box (только rect_box) считает box по quad ковра; если подтверждённых углов нет — находка отбрасывается."""
    out = []
    for it in items:
        cs = []
        for c in it.get("c") or []:
            if isinstance(c.get("box"), list) and len(c["box"]) == 4:
                cs.append(c); continue
            rb = c.get("rect_box")
            if not (isinstance(rb, list) and len(rb) == 4): continue
            q = quad_of(c.get("rid"))
            if not q: continue
            cs.append({**c, "box": rect_to_raw_box(rb, q)})
        if cs: out.append({**it, "c": cs})
    return out


_SC = {"mt": None, "idx": {}}


def scheme_fid(d_work, table, fig):
    """(книжная таблица, рисунок) → id работы студии; кэш сбрасывается при изменении папки работ."""
    try: mt = os.path.getmtime(d_work)
    except OSError: return None
    if _SC["mt"] != mt:
        idx = {}
        for fn in sorted(os.listdir(d_work)):
            if not fn.endswith(".json"): continue
            try: w = json.load(open(os.path.join(d_work, fn), encoding="utf-8"))
            except Exception: continue
            if not w.get("matrix") or w.get("kerimov_fix") == "drop": continue
            bt, bf = w.get("book_table") or w.get("table"), w.get("book_fig") or w.get("fig")
            if bt is None or bf is None: continue
            k = (int(bt), int(bf))
            if k not in idx or (w.get("done") and not idx[k][1]): idx[k] = (w.get("id") or fn[:-5], bool(w.get("done")))
        _SC.update(mt=mt, idx=idx)
    hit = _SC["idx"].get((int(table), int(fig)))
    return hit[0] if hit else None
