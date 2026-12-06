"""v12.81: отпечатки схем DINOv3-B для «≈ похожих схем» (замер 06.12.2026, claude/scheme_sim_dinov3_2026-12-06.md).

Схема рисуется картинкой 224×224 (краски палитры, клетка без сглаживания, поле 8 %, фон белый) и идёт в DINOv3-B
(dv3.embed, берём CLS = первые 768 чисел). На 739 запросах (эталон — одинаковое название схемы у Керимова) верная схема
первой: силуэт 15,6 % → DINOv3-B 23,0 %; среди первых 5: 29 % → 41 %; mAP 0,109 → 0,167; у зверей и птиц mAP 0,132 → 0,212.

Кэш — DATA/scheme_dino/emb.npz: ids, sigs (подпись матрицы и палитры), vecs (n, 768) float16, уже нормированные.
Считаются только новые и изменённые схемы.
"""
import os, hashlib
import numpy as np, cv2

SIZE = 224
DIM = 768


def _rgb(h):
    h = (h or "#000000").lstrip("#")
    try: return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except Exception: return (0, 0, 0)


def sig(rows, pal):
    return hashlib.md5(("\n".join(rows) + "|" + ",".join(pal or [])).encode("utf-8")).hexdigest()[:16]


def render(rows, pal):
    """→ RGB (224, 224, 3) uint8 или None, если матрица пустая"""
    if not rows: return None
    h = len(rows); w = max(len(r) for r in rows)
    if not h or not w: return None
    cols = [_rgb(c) for c in pal] or [(255, 255, 255), (26, 26, 26), (184, 184, 184)]
    img = np.full((h, w, 3), 255, np.uint8)
    for y, r in enumerate(rows):
        for x, ch in enumerate(r):
            if ch == ".": continue
            try: k = int(ch, 36)
            except ValueError: continue
            img[y, x] = cols[k] if 0 < k < len(cols) else (90, 90, 90)
    pad = int(round(max(h, w) * 0.08)); side = max(h, w) + 2 * pad
    can = np.full((side, side, 3), 255, np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2; can[y0:y0 + h, x0:x0 + w] = img
    return cv2.resize(can, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST if side <= SIZE else cv2.INTER_AREA)


def path(data):
    return os.path.join(data, "scheme_dino", "emb.npz")


def load(data):
    """→ ({id: вектор (768,) float32 единичной длины}, {id: подпись})"""
    try:
        z = np.load(path(data), allow_pickle=False)
        ids, sg, v = [str(x) for x in z["ids"]], [str(x) for x in z["sigs"]], z["vecs"].astype(np.float32)
        if v.ndim != 2 or v.shape[1] != DIM or not (len(ids) == len(sg) == len(v)): return {}, {}
        return dict(zip(ids, v)), dict(zip(ids, sg))
    except Exception:
        return {}, {}


def save(data, vecs, sigs):
    ids = sorted(vecs)
    os.makedirs(os.path.dirname(path(data)), exist_ok=True)
    tmp = path(data) + ".tmp.npz"
    np.savez_compressed(tmp, ids=np.array(ids), sigs=np.array([sigs[i] for i in ids]),
                        vecs=np.stack([vecs[i] for i in ids]).astype(np.float16) if ids else np.zeros((0, DIM), np.float16))
    os.replace(tmp, path(data))


def update(data, items, embed, chunk=32, limit=None, should_stop=lambda: False):
    """items: [(id, rows, palette)]; embed(list[BGR]) → (n, ≥768). Досчитывает новые и изменённые схемы, пишет кэш.
    → (vecs, число досчитанных, число ошибок; limit — не больше стольких схем за вызов). Старые отпечатки схем, которых больше нет, выбрасываются."""
    vecs, sigs = load(data)
    live = {i: sig(r, p) for i, r, p in items}
    vecs = {i: v for i, v in vecs.items() if i in live}; sigs = {i: s for i, s in sigs.items() if i in live}
    todo = [(i, r, p) for i, r, p in items if sigs.get(i) != live[i]]
    if limit: todo = todo[:limit]                       # кусками: между кусками фоновая очередь уступает интерактивным запросам
    done = err = 0
    for k in range(0, len(todo), chunk):
        if should_stop(): break
        part, ims = [], []
        for i, r, p in todo[k:k + chunk]:
            im = render(r, p)
            if im is None: err += 1; continue
            part.append(i); ims.append(np.ascontiguousarray(im[:, :, ::-1]))      # dv3.embed ждёт BGR
        if not ims: continue
        e = np.asarray(embed(ims), np.float32)[:, :DIM]
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
        for i, v in zip(part, e): vecs[i] = v; sigs[i] = live[i]
        done += len(part)
    if done or len(vecs) != len(load(data)[0]): save(data, vecs, sigs)
    return vecs, done, err
