"""T-039 п.3 / T-038 п.3: форма схемы по её пиксельной матрице (без нейросети) и «похожие на эту схему».

Форма — подкласс геометрии: ромб, квадрат, круг/восьмиугольник, звезда, крест, шестиугольник (вытянутый медальон),
треугольник, полоса (раппорт каймы). Несимметричные фигуры (звери, птицы, люди) — «другое».
Считается по силуэту схемы (всё, что не фон «.»), дырки внутри закрашиваются.

Похожие — косинус размытых силуэтов 32×32 с лучшим из 8 поворотов/отражений (схема на ковре бывает повёрнута
и зеркальна) плюс тот же косинус для слоя «обводка» (первый цвет после фона), штраф за разницу пропорций и
размера в узлах, бонус за общий смысловой класс. Матрица соседей строится один раз на набор схем (≈1 с на 1 200).
"""
import numpy as np
import cv2

SHAPES = [("rhomb", "◆", "ромб"), ("square", "■", "квадрат"), ("round", "●", "круг"), ("star", "✶", "звезда"),
          ("cross", "✚", "крест"), ("hex", "⬡", "медальон"), ("tri", "▲", "треугольник"), ("band", "▬", "полоса"), ("other", "·", "другое")]
SKEYS = [s[0] for s in SHAPES]
N = 32


def _grid(rows):
    """rows: список строк матрицы ('.' — фон) → массив кодов символов (0 — фон)"""
    if not rows: return None
    w = max(len(r) for r in rows)
    if not w: return None
    a = np.zeros((len(rows), w), np.int32)
    for i, r in enumerate(rows):
        a[i, :len(r)] = [0 if ch == "." else ord(ch) for ch in r]
    return a


def silhouette(rows):
    a = _grid(rows)
    if a is None: return None
    m = (a > 0).astype(np.uint8)
    if m.sum() < 4: return None
    h, w = m.shape
    pad = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)   # закрасить дырки: всё, до чего не дотечь снаружи
    ff = pad.copy(); mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 2)
    return (ff[1:-1, 1:-1] != 2).astype(np.uint8)


def shape_of(rows):
    """→ ключ формы из SKEYS"""
    m = silhouette(rows)
    if m is None: return "other"
    ys, xs = np.nonzero(m)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    if max(w, h) >= 2.6 * min(w, h): return "band"
    iou = lambda x, y: float((x & y).sum()) / max(1, float((x | y).sum()))
    s_lr, s_ud = iou(m, m[:, ::-1]), iou(m, m[::-1])
    s_d = iou(m, m.T) if h == w else 0.0
    asp = max(w, h) / float(min(w, h))
    sym2 = min(s_lr, s_ud) >= 0.72 or (s_d >= 0.8 and iou(m, m[::-1, ::-1]) >= 0.72)   # геометрия: симметрия по двум осям
    if not sym2 and max(s_lr, s_ud) < 0.72: return "other"                          # звери, птицы, люди — не геометрия
    k = max(1, int(round(96 / max(w, h))))
    big = cv2.resize(m * 255, (w * k, h * k), interpolation=cv2.INTER_NEAREST)
    big = cv2.morphologyEx(big, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))   # крючки и ступеньки не делают форму «звездой»
    cs, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return "other"
    ct = max(cs, key=cv2.contourArea); A = cv2.contourArea(ct)
    if A <= 0: return "other"
    hull = cv2.convexHull(ct); HA = cv2.contourArea(hull)
    sol = A / (HA + 1e-9)                                      # плотность: звезда и крест — «дырявые» относительно оболочки
    bw, bh = big.shape[1], big.shape[0]
    fill = A / float(bw * bh)                                  # доля прямоугольника: квадрат ≈1, круг ≈0,79, ромб ≈0,5
    hfill = HA / float(bw * bh)
    def tips():                                                # у ромба вершины — посередине сторон рамки
        top = xs_of(big[:max(1, bh // 12)]); bot = xs_of(big[-max(1, bh // 12):])
        lef = xs_of(big[:, :max(1, bw // 12)].T); rig = xs_of(big[:, -max(1, bw // 12):].T)
        return all(v is not None for v in (top, bot, lef, rig)) and abs(top - .5) < .2 and abs(bot - .5) < .2 and abs(lef - .5) < .2 and abs(rig - .5) < .2
    P = cv2.arcLength(hull, True); circ = 4 * np.pi * HA / (P * P + 1e-9)
    # крест: середины сторон прямоугольника заполнены, углы пусты
    q = max(1, min(bw, bh) // 4)
    corners = [big[:q, :q], big[:q, -q:], big[-q:, :q], big[-q:, -q:]]
    cfill = float(np.mean([c.mean() / 255 for c in corners]))
    mid = big[bh // 2 - q // 2:bh // 2 + q // 2 + 1, :].mean() / 255, big[:, bw // 2 - q // 2:bw // 2 + q // 2 + 1].mean() / 255
    if not sym2:                                               # симметрия только по одной оси: треугольник или «другое»
        ap = cv2.approxPolyDP(hull, 0.06 * P, True)
        return "tri" if len(ap) == 3 and hfill < 0.62 else "other"
    if asp > 1.45:                                             # вытянутая симметричная фигура: ромб или «другое»
        if hfill < 0.66 and tips(): return "rhomb"
        return "hex" if len(cv2.approxPolyDP(hull, 0.04 * P, True)) in (6, 7, 8) and hfill >= 0.66 else "other"
    if sol < 0.70 and cfill < 0.15 and min(mid) > 0.6: return "cross"
    if sol < 0.78:
        # лучи: число выпуклых вершин оболочки, далёких от центра
        cx, cy = bw / 2, bh / 2
        d = np.hypot(ct[:, 0, 0] - cx, ct[:, 0, 1] - cy)
        dd = np.convolve(np.r_[d[-5:], d, d[:5]], np.ones(11) / 11, mode="valid")
        peaks = sum(1 for i in range(len(dd)) if dd[i] >= dd[i - 1] and dd[i] > dd[(i + 1) % len(dd)] and dd[i] > 0.8 * dd.max())
        if peaks >= 5 or sol < 0.62: return "star"
    # треугольник: оболочка из трёх вершин
    ap = cv2.approxPolyDP(hull, 0.06 * P, True)
    if len(ap) == 3 and hfill < 0.62: return "tri"
    if hfill < 0.64 and tips(): return "rhomb"
    if hfill >= 0.9 and fill >= 0.8: return "square"
    if circ >= 0.86 and 0.68 <= hfill < 0.9: return "round"
    if hfill >= 0.86: return "square"
    if 0.64 <= hfill < 0.72: return "rhomb" if (circ < 0.84 and tips()) else "round"
    return "other" if sol < 0.85 else ("round" if circ >= 0.82 else "other")


def xs_of(strip):
    """средняя доля по ширине заполненных пикселей полосы (None — пусто)"""
    c = np.nonzero(strip.max(0))[0]
    if not len(c): return None
    w = strip.shape[1]
    return float((c.min() + c.max()) / 2.0 / max(1, w - 1)) if (c.max() - c.min()) < 0.45 * w else 9.0


def _norm(v):
    v = v.astype(np.float32).ravel(); v -= v.mean(); n = np.linalg.norm(v)
    return v / n if n > 0 else v


def descriptor(rows):
    """8 вариантов (повороты/отражения) × (силуэт, обводка) 32×32 → массив (8, 2*N*N), нормированный"""
    a = _grid(rows)
    if a is None: return None
    sil = silhouette(rows)
    vals = [v for v in np.unique(a) if v]
    if not vals or sil is None: return None
    cnt = {v: int((a == v).sum()) for v in vals}
    outline = (a == min(vals, key=lambda v: (-(cnt[v] > 0), v))).astype(np.uint8)   # первый цвет после фона — обводка
    h, w = a.shape; side = max(h, w)
    def sq(x):
        c = np.zeros((side, side), np.float32); y0, x0 = (side - h) // 2, (side - w) // 2; c[y0:y0 + h, x0:x0 + w] = x
        return cv2.GaussianBlur(cv2.resize(c, (N, N), interpolation=cv2.INTER_AREA), (3, 3), 0)
    s, o = sq(sil), sq(outline)
    out = []
    for k in range(4):
        for fl in (False, True):
            S2, O2 = np.rot90(s, k), np.rot90(o, k)
            if fl: S2, O2 = S2[:, ::-1], O2[:, ::-1]
            out.append(np.r_[_norm(S2), 0.6 * _norm(O2)])
    D = np.array(out, np.float32)
    return D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)


DINO_W = 0.6        # вес DINOv3 в смеси (замер 06.12: 0,5–0,7 лучше всего; чистый силуэт — mAP 0,109, смесь — 0,171)


def _z(sc):
    """оценка каждой строки в долях стандартного отклонения этой строки (диагональ не считается)"""
    import warnings
    m = sc.astype(np.float64).copy(); np.fill_diagonal(m, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                  # строки без единого значения (схема без отпечатка)
        mu = np.nanmean(m, 1, keepdims=True); sd = np.nanstd(m, 1, keepdims=True) + 1e-9
    return (sc - mu) / sd


def neighbors(items, k=25, classes=None, dino=None, w=DINO_W):
    """items: [(id, rows)]; classes: {id: [классы]}; dino: {id: единичный вектор DINOv3} →
    {id: [[id2, сходство 0..1], …]} (лучшие k, без самой схемы).
    Без dino — чистый силуэт. С dino — смесь z-оценок: (1-w)·силуэт + w·косинус DINOv3; у схемы без отпечатка (и для пар
    с такой схемой) вес DINOv3 равен нулю."""
    ids, D, wh = [], [], []
    for fid, rows in items:
        d = descriptor(rows)
        if d is None: continue
        ids.append(fid); D.append(d); wh.append((max(len(r) for r in rows), len(rows)))
    if not ids: return {}
    D = np.stack(D)                                            # (n, 8, F)
    base = D[:, 0, :]                                          # (n, F)
    n = len(ids)
    sim = (base @ D.reshape(n * 8, -1).T).reshape(n, n, 8).max(2)   # лучший из 8 вариантов второй схемы
    wh = np.array(wh, np.float32)
    asp = np.log(wh[:, 0] / wh[:, 1]); asp = np.minimum(np.abs(asp[:, None] - asp[None, :]), np.abs(asp[:, None] + asp[None, :]))   # поворот на 90° меняет пропорции местами
    size = np.abs(np.log(np.sqrt(wh[:, 0] * wh[:, 1]))[:, None] - np.log(np.sqrt(wh[:, 0] * wh[:, 1]))[None, :])
    score = sim - 0.15 * np.clip(asp, 0, 2) - 0.08 * np.clip(size, 0, 2)
    if classes:
        C = [set(classes.get(i) or []) for i in ids]
        bonus = np.array([[0.05 if (a and a & b) else 0.0 for b in C] for a in C], np.float32)
        score = score + bonus
    blended = False
    if dino and w > 0:
        have = np.array([i in dino for i in ids])
        if have.sum() >= 2:
            V = np.zeros((len(ids), len(next(iter(dino.values())))), np.float32)
            for a, i in enumerate(ids):
                if have[a]: V[a] = dino[i]
            cos = V @ V.T
            ok = have[:, None] & have[None, :]
            zs, zd = _z(score), _z(np.where(ok, cos, np.nan))
            zd = np.where(ok, zd, zs)                                # пара без отпечатка — как по силуэту
            score = (1 - w) * zs + w * zd
            blended = True
    np.fill_diagonal(score, -99 if blended else -9)
    out = {}
    kk = min(k, len(ids) - 1)
    if kk <= 0: return {i: [] for i in ids}
    top = np.argpartition(-score, kk - 1, axis=1)[:, :kk]
    for a, row in enumerate(top):
        row = sorted(row, key=lambda b: -score[a, b])
        if blended:                                                  # z → 0..1 монотонно (центр 3 σ), чтобы «%» в интерфейсе остались осмысленными
            out[ids[a]] = [[ids[b], round(float(1.0 / (1.0 + np.exp(-(score[a, b] - 3.0)))), 3)] for b in row]
        else:
            out[ids[a]] = [[ids[b], round(float(max(0.0, min(1.0, score[a, b]))), 3)] for b in row]
    return out


class Index:
    """Формы и соседи всех схем папки work; пересчёт, когда меняются файлы (подпись — имена, размеры и время файлов)."""

    def __init__(self, d_work, skip_kinds=("photo", "junk")):
        import threading
        self.d, self.skip = d_work, set(skip_kinds)
        self.lock = threading.Lock(); self.sig = None; self.rows = {}; self.pal = {}; self.shape = {}; self.nn = None; self.nn_sig = None
        self.dino = {}; self.dino_v = 0

    def _scan(self):
        import os, json
        fs = sorted(f for f in os.listdir(self.d) if f.endswith(".json"))
        sig = []
        for f in fs:
            try: st = os.stat(os.path.join(self.d, f)); sig.append((f, st.st_mtime_ns, st.st_size))
            except OSError: pass
        sig = tuple(sig)
        if sig == self.sig: return
        rows, shape, pal = {}, {}, {}
        for f, _, _ in sig:
            fid = f[:-5]
            old = self.rows.get(fid)
            try:
                with open(os.path.join(self.d, f), encoding="utf-8") as fh: w = json.load(fh)
            except Exception: continue
            if w.get("kind") in self.skip or not (w.get("matrix") or {}).get("rows"): continue
            r = list(w["matrix"]["rows"]); rows[fid] = r; pal[fid] = list(w.get("palette") or [])
            shape[fid] = self.shape[fid] if old == r and fid in self.shape else shape_of(r)
        self.sig, self.rows, self.shape, self.pal = sig, rows, shape, pal

    def shapes(self):
        with self.lock:
            self._scan()
            n = {k: 0 for k in SKEYS}
            for v in self.shape.values(): n[v] += 1
            return {"shapes": [{"k": k, "i": i, "n": l, "c": n[k]} for k, i, l in SHAPES if n[k]], "fig": dict(self.shape)}

    def items(self):
        """[(id, матрица, палитра)] — для отпечатков DINOv3"""
        with self.lock:
            self._scan()
            return [(i, r, self.pal.get(i, [])) for i, r in self.rows.items()]

    def set_dino(self, vecs):
        """отпечатки DINOv3 схем {id: вектор}; соседи пересчитаются при следующем запросе"""
        with self.lock:
            self.dino = dict(vecs or {}); self.dino_v += 1

    def similar(self, fid, k=25, classes=None):
        with self.lock:
            self._scan()
            key = (self.sig, self.dino_v)
            if self.nn is None or self.nn_sig != key:
                self.nn = neighbors(list(self.rows.items()), 40, classes, self.dino or None); self.nn_sig = key
            return (self.nn.get(fid) or [])[:k], fid in self.rows
