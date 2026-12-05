"""T-038: классификация схем по размеру и форме (вторая рубрикация, не по смыслу, а по самой картинке).

Считается по матрице схемы (1 символ = 1 узел, «.» — прозрачно), без нейросетей и без cv2 (только numpy).
Четыре фасета:
  size  — размер по большей стороне в узлах;
  asp   — пропорции рамки (квадрат / вертикальный / горизонтальный / полоса);
  shape — силуэт: ближайший из шаблонов (ромб, круг, квадрат, крест, восьмиугольник, треугольник, ...) по внешнему контуру;
  sym   — симметрия силуэта (4-кратная, 2 оси, зеркальная лево-право / верх-низ, поворот на 180°, нет).
Код каждого значения — короткая строка; подписи и порядок — в FACETS.
"""
import numpy as np

# (id фасета, название, [(код, подпись, подсказка)])
FACETS = [
    ("size", "Размер, узлов", [
        ("s1", "≤ 12", "очень мелкие: до 12 узлов по большей стороне"),
        ("s2", "13–24", "мелкие"),
        ("s3", "25–40", "средние"),
        ("s4", "41–70", "крупные"),
        ("s5", "> 70", "очень крупные, целые поля и медальоны"),
    ]),
    ("asp", "Пропорции", [
        ("sq", "▢ квадрат", "ширина ≈ высота"),
        ("tall", "▯ вертикальный", "выше, чем шире"),
        ("wide", "▭ горизонтальный", "шире, чем высокий"),
        ("band", "▬ полоса", "вытянутый ≥ 2,5 : 1 — кайма, лента, раппорт"),
    ]),
    ("shape", "Силуэт", [
        ("rect", "▮ прямоугольник", "плотный прямоугольник"),
        ("round", "● круг / овал", "круглая розетка, гёль"),
        ("diamond", "◆ ромб", "ромб, вытянутый ромб"),
        ("oct", "⯃ восьмиугольник", "прямоугольник со срезанными углами"),
        ("cross", "✚ крест", "крест, плюс"),
        ("tri", "▲ треугольник", "треугольник, шатёр, стрела"),
        ("star", "✿ розетка / звезда", "лучи или лепестки по кругу"),
        ("blob", "⬮ цельная фигура", "сплошной контур без выступов: бута, лист, ваза, плод"),
        ("jag", "⩚ зубчатая", "контур с выступами: цветок, крючки, лапы"),
        ("branchy", "⚘ ветвистая", "тонкие ветви и ножки: дерево, птица, зверь, гребень"),
    ]),
    ("fill", "Заливка", [
        ("solid", "■ сплошная", "рисунок заполняет силуэт"),
        ("mid", "▤ средняя", "заполнена примерно наполовину"),
        ("open", "▢ ажурная, линейная", "контур и линии, много пустоты внутри"),
    ]),
    ("sym", "Симметрия", [
        ("sym4", "✣ четырёхкратная", "одинаково во все стороны (поворот на 90°)"),
        ("sym2", "✥ две оси", "зеркальна и по горизонтали, и по вертикали"),
        ("symv", "◧ лево-право", "одна вертикальная ось"),
        ("symh", "⬒ верх-низ", "одна горизонтальная ось"),
        ("rot", "◐ поворот 180°", "точечная симметрия без зеркальных осей"),
        ("none", "∅ нет", "несимметричный"),
    ]),
]
KEYS = [f[0] for f in FACETS]
LABEL = {f[0]: {c: l for c, l, _ in f[2]} for f in FACETS}
G = 64   # сетка сравнения силуэта


def size_class(w, h):
    m = max(w, h)
    return "s1" if m <= 12 else "s2" if m <= 24 else "s3" if m <= 40 else "s4" if m <= 70 else "s5"


def asp_class(w, h):
    if not w or not h: return "sq"
    r = w / h
    if r >= 2.5 or r <= 0.4: return "band"
    return "sq" if 0.85 <= r <= 1.18 else ("wide" if r > 1 else "tall")


def _grid(rows):
    a = np.array([list(r) for r in rows if r], dtype="U1") if rows else np.zeros((0, 0), "U1")
    return a


def figure_mask(a):
    """фон — прозрачное «.», а если его нет — самый частый символ по краю рамки; фигура — всё остальное"""
    if a.size == 0: return np.zeros((0, 0), bool), "."
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if (a == ".").any():
        bg = "."   # «.» — прозрачный узел; он всегда фон
    else:
        vals, cnt = np.unique(edge, return_counts=True)
        bg = vals[int(cnt.argmax())]
    m = a != bg
    return m, str(bg)


def _crop(m):
    ys, xs = np.where(m)
    if not len(ys): return m
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _resample(m, n=G):
    """булева маска → n×n по доле заполнения блока (без cv2)"""
    h, w = m.shape
    yi = np.minimum((np.arange(n + 1) * h) // n, h); xi = np.minimum((np.arange(n + 1) * w) // n, w)
    I = np.pad(m.astype(np.float32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    y0 = yi[:-1]; y1 = np.minimum(np.maximum(yi[1:], y0 + 1), h); y0 = np.minimum(y0, h - 1)
    x0 = xi[:-1]; x1 = np.minimum(np.maximum(xi[1:], x0 + 1), w); x0 = np.minimum(x0, w - 1)
    S = I[np.ix_(y1, x1)] - I[np.ix_(y0, x1)] - I[np.ix_(y1, x0)] + I[np.ix_(y0, x0)]
    out = S / np.maximum(np.outer(y1 - y0, x1 - x0), 1)
    return out > 0.5


def _dil(m, k):
    p = np.pad(m, k)
    out = np.zeros_like(m)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out |= p[k + dy:k + dy + m.shape[0], k + dx:k + dx + m.shape[1]]
    return out


def _ero(m, k):
    return ~_dil(~m, k)


def outer_silhouette(m, k=2):
    """внешний контур: ажур и дыры заливаются (закрытие на k клеток + заливка фона с краёв)"""
    d = _dil(m, k)
    free = ~d
    reach = np.zeros_like(free)
    reach[0, :] = free[0, :]; reach[-1, :] |= free[-1, :]; reach[:, 0] |= free[:, 0]; reach[:, -1] |= free[:, -1]
    while True:   # заливка 4-связная итерациями (сетка 64×64 — быстро)
        n = reach | (np.roll(reach, 1, 0) & free) | (np.roll(reach, -1, 0) & free) | (np.roll(reach, 1, 1) & free) | (np.roll(reach, -1, 1) & free)
        n[0, :] |= reach[0, :]; n[-1, :] |= reach[-1, :]
        if (n == reach).all(): break
        reach = n
    filled = ~reach
    return _ero(filled, k) | m


def _templates(n=G):
    c = (np.arange(n) + 0.5) / n - 0.5
    X, Y = np.meshgrid(c, c)
    T = {
        "rect": np.ones((n, n), bool),
        "round": X ** 2 + Y ** 2 <= 0.25,
        "diamond": np.abs(X) + np.abs(Y) <= 0.5,
        "oct": (np.abs(X) + np.abs(Y) <= 0.5 * 1.45) & (np.abs(X) <= 0.5) & (np.abs(Y) <= 0.5),
        "cross": (np.abs(X) <= 1 / 6) | (np.abs(Y) <= 1 / 6),
    }
    up = np.abs(X) <= (Y + 0.5) / 2
    T["tri"] = up
    T["tri_d"] = up[::-1]
    T["tri_l"] = up.T
    T["tri_r"] = up.T[:, ::-1]
    return T


_T = None


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def shape_class(sil):
    """sil — силуэт по bbox (G×G). Возвращает (код, IoU лучшего шаблона)"""
    global _T
    if _T is None: _T = _templates()
    best, bi = "free", 0.0
    for k, t in _T.items():
        v = _iou(sil, t)
        if v > bi: best, bi = k, v
    if best.startswith("tri"): best = "tri"
    thr = {"rect": 0.88, "round": 0.84, "diamond": 0.82, "oct": 0.86, "cross": 0.72, "tri": 0.80}
    if bi < thr.get(best, 1): return None, bi
    return best, bi


def _hull_area(m):
    """площадь выпуклой оболочки клеток маски (в клетках)"""
    ys, xs = np.where(m)
    if len(ys) < 3: return float(m.sum())
    P = sorted({(x + dx, y + dy) for x, y in zip(xs.tolist(), ys.tolist()) for dx in (0, 1) for dy in (0, 1)})
    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0: h.pop()
            h.append(q)
        return h
    hull = half(P)[:-1] + half(P[::-1])[:-1]
    a = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]; x2, y2 = hull[(i + 1) % len(hull)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2


def radial_arms(sil, n=72):
    """лучи по кругу: (число выступов, размах радиуса / средний радиус)"""
    ys, xs = np.where(sil)
    if len(ys) < 12: return 0, 0.0
    cy, cx = ys.mean(), xs.mean()
    t = 2 * np.pi * np.arange(n) / n
    k = np.arange(0, G * 0.75, 0.5)
    Y = np.rint(cy + np.outer(np.sin(t), k)).astype(int); X = np.rint(cx + np.outer(np.cos(t), k)).astype(int)
    ok = (Y >= 0) & (Y < sil.shape[0]) & (X >= 0) & (X < sil.shape[1])
    hit = np.zeros(Y.shape, bool); hit[ok] = sil[Y[ok], X[ok]]
    r = (hit * k[None, :]).max(axis=1)
    if r.mean() <= 0: return 0, 0.0
    sm = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4
    amp = float((sm.max() - sm.min()) / sm.mean())
    peaks = int(sum(1 for i in range(n) if sm[i] > sm[i - 1] and sm[i] >= sm[(i + 1) % n] and sm[i] > sm.mean() * 1.04))
    return peaks, amp


def fine_shape(sil, fig_ratio, sym):
    """силуэт, не похожий на простой шаблон: розетка / цельная / зубчатая / ветвистая"""
    area = float(sil.sum())
    sol = area / max(_hull_area(sil), 1.0)
    peaks, amp = radial_arms(sil)
    if sym in ("sym4", "sym2") and 0.8 <= fig_ratio <= 1.25 and 4 <= peaks <= 16 and amp >= 0.12: return "star"
    if sol >= 0.80: return "blob"
    if sol >= 0.62: return "jag"
    return "branchy"


def sym_class(sil, ratio):
    """симметрия силуэта по bbox (G×G); поворот/диагональ — только у почти квадратных"""
    T = 0.90
    v = _iou(sil, sil[:, ::-1]) >= T
    h = _iou(sil, sil[::-1, :]) >= T
    r180 = _iou(sil, sil[::-1, ::-1]) >= T
    sq = 0.85 <= ratio <= 1.18
    r90 = sq and _iou(sil, np.rot90(sil)) >= T
    if r90 and v and h: return "sym4"
    if v and h: return "sym2"
    if r90 and r180: return "sym4"
    if v: return "symv"
    if h: return "symh"
    if r180: return "rot"
    return "none"


def classify(rows, w=None, h=None):
    """rows — строки матрицы схемы. Возвращает {size, asp, shape, sym}"""
    a = _grid(rows)
    if a.size == 0: return None
    H, W = a.shape
    w = w or W; h = h or H
    m, _ = figure_mask(a)
    cm = _crop(m)
    if cm.size == 0 or not cm.any():
        return {"size": size_class(w, h), "asp": asp_class(w, h), "shape": "rect", "sym": "sym2", "fill": "solid"}
    fh, fw = cm.shape
    sil = outer_silhouette(_resample(cm), 2)
    ratio = fw / fh
    sym = sym_class(sil, ratio)
    shape, _ = shape_class(sil)
    if shape is None: shape = fine_shape(sil, ratio, sym)
    fill = float(cm.sum()) / max(float(sil.sum()) * (fw * fh) / (G * G), 1.0)   # доля заполненных узлов в силуэте
    return {"size": size_class(w, h), "asp": asp_class(fw, fh) if fw * fh > 0.4 * w * h else asp_class(w, h),
            "shape": shape, "sym": sym,
            "fill": "solid" if fill >= 0.75 else ("mid" if fill >= 0.45 else "open")}


def payload(by_id):
    """by_id: {id схемы: {size, asp, shape, sym}} → ответ API: описание фасетов со счётчиками и значения по схемам"""
    cnt = {k: {} for k in KEYS}
    fig = {}
    for fid, d in by_id.items():
        if not d: continue
        fig[fid] = [d[k] for k in KEYS]
        for k in KEYS: cnt[k][d[k]] = cnt[k].get(d[k], 0) + 1
    fac = [{"k": k, "n": n, "o": [{"v": c, "n": l, "t": t, "c": cnt[k].get(c, 0)} for c, l, t in opts if cnt[k].get(c)]} for k, n, opts in FACETS]
    return {"keys": KEYS, "facets": fac, "fig": fig}
