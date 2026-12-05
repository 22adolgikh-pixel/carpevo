"""T-038: классификация схем по размеру и форме (вторая рубрикация, не по смыслу, а по самой картинке).

Считается по матрице схемы (1 символ = 1 узел, «.» — прозрачно), без нейросетей и без cv2 (только numpy).
Фасеты (форму силуэта — ромб, круг, звезда… — даёт scheme_shape.py, T-039):
  size  — размер по большей стороне в узлах;
  asp   — пропорции рамки (квадрат / вертикальный / горизонтальный / полоса);
  sym   — симметрия силуэта (4-кратная, 2 оси, зеркальная лево-право / верх-низ, поворот на 180°, нет).
Код каждого значения — короткая строка; подписи и порядок — в FACETS.
"""
import numpy as np

# (id фасета, название, [(код, подпись, подсказка)])
FACETS = [
    ("cx", "Сложность", [
        ("cx1", "простые", "мало частей: до 30 пятен и дыр — бута, звёздочки, птички, гребни; таких большинство в поле"),
        ("cx2", "средние", "31–80 частей: розетки, гёли средней проработки, звери с заливкой"),
        ("cx3", "сложные", "больше 80 частей: медальоны, полосы кайм с рисунком, многоцветные"),
    ]),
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


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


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


CX_T = (30, 80)   # пороги «простые / средние / сложные» (число частей)


def parts(a):
    """сложность узора = число частей: связные пятна каждой краски (≥ 2 узла) + дыры фона внутри фигуры.
    Не зависит от масштаба рисунка (крупно нарисованный верблюд не сложнее мелкого)."""
    import cv2
    p = np.pad(a, 1, constant_values=".")
    n = 0
    for c in np.unique(p):
        k, lab, st, _ = cv2.connectedComponentsWithStats((p == c).astype(np.uint8), connectivity=4)
        big = int((st[1:, cv2.CC_STAT_AREA] >= 2).sum())
        n += max(big - (1 if c == "." else 0), 0)   # у фона внешнее поле — не часть
    return n


def cx_class(n):
    return "cx1" if n <= CX_T[0] else ("cx2" if n <= CX_T[1] else "cx3")


def classify(rows, w=None, h=None):
    """rows — строки матрицы схемы. Возвращает {size, asp, fill, sym}"""
    a = _grid(rows)
    if a.size == 0: return None
    H, W = a.shape
    w = w or W; h = h or H
    m, _ = figure_mask(a)
    cm = _crop(m)
    if cm.size == 0 or not cm.any():
        return {"cx": "cx1", "size": size_class(w, h), "asp": asp_class(w, h), "sym": "sym2", "fill": "solid", "np": 0}
    fh, fw = cm.shape
    sil = outer_silhouette(_resample(cm), 2)
    ratio = fw / fh
    sym = sym_class(sil, ratio)
    fill = float(cm.sum()) / max(float(sil.sum()) * (fw * fh) / (G * G), 1.0)   # доля заполненных узлов в силуэте
    npt = parts(a)
    return {"cx": cx_class(npt), "np": npt, "size": size_class(w, h), "asp": asp_class(fw, fh) if fw * fh > 0.4 * w * h else asp_class(w, h),
            "sym": sym,
            "fill": "solid" if fill >= 0.75 else ("mid" if fill >= 0.45 else "open")}


def payload(by_id):
    """by_id: {id схемы: {size, asp, fill, sym}} → ответ API: описание фасетов со счётчиками и значения по схемам"""
    cnt = {k: {} for k in KEYS}
    fig = {}
    for fid, d in by_id.items():
        if not d: continue
        fig[fid] = [d[k] for k in KEYS] + [d.get("np", 0)]   # последним — число частей (для сортировки)
        for k in KEYS: cnt[k][d[k]] = cnt[k].get(d[k], 0) + 1
    fac = [{"k": k, "n": n, "o": [{"v": c, "n": l, "t": t, "c": cnt[k].get(c, 0)} for c, l, t in opts if cnt[k].get(c)]} for k, n, opts in FACETS]
    return {"keys": KEYS, "facets": fac, "fig": fig}
