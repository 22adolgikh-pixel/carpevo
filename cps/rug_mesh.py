# rug_mesh.py — выпрямление ковра сеткой поверх перспективы (проба, v11.71).
#
# rug_rect.rectify растягивает по 4 углам, и края между углами остаются такими, какими были на фото (волна, прогиб).
# Здесь второй шаг:
# 1) rectify_padded: то же преобразование, но с запасом по краям — чтобы видеть, где край ковра за линией углов.
# 2) edge_curves: по каждой из 4 сторон ищем линию края — по смене цвета «снаружи / внутри» на полосках вдоль стороны,
#    путь выбираем динамическим программированием (край непрерывен), затем сглаживаем; у углов отклонение сводим к нулю.
# 3) coons_warp: кривые 4 сторон → прямые стороны артборда (лоскут Кунса: точки внутри сдвигаются плавно).
# Результат — прямоугольный ковёр с ровными границами; сами кривые возвращаются, чтобы разметку можно было перевести обратно.
import cv2, numpy as np
from rug_rect import rect_size


def rectify_padded(img, quad, side=1200, pad=0.07):
    """→ canvas (BGR), valid (маска «внутри кадра»), geo: {W,H,px,py} — ковёр W×H лежит в canvas со смещением (px,py)"""
    h, w = img.shape[:2]
    if max(h, w) > 2 * side:
        k = 2 * side / max(h, w); img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); h, w = img.shape[:2]
    src = np.array([[x * w, y * h] for x, y in quad], np.float32)
    W, H = rect_size(src, side, (w, h))
    px, py = int(round(W * pad)), int(round(H * pad))
    dst = np.array([[px, py], [px + W, py], [px + W, py + H], [px, py + H]], np.float32)
    T = cv2.getPerspectiveTransform(src, dst)
    size = (W + 2 * px, H + 2 * py)
    canvas = cv2.warpPerspective(img, T, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    valid = cv2.warpPerspective(np.full((h, w), 255, np.uint8), T, size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return canvas, valid, {"W": W, "H": H, "px": px, "py": py}


def _smooth(v, sigma):
    n = len(v); k = int(sigma * 3) * 2 + 1
    x = np.arange(k) - k // 2; g = np.exp(-0.5 * (x / sigma) ** 2); g /= g.sum()
    p = np.pad(v, (k // 2, k // 2), mode="edge")
    return np.convolve(p, g, mode="valid")[:n]


def _track_side(lab, valid, p0, nrm, tan, length, nst, R, band, strip):
    """Идём вдоль стороны от p0 по направлению tan на длину length, на nst станциях ищем смещение края вдоль нормали nrm (внутрь ковра).
    Возвращает (offsets в пикселях, сила)"""
    H, W = lab.shape[:2]
    js = np.arange(-R, R + 1)
    S = np.zeros((nst, len(js)), np.float32)
    ts = np.linspace(0.03, 0.97, nst)
    for i, t in enumerate(ts):
        c = p0 + tan * (t * length)
        ks = np.arange(-strip, strip + 1, 3)
        # профиль по нормали: средний цвет на расстоянии d от линии (вдоль полоски)
        ds = np.arange(-R - band, R + band + 1)
        pts = c[None, None, :] + ks[:, None, None] * tan[None, None, :] + ds[None, :, None] * nrm[None, None, :]
        xs = np.clip(np.rint(pts[..., 0]).astype(int), 0, W - 1); ys = np.clip(np.rint(pts[..., 1]).astype(int), 0, H - 1)
        col = lab[ys, xs].mean(0)                    # len(ds) × 3
        ok = valid[ys, xs].mean(0) > 0.7             # len(ds)
        cs = np.concatenate([np.zeros((1, 3)), np.cumsum(col, 0)])
        for jj, j in enumerate(js):
            a = j + R + band                          # индекс ds для расстояния j
            if a - band < 0 or a + band >= len(ds): continue
            out_ = (cs[a] - cs[a - band]) / band; in_ = (cs[a + band] - cs[a]) / band
            if not (ok[a - band:a + band].all()): S[i, jj] = 0; continue   # внутри кадра ли обе стороны
            S[i, jj] = np.linalg.norm(in_ - out_)
    return js, S, ts


def _viterbi(S, js, lam=0.9, mu=0.015, maxstep=3):
    n, m = S.shape
    sc = S / (np.percentile(S, 95) + 1e-6)
    cost = -sc + mu * (js[None, :] / max(1, abs(js).max())) ** 2 * 10
    D = np.full((n, m), 1e9, np.float32); B = np.zeros((n, m), np.int32)
    D[0] = cost[0]
    for i in range(1, n):
        for j in range(m):
            lo, hi = max(0, j - maxstep), min(m, j + maxstep + 1)
            seg = D[i - 1, lo:hi] + lam * np.abs(np.arange(lo, hi) - j) / maxstep * 0.5
            k = int(np.argmin(seg)); D[i, j] = seg[k] + cost[i, j]; B[i, j] = lo + k
    j = int(np.argmin(D[-1])); path = [j]
    for i in range(n - 1, 0, -1): j = B[i, j]; path.append(j)
    path = np.array(path[::-1]); return js[path].astype(np.float64), sc[np.arange(n), path]


def edge_curves(canvas, valid, geo, nst=64, search=0.05, taper=0.06):
    """→ {top,bot,left,right: массив смещений края внутрь (px) на nst станциях t∈[0,1]}, strength"""
    W, H, px, py = geo["W"], geo["H"], geo["px"], geo["py"]
    lab = cv2.cvtColor(cv2.GaussianBlur(canvas, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
    R = int(round(search * min(W, H))); band = max(4, int(0.008 * min(W, H)))
    sides = {
        "top":   (np.array([px, py], float),          np.array([0, 1.0]),  np.array([1.0, 0]), W),
        "bot":   (np.array([px, py + H], float),      np.array([0, -1.0]), np.array([1.0, 0]), W),
        "left":  (np.array([px, py], float),          np.array([1.0, 0]),  np.array([0, 1.0]), H),
        "right": (np.array([px + W, py], float),      np.array([-1.0, 0]), np.array([0, 1.0]), H),
    }
    out, strength = {}, {}
    tt = np.linspace(0, 1, nst)
    for k, (p0, nrm, tan, L) in sides.items():
        js, S, ts = _track_side(lab, valid, p0, nrm, tan, L, nst, R, band, strip=max(6, int(L / nst * 0.7)))
        off, sc = _viterbi(S, js)
        off = _smooth(np.median(np.stack([np.roll(off, s) for s in (-2, -1, 0, 1, 2)]), 0), 1.6)
        full = np.interp(tt, ts, off)                       # края t<0.03 и t>0.97 — продолжаем ближайшим значением
        w = np.clip(np.minimum(tt, 1 - tt) / taper, 0, 1); w = w * w * (3 - 2 * w)
        out[k] = full * w; strength[k] = float(np.mean(sc))
    return out, strength


def coons_warp(canvas, geo, curves, c2d=None):
    """4 кривые → ровный прямоугольник W×H. curves — смещения внутрь (px) вдоль каждой стороны.
    v12.40: c2d — кривые сторон точками [[x, y]] в долях рамки углов (правка человеком: узлы можно ставить где угодно, углы тоже двигаются)."""
    W, H, px, py = geo["W"], geo["H"], geo["px"], geo["py"]
    u = (np.arange(W) + 0.5) / W; v = (np.arange(H) + 0.5) / H
    c00, c10, c01, c11 = (px, py), (px + W, py), (px, py + H), (px + W, py + H)
    if c2d:
        C = {k: np.asarray(c, float) for k, c in c2d.items()}; t2 = np.linspace(0, 1, len(C["top"]))
        ev = lambda k, s: (px + np.interp(s, t2, C[k][:, 0]) * W, py + np.interp(s, t2, C[k][:, 1]) * H)
        Tx, Ty = ev("top", u); Bx, By = ev("bot", u); Lx, Ly = ev("left", v); Rx, Ry = ev("right", v)
        c00, c10, c01, c11 = (Tx[0], Ty[0]), (Tx[-1], Ty[-1]), (Bx[0], By[0]), (Bx[-1], By[-1])
    else:
        nst = len(curves["top"]); tt = np.linspace(0, 1, nst)
        fu = lambda k: np.interp(u, tt, curves[k]); fv = lambda k: np.interp(v, tt, curves[k])
        Tx, Ty = px + u * W, py + fu("top")
        Bx, By = px + u * W, py + H - fu("bot")
        Lx, Ly = px + fv("left"), py + v * H
        Rx, Ry = px + W - fv("right"), py + v * H
    U, V = u[None, :], v[:, None]
    def blend(T, B, L, R, c00, c10, c01, c11, TT, BB, LL, RR):
        return ((1 - V) * TT[None, :] + V * BB[None, :] + (1 - U) * LL[:, None] + U * RR[:, None]
                - ((1 - U) * (1 - V) * c00 + U * (1 - V) * c10 + (1 - U) * V * c01 + U * V * c11))
    X = blend(None, None, None, None, c00[0], c10[0], c01[0], c11[0], Tx, Bx, Lx, Rx)
    Y = blend(None, None, None, None, c00[1], c10[1], c01[1], c11[1], Ty, By, Ly, Ry)
    if canvas is None: return X.astype(np.float32), Y.astype(np.float32)          # v11.84: только карты (точка ровного ковра → точка полотна)
    return cv2.remap(canvas, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def mesh_rectify(img, quad, side=1200):
    """→ (картинка, сведения). Сведения: кривые краёв (px), их размах (% короткой стороны), сила краёв."""
    canvas, valid, geo = rectify_padded(img, quad, side)
    curves, strength = edge_curves(canvas, valid, geo)
    out = coons_warp(canvas, geo, curves)
    sh = min(geo["W"], geo["H"])
    rng = {k: float((v.max() - v.min()) / sh * 100) for k, v in curves.items()}
    return out, {"geo": geo, "curves": {k: v.tolist() for k, v in curves.items()}, "range_pct": rng, "strength": strength}


# ---------- v12.19: сетка краёв только там, где она не ухудшает картинку ----------
# Проба 23.11 на 100 коврах: сетка выпрямляет внутренние линии у трети ковров, но у пятой части принимает за край внутреннюю полосу каймы
# и ломает край. Поэтому считаем две метрики для «перспектива» и «перспектива + сетка» и берём сетку, только если она не хуже.
def _gm(img, n=160):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); h, w = g.shape
    k = n / max(h, w); g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def _ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def quality(img):
    """→ {sym: зеркальная симметрия (лучшая из лево-право / верх-низ), dev: средний наклон длинных линий к осям (°), n: сколько линий}"""
    m = _gm(img); h, w = m.shape; c = m[int(h * .05):int(h * .95), int(w * .05):int(w * .95)]
    sym = max(_ncc(c, c[:, ::-1]), _ncc(c, c[::-1, :]))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); h, w = g.shape; k = 800 / max(h, w)
    g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); h, w = g.shape
    e = cv2.Canny(cv2.GaussianBlur(g, (0, 0), 1.5), 40, 110)
    L = cv2.HoughLinesP(e, 1, np.pi / 720, 60, minLineLength=int(0.22 * min(h, w)), maxLineGap=6)
    dev, wt = [], []
    if L is not None:
        for x1, y1, x2, y2 in L.reshape(-1, 4):
            a = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180; d = min(a, abs(a - 90), abs(a - 180))
            if d < 8: dev.append(d); wt.append(np.hypot(x2 - x1, y2 - y1))
    return {"sym": round(sym, 3), "dev": round(float(np.average(dev, weights=wt)), 3) if wt else None, "n": len(wt)}


def fringe_score(img, d=0.035):
    """признак бахромы/полос, упирающихся в край: у бахромы яркость меняется вдоль края (нити поперёк), а поперёк — слабо.
    Проба 23.11 на 100 коврах: ≥1,3 — у ~5 % (бахрома, но и килимы с полосами до края). Неточный, лишь отсев для очереди проверки"""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 0.8); h, w = g.shape
    k = max(2, int(round(min(h, w) * d))); gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)); gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    S = ((gx[:k], gy[:k]), (gx[-k:], gy[-k:]), (gy[:, :k], gx[:, :k]), (gy[:, -k:], gx[:, -k:]))
    return round(max(float(p.mean() / (q.mean() + 1.0)) for p, q in S), 2)


def mesh_better(qr, qm, d_dev=0.15, d_sym=0.05):
    """сетка принимается, если линии не стали заметно кривее и симметрия не просела"""
    dr, dm = qr["dev"], qm["dev"]
    if dr is not None and dm is not None and dm - dr > d_dev: return False
    return qm["sym"] - qr["sym"] >= -d_sym


EF_ST = (0.2, 0.5, 0.8)            # станции правки края: доли длины стороны, где у человека ручки


EF_LIM2 = (-0.30, 1.30)            # v12.40: координаты узлов и углов правки — доли рамки углов (0..1); v12.45: запас ±30 % (было ±12 % — дальше рамка «не тянулась»)
SIDES = {"top": (0, 1), "right": (1, 2), "bot": (3, 2), "left": (0, 3)}   # сторона → (угол-начало, угол-конец); углы TL, TR, BR, BL


def ef_v2(fix):
    """правка края → формат v2: {"v": 2, "c": 4 угла [[x, y]], "top"/"bot"/"left"/"right": узлы [[x, y], …], "mode": "smooth"|"line"},
    координаты — доли рамки углов (0..1; за рамкой — < 0 или > 1). v1 (по три смещения на сторону на станциях EF_ST) переводится без потерь."""
    if not fix: return None
    if fix.get("v") == 2: return fix
    out = {"v": 2, "c": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], "mode": "smooth"}
    for k in ("top", "bot", "left", "right"):
        v = [float(x) for x in (fix.get(k) or [0, 0, 0])][:3]; v += [0.0] * (3 - len(v))
        out[k] = [[t, d] if k == "top" else [t, 1 - d] if k == "bot" else [d, t] if k == "left" else [1 - d, t] for t, d in zip(EF_ST, v)]
    return out


def _side_pts(f, k):
    a, b = SIDES[k]; P = [f["c"][a]] + sorted(f.get(k) or [], key=lambda p: p[0] if k in ("top", "bot") else p[1]) + [f["c"][b]]
    return np.array(P, float)


def side_curve(P, nst=64, smooth=True):
    """узлы стороны (от угла до угла) → nst точек, равномерно по длине. smooth — центростремительный Кэтмелл-Ром (без петель и перелётов), иначе ломаная.
    Тот же расчёт в /m (edgeCurve), чтобы человек видел ту же линию, по которой выпрямится ковёр."""
    P = np.asarray(P, float); m = len(P)
    if m < 2: return np.repeat(P[:1], nst, 0)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); s = np.linspace(0, 1, 24, endpoint=False)[:, None]; pts = []
    for i in range(m - 1):
        p0, p1, p2, p3 = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
        if smooth:
            dt = lambda a, b: max(1e-5, float(np.hypot(b[0] - a[0], b[1] - a[1])) ** 0.5)
            t0, t1 = 0.0, dt(p0, p1)
            t2 = t1 + dt(p1, p2)
            t3 = t2 + dt(p2, p3)
            tt = t1 + s * (t2 - t1)
            A1 = p0 + (p1 - p0) * ((tt - t0) / (t1 - t0))
            A2 = p1 + (p2 - p1) * ((tt - t1) / (t2 - t1))
            A3 = p2 + (p3 - p2) * ((tt - t2) / (t3 - t2))
            B1 = A1 + (A2 - A1) * ((tt - t0) / (t2 - t0))
            B2 = A2 + (A3 - A2) * ((tt - t1) / (t3 - t1))
            pts.append(B1 + (B2 - B1) * ((tt - t1) / (t2 - t1)))
        else: pts.append(p1 + (p2 - p1) * s)
    pts.append(P[-1:]); C = np.vstack(pts)
    L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(C, axis=0).T))]); u = np.linspace(0, L[-1], nst)
    return np.stack([np.interp(u, L, C[:, 0]), np.interp(u, L, C[:, 1])], 1)


def curves2d_from_fix(fix, nst=64):
    f = ef_v2(fix)
    if not f: return None
    sm = f.get("mode", "smooth") != "line"
    return {k: side_curve(_side_pts(f, k), nst, sm) for k in SIDES}


def field_from_nodes(fc, w, h, nst=48):
    """v12.41: граница поля, поставленная углами и узлами (формат как правка края v2, доли выпрямленного ковра) → глубины линии поля
    от каждого края в px на nst станциях вдоль стороны (формат field_curves / layout.field.curves). За углами поля глубина держится постоянной."""
    c2 = curves2d_from_fix(fc, 256); tt = np.linspace(0, 1, nst); out = {}
    for k, v in c2.items():
        if k in ("top", "bot"):
            o = np.argsort(v[:, 0]); y = np.interp(tt, v[o, 0], v[o, 1]); out[k] = (y if k == "top" else 1 - y) * h
        else:
            o = np.argsort(v[:, 1]); x = np.interp(tt, v[o, 1], v[o, 0]); out[k] = (x if k == "left" else 1 - x) * w
    return {k: [round(float(a), 1) for a in v] for k, v in out.items()}


def fix_pad(fix):
    """v12.36: запас полотна под правку края. Было всегда 0,07: ручку, вытянутую за линию углов дальше 7 %, полотно не покрывало —
    край «размазывался» повтором крайних пикселей, и казалось, что ничего не меняется."""
    c2 = curves2d_from_fix(fix, 32)
    if not c2: return 0.07
    over = max(float(max((-v).max(), (v - 1).max())) for v in c2.values())
    return max(0.07, over + 0.03)


def curves_from_fix(fix, geo, nst=64):
    """правка → смещения краёв внутрь (px) вдоль сторон, как у edge_curves (для размаха и старых потребителей). Само выпрямление — по curves2d_from_fix."""
    c2 = curves2d_from_fix(fix, nst); tt = np.linspace(0, 1, nst); out = {}
    for k, v in c2.items():
        if k in ("top", "bot"):
            y = np.interp(tt, v[:, 0], v[:, 1]) if np.all(np.diff(v[:, 0]) > 0) else v[:, 1]
            out[k] = (y if k == "top" else 1 - y) * geo["H"]
        else:
            x = np.interp(tt, v[:, 1], v[:, 0]) if np.all(np.diff(v[:, 1]) > 0) else v[:, 0]
            out[k] = (x if k == "left" else 1 - x) * geo["W"]
    return out


def mesh_rectify_safe(img, quad, side=1200, fix=None):
    """v12.33: сетка только по бокам. На торцах (верх/низ) машина цеплялась за кончики бахромы, полосу килима и внутреннюю линию каймы: по пометкам
    владельца 59 из 66 дефектов сетки — на торцах и 7 — на боках. Поэтому торцы остаются по линии углов, а боковые края сетка выравнивает.
    fix — правка края человеком (все четыре стороны по ручкам): тогда choice = 'human'.
    → (картинка, сведения; choice 'mesh'|'rect'|'human', q_rect, q_mesh, curves_full — что нашла сетка на всех сторонах)"""
    from rug_rect import rectify
    canvas, valid, geo = rectify_padded(img, quad, side, pad=fix_pad(fix) if fix else 0.07)
    if fix:
        n = 64
        c2d = curves2d_from_fix(fix, n)
        curves = curves_from_fix(fix, geo, n)
        out = coons_warp(canvas, geo, curves, c2d)
        sh = min(geo["W"], geo["H"])
        rng = {k: float((v.max() - v.min()) / sh * 100) for k, v in curves.items()}
        info = {"geo": geo, "curves": {k: v.tolist() for k, v in curves.items()}, "range_pct": rng,
                "strength": {k: 1.0 for k in curves}, "curves_full": {},
                "edge2d": {k: [[round(float(a), 5), round(float(b), 5)] for a, b in v] for k, v in c2d.items()},
                "fringe": fringe_score(out), "choice": "human"}
        return out, info
    curves, strength = edge_curves(canvas, valid, geo)
    n = len(curves["top"]); full = {k: v.tolist() for k, v in curves.items()}
    c2d = None
    curves = {**curves, "top": np.zeros(n), "bot": np.zeros(n)}
    out = coons_warp(canvas, geo, curves, c2d)
    sh = min(geo["W"], geo["H"])
    rng = {k: float((v.max() - v.min()) / sh * 100) for k, v in curves.items()}
    info = {"geo": geo, "curves": {k: v.tolist() for k, v in curves.items()}, "range_pct": rng, "strength": strength, "curves_full": full}
    rect = rectify(img, quad, side=side)
    if rect.shape[:2] != out.shape[:2]: rect = cv2.resize(rect, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA)
    info["fringe"] = fringe_score(rect)
    qr, qm = quality(rect), quality(out)
    info["q_rect"], info["q_mesh"] = qr, qm
    if mesh_better(qr, qm): info["choice"] = "mesh"; return out, info
    info["curves_mesh"] = info["curves"]; info["range_mesh"] = info["range_pct"]
    info["curves"] = {k: [0.0] * n for k in info["curves"]}; info["range_pct"] = {k: 0.0 for k in info["range_pct"]}
    info["choice"] = "rect"; info["mesh_img"] = out
    return rect, info


# ---------- второй шаг: линия поля (внутренняя рамка) ----------
def field_curves(rect, nst=64, search=0.035, taper=0.08):
    """rect — ковёр после mesh_rectify (края уже ровные). Линию поля берём из rug_layout.detect(full=True) (самая глубокая граница),
    затем по каждой стороне уточняем её кривую так же, как край. → {top,bot,left,right: расстояние линии от края (px) на nst станциях}, или None"""
    import rug_layout
    H, W = rect.shape[:2]
    det = rug_layout.detect(rect, full=True)
    if not det["bounds"]: return None
    b = max(det["bounds"], key=lambda x: x["ix"])
    d0 = {"left": b["ix"] * W, "right": b["ix"] * W, "top": b["iy"] * H, "bot": b["iy"] * H}
    lab = cv2.cvtColor(cv2.GaussianBlur(rect, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
    valid = np.ones((H, W), bool)
    R = max(6, int(round(search * min(W, H)))); band = max(4, int(0.008 * min(W, H)))
    sides = {"top": (np.array([0, 0.]), np.array([0, 1.]), np.array([1., 0]), W), "bot": (np.array([0, H - 1.]), np.array([0, -1.]), np.array([1., 0]), W),
             "left": (np.array([0, 0.]), np.array([1., 0]), np.array([0, 1.]), H), "right": (np.array([W - 1., 0]), np.array([-1., 0]), np.array([0, 1.]), H)}
    tt = np.linspace(0, 1, nst); out = {}
    for k, (p0, nrm, tan, L) in sides.items():
        js, S, ts = _track_side(lab, valid, p0 + nrm * d0[k], nrm, tan, L, nst, R, band, strip=max(6, int(L / nst * 0.7)))
        off, _ = _viterbi(S, js, mu=0.05)
        off = _smooth(np.median(np.stack([np.roll(off, s) for s in (-2, -1, 0, 1, 2)]), 0), 1.6)
        out[k] = d0[k] + np.interp(tt, ts, off)
    # у углов линия поля идёт к своему среднему значению (углы рамки считаем прямоугольными)
    for k, v in out.items():
        m = float(np.median(v)); w = np.clip(np.minimum(tt, 1 - tt) / taper, 0, 1); w = w * w * (3 - 2 * w)
        out[k] = m + (v - m) * w
    return out


def field_warp(rect, fc, maps=False):
    """внутренняя рамка → прямоугольник: у каждой стороны линия поля становится прямой на своём среднем расстоянии от края;
    смещение плавно гаснет к краю ковра и (противоположными сторонами) в глубине поля"""
    H, W = rect.shape[:2] if hasattr(rect, "shape") else rect; nst = len(fc["top"]); tt = np.linspace(0, 1, nst)
    fc = {k: np.asarray(x, float) for k, x in fc.items()}
    u = (np.arange(W) + 0.5) / W; v = (np.arange(H) + 0.5) / H
    med = {k: float(np.median(x)) for k, x in fc.items()}
    et = np.interp(u, tt, fc["top"] - med["top"]); eb = np.interp(u, tt, fc["bot"] - med["bot"])
    el = np.interp(v, tt, fc["left"] - med["left"]); er = np.interp(v, tt, fc["right"] - med["right"])
    y = np.arange(H, dtype=np.float64); x = np.arange(W, dtype=np.float64)
    def prof(c, d0, d1, L):                      # 0 у края, 1 у линии, затем линейно до 0 у противоположной линии
        s = np.clip(c / max(d0, 1), 0, 1); s = s * s * (3 - 2 * s)
        tail = np.clip((L - d1 - c) / max(L - d0 - d1, 1), 0, 1)
        return np.where(c < d0, s, tail)
    at = prof(y, med["top"], med["bot"], H); ab = prof(H - 1 - y, med["bot"], med["top"], H)
    al = prof(x, med["left"], med["right"], W); ar = prof(W - 1 - x, med["right"], med["left"], W)
    Y = y[:, None] + at[:, None] * et[None, :] - ab[:, None] * eb[None, :]
    X = x[None, :] + al[None, :] * el[:, None] - ar[None, :] * er[:, None]
    if maps: return X.astype(np.float32), Y.astype(np.float32), med
    return cv2.remap(rect, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), med


def border_equalize(img, med):
    """v12.34: кайма одной ширины со всех сторон. Полосы каймы (от края до линии поля) сверху, снизу, слева и справа растягиваются/сжимаются до средней ширины,
    поле остаётся как есть (оно уже прямоугольник). Так у ковров получаются сравнимые пропорции (поле + равная кайма). med — расстояния линии поля от краёв, px."""
    H, W = img.shape[:2]
    l, r, t, b = [float(med[k]) for k in ("left", "right", "top", "bot")]
    bw = (l + r + t + b) / 4.0
    Wf, Hf = W - l - r, H - t - b
    if bw < 2 or Wf < 20 or Hf < 20: return img, bw
    oW, oH = int(round(Wf + 2 * bw)), int(round(Hf + 2 * bw))
    xs = np.interp(np.arange(oW) + 0.5, [0, bw, bw + Wf, oW], [0, l, l + Wf, W])
    ys = np.interp(np.arange(oH) + 0.5, [0, bw, bw + Hf, oH], [0, t, t + Hf, H])
    X = np.tile(xs.astype(np.float32)[None, :], (oH, 1)); Y = np.tile(ys.astype(np.float32)[:, None], (1, oW))
    return cv2.remap(img, X, Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), bw


def mesh_rectify2(img, quad, side=1200):
    """край + линия поля. → (картинка, сведения; field — расстояния линии поля от краёв, px)"""
    out, info = mesh_rectify(img, quad, side)
    fc = field_curves(out)
    if fc is None: info["field"] = None; return out, info
    out2, med = field_warp(out, fc)
    sh = min(out.shape[:2])
    info["field"] = {"median_px": med, "range_pct": {k: float((v.max() - v.min()) / sh * 100) for k, v in fc.items()}}
    return out2, info

# ---------- v11.81: граница «поле / кайма» по контрасту (идея владельца: она обычно самая контрастная) ----------
def _depth_score(lab, side, W, H, d0, d1, band, nst):
    """S[станция, глубина d] — разница цвета «ближе к краю / глубже» на расстоянии d от края, глубины d0..d1 px"""
    ts = np.linspace(0.06, 0.94, nst); ds = np.arange(d0, d1 + 1)
    L = W if side in ("top", "bot") else H
    strip = max(4, int(L / nst * 0.45)); ks = np.arange(-strip, strip + 1, 2)
    S = np.zeros((nst, len(ds)), np.float32)
    for i, t in enumerate(ts):
        c = t * L
        if side in ("top", "bot"):
            xs = np.clip((c + ks).astype(int), 0, W - 1)
            ys = ds if side == "top" else H - 1 - ds
            prof = lab[np.clip(ys, 0, H - 1)[:, None], xs[None, :]].mean(1)          # глубина × 3
        else:
            ys = np.clip((c + ks).astype(int), 0, H - 1)
            xs = ds if side == "left" else W - 1 - ds
            prof = lab[ys[None, :], np.clip(xs, 0, W - 1)[:, None]].mean(1)
        cs = np.concatenate([np.zeros((1, 3)), np.cumsum(prof, 0)])
        for j in range(band, len(ds) - band):
            a = (cs[j] - cs[j - band]) / band; b = (cs[j + band] - cs[j]) / band
            S[i, j] = np.linalg.norm(b - a)
    return ts, ds, S


def field_line(rect, lo=0.04, hi=0.38, nst=48, wob_pct=0.012, cont=20, rel=0.5, pick=None):
    """→ {"depth": общая глубина (px), "curves": {сторона: глубина линии на nst станциях t∈[0,1]}, "strength": сила (0..1), "cands": [...]}, или None.
    Глубину ищем общую для 4 сторон (ширина каймы по кругу одинакова): профиль силы по глубине суммируется по сторонам,
    берётся самый глубокий сильный пик (≥rel от максимума) — кайм несколько, поле внутри всех. Затем изгиб вдоль каждой стороны — Витерби около этой глубины."""
    H, W = rect.shape[:2]; sh = min(W, H)
    lab = cv2.cvtColor(cv2.GaussianBlur(rect, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    d0, d1 = int(lo * sh), int(hi * sh); band = max(3, int(0.008 * sh)); wob = max(2, int(wob_pct * sh))
    prof = {}; maps = {}
    for sd in ("top", "bot", "left", "right"):
        ts, ds, S = _depth_score(lab, sd, W, H, d0, d1, band, nst)
        loc = np.stack([np.roll(S, k, 1) for k in range(-wob, wob + 1)]).max(0)       # изгиб линии ±1,2 % — всё ещё «та же глубина»
        # сплошность: перепад должен быть почти на всей длине стороны (cont-й перцентиль по станциям) — края мотивов в поле прерывисты,
        # граница поля и полосы каймы — непрерывны
        prof[sd] = np.percentile(loc, cont, 0) / (np.percentile(S, 99) + 1e-6); maps[sd] = (ts, ds, S)
    P = sum(prof.values()) / 4
    P = _smooth(P, max(1.0, band / 2))
    if P.max() <= 0: return None
    pk = [j for j in range(1, len(P) - 1) if P[j] >= P[j - 1] and P[j] >= P[j + 1] and P[j] >= rel * P.max()]
    if not pk: return None
    pick = pick or "deep"
    if pick == "deep": j0 = max(pk)
    else:                                                    # "strong": самый сильный (сплошной) пик глубже наружной охранной полосы
        inner = [j for j in pk if ds[j] >= 0.07 * sh] or pk; j0 = max(inner, key=lambda j: P[j])
    depth = int(ds[j0])
    cands = [int(ds[j]) for j in pk]; cand_p = [round(float(P[j] / P.max()), 2) for j in pk]
    curves = {}; tt = np.linspace(0, 1, nst); R = max(3, int(0.025 * sh)); strg = []
    for sd, (ts, dsv, S) in maps.items():
        lo_, hi_ = max(0, j0 - R), min(len(dsv), j0 + R + 1)
        js = np.arange(lo_ - j0, hi_ - j0)
        off, sc = _viterbi(S[:, lo_:hi_], js, mu=0.04)
        off = _smooth(np.median(np.stack([np.roll(off, s) for s in (-2, -1, 0, 1, 2)]), 0), 1.6)
        curves[sd] = depth + np.interp(tt, ts, off)
        strg.append(float(np.median(S[np.arange(len(ts)), np.clip((off + j0).astype(int), 0, len(dsv) - 1)]) / (np.percentile(S, 99) + 1e-6)))
    return {"depth": depth, "depth_pct": depth / sh * 100, "curves": curves, "strength": float(np.median(strg)), "cands": cands, "cand_p": cand_p}


def mesh_rectify3(img, quad, side=1200, pick=None):
    """v11.81: перспектива → края к артборду (сетка) → граница поля по контрасту → поле параллельно краям.
    → (картинка, сведения: края, поле, их изгиб в % короткой стороны)"""
    out, info = mesh_rectify(img, quad, side)
    fl = field_line(out, pick=pick)
    info["field"] = None
    if fl is None: return out, info
    sh = min(out.shape[:2])
    out2, med = field_warp(out, fl["curves"])
    info["field"] = {"depth_pct": round(fl["depth_pct"], 1), "strength": round(fl["strength"], 2), "cands_pct": [round(c / sh * 100, 1) for c in fl["cands"]], "cand_p": fl["cand_p"],
                     "range_pct": {k: round(float((v.max() - v.min()) / sh * 100), 2) for k, v in fl["curves"].items()},
                     "curves": {k: v.tolist() for k, v in fl["curves"].items()}}
    return out2, info


def field_cands(rect, k=3, lo=0.04, hi=0.38, nst=48, wob_pct=0.012, cont=20, rel=0.5, sep=0.025, side_tol=0.08):
    """v11.81: до k кандидатов в границу «поле / кайма» — для выбора человеком (/m, вид «поле»).
    Проба 15.11 на 38 коврах: ни «самая глубокая», ни «самая сильная» сплошная линия не угадывают надёжно
    (глубокая уходит в поле со сплошным узором, сильная цепляется за наружную полосу), но верная почти всегда среди 2–3 сильнейших.
    → [{"depth": px, "depth_pct", "p": сила 0..1, "curves": {сторона: глубина на nst станциях}}], по глубине; [] — нет сплошных линий"""
    H, W = rect.shape[:2]; sh = min(W, H)
    lab = cv2.cvtColor(cv2.GaussianBlur(rect, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    d0, d1 = int(lo * sh), int(hi * sh); band = max(3, int(0.008 * sh)); wob = max(2, int(wob_pct * sh))
    prof, maps = {}, {}
    for sd in ("top", "bot", "left", "right"):
        ts, ds, S = _depth_score(lab, sd, W, H, d0, d1, band, nst)
        loc = np.stack([np.roll(S, kk, 1) for kk in range(-wob, wob + 1)]).max(0)
        prof[sd] = np.percentile(loc, cont, 0) / (np.percentile(S, 99) + 1e-6); maps[sd] = (ts, ds, S)
    P = _smooth(sum(prof.values()) / 4, max(1.0, band / 2))
    if P.max() <= 0: return []
    pk = [j for j in range(1, len(P) - 1) if P[j] >= P[j - 1] and P[j] >= P[j + 1] and P[j] >= rel * P.max() and ds[j] >= 0.06 * sh]
    pk.sort(key=lambda j: -P[j]); pick = []
    for j in pk:
        if all(abs(ds[j] - ds[i]) >= sep * sh for i in pick): pick.append(j)
        if len(pick) >= k: break
    out = []; tt = np.linspace(0, 1, nst); R = max(3, int(0.025 * sh))
    for j0 in sorted(pick):
        cur = {}
        for sd, (ts, dsv, S) in maps.items():
            # v11.83: кайма не одинаковой ширины по сторонам (замечание владельца: три стороны попадают, верх или низ мимо) —
            # у каждой стороны своя глубина: ближайший сильный сплошной пик её собственного профиля в пределах ±side_tol (8 %) от общей
            js = j0; T = int(side_tol * sh); pr = _smooth(prof[sd], max(1.0, band / 2)); a0, a1 = max(1, j0 - T), min(len(pr) - 1, j0 + T + 1)
            loc = [j for j in range(a0, a1) if pr[j] >= pr[j - 1] and pr[j] >= pr[j + 1] and pr[j] >= 0.6 * pr[a0:a1].max()]
            if loc: js = min(loc, key=lambda j: abs(j - j0))
            lo_, hi_ = max(0, js - R), min(len(dsv), js + R + 1)
            off, _ = _viterbi(S[:, lo_:hi_], np.arange(lo_ - js, hi_ - js), mu=0.04)
            off = _smooth(np.median(np.stack([np.roll(off, s2) for s2 in (-2, -1, 0, 1, 2)]), 0), 1.6)
            v = int(ds[js]) + np.interp(tt, ts, off)
            m = float(np.median(v)); w = np.clip(np.minimum(tt, 1 - tt) / 0.08, 0, 1); w = w * w * (3 - 2 * w)
            cur[sd] = [round(float(x), 1) for x in m + (v - m) * w]       # у углов линия идёт к своему среднему (углы рамки прямые)
        out.append({"depth": int(ds[j0]), "depth_pct": round(float(ds[j0]) / sh * 100, 1), "p": round(float(P[j0] / P.max()), 2), "curves": cur})
    return out


# ---------- v11.84: разрезка ковра на материалы — поле и четыре ленты каймы ----------
# После mesh_rectify (края ровные) и field_warp (граница поля — прямые на своей глубине у каждой стороны) ковёр режется на части:
#   field — поле (ровный прямоугольник); top / bot / left / right — ленты каймы. Ленты повёрнуты так, что внешний край ковра сверху,
#   а узор идёт слева направо: в ленте каймы узор повторяется вдоль неё с постоянным шагом — так его и искать.
#   Углы каймы входят в ленты top и bot (они во всю ширину ковра), left и right — только между ними.
# Каймы НЕ растягиваются до одинаковой ширины (это исказило бы узор) — у каждой ленты своя высота.
PARTS = ("field", "top", "bot", "left", "right")


def part_boxes(W, H, med):
    """→ {часть: (x, y, w, h)} в пикселях ковра после field_warp; med — глубина границы поля по сторонам"""
    t, b, l, r = [int(round(med[k])) for k in ("top", "bot", "left", "right")]
    t, b = max(2, min(t, H // 2 - 2)), max(2, min(b, H // 2 - 2)); l, r = max(2, min(l, W // 2 - 2)), max(2, min(r, W // 2 - 2))
    return {"field": (l, t, W - l - r, H - t - b), "top": (0, 0, W, t), "bot": (0, H - b, W, b), "left": (0, t, l, H - t - b), "right": (W - r, t, r, H - t - b)}


_ROT = {"field": None, "top": None, "bot": cv2.ROTATE_180, "left": cv2.ROTATE_90_CLOCKWISE, "right": cv2.ROTATE_90_COUNTERCLOCKWISE}


def cut_parts(mesh_img, fc):
    """mesh_img — ковёр с ровными краями, fc — граница поля (кривые по сторонам, px). → ({часть: картинка}, {часть: (x,y,w,h)}, med)"""
    out, med = field_warp(mesh_img, fc); H, W = out.shape[:2]; B = part_boxes(W, H, med); P = {}
    for k, (x, y, w, h) in B.items():
        c = out[y:y + h, x:x + w]; P[k] = np.ascontiguousarray(c if _ROT[k] is None else cv2.rotate(c, _ROT[k]))
    return P, B, med


def part_to_mesh(part, pts, box):
    """точки части (px картинки части) → точки ковра после field_warp (px)"""
    x, y, w, h = box; out = []
    for px_, py_ in pts:
        if part == "bot": u, v = w - px_, h - py_
        elif part == "left": u, v = py_, h - px_                  # ROTATE_90_CLOCKWISE: (u, v) → (h - v, u)
        elif part == "right": u, v = w - py_, px_                 # ROTATE_90_COUNTERCLOCKWISE: (u, v) → (v, w - u)
        else: u, v = px_, py_
        out.append((x + u, y + v))
    return out


def _lookup(X, Y, pts):
    H, W = X.shape; out = []
    for x, y in pts:
        m = np.float32([[min(max(x, 0), W - 1)]]), np.float32([[min(max(y, 0), H - 1)]])
        out.append((float(cv2.remap(X, m[0], m[1], cv2.INTER_LINEAR)[0, 0]), float(cv2.remap(Y, m[0], m[1], cv2.INTER_LINEAR)[0, 0])))
    return out


def to_photo(part, pts, box, fc, geo, edge, quad, e2d=None):
    """точки части → доли исходного фото. Цепочка: часть → ковёр после выравнивания поля → ковёр с ровными краями (карта field_warp)
    → полотно с запасом (карта coons_warp) → фото (обратная перспектива по 4 углам). geo, edge — из mesh_rectify, quad — углы (доли фото)."""
    W, H = geo["W"], geo["H"]
    p = part_to_mesh(part, pts, box)
    if fc is not None:
        X, Y, _ = field_warp((H, W), fc, maps=True); p = _lookup(X, Y, p)
    X, Y = coons_warp(None, geo, {k: np.asarray(v, float) for k, v in edge.items()}, e2d); p = _lookup(X, Y, p)
    px, py = geo["px"], geo["py"]
    T = cv2.getPerspectiveTransform(np.float32([[px, py], [px + W, py], [px + W, py + H], [px, py + H]]), np.float32(quad))
    q = cv2.perspectiveTransform(np.float32(p).reshape(-1, 1, 2), T).reshape(-1, 2)
    return [[round(float(a), 5), round(float(b), 5)] for a, b in q]


def mesh_boxmap(geo, curves, quad, e2d=None):
    """Доли исходного фото ↔ доли выпрямленного меша: (fwd, back), каждая — рамка [x,y,w,h] → рамка."""
    W, H = int(geo["W"]), int(geo["H"])
    px, py = float(geo["px"]), float(geo["py"])
    X, Y = coons_warp(None, geo, {k: np.asarray(v, float) for k, v in curves.items()}, e2d)
    C = np.float32([[px, py], [px + W, py], [px + W, py + H], [px, py + H]])
    Q = np.float32(quad)
    T_fwd = cv2.getPerspectiveTransform(C, Q)
    T_inv = cv2.getPerspectiveTransform(Q, C)

    def _pts8(b):
        x, y, w, h = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        return [(x, y), (x + w * 0.5, y), (x + w, y), (x + w, y + h * 0.5),
                (x + w, y + h), (x + w * 0.5, y + h), (x, y + h), (x, y + h * 0.5)]

    def _bbox(pts):
        arr = np.asarray(pts, float)
        x0, y0 = np.clip(arr.min(0), 0.0, 1.0)
        x1, y1 = np.clip(arr.max(0), 0.0, 1.0)
        return [round(float(x0), 5), round(float(y0), 5), round(float(max(0.0, x1 - x0)), 5), round(float(max(0.0, y1 - y0)), 5)]

    def back(b):
        """меш [u,v,w,h] → фото [x,y,w,h]"""
        m_pts = [(u * W, v * H) for u, v in _pts8(b)]
        c_pts = _lookup(X, Y, m_pts)
        q_pts = cv2.perspectiveTransform(np.float32(c_pts).reshape(-1, 1, 2), T_fwd).reshape(-1, 2)
        return _bbox(q_pts)

    st = max(4, min(W, H) // 80)
    Xs, Ys = X[::st, ::st], Y[::st, ::st]

    def fwd(b):
        """фото [x,y,w,h] → меш [u,v,w,h]"""
        p_pts = np.float32(_pts8(b)).reshape(-1, 1, 2)
        c_pts = cv2.perspectiveTransform(p_pts, T_inv).reshape(-1, 2)
        out = []
        for cx, cy in c_pts:
            d2 = (Xs - cx) ** 2 + (Ys - cy) ** 2
            iy, ix = np.unravel_index(int(np.argmin(d2)), Xs.shape)
            y_c, x_c = iy * st, ix * st
            y0, y1 = max(0, y_c - st), min(H, y_c + st + 1)
            x0, x1 = max(0, x_c - st), min(W, x_c + st + 1)
            loc = (X[y0:y1, x0:x1] - cx) ** 2 + (Y[y0:y1, x0:x1] - cy) ** 2
            ly, lx = np.unravel_index(int(np.argmin(loc)), loc.shape)
            out.append(((x0 + lx + 0.5) / W, (y0 + ly + 0.5) / H))
        return _bbox(out)

    return fwd, back
