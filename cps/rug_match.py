# rug_match.py — машинные предложения для разметки ковров (v10.23).
#
# 1) find_repeats: человек обвёл один элемент → ищем такие же на этом же фото. Масштаб тот же (одно фото), но повтор
#    может быть повёрнут на 90/180/270° или отражён, а цвета у повторов на коврах часто меняются местами
#    (тот же гёль — то красный на синем, то синий на красном). Поэтому сравниваем две «картинки» сразу:
#    яркость (форма + тон) и карту контуров (только форма — от смены цветов почти не зависит), берём среднее.
# 2) find_scheme: один элемент со схемой уже найден → знаем, сколько пикселей фото приходится на один узел.
#    Тогда схемы других элементов (из студии, 1 px = 1 узел) можно перевести в масштаб фото и искать их контуры.
#    Это грубее: схема — чистый рисунок, фото — шерсть, тени, износ. Даёт кандидатов для проверки человеком.
import math
import cv2, numpy as np

TF = [(a, f) for f in (0, 1) for a in (0, 90, 180, 270)]   # угол, зеркало (по горизонтали — до поворота)


def _tf(t, a, f):
    if f: t = cv2.flip(t, 1)
    if a == 90: t = cv2.rotate(t, cv2.ROTATE_90_CLOCKWISE)
    elif a == 180: t = cv2.rotate(t, cv2.ROTATE_180)
    elif a == 270: t = cv2.rotate(t, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return t


def _maps(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    # контуры по всем трём каналам Lab: смена «красный ↔ синий» при одинаковой яркости тоже даёт контур
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    e = np.zeros(g.shape, np.float32)
    for c in range(3):
        ch = cv2.GaussianBlur(lab[..., c], (0, 0), 1.0)
        e += cv2.magnitude(cv2.Sobel(ch, cv2.CV_32F, 1, 0), cv2.Sobel(ch, cv2.CV_32F, 0, 1))
    e = cv2.GaussianBlur(e, (0, 0), 1.2)
    return g, e


def _nms(c, iou=0.3, cap=200):
    """v12.31: то же, что прежний перебор «каждый с каждым», но сравнение с уже взятыми — разом (numpy): на тысячах мест в 20–50 раз быстрее"""
    c = sorted(c, key=lambda t: -t["score"]); keep = []
    if not c: return keep
    P = np.array([t["px"] for t in c], np.float64)
    KX0 = np.empty(cap); KY0 = np.empty(cap); KX1 = np.empty(cap); KY1 = np.empty(cap); KA = np.empty(cap); n = 0
    for i, a in enumerate(c):
        if n >= cap: break
        x, y, w, h = P[i]
        if n:
            ix = np.minimum(x + w, KX1[:n]) - np.maximum(x, KX0[:n]); iy = np.minimum(y + h, KY1[:n]) - np.maximum(y, KY0[:n])
            inter = np.maximum(0, ix) * np.maximum(0, iy)
            if (inter / np.minimum(w * h, KA[:n]) > iou).any(): continue
        KX0[n], KY0[n], KX1[n], KY1[n], KA[n] = x, y, x + w, y + h, w * h; n += 1
        keep.append(a)
    return keep


def _overlaps(px, boxes, W, H, thr=0.35, nest=3.0):
    """v11.71: рамка в nest раз больше (или меньше) по площади — другой уровень узора (мелкий элемент внутри медальона,
    медальон вокруг мелких): такие не мешают. Раньше мелкий элемент на ковре, где поле покрыто рамками медальонов, не находился нигде."""
    x, y, w, h = px
    for b in boxes:
        bx, by, bw, bh = b[0] * W, b[1] * H, b[2] * W, b[3] * H
        if nest and max(w * h, bw * bh) > nest * max(1e-6, min(w * h, bw * bh)): continue
        inter = max(0, min(x + w, bx + bw) - max(x, bx)) * max(0, min(y + h, by + bh) - max(y, by))
        if inter / min(w * h, bw * bh + 1e-6) > thr: return True
    return False


def _ori(bgr):
    """v11.5: направление линий узора (тензор структуры по Lab в «двойном угле»): не зависит ни от цвета, ни от того,
    светлый узор на тёмном или тёмный на светлом, — повтор с переставленными красками сравнивается по форме."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    Jxx = Jyy = Jxy = 0
    for c in range(3):
        ch = cv2.GaussianBlur(lab[..., c], (0, 0), 1.0); gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0); gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1)
        Jxx = Jxx + gx * gx; Jyy = Jyy + gy * gy; Jxy = Jxy + gx * gy
    Jxx, Jyy, Jxy = [cv2.GaussianBlur(x, (0, 0), 1.5) for x in (Jxx, Jyy, Jxy)]
    m = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) + 1e-6; n = np.sqrt(m)
    return (Jxx - Jyy) / m * n, 2 * Jxy / m * n


def _tf_ori(c, s, ang, fl):
    """поворот/зеркало поля направлений: картинку поворачиваем, а «двойной угол» меняет знак (90°/270° — оба, зеркало — sin)"""
    c, s = _tf(c, ang, fl), _tf(s, ang, fl)
    if ang in (90, 270): c, s = -c, -s
    if fl: s = -s
    return c, s


def find_repeats(img, box, exclude=(), limit=60, min_score=None, boxes=None, loose=False, algo=None):
    """v12.31 / T-144: algo — "hires" (тайловый Hi-Res), "v2" (быстрый с авто-Hi-Res для мелких) или "v1"."""
    chosen = algo or ALGO["repeats"]
    if chosen == "hires":
        return find_repeats_hires(img, box, exclude, limit, min_score, boxes, loose)
    if chosen == "v2":
        return find_repeats_v2(img, box, exclude, limit, min_score, boxes, loose)
    return find_repeats_v1(img, box, exclude, limit, min_score, boxes, loose)


ALGO = {"repeats": "v1"}
DBG = {}
ORI_ALL = False   # уточнять все 8 положений (на пробе: +1 % находок, вдвое дольше) или только найденное грубым проходом


def MM(limit, cands):
    """сколько мест грубого прохода уточнять: все «сильные» (≥ 0,6) + 60, но не меньше 2·limit + 40"""
    return min(len(cands), max(2 * limit + 40, sum(1 for x in cands if x["score"] >= 0.6) + 60))   # rugs.py переключает по замеру /api/open/rep_eval (DATA/rep_algo.json)


def find_repeats_v1(img, box, exclude=(), limit=60, min_score=None, boxes=None, loose=False):
    """img — BGR, box — [x,y,w,h] в долях. → [{box, score, angle, flip, sure}] без пересечений с exclude (уже размеченные).
    boxes — несколько образцов того же элемента (все рамки группы): ищем по каждому, место получает лучший балл —
    так находятся и повторы в других красках. loose — «вижу ещё»: порог ниже, ответ — следующие по сходству места."""
    H0, W0 = img.shape[:2]
    T = [b for b in (boxes or []) if b] or [box]
    if box not in T: T = [box] + T
    T = T[:8]
    bw = float(np.median([b[2] for b in T])) * W0; bh = float(np.median([b[3] for b in T])) * H0
    # шаблон ≈ 56 px по длинной стороне, но фото — не больше 900 px: иначе мелкий элемент (10–20 px) заставляет перебирать
    # фото в полном размере 24 раза, и это минуты. Мелкий шаблон при этом может стать 8–12 px — для поиска хватает.
    s = min(1.0, 56.0 / max(bw, bh), 900.0 / max(H0, W0))
    a = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    H, W = a.shape[:2]
    G, E = _maps(a); C, S = _ori(a); EN = C * C + S * S
    tw, th = max(6, int(round(bw * s))), max(6, int(round(bh * s)))
    cands = []
    for ti, b in enumerate(T):
        x0, y0 = int(round(b[0] * W)), int(round(b[1] * H))
        x0, y0 = max(0, min(W - tw, x0)), max(0, min(H - th, y0))
        tg, te, tc, ts = (M[y0:y0 + th, x0:x0 + tw] for M in (G, E, C, S))
        if tg.shape[0] < 5 or tg.shape[1] < 5: continue
        # v11.74: «вижу ещё» (loose) — шире размеры (элемент исполнен в других пропорциях) и без яркости (см. ниже)
        for sc in ((0.82, 0.92, 1.0, 1.08, 1.2) if loose else (0.92, 1.0, 1.08)):   # повторы бывают разного размера (ручная работа)
            for ang, fl in TF:
                g = _tf(tg, ang, fl); e = _tf(te, ang, fl); c, ss = _tf_ori(tc, ts, ang, fl)
                if sc != 1.0:
                    g, e, c, ss = (cv2.resize(m, None, fx=sc, fy=sc) for m in (g, e, c, ss))
                if g.shape[0] >= H or g.shape[1] >= W: continue
                hh, ww = g.shape[:2]
                num = cv2.matchTemplate(C, c, cv2.TM_CCORR) + cv2.matchTemplate(S, ss, cv2.TM_CCORR)
                en = cv2.boxFilter(EN, -1, (ww, hh), normalize=False, anchor=(0, 0))[:H - hh + 1, :W - ww + 1]
                ro = num / np.sqrt(np.maximum(en, 1e-6) * (float((c * c + ss * ss).sum()) + 1e-6))
                if loose:   # v11.74: только форма (края + направление линий) — тот же элемент в других красках (белый на синем ↔ синий на жёлтом)
                    r = 0.4 * cv2.matchTemplate(E, e, cv2.TM_CCOEFF_NORMED) + 0.6 * ro      # azcm_99: попаданий 39 → 61 из 128, лишних 9 → 48
                else:
                    r = 0.2 * cv2.matchTemplate(G, g, cv2.TM_CCOEFF_NORMED) + 0.35 * cv2.matchTemplate(E, e, cv2.TM_CCOEFF_NORMED) + 0.45 * ro
                # локальные максимумы
                k = max(3, int(min(hh, ww) * 0.5) | 1)
                mx = cv2.dilate(r, np.ones((k, k), np.uint8))
                ys, xs = np.where((r >= mx - 1e-6) & (r > 0.25))
                if len(ys) > 150:                            # мелкие элементы «находятся» везде — берём только лучшие места
                    top = np.argpartition(-r[ys, xs], 150)[:150]; ys, xs = ys[top], xs[top]
                for yy, xx in zip(ys, xs):
                    cands.append({"px": (xx / s, yy / s, ww / s, hh / s), "score": float(r[yy, xx]), "angle": ang, "flip": fl, "tpl": ti})
    if not cands: return []
    cands = sorted(cands, key=lambda t: -t["score"])[:3000]
    cands = _nms(cands)
    ex = list(exclude) + list(T)
    free = [c for c in cands if not _overlaps(c["px"], ex, W0, H0)]
    # порог: образцы находятся с ~1.0; повторы — 0.45–0.85 (в других красках ниже), случайные места — < 0.4.
    scores = [c["score"] for c in free]
    noise = float(np.median(scores[min(len(scores) - 1, 8):])) if len(scores) > 10 else 0.3
    thr = min_score if min_score is not None else max(0.4, noise + 0.1)
    sure_thr = thr
    if loose: thr = max(0.28, noise + 0.03)          # «вижу ещё»: следующие по сходству места (их проверяет человек)
    out = []
    for c in free:
        if c["score"] < thr: break
        _pick_orient(c, T, (G, E, C, S), s, W, H)
        x, y, w, h = c["px"]
        out.append({"box": [round(x / W0, 5), round(y / H0, 5), round(w / W0, 5), round(h / H0, 5)], "score": round(c["score"], 3),
                    "angle": c["angle"], "flip": c["flip"], "above": c["score"] >= sure_thr, "tpl": T[c["tpl"]]})
        if len(out) >= limit: break
    return out


def _score(G, E, C, S, EN, g, e, c, ss, loose):
    """балл сходства шаблона (g, e, c, ss) по всем местам карт G, E, C, S (EN = C² + S²) — та же формула, что в find_repeats_v1"""
    hh, ww = g.shape[:2]; Hh, Ww = G.shape[:2]
    num = cv2.matchTemplate(C, c, cv2.TM_CCORR) + cv2.matchTemplate(S, ss, cv2.TM_CCORR)
    en = cv2.boxFilter(EN, -1, (ww, hh), normalize=False, anchor=(0, 0))[:Hh - hh + 1, :Ww - ww + 1]
    ro = num / np.sqrt(np.maximum(en, 1e-6) * (float((c * c + ss * ss).sum()) + 1e-6))
    if loose: return 0.4 * cv2.matchTemplate(E, e, cv2.TM_CCOEFF_NORMED) + 0.6 * ro
    return 0.2 * cv2.matchTemplate(G, g, cv2.TM_CCOEFF_NORMED) + 0.35 * cv2.matchTemplate(E, e, cv2.TM_CCOEFF_NORMED) + 0.45 * ro


def _tpl(maps, b, W, H, tw, th):
    x0, y0 = int(round(b[0] * W)), int(round(b[1] * H))
    x0, y0 = max(0, min(W - tw, x0)), max(0, min(H - th, y0))
    return tuple(M[y0:y0 + th, x0:x0 + tw] for M in maps)


def _variant(t, ang, fl, sc):
    tg, te, tc, ts = t
    g = _tf(tg, ang, fl); e = _tf(te, ang, fl); c, ss = _tf_ori(tc, ts, ang, fl)
    if sc != 1.0: g, e, c, ss = (cv2.resize(m, None, fx=sc, fy=sc) for m in (g, e, c, ss))
    return g, e, c, ss


def find_repeats_v2(img, box, exclude=(), limit=60, min_score=None, boxes=None, loose=False):
    """v12.31: быстрый поиск повторов — тот же балл, что у v1, но не перебором «всё × всё».
    1) Похожие образцы группы (одинаковые по краскам и форме, балл друг к другу ≥ 0,92) сливаются: у групп с 5–8
       подтверждёнными рамками это обычно 1–3 разных образца вместо 8.
    2) Грубый проход: фото уменьшено так, что шаблон ≈ 28 px, один масштаб (у «вижу ещё» — три), 8 положений.
    3) Уточнение: у каждого кандидата — только своё положение, все образцы и масштабы, в окне вокруг места на полном размере.
    4) Порог шума считается по местам ниже «точных» повторов: у элемента с сотнями повторов (мелкие розетки поля)
       v1 принимал повторы за шум и поднимал порог выше 1 — не находилось ничего; и не больше 200 мест после NMS."""
    H0, W0 = img.shape[:2]
    T = [b for b in (boxes or []) if b] or [box]
    if box not in T: T = [box] + T
    T = T[:8]
    bw = float(np.median([b[2] for b in T])) * W0; bh = float(np.median([b[3] for b in T])) * H0
    s_900 = min(1.0, 56.0 / max(1.0, max(bw, bh)), 900.0 / max(1, max(H0, W0)))
    # T-144: убираем жёсткое сжатие до 900 px для мелких элементов — переключаемся на Hi-Res тайлинг
    if max(H0, W0) > 950 and max(bw, bh) * s_900 < 36.0:
        return find_repeats_hires(img, box, exclude=exclude, limit=limit, min_score=min_score, boxes=boxes, loose=loose)
    s = s_900
    a = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    H, W = a.shape[:2]
    G, E, C, S = _maps(a) + _ori(a); EN = C * C + S * S
    tw, th = max(6, int(round(bw * s))), max(6, int(round(bh * s)))
    if th >= H or tw >= W: return []
    # 1) слить одинаковые образцы
    tp = [(ti, _tpl((G, E, C, S), b, W, H, tw, th)) for ti, b in enumerate(T)]
    tp = [(ti, t) for ti, t in tp if t[0].shape[0] >= 5 and t[0].shape[1] >= 5]
    keep = []
    for ti, t in tp:
        dup = False
        for _, k in keep:
            kEN = k[2] * k[2] + k[3] * k[3]
            for ang, fl in TF:
                v = _variant(t, ang, fl, 1.0)
                if v[0].shape != k[0].shape: continue
                if float(_score(k[0], k[1], k[2], k[3], kEN, *v, loose).max()) >= 0.92: dup = True; break
            if dup: break
        if not dup: keep.append((ti, t))
    if not keep: return []
    # 2) грубый проход
    k = min(1.0, 28.0 / max(tw, th))
    if k < 0.8:
        ac = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        Gc, Ec, Cc, Sc = _maps(ac) + _ori(ac); ENc = Cc * Cc + Sc * Sc
        Hc, Wc = ac.shape[:2]; twc, thc = max(5, int(round(tw * k))), max(5, int(round(th * k)))
        kc = (tw / twc + th / thc) / 2
    else:
        k = 1.0; Gc, Ec, Cc, Sc, ENc, Hc, Wc, twc, thc, kc = G, E, C, S, EN, H, W, tw, th, 1.0
    cands = []
    for ti, _ in keep:
        tc_ = _tpl((Gc, Ec, Cc, Sc), T[ti], Wc, Hc, twc, thc)
        for sc in ((0.86, 1.0, 1.15) if loose else (1.0,)):
            for ang, fl in TF:
                v = _variant(tc_, ang, fl, sc)
                if v[0].shape[0] >= Hc or v[0].shape[1] >= Wc: continue
                r = _score(Gc, Ec, Cc, Sc, ENc, *v, loose)
                hh, ww = v[0].shape[:2]
                kk = max(3, int(min(hh, ww) * 0.5) | 1)
                mx = cv2.dilate(r, np.ones((kk, kk), np.uint8))
                ys, xs = np.where((r >= mx - 1e-6) & (r > 0.2))
                if len(ys) > 400:
                    top = np.argpartition(-r[ys, xs], 400)[:400]; ys, xs = ys[top], xs[top]
                for yy, xx in zip(ys, xs):
                    cands.append({"px": (xx * kc, yy * kc, ww * kc, hh * kc), "score": float(r[yy, xx]), "angle": ang, "flip": fl, "tpl": ti})
    if not cands: return []
    cands = _nms(sorted(cands, key=lambda t: -t["score"])[:6000], cap=1500)
    M = MM(limit, cands)
    # 3) уточнение на полном размере (координаты в пикселях уменьшенного до s фото)
    SC = (0.82, 0.92, 1.0, 1.08, 1.2) if loose else (0.92, 1.0, 1.08)
    var = {}
    out = []
    mg = int(round(kc)) + max(3, int(0.3 * max(tw, th)))
    def local(c, ti, t, ang, fl, sc):
        key = (ti, ang, fl, sc)
        v = var.get(key)
        if v is None: v = var[key] = _variant(t, ang, fl, sc)
        hh, ww = v[0].shape[:2]
        if hh >= H or ww >= W: return None
        cx, cy = c["px"][0] + c["px"][2] / 2, c["px"][1] + c["px"][3] / 2       # центр места грубого прохода ± mg
        X0 = int(max(0, cx - ww / 2 - mg)); Y0 = int(max(0, cy - hh / 2 - mg))
        X1 = int(min(W, cx + ww / 2 + mg + 1)); Y1 = int(min(H, cy + hh / 2 + mg + 1))
        if X1 - X0 < ww or Y1 - Y0 < hh: return None
        r = _score(G[Y0:Y1, X0:X1], E[Y0:Y1, X0:X1], C[Y0:Y1, X0:X1], S[Y0:Y1, X0:X1], EN[Y0:Y1, X0:X1], *v, loose)
        _, mv, _, ml = cv2.minMaxLoc(r)
        return (float(mv), X0 + ml[0], Y0 + ml[1], ww, hh, ti, ang, fl)
    for c in cands[:M]:
        # положение: 8 вариантов на масштабе 1 (грубый проход на мелкой картинке путает почти симметричные), затем масштабы
        best = None
        for ti, t in keep:
            for ang, fl in (TF if ORI_ALL else [(c["angle"], c["flip"])]):
                q = local(c, ti, t, ang, fl, 1.0)
                if q and (best is None or q[0] > best[0]): best = q
        if best is None: continue
        for sc in SC:
            if sc == 1.0: continue
            q = local(c, best[5], dict(keep)[best[5]], best[6], best[7], sc)
            if q and q[0] > best[0]: best = q
        out.append({"px": (best[1] / s, best[2] / s, best[3] / s, best[4] / s), "score": best[0], "angle": best[6], "flip": best[7], "tpl": best[5]})
    if not out: return []
    out = _nms(out, cap=1500)
    ex = list(exclude) + list(T)
    free = [c for c in out if not _overlaps(c["px"], ex, W0, H0)]
    # 4) порог: шум — медиана мест после «точных» повторов (≥ 0,62) и не раньше 8-го (как в v1)
    scores = [c["score"] for c in free]
    k0 = max(8, sum(1 for v in scores if v >= 0.62))
    noise = float(np.median(scores[k0:])) if len(scores) > k0 + 2 else 0.3
    thr = min_score if min_score is not None else max(0.4, noise + 0.1)
    sure_thr = thr
    if loose: thr = max(0.28, noise + 0.03)
    res = []
    for c in free:
        if c["score"] < thr: break
        _pick_orient(c, T, (G, E, C, S), s, W, H)
        x, y, w, h = c["px"]
        res.append({"box": [round(x / W0, 5), round(y / H0, 5), round(w / W0, 5), round(h / H0, 5)], "score": round(c["score"], 3),
                    "angle": c["angle"], "flip": c["flip"], "above": c["score"] >= sure_thr, "tpl": T[c["tpl"]]})
        if len(res) >= limit: break
    return res


def _pick_orient(c, T, maps, s, W, H):
    """v11.15: у почти симметричных элементов (верблюд, гёль) 8 положений шаблона дают почти одинаковый балл, и среди них
    выигрывало случайное — повторы «смотрели» в разные стороны. Перепроверяем 8 положений на найденном месте;
    если «как у образца» (0°, без зеркала) не хуже лучшего более чем на 0.04, берём его (затем 180°, мягче — 0.015)."""
    G, E, C, S = maps
    try:
        b = T[c["tpl"]]; tw0, th0 = None, None
        x, y, w, h = c["px"]; ww, hh = max(6, int(round(w * s))), max(6, int(round(h * s)))
        x0, y0 = int(round(x * s)), int(round(y * s))
        m = 3; X0, Y0 = max(0, x0 - m), max(0, y0 - m); X1, Y1 = min(W, x0 + ww + m), min(H, y0 + hh + m)
        if X1 - X0 < ww or Y1 - Y0 < hh: return
        bx, by = int(round(b[0] * W)), int(round(b[1] * H))
        # шаблон в тех же координатах, что в find_repeats; размер — по исходному положению (0°)
        odd = c["angle"] in (90, 270)
        tw, th = (hh, ww) if odd else (ww, hh)
        bx, by = max(0, min(W - tw, bx)), max(0, min(H - th, by))
        tg, te, tc, ts = (M[by:by + th, bx:bx + tw] for M in (G, E, C, S))
        if tg.shape[0] < 5 or tg.shape[1] < 5: return
        sq = abs(math.log(max(1e-3, tw / th))) < 0.15
        sc = {}
        for ang, fl in TF:
            if (ang in (90, 270)) != odd and not sq: continue
            g = _tf(tg, ang, fl); e = _tf(te, ang, fl); cc, ss = _tf_ori(tc, ts, ang, fl)
            if g.shape[:2] != (hh, ww):
                g, e, cc, ss = (cv2.resize(mm, (ww, hh)) for mm in (g, e, cc, ss))
            Cw, Sw, Gw, Ew = (M[Y0:Y1, X0:X1] for M in (C, S, G, E))
            EN = Cw * Cw + Sw * Sw
            num = cv2.matchTemplate(Cw, cc, cv2.TM_CCORR) + cv2.matchTemplate(Sw, ss, cv2.TM_CCORR)
            en = cv2.boxFilter(EN, -1, (ww, hh), normalize=False, anchor=(0, 0))[:Y1 - Y0 - hh + 1, :X1 - X0 - ww + 1]
            ro = num / np.sqrt(np.maximum(en, 1e-6) * (float((cc * cc + ss * ss).sum()) + 1e-6))
            r = 0.2 * cv2.matchTemplate(Gw, g, cv2.TM_CCOEFF_NORMED) + 0.35 * cv2.matchTemplate(Ew, e, cv2.TM_CCOEFF_NORMED) + 0.45 * ro
            sc[(ang, fl)] = float(r.max())
        if not sc: return
        best = max(sc, key=sc.get); top = sc[best]
        pick = best
        if (0, 0) in sc and sc[(0, 0)] >= top - 0.04: pick = (0, 0)
        elif (180, 0) in sc and sc[(180, 0)] >= top - 0.015: pick = (180, 0)
        if pick != (c["angle"], c["flip"]):
            c["angle"], c["flip"] = pick
            if (pick[0] in (90, 270)) != odd: c["px"] = (x, y, h, w) if sq else c["px"]
    except Exception:
        return


def _extract_hires_templates(img, boxes, s, *, dedup_thr=0.94, loose=False):
    """T-144: Извлечь карты шаблонов (G, E, C, S) для каждого образца на масштабе `s` с отступом без искажений краёв."""
    H0, W0 = img.shape[:2]
    raw_tpls = []
    for ti, b in enumerate(boxes):
        bx, by, bw_n, bh_n = [float(v) for v in b[:4]]
        if bw_n <= 0 or bh_n <= 0:
            continue
        tx0_f = bx * W0 * s
        ty0_f = by * H0 * s
        tw_i = max(6, int(round(bw_n * W0 * s)))
        th_i = max(6, int(round(bh_n * H0 * s)))
        pad_s = 8.0
        ix0 = max(0, int(math.floor((tx0_f - pad_s) / s)))
        iy0 = max(0, int(math.floor((ty0_f - pad_s) / s)))
        ix1 = min(W0, int(math.ceil((tx0_f + tw_i + pad_s) / s)))
        iy1 = min(H0, int(math.ceil((ty0_f + th_i + pad_s) / s)))
        if ix1 - ix0 < 5 or iy1 - iy0 < 5:
            continue
        crop = img[iy0:iy1, ix0:ix1]
        if s < 0.999:
            cw = max(tw_i + 2, int(round((ix1 - ix0) * s)))
            ch = max(th_i + 2, int(round((iy1 - iy0) * s)))
            crop = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA)
        ch_s, cw_s = crop.shape[:2]
        if ch_s < 6 or cw_s < 6:
            continue
        tw_c = min(tw_i, cw_s)
        th_c = min(th_i, ch_s)
        ox0 = max(0, min(cw_s - tw_c, int(round(tx0_f - ix0 * s))))
        oy0 = max(0, min(ch_s - th_c, int(round(ty0_f - iy0 * s))))
        Gm, Em = _maps(crop)
        Cm, Sm = _ori(crop)
        t_maps = tuple(M[oy0:oy0 + th_c, ox0:ox0 + tw_c] for M in (Gm, Em, Cm, Sm))
        if t_maps[0].shape[0] < 5 or t_maps[0].shape[1] < 5:
            continue
        raw_tpls.append((ti, t_maps))

    keep = []
    for ti, t in raw_tpls:
        dup = False
        for _, k in keep:
            kEN = k[2] * k[2] + k[3] * k[3]
            for ang, fl in TF:
                v = _variant(t, ang, fl, 1.0)
                if v[0].shape != k[0].shape:
                    continue
                if float(_score(k[0], k[1], k[2], k[3], kEN, *v, loose).max()) >= dedup_thr:
                    dup = True
                    break
            if dup:
                break
        if not dup:
            keep.append((ti, t))
    return keep


def _score_components(G, E, C, S, EN, g, e, c, ss):
    """Вернуть пару карт сходства `(r_full, r_shape)`: полная (с яркостью) и инвариантная к смене красок (контуры + ориентация)."""
    hh, ww = g.shape[:2]
    Hh, Ww = G.shape[:2]
    num = cv2.matchTemplate(C, c, cv2.TM_CCORR) + cv2.matchTemplate(S, ss, cv2.TM_CCORR)
    en = cv2.boxFilter(EN, -1, (ww, hh), normalize=False, anchor=(0, 0))[:Hh - hh + 1, :Ww - ww + 1]
    ro = num / np.sqrt(np.maximum(en, 1e-6) * (float((c * c + ss * ss).sum()) + 1e-6))
    re = cv2.matchTemplate(E, e, cv2.TM_CCOEFF_NORMED)
    rg = cv2.matchTemplate(G, g, cv2.TM_CCOEFF_NORMED)
    r_shape = 0.40 * re + 0.60 * ro
    r_full = 0.20 * rg + 0.35 * re + 0.45 * ro
    return r_full, r_shape


def refine_box_local(
    img,
    tpl_list,
    cand_box,
    *,
    s=None,
    angles_flips=TF,
    scales=(0.92, 1.0, 1.08),
    margin_frac=0.22,
    loose=False,
):
    """T-144: Локальное уточнение рамки `cand_box` [x,y,w,h] по набору шаблонов `tpl_list` в окне на полном масштабе `s`.
    Возвращает dict `{box, score, shape_score, angle, flip, tpl}` или None."""
    if not tpl_list or img is None or img.size == 0:
        return None
    H0, W0 = img.shape[:2]
    cx, cy, cw, ch = [float(v) for v in cand_box[:4]]
    if cw <= 0 or ch <= 0:
        return None
    if s is None:
        s = min(1.0, 56.0 / max(1.0, max(cw * W0, ch * H0)))
    max_tw = max(t[0].shape[1] for _, t in tpl_list)
    max_th = max(t[0].shape[0] for _, t in tpl_list)
    mg_s = max(6.0, margin_frac * max(max_tw, max_th) * max(scales))
    bx_s = cx * W0 * s
    by_s = cy * H0 * s
    bw_s = cw * W0 * s
    bh_s = ch * H0 * s
    ux0 = max(0.0, bx_s - mg_s)
    uy0 = max(0.0, by_s - mg_s)
    ux1 = min(W0 * s, bx_s + bw_s + mg_s)
    uy1 = min(H0 * s, by_s + bh_s + mg_s)
    ix0 = max(0, int(math.floor(ux0 / s)))
    iy0 = max(0, int(math.floor(uy0 / s)))
    ix1 = min(W0, int(math.ceil(ux1 / s)))
    iy1 = min(H0, int(math.ceil(uy1 / s)))
    if ix1 - ix0 < 6 or iy1 - iy0 < 6:
        return None
    win = img[iy0:iy1, ix0:ix1]
    if s < 0.999:
        ww_s = max(6, int(round((ix1 - ix0) * s)))
        hh_s = max(6, int(round((iy1 - iy0) * s)))
        win = cv2.resize(win, (ww_s, hh_s), interpolation=cv2.INTER_AREA)
    H_w, W_w = win.shape[:2]
    G, E = _maps(win)
    C, S = _ori(win)
    EN = C * C + S * S

    best = None
    best_tpl_idx = tpl_list[0][0]
    best_tpl = tpl_list[0][1]
    for ti, t in tpl_list:
        for ang, fl in angles_flips:
            v = _variant(t, ang, fl, 1.0)
            hh, ww = v[0].shape[:2]
            if hh >= H_w or ww >= W_w or hh < 4 or ww < 4:
                continue
            r_full, r_shape = _score_components(G, E, C, S, EN, *v)
            r = r_shape if loose else np.maximum(r_full, 0.92 * r_shape)
            _, mv, _, ml = cv2.minMaxLoc(r)
            sh_val = float(r_shape[ml[1], ml[0]])
            if best is None or float(mv) > best[0]:
                best = (float(mv), sh_val, ml[0], ml[1], ww, hh, ti, ang, fl)
                best_tpl_idx = ti
                best_tpl = t

    if best is None:
        return None

    for sc in scales:
        if abs(sc - 1.0) < 1e-4:
            continue
        v = _variant(best_tpl, best[7], best[8], sc)
        hh, ww = v[0].shape[:2]
        if hh >= H_w or ww >= W_w or hh < 4 or ww < 4:
            continue
        r_full, r_shape = _score_components(G, E, C, S, EN, *v)
        r = r_shape if loose else np.maximum(r_full, 0.92 * r_shape)
        _, mv, _, ml = cv2.minMaxLoc(r)
        sh_val = float(r_shape[ml[1], ml[0]])
        if float(mv) > best[0]:
            best = (float(mv), sh_val, ml[0], ml[1], ww, hh, best_tpl_idx, best[7], best[8])

    px_x = ix0 + best[2] / s
    px_y = iy0 + best[3] / s
    px_w = best[4] / s
    px_h = best[5] / s
    return {
        "box": [round(px_x / W0, 5), round(px_y / H0, 5), round(px_w / W0, 5), round(px_h / H0, 5)],
        "score": round(best[0], 4),
        "shape_score": round(best[1], 4),
        "angle": int(best[7]),
        "flip": int(best[8]),
        "tpl_idx": int(best[6]),
    }


def _tile_coords(total_len, tile_sz, overlap):
    """Сформировать перекрывающиеся интервалы [start, end) с полным покрытием `[0, total_len)`."""
    if total_len <= tile_sz:
        return [(0, total_len)]
    stride = max(64, tile_sz - overlap)
    starts = list(range(0, max(1, total_len - tile_sz + 1), stride))
    last = max(0, total_len - tile_sz)
    if not starts or starts[-1] < last:
        starts.append(last)
    return [(st, min(total_len, st + tile_sz)) for st in starts]


def find_repeats_hires(
    img,
    box,
    exclude=(),
    limit=60,
    min_score=None,
    boxes=None,
    loose=False,
    tile_px=768,
    max_templates=12,
    max_work_side=3200,
    region=None,
):
    """T-144: Hi-Res тайловый поиск повторов без сжатия всего ковра до 900 px.
    Сохраняет мелкие элементы в нативном разрешении (до ~56 px шаблон / 1:1 для мелких),
    обрабатывает перекрывающиеся тайлы, учитывает смену цветов (r_shape) и возвращает [{box, score, shape_score, angle, flip, above, tpl, source}]."""
    if img is None or img.size == 0:
        return []
    H0, W0 = img.shape[:2]
    T = [b for b in (boxes or []) if isinstance(b, (list, tuple)) and len(b) >= 4] or [box]
    if box and box not in T:
        T = [box] + T
    T = T[:max(1, int(max_templates))]

    bw = float(np.median([b[2] for b in T])) * W0
    bh = float(np.median([b[3] for b in T])) * H0
    if bw < 2 or bh < 2:
        return []

    s = min(1.0, 56.0 / max(1.0, max(bw, bh)))
    if max(H0, W0) * s > float(max_work_side):
        s = min(s, float(max_work_side) / max(1, max(H0, W0)))

    W_s = max(16, int(round(W0 * s)))
    H_s = max(16, int(round(H0 * s)))
    keep = _extract_hires_templates(img, T, s, dedup_thr=0.94, loose=loose)
    if not keep:
        return []

    max_tw = max(t[0].shape[1] for _, t in keep)
    max_th = max(t[0].shape[0] for _, t in keep)
    if max_tw >= W_s or max_th >= H_s:
        return []

    max_tpl_sc = int(math.ceil(max(max_tw, max_th) * (1.20 if loose else 1.08)))
    overlap = max(64, max_tpl_sc + 16)
    eff_tile = max(int(tile_px), overlap * 2 + 64)

    xs_tiles = _tile_coords(W_s, eff_tile, overlap)
    ys_tiles = _tile_coords(H_s, eff_tile, overlap)

    # Optional region ROI filter [rx, ry, rw, rh]
    reg_s = None
    if region and len(region) == 4:
        reg_s = (region[0] * W_s, region[1] * H_s, (region[0] + region[2]) * W_s, (region[1] + region[3]) * H_s)

    raw_cands = []
    use_coarse = max(max_tw, max_th) > 38
    SC_REFINE = (0.84, 0.92, 1.0, 1.08, 1.18) if loose else (0.92, 1.0, 1.08)
    var_cache = {}
    tpl_dict = dict(keep)

    for ty0, ty1 in ys_tiles:
        if reg_s and (ty1 < reg_s[1] or ty0 > reg_s[3]):
            continue
        for tx0, tx1 in xs_tiles:
            if reg_s and (tx1 < reg_s[0] or tx0 > reg_s[2]):
                continue
            ix0 = max(0, int(math.floor(tx0 / s)))
            iy0 = max(0, int(math.floor(ty0 / s)))
            ix1 = min(W0, int(math.ceil(tx1 / s)))
            iy1 = min(H0, int(math.ceil(ty1 / s)))
            if ix1 - ix0 < 8 or iy1 - iy0 < 8:
                continue
            tile_bgr = img[iy0:iy1, ix0:ix1]
            tw_s = max(8, tx1 - tx0)
            th_s = max(8, ty1 - ty0)
            if s < 0.999:
                tile_s = cv2.resize(tile_bgr, (tw_s, th_s), interpolation=cv2.INTER_AREA)
            else:
                tile_s = tile_bgr
            Ht, Wt = tile_s.shape[:2]
            Gt, Et = _maps(tile_s)
            Ct, St = _ori(tile_s)
            ENt = Ct * Ct + St * St

            tile_cands = []
            if use_coarse:
                kc = min(1.0, 28.0 / max(max_tw, max_th))
                ac = cv2.resize(tile_s, None, fx=kc, fy=kc, interpolation=cv2.INTER_AREA)
                Gc, Ec = _maps(ac)
                Cc, Sc = _ori(ac)
                ENc = Cc * Cc + Sc * Sc
                Hc, Wc = ac.shape[:2]
                inv_k = 1.0 / kc
                for ti, t in keep:
                    th_i, tw_i = t[0].shape[:2]
                    twc, thc = max(5, int(round(tw_i * kc))), max(5, int(round(th_i * kc)))
                    tc = tuple(cv2.resize(M, (twc, thc), interpolation=cv2.INTER_AREA) for M in t)
                    for sc in ((0.86, 1.0, 1.15) if loose else (1.0,)):
                        for ang, fl in TF:
                            v = _variant(tc, ang, fl, sc)
                            hh, ww = v[0].shape[:2]
                            if hh >= Hc or ww >= Wc or hh < 4 or ww < 4:
                                continue
                            r_full, r_shape = _score_components(Gc, Ec, Cc, Sc, ENc, *v)
                            r = r_shape if loose else np.maximum(r_full, 0.90 * r_shape)
                            kk = max(3, int(min(hh, ww) * 0.5) | 1)
                            mx = cv2.dilate(r, np.ones((kk, kk), np.uint8))
                            ys, xs = np.where((r >= mx - 1e-6) & (r > 0.22))
                            if len(ys) > 250:
                                top = np.argpartition(-r[ys, xs], 250)[:250]
                                ys, xs = ys[top], xs[top]
                            for yy, xx in zip(ys, xs):
                                tile_cands.append({
                                    "px": (xx * inv_k, yy * inv_k, ww * inv_k, hh * inv_k),
                                    "score": float(r[yy, xx]),
                                    "angle": ang,
                                    "flip": fl,
                                    "tpl": ti,
                                })
                tile_cands = _nms(sorted(tile_cands, key=lambda d: -d["score"])[:2000], cap=220)
                mg = int(round(inv_k)) + max(3, int(0.28 * max(max_tw, max_th)))
                for c in tile_cands:
                    best = None
                    cx_c = c["px"][0] + c["px"][2] / 2.0
                    cy_c = c["px"][1] + c["px"][3] / 2.0
                    for ti, t in keep:
                        key = (ti, c["angle"], c["flip"], 1.0)
                        v = var_cache.get(key)
                        if v is None:
                            v = var_cache[key] = _variant(t, c["angle"], c["flip"], 1.0)
                        hh, ww = v[0].shape[:2]
                        if hh >= Ht or ww >= Wt:
                            continue
                        X0 = max(0, int(cx_c - ww / 2.0 - mg))
                        Y0 = max(0, int(cy_c - hh / 2.0 - mg))
                        X1 = min(Wt, int(cx_c + ww / 2.0 + mg + 1))
                        Y1 = min(Ht, int(cy_c + hh / 2.0 + mg + 1))
                        if X1 - X0 < ww or Y1 - Y0 < hh:
                            continue
                        rf, rs = _score_components(Gt[Y0:Y1, X0:X1], Et[Y0:Y1, X0:X1], Ct[Y0:Y1, X0:X1], St[Y0:Y1, X0:X1], ENt[Y0:Y1, X0:X1], *v)
                        rr = rs if loose else np.maximum(rf, 0.90 * rs)
                        _, mv, _, ml = cv2.minMaxLoc(rr)
                        shv = float(rs[ml[1], ml[0]])
                        if best is None or float(mv) > best[0]:
                            best = (float(mv), shv, X0 + ml[0], Y0 + ml[1], ww, hh, ti, c["angle"], c["flip"])
                    if best is None:
                        continue
                    t_pick = tpl_dict[best[6]]
                    for sc in SC_REFINE:
                        if abs(sc - 1.0) < 1e-4:
                            continue
                        key = (best[6], best[7], best[8], sc)
                        v = var_cache.get(key)
                        if v is None:
                            v = var_cache[key] = _variant(t_pick, best[7], best[8], sc)
                        hh, ww = v[0].shape[:2]
                        if hh >= Ht or ww >= Wt or hh < 4 or ww < 4:
                            continue
                        X0 = max(0, int(cx_c - ww / 2.0 - mg))
                        Y0 = max(0, int(cy_c - hh / 2.0 - mg))
                        X1 = min(Wt, int(cx_c + ww / 2.0 + mg + 1))
                        Y1 = min(Ht, int(cy_c + hh / 2.0 + mg + 1))
                        if X1 - X0 < ww or Y1 - Y0 < hh:
                            continue
                        rf, rs = _score_components(Gt[Y0:Y1, X0:X1], Et[Y0:Y1, X0:X1], Ct[Y0:Y1, X0:X1], St[Y0:Y1, X0:X1], ENt[Y0:Y1, X0:X1], *v)
                        rr = rs if loose else np.maximum(rf, 0.90 * rs)
                        _, mv, _, ml = cv2.minMaxLoc(rr)
                        shv = float(rs[ml[1], ml[0]])
                        if float(mv) > best[0]:
                            best = (float(mv), shv, X0 + ml[0], Y0 + ml[1], ww, hh, best[6], best[7], best[8])
                    raw_cands.append({
                        "px": (ix0 + best[2] / s, iy0 + best[3] / s, best[4] / s, best[5] / s),
                        "score": best[0],
                        "shape_score": best[1],
                        "angle": best[7],
                        "flip": best[8],
                        "tpl": best[6],
                    })
            else:
                # Direct Hi-Res matching (small elements <= 38 px) — zero coarse blur
                for ti, t in keep:
                    for ang, fl in TF:
                        key = (ti, ang, fl, 1.0)
                        v = var_cache.get(key)
                        if v is None:
                            v = var_cache[key] = _variant(t, ang, fl, 1.0)
                        hh, ww = v[0].shape[:2]
                        if hh >= Ht or ww >= Wt or hh < 4 or ww < 4:
                            continue
                        rf, rs = _score_components(Gt, Et, Ct, St, ENt, *v)
                        r = rs if loose else np.maximum(rf, 0.90 * rs)
                        kk = max(3, int(min(hh, ww) * 0.5) | 1)
                        mx = cv2.dilate(r, np.ones((kk, kk), np.uint8))
                        ys, xs = np.where((r >= mx - 1e-6) & (r > 0.25))
                        if len(ys) > 200:
                            top = np.argpartition(-r[ys, xs], 200)[:200]
                            ys, xs = ys[top], xs[top]
                        for yy, xx in zip(ys, xs):
                            tile_cands.append({
                                "px": (xx, yy, ww, hh),
                                "score": float(r[yy, xx]),
                                "shape_score": float(rs[yy, xx]),
                                "angle": ang,
                                "flip": fl,
                                "tpl": ti,
                            })
                tile_cands = _nms(sorted(tile_cands, key=lambda d: -d["score"])[:1500], cap=160)
                mg = max(4, int(0.25 * max(max_tw, max_th)))
                for c in tile_cands:
                    best_sc = (c["score"], c["shape_score"], c["px"][0], c["px"][1], c["px"][2], c["px"][3])
                    if c["score"] >= 0.34:
                        cx_c = c["px"][0] + c["px"][2] / 2.0
                        cy_c = c["px"][1] + c["px"][3] / 2.0
                        t_pick = tpl_dict[c["tpl"]]
                        for sc in SC_REFINE:
                            if abs(sc - 1.0) < 1e-4:
                                continue
                            key = (c["tpl"], c["angle"], c["flip"], sc)
                            v = var_cache.get(key)
                            if v is None:
                                v = var_cache[key] = _variant(t_pick, c["angle"], c["flip"], sc)
                            hh, ww = v[0].shape[:2]
                            if hh >= Ht or ww >= Wt or hh < 4 or ww < 4:
                                continue
                            X0 = max(0, int(cx_c - ww / 2.0 - mg))
                            Y0 = max(0, int(cy_c - hh / 2.0 - mg))
                            X1 = min(Wt, int(cx_c + ww / 2.0 + mg + 1))
                            Y1 = min(Ht, int(cy_c + hh / 2.0 + mg + 1))
                            if X1 - X0 < ww or Y1 - Y0 < hh:
                                continue
                            rf, rs = _score_components(Gt[Y0:Y1, X0:X1], Et[Y0:Y1, X0:X1], Ct[Y0:Y1, X0:X1], St[Y0:Y1, X0:X1], ENt[Y0:Y1, X0:X1], *v)
                            rr = rs if loose else np.maximum(rf, 0.90 * rs)
                            _, mv, _, ml = cv2.minMaxLoc(rr)
                            if float(mv) > best_sc[0]:
                                best_sc = (float(mv), float(rs[ml[1], ml[0]]), X0 + ml[0], Y0 + ml[1], ww, hh)
                    raw_cands.append({
                        "px": (ix0 + best_sc[2] / s, iy0 + best_sc[3] / s, best_sc[4] / s, best_sc[5] / s),
                        "score": best_sc[0],
                        "shape_score": best_sc[1],
                        "angle": c["angle"],
                        "flip": c["flip"],
                        "tpl": c["tpl"],
                    })

    if not raw_cands:
        return []
    raw_cands = _nms(sorted(raw_cands, key=lambda d: -d["score"])[:6000], iou=0.35, cap=1500)
    ex = list(exclude) + list(T)
    free = [c for c in raw_cands if not _overlaps(c["px"], ex, W0, H0)]
    if not free:
        return []

    scores = [c["score"] for c in free]
    k0 = max(8, sum(1 for v in scores if v >= 0.62))
    noise = float(np.median(scores[k0:])) if len(scores) > k0 + 2 else 0.30
    thr = min_score if min_score is not None else max(0.36, noise + 0.08)
    sure_thr = max(thr, 0.55)
    if loose:
        thr = min_score if min_score is not None else max(0.28, noise + 0.03)

    res = []
    for c in free:
        if c["score"] < thr:
            break
        x, y, w, h = c["px"]
        box_norm = [round(x / W0, 5), round(y / H0, 5), round(w / W0, 5), round(h / H0, 5)]
        ang, fl = c["angle"], c["flip"]
        if (ang, fl) != (0, 0):
            loc0 = refine_box_local(
                img,
                [(c["tpl"], dict(keep)[c["tpl"]])],
                box_norm,
                s=s,
                angles_flips=[(0, 0)],
                scales=(1.0,),
                margin_frac=0.10,
                loose=loose,
            )
            if loc0 and loc0["score"] >= float(c["score"]) - 0.035:
                ang, fl = 0, 0
        res.append({
            "box": box_norm,
            "score": round(float(c["score"]), 4),
            "shape_score": round(float(c.get("shape_score") or c["score"]), 4),
            "angle": ang,
            "flip": fl,
            "above": c["score"] >= sure_thr,
            "tpl": T[c["tpl"]],
            "source": "hires_cv",
            "scale_s": round(s, 4),
        })
        if len(res) >= limit:
            break
    return res


def _scheme_edges(png):
    """схема студии (1 px = 1 узел, фон прозрачный/белый) → карта «узор / фон» (0..1)."""
    if png.ndim == 3 and png.shape[2] == 4:
        m = (png[..., 3] > 0).astype(np.float32)
        col = png[..., :3]
        # несколько цветов узора: границы между цветами тоже контуры
        lab = cv2.cvtColor(col, cv2.COLOR_BGR2LAB).astype(np.float32) * m[..., None]
        return m, lab
    g = cv2.cvtColor(png, cv2.COLOR_BGR2GRAY) if png.ndim == 3 else png
    m = (g < 200).astype(np.float32)
    return m, cv2.cvtColor(png if png.ndim == 3 else cv2.cvtColor(png, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2LAB).astype(np.float32)


def find_scheme(img, png, kx, ky, exclude=(), limit=12, region=None):
    """Ищем на фото элемент по схеме студии. kx, ky — пикселей фото на узел (известно по уже найденному элементу со схемой)."""
    H0, W0 = img.shape[:2]
    kh, kw = png.shape[:2]
    pw, ph = kw * kx, kh * ky                         # ожидаемый размер элемента на фото, px
    if pw < 8 or ph < 8 or pw > W0 or ph > H0: return []
    s = min(1.0, 64.0 / max(pw, ph), 900.0 / max(H0, W0))
    a = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    _, E = _maps(a)
    m, lab = _scheme_edges(png)
    tw, th = max(6, int(round(pw * s))), max(6, int(round(ph * s)))
    # контуры схемы: границы маски + границы между цветами, в масштабе фото
    lab = cv2.resize(lab, (tw, th), interpolation=cv2.INTER_NEAREST)
    te = np.zeros((th, tw), np.float32)
    for c in range(3):
        ch = cv2.GaussianBlur(lab[..., c], (0, 0), 1.0)
        te += cv2.magnitude(cv2.Sobel(ch, cv2.CV_32F, 1, 0), cv2.Sobel(ch, cv2.CV_32F, 0, 1))
    te = cv2.GaussianBlur(te, (0, 0), 1.2)
    if region:
        rx0, ry0 = int(region[0] * E.shape[1]), int(region[1] * E.shape[0])
        rx1, ry1 = int((region[0] + region[2]) * E.shape[1]), int((region[1] + region[3]) * E.shape[0])
    else: rx0, ry0, rx1, ry1 = 0, 0, E.shape[1], E.shape[0]
    Er = E[ry0:ry1, rx0:rx1]
    cands = []
    for sc in (0.9, 1.0, 1.1):
        for ang, fl in TF:
            t = _tf(te, ang, fl)
            if sc != 1.0: t = cv2.resize(t, None, fx=sc, fy=sc)
            if t.shape[0] >= Er.shape[0] or t.shape[1] >= Er.shape[1] or t.std() < 1e-3: continue
            r = cv2.matchTemplate(Er, t, cv2.TM_CCOEFF_NORMED)
            hh, ww = t.shape[:2]; k = max(3, int(min(hh, ww) * 0.5) | 1)
            mx = cv2.dilate(r, np.ones((k, k), np.uint8))
            ys, xs = np.where((r >= mx - 1e-6) & (r > 0.2))
            for yy, xx in zip(ys, xs):
                cands.append({"px": ((xx + rx0) / s, (yy + ry0) / s, ww / s, hh / s), "score": float(r[yy, xx]), "angle": ang, "flip": fl})
    if not cands: return []
    cands = _nms(cands)
    scores = [c["score"] for c in cands]
    thr = max(0.3, float(np.percentile(scores, 90)) if len(scores) > 10 else 0.3)
    out = []
    for c in cands:
        if c["score"] < thr: break
        if _overlaps(c["px"], exclude, W0, H0): continue
        x, y, w, h = c["px"]
        out.append({"box": [round(x / W0, 5), round(y / H0, 5), round(w / W0, 5), round(h / H0, 5)], "score": round(c["score"], 3),
                    "angle": c["angle"], "flip": c["flip"]})
        if len(out) >= limit: break
    return out


def find_carpets(img):
    """Сколько ковров на фото (развороты книг: два ковра на двух страницах, или фото + фото). → [[x,y,w,h] в долях]."""
    H0, W0 = img.shape[:2]; s = 600 / max(H0, W0)
    a = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
    h, w = a.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(a, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    # «текстурность»: у ковра много мелких деталей, у бумаги, полей и стола — почти нет
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    det = cv2.GaussianBlur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 2.5)), (0, 0), 4)
    m = max(4, int(min(h, w) * 0.02))
    edge = np.concatenate([lab[:m].reshape(-1, 3), lab[-m:].reshape(-1, 3), lab[:, :m].reshape(-1, 3), lab[:, -m:].reshape(-1, 3)])
    bg = np.median(edge, 0); d = np.linalg.norm(lab - bg, axis=2)
    fg = ((det > max(3.0, np.percentile(det, 30))) & (d > 12)) | (det > np.percentile(det, 60))
    fg = fg.astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    # строки/столбцы почти без ковра — разрез между страницами/фото
    rows = fg.mean(1); cols = fg.mean(0)
    def runs(p, thr):
        out, st = [], None
        for i, v in enumerate(p):
            if v >= thr and st is None: st = i
            if v < thr and st is not None: out.append((st, i)); st = None
        if st is not None: out.append((st, len(p)))
        return out
    best = None
    for axis, prof, L in (("y", rows, h), ("x", cols, w)):
        rs = [r for r in runs(prof, 0.25) if r[1] - r[0] > L * 0.15]
        if len(rs) >= 2 and (best is None or len(rs) > len(best[1])): best = (axis, rs)
    parts = []
    if best:
        axis, rs = best
        for a0, a1 in rs:
            sub = fg[a0:a1, :] if axis == "y" else fg[:, a0:a1]
            pr = sub.mean(0) if axis == "y" else sub.mean(1)
            on = np.where(pr > 0.25)[0]
            if len(on) < 10: continue
            b0, b1 = on[0], on[-1] + 1
            if axis == "y": parts.append([b0 / w, a0 / h, (b1 - b0) / w, (a1 - a0) / h])
            else: parts.append([a0 / w, b0 / h, (a1 - a0) / w, (b1 - b0) / h])
    if len(parts) < 2: return []
    return [[round(v, 4) for v in p] for p in parts]


def align(a, b):
    """Совместить два фото одного ковра (двойники из разных источников): SIFT-точки + гомография (RANSAC).
    → (H 3×3 в долях: точка (x,y) фото a → фото b, число совпавших точек) или (None, n)."""
    def prep(x):
        s = min(1.0, 1200.0 / max(x.shape[:2]))
        g = cv2.cvtColor(cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else x, cv2.COLOR_BGR2GRAY)
        return cv2.createCLAHE(2.0, (8, 8)).apply(g)
    ga, gb = prep(a), prep(b)
    sift = cv2.SIFT_create(nfeatures=6000)
    ka, da = sift.detectAndCompute(ga, None); kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10: return None, 0
    def root(d): d = d / (d.sum(1, keepdims=True) + 1e-7); return np.sqrt(d).astype(np.float32)
    m = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64)).knnMatch(root(da), root(db), k=2)
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < 12: return None, len(good)
    pa = np.float32([ka[g.queryIdx].pt for g in good]) / [ga.shape[1], ga.shape[0]]
    pb = np.float32([kb[g.trainIdx].pt for g in good]) / [gb.shape[1], gb.shape[0]]
    return _spread_homography(pa, pb)


def cover_iou(H):
    """v11.79: насколько совмещение накладывает фото a на фото b целиком (оба — выпрямленные ковры): углы кадра a через H,
    пересечение с кадром b / объединение. Один и тот же ковёр — ≈0,9; разные ковры с общими мотивами каймы — 0
    (проба 15.11 на 107 парах выпрямленных: настоящий двойник 0,94, у остальных 106 — 0, даже при 289 «совпавших» точках)."""
    if H is None: return 0.0
    sq = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    try: c = cv2.perspectiveTransform(sq.reshape(-1, 1, 2), np.float64(H)).reshape(-1, 2).astype(np.float32)
    except cv2.error: return 0.0
    if not np.isfinite(c).all() or not cv2.isContourConvex(c.reshape(-1, 1, 2)): return 0.0
    a = abs(cv2.contourArea(c))
    if a <= 0: return 0.0
    inter, _ = cv2.intersectConvexConvex(sq, c)
    return float(inter / (1.0 + a - inter))


def quad_iou(H, qa=None, qb=None):
    """v11.86: насколько ковёр фото a ложится на ковёр фото b после совмещения H (доли a → доли b).
    qa, qb — 4 угла ковра в долях фото (если известны), иначе берётся весь кадр. 1 — совпали целиком, 0 — нет."""
    if H is None: return 0.0
    sq = [[0, 0], [1, 0], [1, 1], [0, 1]]
    A = np.float32(qa if qa and len(qa) == 4 else sq); B = np.float32(qb if qb and len(qb) == 4 else sq)
    try: c = cv2.perspectiveTransform(A.reshape(-1, 1, 2), np.float64(H)).reshape(-1, 2).astype(np.float32)
    except cv2.error: return 0.0
    if not np.isfinite(c).all() or not cv2.isContourConvex(c.reshape(-1, 1, 2)) or not cv2.isContourConvex(B.reshape(-1, 1, 2)): return 0.0
    a, b = abs(cv2.contourArea(c)), abs(cv2.contourArea(B))
    if a <= 0 or b <= 0: return 0.0
    inter, _ = cv2.intersectConvexConvex(B, c)
    return float(inter / (a + b - inter + 1e-9))


def _hull_area(p):
    """площадь выпуклой оболочки точек (координаты в долях фото)"""
    if len(p) < 3: return 0.0
    return float(cv2.contourArea(cv2.convexHull(np.float32(p).reshape(-1, 1, 2))))


def _spread_ok(p, g=6):
    """точки разбросаны по кадру: заняты (≥2 точки) хотя бы 3 ряда и 3 столбца сетки 6×6 — полоса шкалы или линейки так не может"""
    if len(p) < 12: return False
    c = np.clip((np.float32(p) * g).astype(int), 0, g - 1)
    cnt = np.zeros((g, g), int); np.add.at(cnt, (c[:, 1], c[:, 0]), 1)
    occ = cnt >= 2
    return int(occ.any(1).sum()) >= 3 and int(occ.any(0).sum()) >= 3 and int(occ.sum()) >= 6


def _spread_homography(pa, pb, thr=0.01, min_area=0.12, tries=4):
    """v11.18: RANSAC находит самое большое согласованное скопление точек. На музейных фото (MET «wb-…», DT…) это часто
    цветовая шкала и линейка внизу кадра — одинаковые на фото РАЗНЫХ ковров, и сотни «совпавших точек» склеивали
    разные ковры. Скопление засчитывается, только если точки покрывают заметную часть хотя бы одного фото
    (у фрагмента-крупного плана — почти весь кадр крупного плана); иначе его точки выбрасываются и ищется следующее."""
    pa, pb = np.float32(pa), np.float32(pb)
    for _ in range(tries):
        if len(pa) < 12: return None, 0
        H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, thr)
        if H is None or inl is None: return None, 0
        m = inl.ravel().astype(bool); n = int(m.sum())
        if n < 12: return None, n
        if _spread_ok(pa[m]) or _spread_ok(pb[m]): return H, n
        pa, pb = pa[~m], pb[~m]                      # шкала / линейка / подпись — убираем и смотрим, что совпадает кроме неё
    return None, 0


def map_box(H, box):
    """рамка [x,y,w,h] в долях фото a → рамка на фото b (охватывающий прямоугольник) + поворот фото b относительно a (0/90/180/270)."""
    x, y, w, h = box
    pts = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    v = q[1] - q[0]; ang = int(round(np.degrees(np.arctan2(v[1], v[0])) / 90.0)) * 90 % 360
    x0, y0 = max(0.0, float(x0)), max(0.0, float(y0)); x1, y1 = min(1.0, float(x1)), min(1.0, float(y1))
    if x1 - x0 < 0.003 or y1 - y0 < 0.003: return None, 0
    return [round(x0, 5), round(y0, 5), round(x1 - x0, 5), round(y1 - y0, 5)], ang


# ---------------------------------------------------------------- v11.7: все ожидаемые элементы сразу, масштаб неизвестен
def _scheme_tpl(png, tw, th):
    """схема (1 px = 1 узел) → карты контуров и направлений линий размером tw×th (как у фото)"""
    if png.ndim == 2: png = cv2.cvtColor(png, cv2.COLOR_GRAY2BGRA)
    if png.shape[2] == 3:
        bg = np.median(np.concatenate([png[0], png[-1], png[:, 0], png[:, -1]]), 0)
        al = (np.abs(png.astype(np.int16) - bg).sum(-1) > 30).astype(np.uint8) * 255
        png = np.dstack([png, al])
    big = cv2.resize(png, (tw, th), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    al = big[..., 3:4] / 255.0
    rgb = np.clip(big[..., :3] * al + 128 * (1 - al), 0, 255).astype(np.uint8)
    rgb = cv2.GaussianBlur(rgb, (0, 0), max(0.6, 0.35 * tw / max(1, png.shape[1])))
    _, E = _maps(rgb); C, S = _ori(rgb)
    # прозрачность — тоже граница (силуэт элемента на фоне ковра)
    a = cv2.GaussianBlur(al[..., 0] * 100, (0, 0), 1.0)
    E = E + cv2.GaussianBlur(cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)), (0, 0), 1.2)
    return E, C, S


def _score_maps(PE, PC, PS, PEN, E, C, S):
    """карта сходства: контуры (TM_CCOEFF_NORMED) + направления линий (нормированная корреляция поля направлений)"""
    hh, ww = E.shape
    if E.std() < 1e-3: return None
    re_ = cv2.matchTemplate(PE, E, cv2.TM_CCOEFF_NORMED)
    num = cv2.matchTemplate(PC, C, cv2.TM_CCORR) + cv2.matchTemplate(PS, S, cv2.TM_CCORR)
    en = cv2.boxFilter(PEN, -1, (ww, hh), normalize=False, anchor=(0, 0))[:PE.shape[0] - hh + 1, :PE.shape[1] - ww + 1]
    ro = num / np.sqrt(np.maximum(en, 1e-6) * (float((C * C + S * S).sum()) + 1e-6))
    return 0.45 * re_ + 0.55 * ro


def find_schemes_auto(img, schemes, knots=None, exclude=(), per=4, work=900, progress=None, min_z=4.0):
    """img — фото ковра (BGR); schemes — {id: png схемы}; knots — сколько узлов по ширине фото (если известно по уже найденному
    элементу со схемой), иначе подбирается сразу по всем схемам: у одного ковра один масштаб, и он тот, при котором элементы
    находятся увереннее всего (по крупным схемам: мелкие, до 12 узлов, «находятся» где угодно).
    Уверенность — не абсолютный балл (на шерстяном фото он низкий), а насколько лучшее место выделяется среди всех мест
    этого же фото: z = (балл − среднее) / разброс по 200 лучшим местам. → (узлов по ширине, {id: [{box, score, z, angle, flip}]})"""
    H0, W0 = img.shape[:2]

    def prep(side):
        s = min(1.0, side / max(H0, W0)); a = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        _, PE = _maps(a); PC, PS = _ori(a)
        return s, a.shape[1], a.shape[0], PE, PC, PS, PC * PC + PS * PS

    def run(M, K, ids, jit=(1.0,), ky=(1.0,), tfs=TF, cap=200):
        s, W, H, PE, PC, PS, PEN = M; k = W / K; out = {}
        for sid in ids:
            png = schemes[sid]; kh, kw = png.shape[:2]; best = []
            for j in jit:
                for q in ky:
                    tw, th = int(round(kw * k * j)), int(round(kh * k * j * q))
                    if tw < 8 or th < 8 or tw >= W * 0.9 or th >= H * 0.9: continue
                    E0, C0, S0 = _scheme_tpl(png, tw, th)
                    for ang, fl in tfs:
                        E = _tf(E0, ang, fl); C, S = _tf_ori(C0, S0, ang, fl)
                        if E.shape[0] >= H or E.shape[1] >= W: continue
                        r = _score_maps(PE, PC, PS, PEN, E, C, S)
                        if r is None: continue
                        hh, ww = E.shape; kk = max(3, int(min(hh, ww) * 0.5) | 1)
                        mx = cv2.dilate(r, np.ones((kk, kk), np.uint8))
                        ys, xs = np.where(r >= mx - 1e-6)
                        if len(ys) > cap:
                            t = np.argpartition(-r[ys, xs], cap)[:cap]; ys, xs = ys[t], xs[t]
                        for yy, xx in zip(ys, xs):
                            best.append({"px": (xx / s, yy / s, ww / s, hh / s), "score": float(r[yy, xx]), "angle": ang, "flip": fl})
            c = _nms(best, iou=0.3, cap=200)
            if len(c) >= 8:
                v = np.array([x["score"] for x in c[1:]]); mu, sd = float(v.mean()), float(v.std()) + 1e-4
            else: mu, sd = 0.2, 0.1
            for x in c: x["z"] = (x["score"] - mu) / sd
            out[sid] = c
        return out
    ids = list(schemes)
    if not ids: return knots, {}
    big = [i for i in ids if max(schemes[i].shape[:2]) >= 12] or ids
    if not knots:
        M = prep(560)
        med_w = float(np.median([schemes[i].shape[1] for i in big]))
        cands = sorted({max(30, int(round(med_w * f))) for f in (4, 5.5, 7, 9, 12, 16, 22)})     # элемент ≈ 1/4 … 1/22 ширины фото
        sc = []
        def val(r):
            b = sorted((v[0]["z"] if v else 0 for v in r.values()), reverse=True)
            return float(np.mean(b[:max(1, (len(b) + 1) // 2)]))
        for n, K in enumerate(cands):
            sc.append((val(run(M, K, big, tfs=[(a, 0) for a in (0, 90, 180, 270)], cap=120)), K))
            if progress: progress(n + 1, len(cands) + 3)
        best, knots = max(sc)
        for K in (int(knots * 0.87), int(knots * 1.15)):
            v = val(run(M, K, big, tfs=[(a, 0) for a in (0, 90, 180, 270)], cap=120))
            if v > best: best, knots = v, K
    res = run(prep(work), knots, ids, jit=(0.92, 1.0, 1.08), ky=(1.0, 1.18))
    if progress: progress(1, 1)
    out = {}
    for sid, c in res.items():
        keep = []
        if c:
            top = c[0]
            for x in c:
                # первое место — если выделяется (z ≥ min_z; у настоящего элемента обычно 8–11, у случайного места 3–5; сервер предлагает от 6); повторы того же элемента — почти так же хорошие
                if x["z"] < min_z or x["score"] < top["score"] * 0.88: break
                if _overlaps(x["px"], exclude, W0, H0): continue
                X, Y, w, h = x["px"]
                keep.append({"box": [round(X / W0, 5), round(Y / H0, 5), round(w / W0, 5), round(h / H0, 5)], "score": round(x["score"], 3),
                             "z": round(x["z"], 2), "angle": x["angle"], "flip": x["flip"]})
                if len(keep) >= per: break
        out[sid] = keep
    return knots, out
