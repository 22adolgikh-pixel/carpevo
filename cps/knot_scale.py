"""T-038: масштаб в узлах — сколько узлов в выделенном блоке ковра, даже когда в паспорте нет плотности.

Порядок источников (берётся первый доступный, уровень `level` — чем меньше, тем надёжнее):
  0  «измерено» — на этом ковре уже есть рамка со схемой (пикселей на узел) или найденный масштаб r["knots"]
     (узлов по ширине фото): плотность и размер в см не нужны;
  1  «паспорт» — плотность из полей паспорта или из текста (technique / notes / cat.text): «40×40 узлов на 10 см»,
     «160 000 узлов на м²», «120 kpsi», «1600 knots/dm²»;
  2  «тип ковра» — таблица cps/models/knot_density.json по composition (Керимов т. II, замеры Gans-Ruedin, Мурадов 2010),
     сжатая к школе, если свидетельств мало;
  3  «школа» / «группа Керимова»;
  4  «все ковры» — общий прогноз.
Размер ковра в см: паспорт (size, cat.text) → типичный размер типа / школы (ширина — медиана, длина — по пропорции ковра на фото).

Единицы: плотность — узлов на 10 см, w — по ширине ковра (узлов в ряду), l — по длине (рядов). Длина ковра — длинная сторона.
Таблицу пересобирает cps/tools/build_knot_density.py.
"""
from __future__ import annotations

import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_PATH = os.path.join(HERE, "models", "knot_density.json")
SCHOOL_GROUP = {"guba": "guba-shirvan", "shirvan": "guba-shirvan", "baku": "guba-shirvan", "guba-shirvan": "guba-shirvan",
                "ganja": "ganja-gazakh", "gazakh": "ganja-gazakh", "ganja-gazakh": "ganja-gazakh",
                "karabakh": "karabakh", "tabriz": "tabriz", "nakhchivan": "nakhchivan"}
SHRINK = 3.0          # сколько «весов» свидетельств у уровня выше: тип с 1–2 замерами тянется к школе
LEVEL_RU = {0: "измерено на фото", 1: "паспорт", 2: "тип ковра", 3: "школа", 4: "все ковры"}
_TABLE = None


def table(path=None):
    global _TABLE
    if path:
        with open(path, encoding="utf-8") as f: return json.load(f)
    if _TABLE is None:
        try:
            with open(TABLE_PATH, encoding="utf-8") as f: _TABLE = json.load(f)
        except Exception: _TABLE = {}
    return _TABLE


# ---------------- разбор паспорта ----------------
_NUM = r"(\d{2,3}(?:[.,]\d)?)"
_PAIR = _NUM + r"\s*[×xх*]\s*" + _NUM
_DENS_WORD = r"(?:узл|knot|ilm|sıxlıq|плотн|density|рядов)"


def _f(s): return float(str(s).replace(",", "."))


def _texts(r):
    c = r.get("cat") or {}
    return [str(r.get(k) or "") for k in ("density", "technique", "notes")] + [str(c.get("text") or ""), str(c.get("technique") or "")]


def passport_density(r):
    """плотность из паспорта → (w, l, откуда) или None. Пары «A×B» без явной единицы считаем узлами на 10 см (дм)."""
    for k in ("knots_10cm_width", "knots_w"):
        if r.get(k):
            w = _f(r[k]); l = _f(r.get(k.replace("width", "length").replace("_w", "_l")) or w)
            return w, l, "паспорт: " + k
    if r.get("knot_density_per_dm2"):
        k = math.sqrt(_f(r["knot_density_per_dm2"])); return k, k, "паспорт: узлов на дм²"
    for t in _texts(r):
        if not t: continue
        low = t.lower()
        # kpsi — узлов на кв. дюйм
        m = re.search(r"(\d{2,4})\s*(?:kpsi|knots?\s*(?:per|/)\s*(?:sq\.?\s*in(?:ch)?|square\s+inch|in²))", low)
        if m:
            k = math.sqrt(_f(m.group(1))) / 2.54 * 10; return round(k, 1), round(k, 1), "паспорт: %s kpsi" % m.group(1)
        # на дм²
        m = re.search(r"(\d{3,5})\s*(?:knots?|узл\w*)\s*(?:per|/|на)\s*(?:dm²|dm2|sq\.?\s*dm|кв\.?\s*дм|дм²|дм2)", low)
        if m:
            k = math.sqrt(_f(m.group(1))); return round(k, 1), round(k, 1), "паспорт: %s на дм²" % m.group(1)
        # на м²: «160 000 узлов на м²», «160 тыс. узлов на м²», «250,000 knots per m²»
        m = re.search(r"(\d{2,3})(?:[\s ,.]?000|\s*тыс\.?)\s*(?:knots?|узл\w*)\s*(?:per|/|на)\s*(?:m²|m2|sq\.?\s*m|м²|м2|кв\.?\s*м)", low)
        if m:
            k = math.sqrt(_f(m.group(1)) * 1000) / 10; return round(k, 1), round(k, 1), "паспорт: %s тыс. на м²" % m.group(1)
        # «40×45 узлов на 10 см / на дм», «ilmə sıxlığı 35x35»
        for sent in re.split(r"(?<=[.;])\s+", t):
            if not re.search(_DENS_WORD, sent.lower()): continue
            m = re.search(_PAIR + r"(?!\s*(?:см|cm|mm|мм|м\b|m\b))", sent)
            if m:
                w, l = _f(m.group(1)), _f(m.group(2))
                if 12 <= w <= 120 and 12 <= l <= 120: return w, l, "паспорт: %s×%s" % (m.group(1), m.group(2))
    return None


def passport_size_cm(r):
    """размер ковра из паспорта → (ширина, длина) см или None: «120×190 см», «1,2 x 1,9 m», «4'6" x 6'2"»."""
    c = r.get("cat") or {}
    for t in (str(r.get("size") or ""), str(c.get("size") or ""), str(c.get("text") or ""), str(r.get("notes") or "")):
        if not t: continue
        m = re.search(r"(\d{2,4}(?:[.,]\d)?)\s*[×xх]\s*(\d{2,4}(?:[.,]\d)?)\s*(?:см|cm)", t, re.I)
        if m:
            a, b = _f(m.group(1)), _f(m.group(2)); return min(a, b), max(a, b)
        m = re.search(r"(\d(?:[.,]\d{1,2})?)\s*[×xх]\s*(\d{1,2}(?:[.,]\d{1,2})?)\s*(?:м|m)\b", t)
        if m:
            a, b = _f(m.group(1)) * 100, _f(m.group(2)) * 100
            if 30 <= min(a, b) and max(a, b) <= 2000: return min(a, b), max(a, b)
        m = re.search(r"(\d{1,2})'\s*(?:(\d{1,2})(?:\"|''|”))?\s*[×xх]\s*(\d{1,2})'\s*(?:(\d{1,2})(?:\"|''|”))?", t)
        if m:
            a = (int(m.group(1)) * 12 + int(m.group(2) or 0)) * 2.54; b = (int(m.group(3)) * 12 + int(m.group(4) or 0)) * 2.54
            return round(min(a, b)), round(max(a, b))
        if not r.get("size"):
            m = re.match(r"\s*(\d{2,4})\s*[×xх]\s*(\d{2,4})\s*$", t)
            if m:
                a, b = int(m.group(1)), int(m.group(2)); return min(a, b), max(a, b)
    return None


def is_flatweave(r):
    t = " ".join(str(x or "") for x in (r.get("technique"), (r.get("cat") or {}).get("technique"))).lower()
    return "безворс" in t or any(w in t for w in ("сумах", "зили", "верни", "килим", "шадда", "палас", "sumakh", "soumak", "kilim", "verneh", "flatweave", "flat-weave"))


# ---------------- оценка по таблице ----------------
def _blend(child, parent):
    """сжатие оценки к уровню выше: child, parent — {w: [lo, med, hi], l: [...], wt}"""
    if not parent: return child
    a = float(child.get("wt") or child.get("n") or 1); b = SHRINK
    out = {"n": child.get("n"), "wt": child.get("wt")}
    for k in ("w", "l"):
        out[k] = [round(math.exp((a * math.log(c) + b * math.log(p)) / (a + b)), 1) for c, p in zip(child[k], parent[k])]
    return out


def _school_of(r, T):
    s = (r.get("school") or "").strip()
    if s: return s, "школа из паспорта"
    sug = r.get("school_suggest") or {}
    if sug.get("school"): return sug["school"], "школа — подсказка по похожим"
    cs = (T.get("comp_school") or {}).get(r.get("composition") or "") or []
    if len({SCHOOL_GROUP.get(x, x) for x in cs}) == 1: return cs[0], "школа по типу ковра"
    return "", ""


def _chain(sec, r, T):
    """[(уровень, ключ, запись)] от точного к общему для раздела sec таблицы ('pile' / 'size_cm')"""
    S = T.get(sec) or {}
    comp = r.get("composition") or ""
    sch, _ = _school_of(r, T); grp = SCHOOL_GROUP.get(sch, sch)
    out = []
    if comp and comp in (S.get("comp") or {}): out.append((2, "тип «%s»" % comp, S["comp"][comp]))
    if sch and sch in (S.get("school") or {}) and sch != grp: out.append((3, "школа %s" % sch, S["school"][sch]))
    if grp and grp in (S.get("group") or {}): out.append((3, "группа %s" % grp, S["group"][grp]))
    if S.get("all"): out.append((4, "все ковры", S["all"]))
    return out


def _from_chain(ch):
    """первая запись цепочки, сжатая ко всем следующим (снизу вверх)"""
    if not ch: return None
    est = ch[-1][2]
    for _, _, rec in reversed(ch[:-1]): est = _blend(rec, est)
    return est


def density_estimate(r, T=None):
    """плотность ковра → {w, l, w_rng, l_rng, level, how}. w, l — узлов на 10 см (ширина, длина)."""
    T = T or table()
    p = passport_density(r)
    if p:
        w, l, how = p
        return {"w": w, "l": l, "w_rng": [w * 0.95, w * 1.05], "l_rng": [l * 0.95, l * 1.05], "level": 1, "how": how, "flat": is_flatweave(r)}
    if is_flatweave(r) and ((T.get("flat") or {}).get("all")):
        a = T["flat"]["all"]
        return {"w": a["w"][1], "l": a["l"][1], "w_rng": [a["w"][0], a["w"][2]], "l_rng": [a["l"][0], a["l"][2]], "level": 4,
                "how": "безворсовый: общий прогноз (это не узлы, а ходы утка — масштаб приблизительный)", "flat": True}
    ch = _chain("pile", r, T)
    if not ch:      # таблицы нет — классика: 40×40 на 10 см
        return {"w": 37.0, "l": 40.0, "w_rng": [28.0, 50.0], "l_rng": [30.0, 55.0], "level": 4, "how": "по умолчанию (таблицы нет)", "flat": False}
    e = _from_chain(ch)
    lvl, key, rec = ch[0]
    sch, sh = _school_of(r, T)
    how = "%s, свидетельств %s" % (key, rec.get("n")) + ("; %s" % sh if sh and lvl >= 3 else "")
    return {"w": e["w"][1], "l": e["l"][1], "w_rng": [e["w"][0], e["w"][2]], "l_rng": [e["l"][0], e["l"][2]], "level": lvl, "how": how, "flat": False}


def size_estimate(r, aspect=None, T=None):
    """размер ковра в см → {w, l, w_rng, l_rng, level, how}. aspect — длина/ширина ковра по фото (≥ 1), если известна."""
    T = T or table()
    p = passport_size_cm(r)
    if p:
        w, l = p
        if aspect and l / w > 1.6 * aspect or (aspect and aspect > 1.6 * l / w):
            how = "паспорт (пропорции на фото не сходятся — возможно, фрагмент)"
        else: how = "паспорт"
        return {"w": w, "l": l, "w_rng": [w * 0.97, w * 1.03], "l_rng": [l * 0.97, l * 1.03], "level": 1, "how": how}
    ch = _chain("size_cm", r, T)
    if ch: e = _from_chain(ch); lvl, key, rec = ch[0]; how = "типичный размер: %s (n=%s)" % (key, rec.get("n"))
    else: e = {"w": [100, 130, 180], "l": [150, 200, 300]}; lvl, how = 4, "типичный размер по умолчанию"
    w, wr = e["w"][1], [e["w"][0], e["w"][2]]
    if aspect:          # пропорция с фото надёжнее типичной длины
        l, lr = w * aspect, [wr[0] * aspect, wr[1] * aspect]
    else: l, lr = e["l"][1], [e["l"][0], e["l"][2]]
    return {"w": w, "l": l, "w_rng": wr, "l_rng": lr, "level": lvl, "how": how}


# ---------------- узлы в выделении ----------------
def _hw(rng, mid):
    """полуширина диапазона в логарифмах"""
    lo, hi = max(rng[0], 1e-6), max(rng[1], 1e-6)
    return max(abs(math.log(hi / mid)), abs(math.log(mid / lo)))


def selection_knots(r, box, W=None, H=None, rug_box=None, px_per_knot=None, T=None):
    """сколько узлов в выделенном блоке.
    box      — [x, y, w, h] в долях фото (как m["box"] в разметке);
    W, H     — размеры фото в пикселях (нужны для масштаба level 0 и для пропорций ковра);
    rug_box  — [x, y, w, h] ковра в долях фото (по углам); нет — весь кадр;
    px_per_knot — (kx, ky) пикселей на узел, если масштаб уже измерен (rugs.scale_of).
    → {w, h, w_rng, h_rng, level, how, density, size}: w — узлов по горизонтали фото, h — по вертикали."""
    T = T or table()
    bx, by, bw, bh = [float(v) for v in box]
    rx, ry, rw, rh = [float(v) for v in (rug_box or (0, 0, 1, 1))]
    Wp, Hp = float(W or 1000), float(H or 1000)
    rug_px_w, rug_px_h = rw * Wp, rh * Hp
    upright = rug_px_h >= rug_px_w          # длина ковра идёт по вертикали фото
    dens = density_estimate(r, T)
    # ширина узла / высота узла: рядов по длине обычно больше, чем узлов в ряду
    ratio = dens["l"] / dens["w"] if dens["w"] else 1.0
    if px_per_knot:
        kx, ky = px_per_knot
        w, h = bw * Wp / kx, bh * Hp / ky
        return {"w": round(w, 1), "h": round(h, 1), "w_rng": [round(w * 0.92, 1), round(w * 1.08, 1)], "h_rng": [round(h * 0.92, 1), round(h * 1.08, 1)],
                "level": 0, "how": "измерено по рамке со схемой", "density": dens, "size": None}
    if r.get("knots") and W:
        kx = Wp / float(r["knots"])
        ky = kx / ratio if upright else kx * ratio
        w, h = bw * Wp / kx, bh * Hp / ky
        return {"w": round(w, 1), "h": round(h, 1), "w_rng": [round(w * 0.88, 1), round(w * 1.12, 1)], "h_rng": [round(h * 0.85, 1), round(h * 1.15, 1)],
                "level": 0, "how": "масштаб найден по элементам Керимова (%d узлов по ширине фото)" % int(r["knots"]), "density": dens, "size": None}
    aspect = (max(rug_px_w, rug_px_h) / max(1.0, min(rug_px_w, rug_px_h))) if (W and H) else None
    size = size_estimate(r, aspect, T)
    # сантиметры ковра по осям фото и плотность по осям фото
    cm_x, cm_y = (size["w"], size["l"]) if upright else (size["l"], size["w"])
    d_x, d_y = (dens["w"], dens["l"]) if upright else (dens["l"], dens["w"])
    w = (bw / rw) * cm_x / 10.0 * d_x
    h = (bh / rh) * cm_y / 10.0 * d_y
    # неопределённость: размер и плотность независимы → складываем в логарифмах
    sx_rng, sy_rng = (size["w_rng"], size["l_rng"]) if upright else (size["l_rng"], size["w_rng"])
    dx_rng, dy_rng = (dens["w_rng"], dens["l_rng"]) if upright else (dens["l_rng"], dens["w_rng"])
    ux = math.hypot(_hw(sx_rng, cm_x), _hw(dx_rng, d_x)); uy = math.hypot(_hw(sy_rng, cm_y), _hw(dy_rng, d_y))
    lvl = max(dens["level"], size["level"])
    return {"w": round(w, 1), "h": round(h, 1),
            "w_rng": [round(w * math.exp(-ux), 1), round(w * math.exp(ux), 1)], "h_rng": [round(h * math.exp(-uy), 1), round(h * math.exp(uy), 1)],
            "level": lvl, "how": "плотность — %s; размер — %s" % (dens["how"], size["how"]), "density": dens, "size": size}


def size_factor(est, scheme_wh):
    """множитель к баллу схемы по близости её размера в узлах (kw, kh) к оценке est (selection_knots).
    Поворот на 90° допускается. 0.5×–2× от оценки — буст, 3× и дальше — штраф. Чем слабее оценка (level 4,
    широкий диапазон), тем мягче множитель."""
    if not est or not scheme_wh: return 1.0
    kw, kh = float(scheme_wh[0]), float(scheme_wh[1])
    if kw <= 0 or kh <= 0 or est["w"] <= 0 or est["h"] <= 0: return 1.0
    d = min(abs(math.log(kw / est["w"])) + abs(math.log(kh / est["h"])),
            abs(math.log(kh / est["w"])) + abs(math.log(kw / est["h"]))) / 2       # средний лог-отрыв по осям
    r = math.exp(d)
    if r <= 1.5: f = 1.15
    elif r <= 2.0: f = 1.08
    elif r < 3.0: f = 1.0
    else: f = max(0.6, 1.0 - 0.25 * math.log(r / 3.0, 2) - 0.1)
    soft = {0: 1.0, 1: 1.0, 2: 0.8, 3: 0.6, 4: 0.4}.get(est.get("level", 4), 0.4)
    return round(1.0 + (f - 1.0) * soft, 4)


# ---------------- статус масштаба ковра и отчёт по пулу ----------------
NEED_TIP = ("нет масштаба: на ковре нет ни одного элемента со схемой и в паспорте нет размера — "
            "обведите любой элемент, который узнаёте, и выберите ему схему: по нему машина поймёт, сколько пикселей в узле")


def scale_status(r):
    """насколько известен масштаб ковра → {lvl, why}:
    0 — измерен (есть рамка со схемой или найденный масштаб r["knots"]);
    1 — в паспорте есть размер (масштаб считается по размеру и плотности);
    2 — нет ни того, ни другого: нужен хотя бы один элемент со схемой, найденный руками."""
    if any(m.get("scheme") and m.get("status") != "rejected" for m in (r.get("marks") or [])):
        return {"lvl": 0, "why": "масштаб измерен по рамке со схемой"}
    if r.get("knots"): return {"lvl": 0, "why": "масштаб найден по элементам Керимова"}
    if passport_size_cm(r): return {"lvl": 1, "why": "размер из паспорта, плотность — по типу / школе"}
    return {"lvl": 2, "why": NEED_TIP}


def png_wh(path):
    """(ширина, высота) PNG по заголовку, без чтения картинки; None — не PNG"""
    import struct
    try:
        with open(path, "rb") as f: h = f.read(24)
        if h[:8] != b"\x89PNG\r\n\x1a\n" or h[12:16] != b"IHDR": return None
        return struct.unpack(">II", h[16:24])
    except OSError:
        return None


def quad_box(q):
    """четырёхугольник ковра в долях кадра → [x, y, w, h]"""
    if not q: return None
    xs, ys = [float(p[0]) for p in q], [float(p[1]) for p in q]
    x0, y0 = max(0.0, min(xs)), max(0.0, min(ys))
    return [x0, y0, max(1e-3, min(1.0, max(xs)) - x0), max(1e-3, min(1.0, max(ys)) - y0)]


def short_est(e):
    """оценка для ответа API / интерфейса"""
    if not e: return None
    o = {k: e[k] for k in ("w", "h", "w_rng", "h_rng", "level", "how")}; o["level_ru"] = LEVEL_RU.get(e["level"], "")
    return o


def rug_report(r, T=None):
    """строка отчёта по ковру: статус масштаба, плотность, размер и весь ковёр в узлах"""
    T = T or table()
    st = scale_status(r); d = density_estimate(r, T)
    W, H = r.get("w") or 0, r.get("h") or 0
    asp = (max(W, H) / max(1, min(W, H))) if W and H else None
    s = size_estimate(r, asp, T)
    return {"id": r.get("id"), "title": r.get("title") or "", "school": r.get("school") or "", "composition": r.get("composition") or "",
            "scale": st["lvl"], "need_element": st["lvl"] == 2, "dens": [d["w"], d["l"]], "dens_level": d["level"], "dens_how": d["how"],
            "size_cm": [round(s["w"]), round(s["l"])], "size_level": s["level"],
            "rug_knots": [round(s["w"] / 10 * d["w"]), round(s["l"] / 10 * d["l"])]}


def pool_report(rugs, T=None):
    """rugs — паспорта ковров пула → {counts, rows}; rows — сначала те, где нужен элемент"""
    T = T or table()
    rows = [rug_report(r, T) for r in rugs]
    c = {"rugs": len(rows), "measured": sum(x["scale"] == 0 for x in rows), "size_only": sum(x["scale"] == 1 for x in rows),
         "need_element": sum(x["need_element"] for x in rows)}
    for k in (1, 2, 3, 4): c["dens_level_%d" % k] = sum(x["dens_level"] == k for x in rows)
    rows.sort(key=lambda x: (-x["scale"], x["dens_level"], x["id"]))
    return {"counts": c, "rows": rows}


def report_md(rep, title="Золотой пул"):
    c = rep["counts"]; n = max(1, c["rugs"])
    L = ["# T-038: масштаб в узлах — %s" % title, "",
         "| | ковров | доля |", "|---|---:|---:|",
         "| всего | %d | 100 %% |" % c["rugs"],
         "| масштаб измерен (есть элемент со схемой) | %d | %d %% |" % (c["measured"], round(100 * c["measured"] / n)),
         "| есть только размер в паспорте | %d | %d %% |" % (c["size_only"], round(100 * c["size_only"] / n)),
         "| **нужен элемент руками** (нет ни схемы, ни размера) | **%d** | **%d %%** |" % (c["need_element"], round(100 * c["need_element"] / n)),
         "", "Плотность взята: паспорт %d · тип ковра %d · школа %d · общий прогноз %d." % (c["dens_level_1"], c["dens_level_2"], c["dens_level_3"], c["dens_level_4"]),
         "", "## Нужен элемент (первые 100)", "", "| ковёр | школа | тип | плотность (оценка) | откуда |", "|---|---|---|---|---|"]
    for x in [x for x in rep["rows"] if x["need_element"]][:100]:
        L.append("| %s | %s | %s | %g×%g | %s |" % (x["id"], x["school"] or "—", x["composition"] or "—", x["dens"][0], x["dens"][1], x["dens_how"]))
    return "\n".join(L) + "\n"


# ---------------- T-123: физический масштаб px/knot от подтверждённых рамок со схемой ----------------
_SCHEME_WH_CACHE = None


def _bundle_wh_map():
    global _SCHEME_WH_CACHE
    if _SCHEME_WH_CACHE is not None:
        return _SCHEME_WH_CACHE
    m = {}
    bp = os.path.join(HERE, "pixel_schemes_bundle_v2.json")
    if os.path.exists(bp):
        try:
            with open(bp, encoding="utf-8") as f:
                raw = json.load(f)
            items = raw.get("items") if isinstance(raw, dict) and "items" in raw else (raw.get("schemes", raw) if isinstance(raw, dict) else raw)
            if isinstance(items, dict):
                for k, v in items.items():
                    if isinstance(v, dict):
                        mat = v.get("matrix") or v
                        w, h = mat.get("w") or (len((mat.get("rows") or [""])[0])), mat.get("h") or len(mat.get("rows") or [])
                        if w and h:
                            m[str(k)] = (int(w), int(h))
            elif isinstance(items, list):
                for v in items:
                    if isinstance(v, dict) and v.get("id"):
                        mat = v.get("matrix") or v
                        w, h = mat.get("w") or (len((mat.get("rows") or [""])[0])), mat.get("h") or len(mat.get("rows") or [])
                        if w and h:
                            m[str(v["id"])] = (int(w), int(h))
        except Exception:
            pass
    _SCHEME_WH_CACHE = m
    return m


def scheme_knots_wh(fid, schemes_map=None, work_dir=None, out_dir=None):
    """(w_knots, h_knots) схемы Керимова по id или None."""
    if not fid:
        return None
    fid = os.path.basename(str(fid))
    if schemes_map and fid in schemes_map:
        v = schemes_map[fid]
        if isinstance(v, (tuple, list)) and len(v) >= 2 and v[0] and v[1]:
            return int(v[0]), int(v[1])
        if isinstance(v, dict):
            mat = v.get("matrix") or v
            w = mat.get("w") or mat.get("kw")
            h = mat.get("h") or mat.get("kh")
            if not (w and h) and mat.get("rows"):
                h = len(mat["rows"])
                w = len(mat["rows"][0]) if h else 0
            if w and h:
                return int(w), int(h)
    for wd in [work_dir, os.path.join(HERE, "data", "work")]:
        if not wd:
            continue
        wp = os.path.join(wd, fid + ".json")
        if os.path.exists(wp):
            try:
                with open(wp, encoding="utf-8") as f:
                    d = json.load(f)
                mat = d.get("matrix") or d
                rows = mat.get("rows") or []
                w = mat.get("w") or (len(rows[0]) if rows else 0)
                h = mat.get("h") or len(rows)
                if w and h:
                    return int(w), int(h)
            except Exception:
                pass
    bmap = _bundle_wh_map()
    if fid in bmap:
        return bmap[fid]
    for od in [out_dir, os.path.join(HERE, "data", "out")]:
        if not od:
            continue
        wh = png_wh(os.path.join(od, fid + ".png"))
        if wh and wh[0] and wh[1]:
            return int(wh[0]), int(wh[1])
    return None


def compute_rug_px_per_knot(rug, img_w, img_h, schemes_map=None, work_dir=None, out_dir=None):
    """Медиана px_per_knot ковра по подтверждённым рамкам со схемой Керимова (T-123)."""
    import statistics

    W = float(img_w or (rug or {}).get("w") or 0)
    H = float(img_h or (rug or {}).get("h") or 0)
    if W <= 0 or H <= 0:
        return {"has_scale": False, "n_anchors": 0, "px_per_knot": None, "kx": None, "ky": None, "anchors": []}

    samples = []
    for m in (rug or {}).get("marks") or []:
        if m.get("status") != "confirmed":
            continue
        sid = m.get("scheme")
        box = m.get("box")
        if not sid or not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        wh = scheme_knots_wh(sid, schemes_map=schemes_map, work_dir=work_dir, out_dir=out_dir)
        if not wh or wh[0] <= 0 or wh[1] <= 0:
            continue
        kw, kh = float(wh[0]), float(wh[1])
        if int(m.get("angle") or 0) in (90, 270):
            kw, kh = kh, kw
        bw_px = float(box[2]) * W
        bh_px = float(box[3]) * H
        if bw_px <= 1.0 or bh_px <= 1.0:
            continue
        kx = bw_px / kw
        ky = bh_px / kh
        k_avg = 0.5 * (kx + ky)
        samples.append({
            "mark_id": m.get("id") or "",
            "scheme": str(sid),
            "w_knots": int(kw),
            "h_knots": int(kh),
            "kx": round(kx, 3),
            "ky": round(ky, 3),
            "px_per_knot": round(k_avg, 3),
        })

    if not samples:
        return {"has_scale": False, "n_anchors": 0, "px_per_knot": None, "kx": None, "ky": None, "anchors": []}

    px_per_knot = float(statistics.median([s["px_per_knot"] for s in samples]))
    kx_med = float(statistics.median([s["kx"] for s in samples]))
    ky_med = float(statistics.median([s["ky"] for s in samples]))
    return {
        "has_scale": True,
        "n_anchors": len(samples),
        "px_per_knot": round(px_per_knot, 3),
        "kx": round(kx_med, 3),
        "ky": round(ky_med, 3),
        "est_rug_knots_w": round(W / max(kx_med, 1e-6), 1),
        "est_rug_knots_h": round(H / max(ky_med, 1e-6), 1),
        "anchors": samples,
    }


def expected_box_px(scheme_wh, scale_info, angle=0, tol=0.25):
    """Ожидаемый размер схемы (w_knots × h_knots) в пикселях на данном ковре при известном масштабе (T-123)."""
    if not scale_info or not scale_info.get("has_scale") or not scheme_wh:
        return None
    kw, kh = float(scheme_wh[0]), float(scheme_wh[1])
    if kw <= 0 or kh <= 0:
        return None
    if int(angle or 0) in (90, 270):
        kw, kh = kh, kw
    kx = float(scale_info.get("kx") or scale_info["px_per_knot"])
    ky = float(scale_info.get("ky") or scale_info["px_per_knot"])
    w_px = kw * kx
    h_px = kh * ky
    lo = max(0.0, 1.0 - float(tol))
    hi = 1.0 + float(tol)
    return {
        "w_px": round(w_px, 1),
        "h_px": round(h_px, 1),
        "area_px": round(w_px * h_px, 1),
        "min_w_px": round(w_px * lo, 1),
        "max_w_px": round(w_px * hi, 1),
        "min_h_px": round(h_px * lo, 1),
        "max_h_px": round(h_px * hi, 1),
    }


def box_matches_scale(box_norm, img_w, img_h, scale_info, expected_knots_wh=None, tol=0.25):
    """Фильтр масштаба (±25%): проверяет, укладывается ли рамка в физический масштаб ковра (T-123)."""
    if not scale_info or not scale_info.get("has_scale"):
        return True
    if not isinstance(box_norm, (list, tuple)) or len(box_norm) != 4:
        return False
    bw_px = float(box_norm[2]) * float(img_w)
    bh_px = float(box_norm[3]) * float(img_h)
    if bw_px <= 1.0 or bh_px <= 1.0:
        return False
    if expected_knots_wh:
        exp = expected_box_px(expected_knots_wh, scale_info, tol=tol)
        if not exp:
            return True
        ew, eh = exp["w_px"], exp["h_px"]
        lo, hi = 1.0 - float(tol), 1.0 + float(tol)
        ok_direct = (ew * lo <= bw_px <= ew * hi) and (eh * lo <= bh_px <= eh * hi)
        ok_rot = (eh * lo <= bw_px <= eh * hi) and (ew * lo <= bh_px <= ew * hi)
        return bool(ok_direct or ok_rot)
    kx = float(scale_info.get("kx") or scale_info["px_per_knot"])
    ky = float(scale_info.get("ky") or scale_info["px_per_knot"])
    w_kn = bw_px / max(kx, 1e-6)
    h_kn = bh_px / max(ky, 1e-6)
    return bool(min(w_kn, h_kn) >= 4.0 and max(w_kn, h_kn) <= 240.0)


if __name__ == "__main__":     # отчёт по папке с паспортами: python3 cps/knot_scale.py cps/data/rugs [ids.txt]
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "rugs")
    only = set(open(sys.argv[2]).read().split()) if len(sys.argv) > 2 else None
    rs = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".json") and (only is None or f[:-5] in only):
            with open(os.path.join(d, f), encoding="utf-8") as fh: rs.append(json.load(fh))
    print(report_md(pool_report(rs)))
