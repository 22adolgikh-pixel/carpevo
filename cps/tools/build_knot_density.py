#!/usr/bin/env python3
"""T-038: таблица плотности узлов по типу ковра / школе / технике → cps/models/knot_density.json.

Нужна, когда в паспорте ковра плотности нет (почти всегда): по ней `cps/knot_scale.py` оценивает,
сколько узлов в выделенном блоке, и переранжирует схемы по размеру в узлах.

Источники (всё уже лежит в репозитории):
  * замеры отдельных ковров — site/model/sources/gans_ruedin_1986/plates.json (узлов на 10 см по длине и ширине),
    site/model/sources/muradov_2010_qarabag/plates.json («25x25», Карабах, коллекция «Азер-ильме»);
  * диапазоны по типу ковра — разделы «Техника» в site/model/descriptions/*.json (Керимов т. II и др.);
  * диапазоны по школе — Мурадов 2008 / 2013, симпозиум 2007 (там — узлов на м²).

Единица: узлов на 10 см (= на дециметр). w — по ширине ковра (узлов в ряду), l — по длине (рядов).
В текстах «A×B» читаем как ширина × длина (так у Мурадова 2013, с. m13-87); у Керимова почти всегда A = B.
Безворсовые (зили, верни, килим, шадда, сумах…) считаются отдельно: их «плотность» — другая величина.

Запуск из корня репозитория:  python3 cps/tools/build_knot_density.py   (--check — только напечатать сводку)
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CPS = os.path.dirname(HERE)
ROOT = os.path.dirname(CPS)
OUT = os.path.join(CPS, "models", "knot_density.json")

FLAT_WORDS = ("zili", "zilit", "vərni", "verni", "kilim", "şəddə", "shedde", "sumax", "palaz", "cecim", "ladı", "ladi",
              "məfrəş", "mefresh", "xurcun", "çul", "безворс", "сумах", "зили", "верни", "килим", "шадда", "паласс", "палас")
FLAT_IDS = {"zili", "verni", "kilim", "shedde", "sumax", "sumax-object", "palaz", "cecim", "ladi", "mefresh", "qarabag-sheddesi", "qarabag-vernisi"}
SCHOOL_GROUP = {"guba": "guba-shirvan", "shirvan": "guba-shirvan", "baku": "guba-shirvan", "guba-shirvan": "guba-shirvan",
                "ganja": "ganja-gazakh", "gazakh": "ganja-gazakh", "ganja-gazakh": "ganja-gazakh",
                "karabakh": "karabakh", "tabriz": "tabriz", "nakhchivan": "nakhchivan", "irevan": "ganja-gazakh"}
# вес свидетельства: замер конкретного ковра — 1; граница диапазона у Керимова — 1.5 (главный источник проекта);
# прочие книги — 1; обобщение по школе — 0.7
W_PLATE, W_KERIMOV, W_BOOK, W_SCHOOL = 1.0, 1.5, 1.0, 0.7
PILE_MIN, PILE_MAX = 15, 75          # правдоподобные пределы ворсового ковра, узлов на 10 см


def jload(p, d=None):
    try:
        with open(p, encoding="utf-8") as f: return json.load(f)
    except Exception:
        return d


def plates_of(src):
    d = jload(os.path.join(ROOT, "site", "model", "sources", src, "plates.json"), [])
    return d if isinstance(d, list) else next((v for v in d.values() if isinstance(v, list)), [])


def is_flat(*texts):
    t = " ".join(str(x or "") for x in texts).lower()
    return any(w in t for w in FLAT_WORDS)


def fine_school(s):
    """'guba-shirvan/guba' → 'guba'; {'type': 'karabakh'} → 'karabakh'"""
    if isinstance(s, dict): s = s.get("group") or s.get("type")
    s = str(s or "").strip().lower()
    if not s or s == "none": return ""
    return s.split("/")[-1]


def dims_cm(s):
    m = re.search(r"(\d{2,4}(?:[.,]\d)?)\s*[x×х]\s*(\d{2,4}(?:[.,]\d)?)", str(s or ""))
    if not m: return None
    a, b = float(m.group(1).replace(",", ".")), float(m.group(2).replace(",", "."))
    return (min(a, b), max(a, b))          # (ширина, длина): длина — длинная сторона


# ---------------- разбор текста ----------------
PAIR = r"(\d{2,3})\s*[×xх]\s*(\d{2,3})"
SENT = r"(?<=[.;])(?<!тыс\.)(?<!\bс\.)(?<!\bок\.)\s+"     # «тыс.», «с.» — не конец предложения


def density_pairs(text):
    """все пары плотности из фразы про плотность: [(w, l), …]. Берём только предложения со словом «плотн»/«узл»/«density»
    и без «см»/«cm» сразу после пары (это размеры)."""
    out = []
    for sent in re.split(SENT, text or ""):
        low = sent.lower()
        if not re.search(r"плотн|узл|рядов|density|knots|sıxlıq", low): continue
        for m in re.finditer(PAIR + r"(?!\s*(?:см|cm|м\b|m\b))", sent):
            w, l = int(m.group(1)), int(m.group(2))
            if PILE_MIN <= w <= 120 and PILE_MIN <= l <= 120: out.append((w, l))
        # «55 рядов на дециметр по длине и 35 по ширине»
        m = re.search(r"(\d{2})\s*рядов[^.]*?по длине[^.]*?(\d{2})\s*по ширине", sent)
        if m: out.append((int(m.group(2)), int(m.group(1))))
        # «160 000–300 000 узлов на м²», «160–300 тыс. узлов на м²» — только если пар нет
        if not out:
            for m in re.finditer(r"(\d{2,3})(?:[\s ]?000)?\s*[–-]\s*(\d{2,3})(?:[\s ]?000)?\s*тыс?\.?[^.]*?м²|(\d{2,3})[\s ]000\s*[–-]\s*(\d{2,3})[\s ]000[^.]*?м²", sent):
                a, b = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
                for v in (int(a), int(b)):
                    k = math.sqrt(v * 1000) / 10.0          # узлов на м² → на 10 см (квадратный узел)
                    out.append((round(k, 1), round(k, 1)))
    return out


def size_pairs(text):
    """размеры из фразы «Размер от 110×220 см … до 130×200 см» → [(ширина, длина) см]"""
    out = []
    for sent in re.split(SENT, text or ""):
        if not re.search(r"размер|ölçü|size", sent.lower()): continue
        for m in re.finditer(PAIR + r"\s*(?:см|cm)?", sent):
            a, b = int(m.group(1)), int(m.group(2))
            if 40 <= a <= 900 and 40 <= b <= 1500: out.append((min(a, b), max(a, b)))
    return out


# ---------------- сбор свидетельств ----------------
def collect():
    """→ список свидетельств {kind: pile|flat, comp, school, w, l, wt, src} и размеров {comp, school, w_cm, l_cm, wt}"""
    dens, sizes = [], []
    seen = set()
    # 1. Gans-Ruedin 1986: узлов на 10 см по длине и ширине
    for p in plates_of("gans_ruedin_1986"):
        kl, kw = p.get("knots_10cm_length"), p.get("knots_10cm_width")
        sc = fine_school(p.get("school")); d = dims_cm(p.get("dimensions_cm")); cid = p.get("concept") or ""
        if kl and kw:
            key = ("gr", kl, kw, p.get("dimensions_cm"))
            if key not in seen:
                seen.add(key)
                dens.append({"kind": "flat" if is_flat(p.get("title_raw"), p.get("knot")) else "pile", "comp": cid, "school": sc,
                             "w": float(kw), "l": float(kl), "wt": W_PLATE, "src": "gans_ruedin_1986 с. %s" % p.get("printed_page")})
        if d and sc: sizes.append({"comp": cid, "school": sc, "w": d[0], "l": d[1], "wt": W_PLATE})
    # 2. Мурадов 2010, Карабах: «25x25» (ширина × длина)
    for p in plates_of("muradov_2010_qarabag"):
        m = re.match(r"\s*(\d{2,3})\s*[x×]\s*(\d{2,3})", str(p.get("density") or ""))
        d = dims_cm(p.get("dimensions_cm")); cid = p.get("concept") or ""
        flat = is_flat(p.get("title_raw"), p.get("type_name")) or cid in FLAT_IDS
        if m:
            key = ("m10", p.get("density"), p.get("dimensions_cm"), p.get("title_raw"))
            if key not in seen:
                seen.add(key)
                dens.append({"kind": "flat" if flat else "pile", "comp": cid, "school": "karabakh",
                             "w": float(m.group(1)), "l": float(m.group(2)), "wt": W_PLATE, "src": "muradov_2010 pdf %s" % p.get("pdf_page")})
        if d and not flat: sizes.append({"comp": cid, "school": "karabakh", "w": d[0], "l": d[1], "wt": W_PLATE})
    # 3. описания типов и школ (Керимов т. II, Мурадов, симпозиум)
    for f in sorted(glob.glob(os.path.join(ROOT, "site", "model", "descriptions", "*.json"))):
        d = jload(f, {}) or {}; base = os.path.basename(f)
        ker = base.startswith(("vol2_", "pilot_"))
        for cid, it in (d.get("items") or {}).items():
            secs = it.get("sections") if isinstance(it, dict) else None
            if secs is None and isinstance(it, dict):
                secs = [v for v in it.values() if isinstance(v, list)]
                secs = [s for lst in secs for s in lst if isinstance(s, dict)]
            school = cid.split(":", 1)[1] if cid.startswith("school:") else ""
            comp = "" if school else cid
            flat = comp in FLAT_IDS
            for s in secs or []:
                t = s.get("text") or ""
                if school and not re.search(r"плотн|узл", t.lower()): continue
                if not school and (s.get("title") or "") != "Техника" and not re.search(r"плотн", t.lower()): continue
                prs = density_pairs(t)
                if school and "muradov2013" in base and len(prs) > 2: prs = prs[-2:]   # глава и приложение расходятся — берём приложение
                wt = W_SCHOOL if school else (W_KERIMOV if ker else W_BOOK)
                for w, l in prs:
                    dens.append({"kind": "flat" if flat else "pile", "comp": comp, "school": school, "w": float(w), "l": float(l),
                                 "wt": wt, "src": "%s:%s" % (base[:-5], cid)})
                for w, l in size_pairs(t):
                    sizes.append({"comp": comp, "school": school, "w": float(w), "l": float(l), "wt": wt})
    return dens, sizes


# ---------------- статистика ----------------
def wq(vals, q):
    """взвешенный квантиль: vals — [(v, wt)]"""
    vs = sorted(vals); tot = sum(w for _, w in vs)
    if not vs: return None
    acc = 0.0
    for v, w in vs:
        acc += w
        if acc >= q * tot - 1e-9: return v
    return vs[-1][0]


def summarize(ev, keys=("w", "l")):
    out = {"n": len(ev), "wt": round(sum(e["wt"] for e in ev), 2)}
    for k in keys:
        vals = [(e[k], e["wt"]) for e in ev]
        out[k] = [round(wq(vals, 0.1), 1), round(wq(vals, 0.5), 1), round(wq(vals, 0.9), 1)]
    return out


def build():
    dens, sizes = collect()
    comp_school = {}
    dic = jload(os.path.join(CPS, "models", "dictionary.json"), {}) or {}
    for it in dic.get("items", []):
        sc = [s for s in it.get("schools") or [] if s]
        if sc: comp_school[it["id"]] = sc
    for e in dens + sizes:                    # школа по типу ковра, если у замера её нет
        if not e["school"] and e["comp"] in comp_school and len({SCHOOL_GROUP.get(s, s) for s in comp_school[e["comp"]]}) == 1:
            e["school"] = comp_school[e["comp"]][0]

    pile = [e for e in dens if e["kind"] == "pile" and PILE_MIN <= e["w"] <= PILE_MAX and PILE_MIN <= e["l"] <= PILE_MAX]
    flat = [e for e in dens if e["kind"] == "flat"]

    def group(ev, key):
        g = collections.defaultdict(list)
        for e in ev:
            k = key(e)
            if k: g[k].append(e)
        return {k: summarize(v) for k, v in sorted(g.items())}

    tab = {
        "_about": "T-038: плотность узлов (узлов на 10 см; w — по ширине, l — рядов по длине) и типичные размеры (см; w — ширина, "
                  "l — длина) по типу ковра, школе и группе Керимова. [q10, медиана, q90], n — число свидетельств, wt — их вес. "
                  "Собрано cps/tools/build_knot_density.py из замеров Gans-Ruedin 1986, Мурадова 2010 и разделов «Техника» "
                  "описаний (Керимов т. II, Мурадов 2008/2013, симпозиум 2007). Черновик: книги, человеком не сверено.",
        "unit": "knots_per_10cm",
        "pile": {
            "comp": group(pile, lambda e: e["comp"]),
            "school": group(pile, lambda e: e["school"]),
            "group": group(pile, lambda e: SCHOOL_GROUP.get(e["school"], "")),
            "all": summarize(pile),
        },
        "flat": {"all": summarize(flat) if flat else None},
        "size_cm": {
            "comp": group(sizes, lambda e: e["comp"]),
            "school": group(sizes, lambda e: e["school"]),
            "group": group(sizes, lambda e: SCHOOL_GROUP.get(e["school"], "")),
            "all": summarize(sizes),
        },
        "comp_school": {k: v for k, v in sorted(comp_school.items())},
        "sources": sorted({e["src"].split(" ")[0].split(":")[0] for e in dens}),
    }
    return tab, dens


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    tab, dens = build()
    P = tab["pile"]
    print("свидетельств: ворсовые %d, безворсовые %d" % (P["all"]["n"], (tab["flat"]["all"] or {}).get("n", 0)))
    print("все ворсовые  w=%s  l=%s" % (P["all"]["w"], P["all"]["l"]))
    for k, v in P["group"].items(): print("  группа %-13s n=%3d  w=%s l=%s" % (k, v["n"], v["w"], v["l"]))
    for k, v in P["school"].items(): print("  школа  %-13s n=%3d  w=%s l=%s" % (k, v["n"], v["w"], v["l"]))
    print("типов ковра с плотностью: %d, с размерами: %d" % (len(P["comp"]), len(tab["size_cm"]["comp"])))
    if not a.check:
        json.dump(tab, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("→", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
