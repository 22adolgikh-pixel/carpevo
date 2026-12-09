"""T-104: исторический замер Latif по тому, что уже записано в карточках (без сервера и картинок).

Это НЕ перезапуск моделей, а «что машина предложила тогда»:
  T1 — все рамки группы, у которых есть машинный источник (поиск повторов, сеть, симметрия,
       ночной поиск), в исходном положении машины (box0, если человек двигал рамку);
       включая отклонённые человеком. Образец не считается.
  T5 — углы сети уточнения (auto.ref_quad), посчитанные ДО ответа человека, то есть сеть
       того времени этот ковёр не видела в обучении.
Ограничение Т1: часть предложений получена после нескольких подтверждённых образцов
(поиск растёт с разметкой), поэтому это оценка сверху для режима «один образец».
Честный перезапуск с одним образцом — `run_latif_live.py` (нужен ключ-наблюдатель).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

MACHINE = {"1", "embed", "sym", "xfind", "cluster", "kerimov"}


def machine_boxes(card, group):
    out = []
    for m in card.get("marks") or []:
        if (m.get("group") or m["id"]) != group:
            continue
        mach = str(m.get("machine"))
        if mach not in MACHINE and "машина" not in str(m.get("by", "")):
            continue
        out.append(m.get("box0") or m["box"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gold", default="cps/tools/bench/gold.json")
    ap.add_argument("--out", default="cps/tools/bench/preds/latif_hist.jsonl")
    a = ap.parse_args()
    gold = json.load(open(a.gold, encoding="utf-8"))
    cards = {}
    for f in glob.glob(os.path.join(a.data, "rugs", "*.json")):
        d = json.load(open(f, encoding="utf-8"))
        cards[d["id"]] = d
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    n = 0
    with open(a.out, "w", encoding="utf-8") as w:
        for g in gold["T1"]:
            c = cards.get(g["rid"])
            if c is None:
                continue
            w.write(json.dumps({"task": "T1", "rid": g["rid"], "group": g["group"], "boxes": machine_boxes(c, g["group"])}) + "\n")
            n += 1
        for g in gold["T5"]:
            if g.get("machine_ref_quad"):
                w.write(json.dumps({"task": "T5", "rid": g["rid"], "quad": g["machine_ref_quad"]}) + "\n")
                n += 1
    print(f"{n} строк → {a.out}")


if __name__ == "__main__":
    main()
