"""T-104: подсчёт метрик бенчмарка Latif с бутстрэп-интервалами.

    python3 -m cps.tools.bench.score --gold cps/tools/bench/gold.json \
        --pred cps/tools/bench/preds/latif_hist.jsonl --split test [--vs preds/gemini.jsonl]

Формат предсказаний — JSONL, по строке на пример (рамки [x, y, w, h] в долях изображения 0–1):
  {"task":"T1","rid":…,"group":…,"boxes":[[x,y,w,h],…]}
  {"task":"T2","rid":…,"group":…,"top3":["name1","name2","name3"]}
  {"task":"T3","rid":…,"ranking":[rid1,…,rid20],"boxes":{rid:[x,y,w,h]}}
  {"task":"T4","a":…,"b":…,"p":0.83}
  {"task":"T5","rid":…,"quad":[[x,y]×4]}   # порядок: ЛВ, ПВ, ПН, ЛН
  {"task":"T6","rid":…,"school":…}
Пример без предсказания считается промахом (не выбрасывается).
Бутстрэп — по коврам (кластер = ковёр), 2 000 повторов, seed фиксирован.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict

B = 2000
SEED = 7


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def match_count(preds, targets, thr=0.5):
    """Жадное сопоставление один-к-одному по IoU."""
    pairs = sorted(((iou(p, t), i, j) for i, p in enumerate(preds) for j, t in enumerate(targets)), reverse=True)
    up, ut, n = set(), set(), 0
    for v, i, j in pairs:
        if v < thr:
            break
        if i in up or j in ut:
            continue
        up.add(i), ut.add(j)
        n += 1
    return n


def quad_worst(pred, gold):
    """Ошибка худшего угла в долях короткой стороны ковра (по эталонному четырёхугольнику)."""
    sides = [math.dist(gold[i], gold[(i + 1) % 4]) for i in range(4)]
    short = min((sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2) or 1e-9
    return max(math.dist(p, g) for p, g in zip(pred, gold)) / short


def per_example(task, gold_rows, preds):
    """Список (ключ_ковра, {метрика: значение}) по каждому примеру эталона."""
    out = []
    if task == "T1":
        idx = {(p["rid"], p["group"]): p for p in preds}
        for g in gold_rows:
            p = idx.get((g["rid"], g["group"]))
            targets = [t for t in g["targets"] if iou(t, g["exemplar"]) < 0.5]  # образец не считается находкой
            boxes = [b for b in (p or {}).get("boxes", []) if iou(b, g["exemplar"]) < 0.5]
            m = match_count(boxes, targets)
            out.append((g["rid"], {"tp": m, "n_pred": len(boxes), "n_gold": len(targets)}))
    elif task == "T2":
        idx = {(p["rid"], p["group"]): p for p in preds}
        for g in gold_rows:
            top = (idx.get((g["rid"], g["group"])) or {}).get("top3", [])
            out.append((g["rid"], {"top1": float(top[:1] == [g["name"]]), "top3": float(g["name"] in top[:3])}))
    elif task == "T3":
        idx = {p["rid"]: p for p in preds}
        for g in gold_rows:
            p = idx.get(g["rid"]) or {}
            rank = p.get("ranking", [])
            pos = set(g["positives"])
            hits = [i for i, r in enumerate(rank) if r in pos]
            ap, k = 0.0, 0
            for i, r in enumerate(rank):
                if r in pos:
                    k += 1
                    ap += k / (i + 1)
            out.append((g["rid"], {"hit1": float(bool(hits) and hits[0] == 0), "hit5": float(bool(hits) and hits[0] < 5),
                                   "ap": ap / len(pos) if pos else 0.0}))
    elif task == "T4":
        idx = {tuple(sorted((p["a"], p["b"]))): p for p in preds}
        for g in gold_rows:
            p = idx.get(tuple(sorted((g["a"], g["b"]))))
            pr = p["p"] if p else 0.5
            out.append((g["a"], {"y": g["same"], "p": pr, "acc": float((pr >= 0.5) == bool(g["same"]))}))
    elif task == "T5":
        idx = {p["rid"]: p for p in preds}
        for g in gold_rows:
            p = idx.get(g["rid"])
            e = quad_worst(p["quad"], g["quad"]) if p and p.get("quad") else 1.0
            out.append((g["rid"], {"err": e, "le1": float(e <= 0.01), "le2": float(e <= 0.02)}))
    elif task == "T6":
        idx = {p["rid"]: p for p in preds}
        for g in gold_rows:
            p = idx.get(g["rid"]) or {}
            out.append((g["rid"], {"acc": float(p.get("school") == g["school"]), "y": g["school"], "yhat": p.get("school")}))
    return out


def auc(rows):
    pos = [r["p"] for r in rows if r["y"] == 1]
    neg = [r["p"] for r in rows if r["y"] == 0]
    if not pos or not neg:
        return float("nan")
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def aggregate(task, rows):
    vals = [v for _, v in rows]
    if not vals:
        return {}
    mean = lambda k: sum(v[k] for v in vals) / len(vals)
    if task == "T1":
        tp = sum(v["tp"] for v in vals)
        npd = sum(v["n_pred"] for v in vals)
        ng = sum(v["n_gold"] for v in vals)
        p = tp / npd if npd else 0.0
        r = tp / ng if ng else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
    if task == "T2":
        return {"top1": mean("top1"), "top3": mean("top3")}
    if task == "T3":
        return {"hit1": mean("hit1"), "hit5": mean("hit5"), "mAP": mean("ap")}
    if task == "T4":
        return {"acc": mean("acc"), "auc": auc(vals)}
    if task == "T5":
        errs = sorted(v["err"] for v in vals)
        return {"le1": mean("le1"), "le2": mean("le2"), "median_err": errs[len(errs) // 2]}
    if task == "T6":
        by = defaultdict(list)
        for v in vals:
            by[v["y"]].append(v["acc"])
        return {"acc": mean("acc"), "balanced_acc": sum(sum(x) / len(x) for x in by.values()) / len(by)}
    return {}


def bootstrap(task, rows, b=B, seed=SEED):
    by_rug = defaultdict(list)
    for k, v in rows:
        by_rug[k].append((k, v))
    keys = sorted(by_rug)
    rng = random.Random(seed)
    samples = defaultdict(list)
    for _ in range(b):
        res = []
        for _k in range(len(keys)):
            res += by_rug[keys[rng.randrange(len(keys))]]
        for m, x in aggregate(task, res).items():
            if x == x:
                samples[m].append(x)
    ci = {}
    for m, xs in samples.items():
        xs.sort()
        ci[m] = (xs[int(0.025 * len(xs))], xs[min(len(xs) - 1, int(0.975 * len(xs)))])
    return ci


def paired_p(task, rows_a, rows_b, metric, b=B, seed=SEED):
    """Односторонний парный бутстрэп: доля повторов, где A не лучше B."""
    ka = defaultdict(list)
    kb = defaultdict(list)
    for k, v in rows_a:
        ka[k].append((k, v))
    for k, v in rows_b:
        kb[k].append((k, v))
    keys = sorted(set(ka) & set(kb))
    rng = random.Random(seed)
    worse = 0
    for _ in range(b):
        pick = [keys[rng.randrange(len(keys))] for _ in keys]
        ra = sum((ka[k] for k in pick), [])
        rb = sum((kb[k] for k in pick), [])
        if aggregate(task, ra).get(metric, 0) <= aggregate(task, rb).get(metric, 0):
            worse += 1
    return worse / b


def load_preds(path):
    by = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            by[r["task"]].append(r)
    return by


def score(gold, preds, split="test", tasks=None):
    res = {}
    for task in tasks or ("T1", "T2", "T3", "T4", "T5", "T6"):
        rows_g = [g for g in gold.get(task, []) if g["split"] == split]
        if not rows_g or task not in preds:
            continue
        rows = per_example(task, rows_g, preds[task])
        res[task] = {"n": len(rows), "n_rugs": len({k for k, _ in rows}), "point": aggregate(task, rows), "ci95": bootstrap(task, rows)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="cps/tools/bench/gold.json")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--vs")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    gold = json.load(open(a.gold, encoding="utf-8"))
    pa = load_preds(a.pred)
    res = score(gold, pa, a.split)
    for t, r in res.items():
        line = ", ".join(f"{m} {v:.3f} [{r['ci95'].get(m, (float('nan'),) * 2)[0]:.3f}–{r['ci95'].get(m, (float('nan'),) * 2)[1]:.3f}]"
                         for m, v in r["point"].items())
        print(f"{t} (n={r['n']}, ковров {r['n_rugs']}): {line}")
    if a.vs:
        pb = load_preds(a.vs)
        for t in res:
            if t not in pb:
                continue
            rows_g = [g for g in gold[t] if g["split"] == a.split]
            ra, rb = per_example(t, rows_g, pa[t]), per_example(t, rows_g, pb[t])
            for m in res[t]["point"]:
                print(f"  {t}.{m}: p(A не лучше B) = {paired_p(t, ra, rb, m):.3f}")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
