"""T-104 / T-119: еженедельный прогон бенчмарка и запись строки роста Latif.

    python3 -m cps.tools.bench.weekly --pred cps/tools/bench/preds/latif_hist.jsonl \
        --label "latif_hist" [--ops ops.json]

Пишет одну строку в eval_out/latif_growth.jsonl: дата, метка версии, метрики Т1–Т6
с 95 % CI и (если дан --ops) операционные показатели недели: доля принятых без правки,
покрытие автоприёма, ошибка аудита, минуты эксперта на ковёр, имён с ≥ 5 примерами.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os

from cps.tools.bench.score import load_preds, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="cps/tools/bench/gold.json")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--ops")
    ap.add_argument("--out", default="eval_out/latif_growth.jsonl")
    a = ap.parse_args()
    gold_raw = open(a.gold, "rb").read()
    gold = json.loads(gold_raw)
    res = score(gold, load_preds(a.pred), "test")
    row = {
        "date": dt.date.today().isoformat(),
        "label": a.label,
        "gold_sha1": hashlib.sha1(gold_raw).hexdigest()[:12],
        "bench": {t: {"n": r["n"], **{m: [round(v, 4), *[round(x, 4) for x in r["ci95"].get(m, (v, v))]]
                                      for m, v in r["point"].items()}} for t, r in res.items()},
    }
    if a.ops:
        row["ops"] = json.load(open(a.ops, encoding="utf-8"))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as w:
        w.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
