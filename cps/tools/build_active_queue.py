"""T-106: собрать план очереди активного обучения для /m (`DATA/active_queue.json`).

    python3 -m cps.tools.build_active_queue --dv3 dv3.npz --data <cps-data>/data --out active_queue.json

dv3.npz — `/api/open/dv3.npz` (ключ-наблюдатель): ids, E[n, 2, 1536] (фото, выпрямленный).
Берётся выпрямленный ковёр (E[:, 1]). Размеченный = есть подтверждённые человеком рамки.
Задача «marks» (элементы): пока меток < 500 групп — TypiClust по коврам.
Включение в /m: `/api/micro/next?order=active` (в неделю B; в неделю A — без параметра).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from cps import active_queue as aq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dv3", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--out", default="active_queue.json")
    a = ap.parse_args()
    z = np.load(a.dv3)
    ids = [str(x) for x in z["ids"]]
    E = z["E"].astype(np.float32)
    E = E[:, 1] if E.ndim == 3 else E
    cards = {}
    for f in glob.glob(os.path.join(a.data, "rugs", "*.json")):
        d = json.load(open(f, encoding="utf-8"))
        cards[d["id"]] = d
    keep = [i for i, r in enumerate(ids) if r in cards and (cards[r].get("layout") or {}).get("quad_status") in ("confirmed", "accepted", "edited")
            and cards[r].get("frame") in (None, "whole")]
    ids = [ids[i] for i in keep]
    E = E[keep]
    labeled = [any(m.get("status") == "confirmed" for m in cards[r].get("marks") or []) for r in ids]
    n_groups = sum(len({m.get("group") for m in cards[r].get("marks") or [] if m.get("status") == "confirmed"}) for r in ids)
    p = aq.plan(ids, E, labeled, n_groups, budget=a.budget, exclude=aq.bench_exclude())
    out = {"t": int(time.time()), "marks": {**p, "n_labeled_rugs": int(sum(labeled)), "n_groups": n_groups, "n_pool": len(ids)}}
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"marks: {p['mode']}, {len(p['order'])} ковров (размечено {sum(labeled)} из {len(ids)}, групп {n_groups}) → {a.out}")


if __name__ == "__main__":
    main()
