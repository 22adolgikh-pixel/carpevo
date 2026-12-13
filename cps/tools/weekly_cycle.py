"""T-118: Еженедельный цикл «учитель → псевдометки → проверка в /m → ученик».

    python3 -m cps.tools.weekly_cycle --pred preds.jsonl --label "week1" \
        [--gold cps/tools/bench/gold.json] [--conformal cps/models/conformal_accept_v1.json] \
        [--growth eval_out/latif_growth.jsonl] [--write-growth]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import random
from typing import Any, Dict, Iterable, List, Optional, Tuple

from cps import conformal_accept as ca
from cps.tools.bench.score import load_preds, score


def split_proposals_conformal(
    proposals: Iterable[Dict[str, Any]],
    model: Dict[str, Any],
    *,
    audit_frac: float = 0.05,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Split machine proposals into auto_accept, 5% blind audit, and /m review_queue."""
    rng = random.Random(seed)
    auto_accept: List[Dict[str, Any]] = []
    audit_sample: List[Dict[str, Any]] = []
    review_queue: List[Dict[str, Any]] = []

    for p in proposals:
        q_name = str(p.get("queue") or "repeats")
        sc = p.get("score")
        if ca.accept(model, q_name, float(sc) if sc is not None else None):
            if rng.random() < audit_frac:
                audit_sample.append(p)
            else:
                auto_accept.append(p)
        else:
            review_queue.append(p)

    return {
        "auto_accept": auto_accept,
        "audit_sample": audit_sample,
        "review_queue": review_queue,
    }


def check_promotion_gate(
    prev_bench: Optional[Dict[str, Any]],
    curr_bench: Dict[str, Any],
) -> Tuple[bool, Dict[str, Any]]:
    """T-118 promotion rule: at least one metric lower CI > prev lower CI, and no significant regression."""
    if not prev_bench:
        return True, {"reason": "no_previous_baseline", "improved": [], "regressed": []}

    improved: List[str] = []
    regressed: List[str] = []
    for task, curr_metrics in curr_bench.items():
        prev_metrics = prev_bench.get(task) or {}
        for m, cv in curr_metrics.items():
            pv = prev_metrics.get(m)
            if not (isinstance(cv, list) and len(cv) >= 3 and isinstance(pv, list) and len(pv) >= 3):
                continue
            # Lower CI improved
            if float(cv[1]) > float(pv[1]):
                improved.append(f"{task}.{m}")
            # Significant regression: current upper CI < previous lower CI
            if float(cv[2]) < float(pv[1]):
                regressed.append(f"{task}.{m}")

    ok = len(improved) >= 1 and len(regressed) == 0
    return ok, {"improved": improved, "regressed": regressed}


def run_cycle(
    *,
    pred_path: str,
    label: str,
    gold_path: str = "cps/tools/bench/gold.json",
    conformal_path: str = "cps/models/conformal_accept_v1.json",
    growth_path: str = "eval_out/latif_growth.jsonl",
    ops: Optional[Dict[str, Any]] = None,
    write_growth: bool = False,
) -> Dict[str, Any]:
    """Run T-104 scoring, T-118 promotion gate check, and optionally append to latif_growth.jsonl."""
    gold_raw = open(gold_path, "rb").read()
    gold = json.loads(gold_raw)
    res = score(gold, load_preds(pred_path), "test")
    curr_bench = {
        t: {
            "n": r["n"],
            **{m: [round(v, 4), *[round(x, 4) for x in r["ci95"].get(m, (v, v))]] for m, v in r["point"].items()},
        }
        for t, r in res.items()
    }

    prev_bench = None
    if os.path.exists(growth_path):
        with open(growth_path, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if lines:
            prev_bench = json.loads(lines[-1]).get("bench")

    promote, gate_info = check_promotion_gate(prev_bench, curr_bench)
    row: Dict[str, Any] = {
        "date": dt.date.today().isoformat(),
        "label": label,
        "gold_sha1": hashlib.sha1(gold_raw).hexdigest()[:12],
        "bench": curr_bench,
        "promote": promote,
        "gate": gate_info,
    }
    if ops:
        row["ops"] = ops

    if write_growth:
        os.makedirs(os.path.dirname(growth_path) or ".", exist_ok=True)
        with open(growth_path, "a", encoding="utf-8") as w:
            w.write(json.dumps(row, ensure_ascii=False) + "\n")

    conformal = ca.load_model(conformal_path) if os.path.exists(conformal_path) else {"queues": {}}
    active_queues = [k for k, v in (conformal.get("queues") or {}).items() if v.get("threshold") is not None]
    return {"row": row, "promote": promote, "gate": gate_info, "active_conformal_queues": active_queues}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--gold", default="cps/tools/bench/gold.json")
    ap.add_argument("--conformal", default="cps/models/conformal_accept_v1.json")
    ap.add_argument("--growth", default="eval_out/latif_growth.jsonl")
    ap.add_argument("--ops")
    ap.add_argument("--write-growth", action="store_true")
    a = ap.parse_args()
    ops_data = json.load(open(a.ops, encoding="utf-8")) if a.ops else None
    out = run_cycle(
        pred_path=a.pred,
        label=a.label,
        gold_path=a.gold,
        conformal_path=a.conformal,
        growth_path=a.growth,
        ops=ops_data,
        write_growth=a.write_growth,
    )
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
