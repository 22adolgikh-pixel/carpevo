"""Wave 5 Track A1: Unified Colab T4 runner for top Wave 4 hypotheses (T-108+T-113 -> T-109 -> T-114) + T-118 weekly_cycle.

Usage in Colab T4:
    %env CPS_KEY=<observer-key>
    %cd /content/carpevo
    !python3 cps/tools/colab/run_wave4_all.py --label "week1_wave4" --write-growth
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from typing import List, Tuple

STAGES: List[Tuple[str, str, str]] = [
    ("t108", "cps/tools/colab/t108_scheme_photo_bridge_colab.py", "cps/tools/bench/preds/t108_t2.jsonl"),
    ("t109", "cps/tools/colab/t109_metric_learning_colab.py", "cps/tools/bench/preds/t109_t2.jsonl"),
    ("t114", "cps/tools/colab/t114_birefnet_edge_colab.py", "cps/tools/bench/preds/t114_t5.jsonl"),
]


def merge_preds(paths: List[str], out_path: str) -> int:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as w:
        for p in paths:
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as f:
                for ln in f:
                    s = ln.strip()
                    if s:
                        w.write(s + "\n")
                        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated stage ids to run (e.g. t108,t109)")
    ap.add_argument("--skip", default="", help="Comma-separated stage ids to skip")
    ap.add_argument("--label", default="wave4_colab")
    ap.add_argument("--merged-pred", default="cps/tools/bench/preds/wave4_merged.jsonl")
    ap.add_argument("--write-growth", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    only = {s.strip() for s in a.only.split(",") if s.strip()}
    skip = {s.strip() for s in a.skip.split(",") if s.strip()}

    produced: List[str] = []
    for sid, script, pred_out in STAGES:
        if only and sid not in only:
            continue
        if sid in skip:
            continue
        t0 = time.time()
        print(f"=== [{sid}] {script} ===", flush=True)
        if not a.dry_run:
            rc = subprocess.call([sys.executable, script])
            if rc != 0:
                print(f"WARNING: stage {sid} exited with code {rc}", flush=True)
        if os.path.exists(pred_out):
            produced.append(pred_out)
        print(f"=== [{sid}] finished in {time.time() - t0:.1f}s ===", flush=True)

    if produced and not a.dry_run:
        n = merge_preds(produced, a.merged_pred)
        print(f"Merged {n} prediction rows -> {a.merged_pred}", flush=True)
        cmd = [sys.executable, "-m", "cps.tools.weekly_cycle", "--pred", a.merged_pred, "--label", a.label]
        if a.write_growth:
            cmd.append("--write-growth")
        subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
