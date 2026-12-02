#!/usr/bin/env python3
"""A/B benchmark of free OpenRouter vision models vs existing Gemini 3.8 Flash verdicts in staging/."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.tools.crawler.common import STAGING_DIR, polite_sleep
from cps.tools.crawler.curator import OpenRouterCurator

DEFAULT_MODELS = [
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
]


def load_sample(staging_dir: Path, n_ready: int = 4, n_rejected: int = 4) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []

    ready_dir = staging_dir / "ready_cards"
    for d in sorted(ready_dir.iterdir()):
        if not d.is_dir():
            continue
        img = d / "image.jpg"
        if not img.exists():
            img = d / "image_raw.jpg"
        card_path = d / "card.json"
        meta_path = d / "meta_raw.json"
        if not (img.exists() and card_path.exists()):
            continue
        card = json.loads(card_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        samples.append(
            {
                "hash_id": d.name,
                "image_path": img,
                "meta_raw": meta,
                "baseline": {
                    "model": card.get("curator", {}).get("model_used", "gemini-3.8-flash"),
                    "accepted": True,
                    "frame": card.get("frame", ""),
                    "school": card.get("school", ""),
                    "technique": card.get("technique", ""),
                    "composition": card.get("composition", ""),
                },
            }
        )
        if len(samples) >= n_ready:
            break

    rej_dir = staging_dir / "rejected"
    rej_count = 0
    for d in sorted(rej_dir.iterdir()):
        if not d.is_dir():
            continue
        img = d / "image_raw.jpg"
        rej_path = d / "reject.json"
        meta_path = d / "meta_raw.json"
        if not (img.exists() and rej_path.exists()):
            continue
        rej = json.loads(rej_path.read_text(encoding="utf-8"))
        cat = rej.get("reject_category", "")
        if cat in ("duplicate", "superseded_by_higher_quality"):
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        samples.append(
            {
                "hash_id": d.name,
                "image_path": img,
                "meta_raw": meta,
                "baseline": {
                    "model": rej.get("model_used", "gemini-3.8-flash"),
                    "accepted": False,
                    "frame": "not_rug",
                    "reject_category": cat,
                    "school": "",
                    "technique": "",
                    "composition": "",
                },
            }
        )
        rej_count += 1
        if rej_count >= n_rejected:
            break

    return samples


def eval_model(model_id: str, samples: List[Dict[str, Any]], delay: float) -> Dict[str, Any]:
    curator = OpenRouterCurator(model=model_id, delay=delay)
    curator.fallback_models = ()  # disable fallback during A/B benchmark so we measure exact model
    rows: List[Dict[str, Any]] = []
    gate_match = 0
    frame_match = 0
    school_match = 0
    tech_match = 0
    errors = 0
    total_s = 0.0

    for idx, item in enumerate(samples, start=1):
        t0 = time.monotonic()
        try:
            verdict, orig_w, orig_h, used = curator.analyze_item(item["image_path"], item["meta_raw"])
            accepted, payload = curator.build_decision(
                item["hash_id"], item["meta_raw"], verdict, orig_w, orig_h, used
            )
            dt = time.monotonic() - t0
            total_s += dt
            base = item["baseline"]
            g_ok = accepted == base["accepted"]
            pred_frame = payload.get("frame", "not_rug") if accepted else "not_rug"
            f_ok = pred_frame == base["frame"]
            s_ok = accepted and base["accepted"] and (payload.get("school", "") == base["school"])
            t_ok = accepted and base["accepted"] and (payload.get("technique", "") == base["technique"])

            gate_match += int(g_ok)
            frame_match += int(f_ok)
            school_match += int(s_ok)
            tech_match += int(t_ok)

            rows.append(
                {
                    "hash_id": item["hash_id"],
                    "status": "ok",
                    "latency_s": round(dt, 2),
                    "baseline_accepted": base["accepted"],
                    "pred_accepted": accepted,
                    "gate_match": g_ok,
                    "baseline_frame": base["frame"],
                    "pred_frame": pred_frame,
                    "baseline_school": base["school"],
                    "pred_school": payload.get("school", "") if accepted else "",
                    "baseline_technique": base["technique"],
                    "pred_technique": payload.get("technique", "") if accepted else "",
                    "reject_category": "" if accepted else payload.get("reject_category", ""),
                }
            )
        except Exception as exc:
            dt = time.monotonic() - t0
            total_s += dt
            errors += 1
            rows.append(
                {
                    "hash_id": item["hash_id"],
                    "status": "error",
                    "latency_s": round(dt, 2),
                    "error": str(exc)[:220],
                }
            )
        if idx < len(samples):
            polite_sleep(delay)

    ok_n = len(samples) - errors
    n_pos_both = sum(1 for r in rows if r.get("status") == "ok" and r["baseline_accepted"])
    return {
        "model": model_id,
        "total": len(samples),
        "ok": ok_n,
        "errors": errors,
        "gate_acc": round(gate_match / ok_n, 3) if ok_n else 0.0,
        "frame_acc": round(frame_match / ok_n, 3) if ok_n else 0.0,
        "school_match_on_pos": f"{school_match}/{n_pos_both}",
        "tech_match_on_pos": f"{tech_match}/{n_pos_both}",
        "avg_latency_s": round(total_s / len(samples), 2) if samples else 0.0,
        "rows": rows,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n-ready", type=int, default=4)
    p.add_argument("--n-rejected", type=int, default=4)
    p.add_argument("--delay", type=float, default=1.5)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--out-json", default=str(REPO_ROOT / "eval_out" / "openrouter_curator_ab.json"))
    args = p.parse_args()

    samples = load_sample(STAGING_DIR, n_ready=args.n_ready, n_rejected=args.n_rejected)
    results = []
    for m in args.models:
        print(f"=== Evaluating {m} on {len(samples)} items ===", flush=True)
        res = eval_model(m, samples, delay=args.delay)
        print(
            f"  ok={res['ok']}/{res['total']} errors={res['errors']} "
            f"gate_acc={res['gate_acc']} frame_acc={res['frame_acc']} "
            f"school={res['school_match_on_pos']} tech={res['tech_match_on_pos']} "
            f"avg_s={res['avg_latency_s']}",
            flush=True,
        )
        results.append(res)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"samples": len(samples), "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
