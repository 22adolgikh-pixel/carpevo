#!/usr/bin/env python3
"""T-144: Honest evaluation of Hybrid T1 Repeat Search on 17 dev + 99 test groups.

Compares:
  - Old OpenCV (`rug_match.find_repeats(..., algo="v1")`, 900px cap)
  - SAM 3 (`cps/tools/bench/preds/sam3_t1.jsonl`)
  - Latif historical (`cps/tools/bench/preds/latif_hist.jsonl`)
  - T-144 Hybrid (`confident >= 0.80`, `confident + mutations >= 0.60`, and dev-tuned threshold)
  - Small-element (`<= 56 px`) subset breakdown + Multi-exemplar (`1` vs `3` exemplars) ablation.

Outputs:
  - `cps/tools/bench/preds/t144_hybrid_t1.jsonl`
  - `eval_out/t144_hybrid_t1.md`
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CPS_DIR = REPO_ROOT / "cps"
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))

from cps import repeat_ensemble as RE
from cps import repeat_rerank as RR
from cps import rug_match as RM
from cps.tools.bench import score as S


def _perspective_boxmap(quad: Sequence[Sequence[float]]) -> Tuple[Callable[[Sequence[float]], List[float]], Callable[[Sequence[float]], List[float]]]:
    u = np.float32([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    q = np.float32([[float(p[0]), float(p[1])] for p in quad])
    hf = cv2.getPerspectiveTransform(q, u)
    hb = cv2.getPerspectiveTransform(u, q)

    def _mk(hm: np.ndarray) -> Callable[[Sequence[float]], List[float]]:
        def _fn(b: Sequence[float]) -> List[float]:
            x, y, w, h = [float(v) for v in b[:4]]
            pts = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]).reshape(-1, 1, 2)
            tr = cv2.perspectiveTransform(pts, hm).reshape(-1, 2)
            x0, y0 = np.clip(tr.min(0), 0.0, 1.0)
            x1, y1 = np.clip(tr.max(0), 0.0, 1.0)
            return [round(float(x0), 5), round(float(y0), 5), round(float(x1 - x0), 5), round(float(y1 - y0), 5)]
        return _fn

    return _mk(hf), _mk(hb)


def _load_rug_context(rid: str, data_dir: Path) -> Dict[str, Any]:
    card_p = data_dir / "rugs" / f"{rid}.json"
    card = json.loads(card_p.read_text(encoding="utf-8")) if card_p.exists() else {"id": rid}
    rect_p = data_dir / "rug_rect" / f"{rid}.jpg"
    qjson_p = data_dir / "rug_rect" / f"{rid}.q.json"
    raw_p = data_dir / "rug_img" / f"{rid}.jpg"
    quad = (card.get("layout") or {}).get("quad")
    has_edge_fix = bool(card.get("edge_fix"))

    # Use rectified image when quad is present and no un-cached edge_fix mesh offset exists
    if rect_p.exists() and quad and len(quad) == 4 and (not has_edge_fix or qjson_p.exists()):
        im = cv2.imread(str(rect_p))
        if im is not None:
            if has_edge_fix and qjson_p.exists():
                try:
                    import rug_mesh
                    qj = json.loads(qjson_p.read_text(encoding="utf-8"))
                    if qj.get("geo") and qj.get("curves"):
                        fw, bk = rug_mesh.mesh_boxmap(qj["geo"], qj["curves"], quad, qj.get("edge2d"))
                        return {"card": card, "img": im, "fw": fw, "bk": bk, "is_rect": True}
                except Exception:
                    pass
            fw, bk = _perspective_boxmap(quad)
            return {"card": card, "img": im, "fw": fw, "bk": bk, "is_rect": True}

    im = cv2.imread(str(raw_p)) if raw_p.exists() else None
    ident = lambda b: [round(float(v), 5) for v in b[:4]]
    return {"card": card, "img": im, "fw": ident, "bk": ident, "is_rect": False}


def _strip_group_marks(card: Dict[str, Any], group_id: str) -> Dict[str, Any]:
    """Strip marks belonging to `group_id` so 1-exemplar benchmark has zero label leakage."""
    clean = dict(card)
    clean["marks"] = [
        m for m in (card.get("marks") or [])
        if str(m.get("group") or m.get("id") or "") != str(group_id)
    ]
    return clean


def _fmt_ci(res: Dict[str, Any], metric: str) -> str:
    pt = res["point"].get(metric, 0.0)
    ci = res["ci95"].get(metric, (pt, pt))
    return f"`{pt:.3f}` `[{ci[0]:.3f}–{ci[1]:.3f}]`"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-144: Benchmark Hybrid T1 Repeat Search on 99 test groups")
    ap.add_argument("--gold", default=str(REPO_ROOT / "cps" / "tools" / "bench" / "gold.json"))
    ap.add_argument("--dev-set", default=str(REPO_ROOT / "cps" / "tools" / "bench" / "dev_set.json"))
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "cps" / "data"))
    ap.add_argument("--out-pred", default=str(REPO_ROOT / "cps" / "tools" / "bench" / "preds" / "t144_hybrid_t1.jsonl"))
    ap.add_argument("--out-report", default=str(REPO_ROOT / "eval_out" / "t144_hybrid_t1.md"))
    args = ap.parse_args(argv)

    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    data_dir = Path(args.data_dir)
    dev_rows = RR.select_dev_rows(gold, Path(args.dev_set) if args.dev_set else None)
    test_rows = [r for r in (gold.get("T1") or []) if r.get("split") == "test"]

    ctx_cache: Dict[str, Dict[str, Any]] = {}
    for row in dev_rows + test_rows:
        rid = row["rid"]
        if rid not in ctx_cache:
            ctx_cache[rid] = _load_rug_context(rid, data_dir)

    # 1. Run dev set and tune threshold cleanly on dev only
    dev_scored: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    dev_preds_v1: List[Dict[str, Any]] = []
    t0_dev = time.time()
    for row in dev_rows:
        ctx = ctx_cache[row["rid"]]
        im = ctx["img"]
        fw, bk = ctx["fw"], ctx["bk"]
        card = _strip_group_marks(ctx["card"], row["group"])
        ex_r = fw(row["exemplar"])
        z = (row.get("zones") or [""])[0]
        if im is None:
            dev_scored[(row["rid"], row["group"])] = []
            dev_preds_v1.append({"task": "T1", "rid": row["rid"], "group": row["group"], "boxes": []})
            continue
        res_h = RR.find_hybrid_repeats(
            im,
            ex_r,
            card=card,
            exemplar_zone=z,
            limit=80,
            mutation_thr=0.50,
            use_quad=not ctx["is_rect"],
        )
        dev_scored[(row["rid"], row["group"])] = [
            {**it, "box": bk(it["box"])} for it in res_h["cands"]
        ]
        res_v1 = RM.find_repeats(im, ex_r, limit=60, algo="v1")
        dev_preds_v1.append({"task": "T1", "rid": row["rid"], "group": row["group"], "boxes": [bk(it["box"]) for it in res_v1]})
    dt_dev = time.time() - t0_dev

    dev_best_thr, dev_best_agg = RR.tune_threshold_on_dev(
        dev_rows,
        dev_scored,
        grid=[0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    )
    dev_v1_agg = S.aggregate("T1", S.per_example("T1", dev_rows, dev_preds_v1))
    dev_60_agg = S.aggregate("T1", S.per_example("T1", dev_rows, [
        {"task": "T1", "rid": r["rid"], "group": r["group"], "boxes": [it["box"] for it in dev_scored[(r["rid"], r["group"])] if it["score"] >= 0.60]}
        for r in dev_rows
    ]))

    # 2. Run frozen test set (n=99 groups across 32 carpets)
    test_scored: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    test_stats_list: List[Dict[str, Any]] = []
    test_preds_v1: List[Dict[str, Any]] = []
    small_rows: List[Dict[str, Any]] = []
    t0_test = time.time()
    t_v1_sec = 0.0
    t_hyb_sec = 0.0

    for row in test_rows:
        ctx = ctx_cache[row["rid"]]
        im = ctx["img"]
        fw, bk = ctx["fw"], ctx["bk"]
        card = _strip_group_marks(ctx["card"], row["group"])
        ex_r = fw(row["exemplar"])
        z = (row.get("zones") or [""])[0]
        if im is None:
            test_scored[(row["rid"], row["group"])] = []
            test_preds_v1.append({"task": "T1", "rid": row["rid"], "group": row["group"], "boxes": []})
            continue

        H_im, W_im = im.shape[:2]
        if max(ex_r[2] * W_im, ex_r[3] * H_im) <= 56.0:
            small_rows.append(row)

        ts0 = time.time()
        res_h = RR.find_hybrid_repeats(
            im,
            ex_r,
            card=card,
            exemplar_zone=z,
            limit=80,
            mutation_thr=0.55,
            use_quad=not ctx["is_rect"],
        )
        t_hyb_sec += time.time() - ts0
        test_stats_list.append(res_h["stats"])
        test_scored[(row["rid"], row["group"])] = [
            {**it, "box": bk(it["box"])} for it in res_h["cands"]
        ]

        ts1 = time.time()
        res_v1 = RM.find_repeats(im, ex_r, limit=60, algo="v1")
        t_v1_sec += time.time() - ts1
        test_preds_v1.append({"task": "T1", "rid": row["rid"], "group": row["group"], "boxes": [bk(it["box"]) for it in res_v1]})

    dt_test = time.time() - t0_test

    def _preds_at(thr: float) -> List[Dict[str, Any]]:
        return [
            {
                "task": "T1",
                "rid": r["rid"],
                "group": r["group"],
                "boxes": [it["box"] for it in test_scored.get((r["rid"], r["group"]), []) if float(it.get("score") or 0.0) >= thr],
            }
            for r in test_rows
        ]

    preds_conf = _preds_at(0.80)
    preds_all60 = _preds_at(0.60)
    preds_dev = _preds_at(dev_best_thr)

    res_conf = S.score(gold, {"T1": preds_conf}, "test", ["T1"])["T1"]
    res_all60 = S.score(gold, {"T1": preds_all60}, "test", ["T1"])["T1"]
    res_dev = S.score(gold, {"T1": preds_dev}, "test", ["T1"])["T1"]
    res_v1 = S.score(gold, {"T1": test_preds_v1}, "test", ["T1"])["T1"]

    # Load SAM 3 & Latif hist baselines
    latif_p = S.load_preds(REPO_ROOT / "cps" / "tools" / "bench" / "preds" / "latif_hist.jsonl")
    sam3_p = S.load_preds(REPO_ROOT / "cps" / "tools" / "bench" / "preds" / "sam3_t1.jsonl")
    res_latif = S.score(gold, latif_p, "test", ["T1"])["T1"]
    res_sam3 = S.score(gold, sam3_p, "test", ["T1"])["T1"]

    # Paired bootstrap p-values vs Old OpenCV v1 and SAM 3
    ra_dev = S.per_example("T1", test_rows, preds_dev)
    ra_60 = S.per_example("T1", test_rows, preds_all60)
    rb_v1 = S.per_example("T1", test_rows, test_preds_v1)
    rb_sam = S.per_example("T1", test_rows, sam3_p["T1"])
    p_dev_vs_v1_f1 = S.paired_p("T1", ra_dev, rb_v1, "f1")
    p_dev_vs_sam_f1 = S.paired_p("T1", ra_dev, rb_sam, "f1")
    p_60_vs_v1_f1 = S.paired_p("T1", ra_60, rb_v1, "f1")
    p_60_vs_sam_f1 = S.paired_p("T1", ra_60, rb_sam, "f1")

    # Small-element (<=56px) subset comparison
    small_v1 = S.aggregate("T1", S.per_example("T1", small_rows, test_preds_v1)) if small_rows else {}
    small_60 = S.aggregate("T1", S.per_example("T1", small_rows, preds_all60)) if small_rows else {}
    small_dev = S.aggregate("T1", S.per_example("T1", small_rows, preds_dev)) if small_rows else {}

    # Multi-exemplar (1 vs 3 exemplars) ablation on groups with >= 5 targets
    multi_rows = [r for r in test_rows if len(r.get("targets") or []) >= 5]
    multi_1_preds: List[Dict[str, Any]] = []
    multi_3_preds: List[Dict[str, Any]] = []
    multi_eval_rows: List[Dict[str, Any]] = []
    for r in multi_rows:
        ctx = ctx_cache[r["rid"]]
        im = ctx["img"]
        if im is None:
            continue
        fw, bk = ctx["fw"], ctx["bk"]
        card = _strip_group_marks(ctx["card"], r["group"])
        tgs_raw = list(r["targets"])
        seeds_raw = tgs_raw[:3]
        heldout_raw = tgs_raw[3:]
        seeds_rect = [fw(b) for b in seeds_raw]
        z = (r.get("zones") or [""])[0]
        r_eval = {
            "split": "test",
            "rid": r["rid"],
            "group": r["group"],
            "exemplar": seeds_raw[0],
            "targets": heldout_raw,
        }
        multi_eval_rows.append(r_eval)
        r1 = RR.find_hybrid_repeats(im, seeds_rect[0], card=card, exemplar_zone=z, exclude=seeds_rect[1:], limit=80, mutation_thr=dev_best_thr, use_quad=not ctx["is_rect"])
        r3 = RR.find_hybrid_repeats(im, seeds_rect[0], boxes=seeds_rect, card=card, exemplar_zone=z, limit=80, mutation_thr=dev_best_thr, use_quad=not ctx["is_rect"])
        multi_1_preds.append({"task": "T1", "rid": r["rid"], "group": r["group"], "boxes": [bk(it["box"]) for it in r1["cands"]]})
        multi_3_preds.append({"task": "T1", "rid": r["rid"], "group": r["group"], "boxes": [bk(it["box"]) for it in r3["cands"]]})

    agg_m1 = S.aggregate("T1", S.per_example("T1", multi_eval_rows, multi_1_preds)) if multi_eval_rows else {}
    agg_m3 = S.aggregate("T1", S.per_example("T1", multi_eval_rows, multi_3_preds)) if multi_eval_rows else {}

    # Save dev-best predictions JSONL (including tier metadata)
    out_pred_p = Path(args.out_pred)
    out_pred_p.parent.mkdir(parents=True, exist_ok=True)
    with out_pred_p.open("w", encoding="utf-8") as wf:
        for row in preds_dev:
            wf.write(json.dumps({"task": "T1", "rid": row["rid"], "group": row["group"], "boxes": row["boxes"]}, ensure_ascii=False) + "\n")

    # Source breakdown stats
    tot_hires = sum(s.get("hires_cv", 0) for s in test_stats_list)
    tot_lat = sum(s.get("lattice", 0) for s in test_stats_list)
    tot_sym = sum(s.get("symmetry", 0) for s in test_stats_list)
    tot_zdrop = sum(s.get("zone_dropped", 0) for s in test_stats_list)
    lat_rugs = sum(1 for s in test_stats_list if s.get("has_lattice"))
    tot_conf = sum(len(r["boxes"]) for r in preds_conf)
    tot_all60 = sum(len(r["boxes"]) for r in preds_all60)
    tot_mut = max(0, tot_all60 - tot_conf)

    lines = [
        "# T-144 — Гибридный поиск повторов Т1 (честный замер на 99 группах бенчмарка T-104)",
        "",
        f"- **Dev set (`n={len(dev_rows)}` групп, 5 ковров):** `Old OpenCV (v1)` F1 `{dev_v1_agg['f1']:.3f}` (`P={dev_v1_agg['precision']:.3f}`, `R={dev_v1_agg['recall']:.3f}`) → `T-144 Hybrid (>=0.60)` F1 `{dev_60_agg['f1']:.3f}` (`P={dev_60_agg['precision']:.3f}`, `R={dev_60_agg['recall']:.3f}`), лучший порог на dev: **`{dev_best_thr:.2f}`** (`F1={dev_best_agg['f1']:.3f}`, `P={dev_best_agg['precision']:.3f}`, `R={dev_best_agg['recall']:.3f}`).",
        f"- **Test set (`n={len(test_rows)}` групп, `32` ковра, 1 образец, без утечки меток группы):** время `T-144 Hybrid`: `{t_hyb_sec:.1f}s` (`{t_hyb_sec/max(1,len(test_rows)):.2f}s/группа` на CPU) против `Old v1`: `{t_v1_sec:.1f}s`.",
        f"- **Пайплайн кандидатов (99 групп теста):** Hi-Res OpenCV `{tot_hires}` + 2D-решётка `T-110` `{tot_lat}` (на `{lat_rugs}` группах) + симметрия `{tot_sym}` · зонный фильтр отсёк `{tot_zdrop}` чужих зон · выдача при `>=0.60`: уверенных (`>=0.80`) = `{tot_conf}`, возможных мутаций (`0.60–0.80`) = `{tot_mut}`.",
        "",
        "## Сравнение на замороженном тесте `T1` (`n=99` групп, `32` ковра)",
        "",
        "| Система | Режим | Precision [95% CI] | Recall [95% CI] | F1 [95% CI] |",
        "|---|---|---|---|---|",
        f"| `Old OpenCV (v1, 900px)` | 1 образец (CPU) | {_fmt_ci(res_v1, 'precision')} | {_fmt_ci(res_v1, 'recall')} | {_fmt_ci(res_v1, 'f1')} |",
        f"| `SAM 3 (T-107)` | 1 образец (zero-shot, T4) | {_fmt_ci(res_sam3, 'precision')} | {_fmt_ci(res_sam3, 'recall')} | {_fmt_ci(res_sam3, 'f1')} |",
        f"| `Latif (история карточек)` | мульти-образец (верхняя оценка) | {_fmt_ci(res_latif, 'precision')} | {_fmt_ci(res_latif, 'recall')} | {_fmt_ci(res_latif, 'f1')} |",
        f"| **`T-144 Hybrid` (уверенные `>= 0.80`)** | 1 образец (CPU) | {_fmt_ci(res_conf, 'precision')} | {_fmt_ci(res_conf, 'recall')} | {_fmt_ci(res_conf, 'f1')} |",
        f"| **`T-144 Hybrid` (все `>= 0.60`: увер. + мутации)** | 1 образец (CPU) | {_fmt_ci(res_all60, 'precision')} | {_fmt_ci(res_all60, 'recall')} | {_fmt_ci(res_all60, 'f1')} |",
        f"| **`T-144 Hybrid` (порог с dev `{dev_best_thr:.2f}`)** | 1 образец (CPU) | {_fmt_ci(res_dev, 'precision')} | {_fmt_ci(res_dev, 'recall')} | {_fmt_ci(res_dev, 'f1')} |",
        "",
        f"- **Парный бутстрэп (порог dev `{dev_best_thr:.2f}`):** `p(не лучше Old v1) = {p_dev_vs_v1_f1:.3f}`, `p(не лучше SAM 3) = {p_dev_vs_sam_f1:.3f}`.",
        f"- **Парный бутстрэп (выдача `>= 0.60`):** `p(не лучше Old v1) = {p_60_vs_v1_f1:.3f}`, `p(не лучше SAM 3) = {p_60_vs_sam_f1:.3f}`.",
        "",
        f"## Мелкие элементы (`max_side <= 56 px`, `n={len(small_rows)}` групп теста)",
        "",
        "| Метод | Precision | Recall | F1 |",
        "|---|---:|---:|---:|",
        f"| `Old OpenCV (v1, 900px)` | `{small_v1.get('precision', 0.0):.3f}` | `{small_v1.get('recall', 0.0):.3f}` | `{small_v1.get('f1', 0.0):.3f}` |",
        f"| `T-144 Hybrid (>= 0.60)` | `{small_60.get('precision', 0.0):.3f}` | `{small_60.get('recall', 0.0):.3f}` | `{small_60.get('f1', 0.0):.3f}` |",
        f"| `T-144 Hybrid (порог {dev_best_thr:.2f})` | `{small_dev.get('precision', 0.0):.3f}` | `{small_dev.get('recall', 0.0):.3f}` | `{small_dev.get('f1', 0.0):.3f}` |",
        "",
        f"## Мульти-образцовый реранкер (`1` vs `3` образца на группах с >= 5 целями, `n={len(multi_eval_rows)}`)",
        "",
        "| Режим | Precision | Recall | F1 |",
        "|---|---:|---:|---:|",
        f"| `T-144 Hybrid` (1 образец) | `{agg_m1.get('precision', 0.0):.3f}` | `{agg_m1.get('recall', 0.0):.3f}` | `{agg_m1.get('f1', 0.0):.3f}` |",
        f"| `T-144 Hybrid` (3 образца / `max` по группе) | `{agg_m3.get('precision', 0.0):.3f}` | `{agg_m3.get('recall', 0.0):.3f}` | `{agg_m3.get('f1', 0.0):.3f}` |",
        "",
    ]

    rep_p = Path(args.out_report)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "dev_best_thr": dev_best_thr,
        "dev_v1": dev_v1_agg,
        "dev_hybrid_best": dev_best_agg,
        "test_v1": res_v1["point"],
        "test_sam3": res_sam3["point"],
        "test_latif": res_latif["point"],
        "test_hybrid_080": res_conf["point"],
        "test_hybrid_060": res_all60["point"],
        "test_hybrid_devthr": res_dev["point"],
        "small_v1": small_v1,
        "small_hybrid_060": small_60,
        "small_hybrid_devthr": small_dev,
        "multi_1": agg_m1,
        "multi_3": agg_m3,
        "report": str(rep_p),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
