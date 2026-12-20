"""T-137: Recheck T-105 Learn-Then-Test conformal auto-accept on Wave 5 T-109/T-108 predictions.

Usage:
    python3 -m cps.tools.run_t105_wave5_recheck --data /path/to/data
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from cps import conformal_accept as CA
except ImportError:
    import conformal_accept as CA


def _load_excluded_rids(leak_path: Optional[Path]) -> set[str]:
    if not leak_path or not leak_path.exists():
        return set()
    try:
        raw = json.loads(leak_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            ids = raw.get("test_clusters") or raw.get("exclude") or []
            return {str(x) for x in ids}
        if isinstance(raw, list):
            return {str(x) for x in raw}
    except Exception:
        pass
    return set()


def _eval_queue(
    rows: List[Tuple[float, int, int, str]],
    *,
    n_candidates: int,
    label: str,
    alpha: float,
    delta: float,
    min_n: int,
    frac_cal: float = 0.6,
) -> Dict[str, Any]:
    ordered = sorted(rows, key=lambda r: r[2])
    n_labeled = len(ordered)
    raw_prec = (sum(r[1] for r in ordered) / n_labeled) if n_labeled else None

    k = int(n_labeled * frac_cal)
    cal, test = ordered[:k], ordered[k:]
    thr_cal = CA.ltt_threshold([r[0] for r in cal], [r[1] for r in cal], alpha=alpha, delta=delta, min_n=min_n)
    thr_full = CA.ltt_threshold([r[0] for r in ordered], [r[1] for r in ordered], alpha=alpha, delta=delta, min_n=min_n)

    base_prec_test = (sum(r[1] for r in test) / len(test)) if test else None
    temporal: Dict[str, Any] = {
        "n_cal": len(cal),
        "n_test": len(test),
        "base_precision_test": round(base_prec_test, 4) if base_prec_test is not None else None,
        "threshold": None,
        "coverage_test": 0.0,
        "n_accept_test": 0,
        "errors_test": 0,
        "error_rate_test": None,
        "error_upper95_test": None,
    }
    if thr_cal is not None:
        acc = [r for r in test if r[0] >= thr_cal["threshold"]]
        err = sum(1 - r[1] for r in acc)
        temporal.update({
            "threshold": round(float(thr_cal["threshold"]), 4),
            "coverage_cal": round(thr_cal["n_accept"] / max(1, len(cal)), 4),
            "coverage_test": round(len(acc) / max(1, len(test)), 4) if test else 0.0,
            "n_accept_test": len(acc),
            "errors_test": int(err),
            "error_rate_test": round(err / len(acc), 4) if acc else 0.0,
            "error_upper95_test": round(CA.cp_upper(err, len(acc)), 4) if acc else None,
        })

    shadow: Optional[Dict[str, Any]] = None
    if thr_full is not None:
        shadow = {
            "threshold": round(float(thr_full["threshold"]), 4),
            "n_accept": int(thr_full["n_accept"]),
            "errors": int(thr_full["errors"]),
            "coverage": round(thr_full["n_accept"] / max(1, n_labeled), 4),
            "error_upper95": round(CA.cp_upper(thr_full["errors"], thr_full["n_accept"]), 4),
        }

    if temporal["threshold"] is not None:
        q_status = "unlocked"
    elif shadow is not None:
        q_status = "shadow_unlocked"
    elif n_labeled < min_n:
        q_status = "insufficient_labeled"
    else:
        q_status = "no_threshold"

    return {
        "label": label,
        "status": q_status,
        "n_candidates": n_candidates,
        "n_labeled": n_labeled,
        "raw_precision": round(raw_prec, 4) if raw_prec is not None else None,
        "temporal": temporal,
        "shadow": shadow,
    }


def _cand_score(cand: Dict[str, Any]) -> Optional[float]:
    for k in ("score", "sim", "prob", "conf", "confidence"):
        v = cand.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _render_markdown(result: Dict[str, Any]) -> str:
    lines = [
        "# T-105 Wave 5 Recheck (T-109 / T-108 / T-115)",
        "",
        f"- Статус: `{result['status']}` · α=`{result['alpha']:.2f}` · δ=`{result['delta']:.2f}` · исключено T-104/двойников: `{result['excluded_rugs']}`",
        f"- Файл предсказаний: `{result['suggestions_path']}`",
        "",
    ]
    if not result["has_suggestions"]:
        lines.append(result["message"])
        return "\n".join(lines) + "\n"

    lines.extend([
        "| Очередь | Предсказаний | Размечено | Точность (всё) | Порог LTT (ранние→поздние) | Автоприём (test) | Ошибок / Принято | 95% верхняя граница |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for qk, q in (result.get("queues") or {}).items():
        tp = q["temporal"]
        prec = f"{q['raw_precision'] * 100:.1f}%" if q["raw_precision"] is not None else "—"
        thr = f"{tp['threshold']:.3f}" if tp["threshold"] is not None else "—"
        cov = f"{tp['coverage_test'] * 100:.1f}%" if tp["threshold"] is not None else "0%"
        err_acc = f"{tp['errors_test']} / {tp['n_accept_test']}" if tp["threshold"] is not None else "—"
        up95 = f"{tp['error_upper95_test'] * 100:.1f}%" if tp.get("error_upper95_test") is not None else "—"
        lines.append(f"| {q['label']} (`{qk}`) | {q['n_candidates']} | {q['n_labeled']} | {prec} | {thr} | {cov} | {err_acc} | {up95} |")
    return "\n".join(lines) + "\n"


def run_t105_wave5_recheck(
    data_dir: str | Path,
    *,
    suggestions_path: Optional[str | Path] = None,
    leak_path: Optional[str | Path] = None,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    alpha: float = CA.ALPHA,
    delta: float = CA.DELTA,
    min_n: int = CA.MIN_N,
    out_report: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Evaluate LTT conformal auto-accept thresholds on Wave 5 T-109 / T-108 / T-115 outputs."""
    data_path = Path(data_dir)
    repo_root = Path(__file__).resolve().parents[2]
    sugg_p = Path(suggestions_path) if suggestions_path else (data_path / "wave5_batch_suggestions.json")
    if not sugg_p.exists() and not suggestions_path:
        try:
            is_repo_data = data_path.resolve() in (
                (repo_root / "cps" / "data").resolve(),
                (repo_root / "data").resolve(),
            )
        except OSError:
            is_repo_data = False
        if is_repo_data:
            for alt in (
                repo_root / "eval_out" / "wave5_batch" / "wave5_batch_suggestions.json",
                repo_root / "eval_out" / "wave5_batch_suggestions.json",
            ):
                if alt.exists():
                    sugg_p = alt
                    break

    excl = _load_excluded_rids(Path(leak_path) if leak_path else (repo_root / "eval_out" / "leak_exclude.json"))

    if not sugg_p.exists():
        res: Dict[str, Any] = {
            "ok": True,
            "status": "awaiting_batch",
            "has_suggestions": False,
            "any_unlocked": False,
            "suggestions_path": str(sugg_p),
            "alpha": alpha,
            "delta": delta,
            "min_n": min_n,
            "excluded_rugs": len(excl),
            "models": {},
            "queues": {},
            "message": "wave5_batch_suggestions.json не найден — сначала прогоните Colab-батч T-125 и загрузите результаты.",
            "checked_at": int(time.time()),
        }
        if out_report:
            Path(out_report).parent.mkdir(parents=True, exist_ok=True)
            Path(out_report).write_text(_render_markdown(res), encoding="utf-8")
        return res

    doc = json.loads(sugg_p.read_text(encoding="utf-8"))
    raw_rugs = doc.get("rugs")
    if isinstance(raw_rugs, list):
        sugg_map = {str(it["rid"]): it for it in raw_rugs if isinstance(it, dict) and it.get("rid")}
    elif isinstance(raw_rugs, dict):
        sugg_map = {str(k): v for k, v in raw_rugs.items() if isinstance(v, dict)}
    else:
        sugg_map = {}

    rugs_dir = data_path / "rugs"
    rows_t109: List[Tuple[float, int, int, str]] = []
    rows_t108: List[Tuple[float, int, int, str]] = []
    rows_t115: List[Tuple[float, int, int, str]] = []
    cands_t109 = 0
    cands_t108 = 0
    cands_t115 = 0
    skipped_excl = 0

    for rid, entry in sorted(sugg_map.items()):
        if rid in excl:
            skipped_excl += 1
            continue
        r = load_rug_fn(rid) if load_rug_fn else None
        if r is None:
            rp = rugs_dir / f"{os.path.basename(rid)}.json"
            if not rp.exists():
                continue
            try:
                r = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                continue
        if not r or r.get("hidden") or r.get("split_into") or r.get("dup_of"):
            continue
        rug_ts = int(r.get("updated") or 0)

        ss = entry.get("school_suggest")
        if isinstance(ss, dict) and ss.get("school"):
            sc = _cand_score(ss)
            if sc is not None:
                cands_t115 += 1
                actual_sch = str(r.get("school") or "").strip()
                if actual_sch:
                    rows_t115.append((sc, int(actual_sch == str(ss["school"]).strip()), rug_ts, rid))

        mk_map = entry.get("marks")
        if not isinstance(mk_map, dict):
            continue
        marks_by_id = {
            str(m.get("id") or ""): m
            for m in (r.get("marks") or [])
            if isinstance(m, dict) and m.get("id")
        }
        for mid, hint in mk_map.items():
            if not isinstance(hint, dict):
                continue
            m = marks_by_id.get(str(mid))
            if not m:
                continue
            st = str(m.get("status") or "")
            mts = int(m.get("confirmed_at") or m.get("fixed_at") or m.get("at") or rug_ts)

            mc = hint.get("motif_cands")
            if isinstance(mc, list) and mc and isinstance(mc[0], dict):
                pred_m = str(mc[0].get("motif") or mc[0].get("id") or "").strip()
                sc_m = _cand_score(mc[0])
                if pred_m and sc_m is not None:
                    cands_t109 += 1
                    actual_m = str(m.get("motif") or "").strip()
                    if st == "confirmed" and actual_m:
                        rows_t109.append((sc_m, int(actual_m == pred_m), mts, rid))
                    elif st == "rejected":
                        rows_t109.append((sc_m, 0, mts, rid))

            sc_list = hint.get("scheme_cands")
            if isinstance(sc_list, list) and sc_list and isinstance(sc_list[0], dict):
                pred_s = str(sc_list[0].get("id") or sc_list[0].get("scheme") or "").strip()
                sc_s = _cand_score(sc_list[0])
                if pred_s and sc_s is not None:
                    cands_t108 += 1
                    actual_s = str(m.get("scheme") or "").strip()
                    if st == "confirmed" and actual_s:
                        rows_t108.append((sc_s, int(actual_s == pred_s), mts, rid))
                    elif st == "rejected":
                        rows_t108.append((sc_s, 0, mts, rid))

    queues = {
        "t109_motif": _eval_queue(rows_t109, n_candidates=cands_t109, label="T-109 Имя узора (DINOv3 LoRA)", alpha=alpha, delta=delta, min_n=min_n),
        "t108_scheme": _eval_queue(rows_t108, n_candidates=cands_t108, label="T-108 Мост фото→схема", alpha=alpha, delta=delta, min_n=min_n),
        "t115_school": _eval_queue(rows_t115, n_candidates=cands_t115, label="T-115 Школа ковра", alpha=alpha, delta=delta, min_n=min_n),
    }
    any_unlocked = any(q["temporal"]["threshold"] is not None for q in queues.values())
    any_shadow = any(q["shadow"] is not None for q in queues.values())
    has_enough = any(q["n_labeled"] >= min_n for q in queues.values())

    status = "unlocked" if any_unlocked else ("shadow_unlocked" if any_shadow else ("evaluated" if has_enough else "insufficient_labeled"))
    res = {
        "ok": True,
        "status": status,
        "has_suggestions": True,
        "any_unlocked": any_unlocked,
        "suggestions_path": str(sugg_p),
        "suggestions_t": int(doc.get("t") or 0),
        "alpha": alpha,
        "delta": delta,
        "min_n": min_n,
        "excluded_rugs": len(excl),
        "skipped_excluded": skipped_excl,
        "models": doc.get("models") or {},
        "queues": queues,
        "message": (
            "Конформный порог открылся хотя бы на одной очереди Wave 5."
            if any_unlocked
            else ("Теневой порог LTT найден (нужно больше размеченных ответов для temporal split)." if any_shadow else "Пока мало размеченных ответов эксперта на предсказаниях Wave 5 или ошибка > α.")
        ),
        "checked_at": int(time.time()),
    }
    if out_report:
        Path(out_report).parent.mkdir(parents=True, exist_ok=True)
        Path(out_report).write_text(_render_markdown(res), encoding="utf-8")
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-137: Recheck T-105 conformal thresholds on Wave 5 predictions.")
    ap.add_argument("--data", required=True, help="Path to CPS data directory (containing rugs/ and wave5_batch_suggestions.json)")
    ap.add_argument("--suggestions", default="", help="Optional explicit path to wave5_batch_suggestions.json")
    ap.add_argument("--leak", default="", help="Optional path to leak_exclude.json")
    ap.add_argument("--alpha", type=float, default=CA.ALPHA)
    ap.add_argument("--delta", type=float, default=CA.DELTA)
    ap.add_argument("--min-n", type=int, default=CA.MIN_N)
    ap.add_argument("--out", default="", help="Optional path to write markdown report")
    ap.add_argument("--json", action="store_true", help="Print JSON output")
    args = ap.parse_args(argv)

    res = run_t105_wave5_recheck(
        args.data,
        suggestions_path=args.suggestions or None,
        leak_path=args.leak or None,
        alpha=args.alpha,
        delta=args.delta,
        min_n=args.min_n,
        out_report=args.out or None,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(_render_markdown(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
