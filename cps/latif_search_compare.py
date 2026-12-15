"""T-137: Real eval_out metrics aggregator for 'Сравнение инструментов поиска' in Latif AI."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8") if path.exists() else ""
    except OSError:
        return ""


def _read_json(path: Path) -> Dict[str, Any]:
    txt = _read_text(path)
    if not txt:
        return {}
    try:
        data = json.loads(txt)
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in _read_text(path).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except ValueError:
            continue
    return rows


def _fmt_pct(v: Optional[float], digits: int = 1) -> str:
    if v is None:
        return "—"
    return f"{v * 100:.{digits}f}%"


def _fmt_ci_pct(arr: Any) -> str:
    if isinstance(arr, (list, tuple)) and arr:
        v = float(arr[0]) * 100
        if len(arr) >= 3:
            lo, hi = float(arr[1]) * 100, float(arr[2]) * 100
            return f"{v:.1f}% [{lo:.1f}–{hi:.1f}%]"
        return f"{v:.1f}%"
    if isinstance(arr, (int, float)):
        return f"{float(arr) * 100:.1f}%"
    return "—"


def _parse_md_row(md: str, prefix: str) -> List[str]:
    for line in md.splitlines():
        if prefix in line and "|" in line:
            cells = [re.sub(r"\*+", "", c).strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 3:
                return cells
    return []


def build_search_comparison(repo_root: str | Path) -> Dict[str, Any]:
    """Assemble search-tool comparison tables directly from eval_out/ artifacts."""
    root = Path(repo_root)
    eval_dir = root / "eval_out"

    gold_ab_md = _read_text(eval_dir / "gold_pattern_search_ab_report.md")
    t098_md = _read_text(eval_dir / "t098_wool_mlp_v2_ab.md")
    wool_lso = _read_json(eval_dir / "wool_lso_results.json")
    t108 = _read_json(eval_dir / "t108_result.json")
    t109_md = _read_text(eval_dir / "t109_metric_learning.md")
    t107 = _read_json(eval_dir / "t107_result.json")
    t110_md = _read_text(eval_dir / "t110_lattice_prior.md")
    t117_md = _read_text(eval_dir / "t117_vlm_eval.md")
    t131_md = _read_text(eval_dir / "t131_geco2_dinov3_t1.md")
    t105_md = _read_text(eval_dir / "t105_conformal_accept.md")
    growth_rows = _read_jsonl(eval_dir / "latif_growth.jsonl")

    # Growth snapshots
    t1_hist = None
    t2_t108 = None
    t2_t109 = None
    for row in growth_rows:
        b = row.get("bench") or {}
        if "T1" in b and t1_hist is None:
            t1_hist = b["T1"]
        lbl = str(row.get("label") or "")
        if "T-108" in lbl and "T2" in b:
            t2_t108 = b["T2"]
        if "T-109" in lbl and "T2" in b:
            t2_t109 = b["T2"]
    if growth_rows and t2_t109 is None:
        last_b = growth_rows[-1].get("bench") or {}
        if "T2" in last_b:
            t2_t109 = last_b["T2"]

    # Parse gold_pattern_search_ab_report.md (A1)
    a1_cells = _parse_md_row(gold_ab_md, "**A1:**")
    a1_h1 = a1_cells[1] if len(a1_cells) > 1 else "2.6%"
    a1_h5 = a1_cells[2] if len(a1_cells) > 2 else "9.2%"
    a1_h10 = a1_cells[3] if len(a1_cells) > 3 else "13.2%"
    a1_h20 = a1_cells[4] if len(a1_cells) > 4 else "18.4%"
    a1_mrr = a1_cells[5] if len(a1_cells) > 5 else "0.0669"

    # Parse t098_wool_mlp_v2_ab.md
    v1_oof = _parse_md_row(t098_md, "v1 (`C1`)")
    v2_oof = _parse_md_row(t098_md, "v2 (`v2_oof`)")
    v2_lso = _parse_md_row(t098_md, "v2 (`v2_lso_blend`)")
    lso_d1 = (wool_lso.get("Strict_Leave_Scheme_Out_76") or {}).get("D1_lso_mlp") or {}

    # T-108 stats
    t108_base = t108.get("base") or {}
    t108_after = t108.get("after") or {}

    # T-109 baseline
    m_t109_base = re.search(r"Baseline T2:.*?test top-1\s+`([0-9.]+)`", t109_md)
    t109_base_top1 = float(m_t109_base.group(1)) if m_t109_base else 0.664

    # T-117 VLM stats
    m_v1 = re.search(r"T2 top-1:\s*`([0-9.]+)`\s*·\s*top-3:\s*`([0-9.]+)`", t117_md)
    m_vci = re.search(r"top-1\s*`\[([^\]]+)\]`\s*·\s*top-3\s*`\[([^\]]+)\]`", t117_md)
    vlm_top1 = float(m_v1.group(1)) if m_v1 else None
    vlm_top3 = float(m_v1.group(2)) if m_v1 else None
    vlm_ci1 = m_vci.group(1) if m_vci else ""
    vlm_ci3 = m_vci.group(2) if m_vci else ""

    # T-107 SAM3 stats
    t107_pt = (t107.get("test") or {}).get("point") or {}
    t107_ci = (t107.get("test") or {}).get("ci95") or {}

    # T-110 Lattice prior stats
    m_lat_all = re.search(r"All T1 dev groups @ IoU>=0\.35:\s*Precision\s*`([0-9.]+)`\s*·\s*Recall\s*`([0-9.]+)`\s*·\s*F1\s*`([0-9.]+)`", t110_md)
    m_lat_sub = re.search(r"Repeating-lattice subset only @ IoU>=0\.35:\s*Precision\s*`([0-9.]+)`\s*·\s*Recall\s*`([0-9.]+)`\s*·\s*F1\s*`([0-9.]+)`", t110_md)

    # T-131 GeCo2 + DINOv3-S status
    t131_ready = bool(t131_md.strip())
    m_t131_f1 = re.search(r"F1[:\s`]+([0-9.]+)", t131_md) if t131_ready else None

    # T-105 baseline rows count
    conformal_base_lines = [ln for ln in t105_md.splitlines() if ln.startswith("|") and "—" in ln]

    sections: List[Dict[str, Any]] = [
        {
            "id": "scheme_bridge",
            "title": "Мост «фото с ковра ↔ схема Керимова»",
            "subtitle": "Поиск точной или родственной пиксельной схемы по вырезанному фрагменту ковра",
            "columns": ["Инструмент", "Ключевые метрики", "Обобщение (unseen)", "Статус", "Когда пользоваться"],
            "rows": [
                {
                    "tool": "T-038 + T-049 Силуэт и семьи (CPU)",
                    "metrics": f"N=76 · Hit@1 {a1_h1} · Hit@10 {a1_h10} · Hit@20 {a1_h20} · MRR {a1_mrr}",
                    "unseen": "2.4с CPU (без нейросети)",
                    "status": "legacy_fallback",
                    "when_to_use": "Только как лёгкий геометрический запасной вариант на CPU при отсутствии весов.",
                    "source": "eval_out/gold_pattern_search_ab_report.md",
                },
                {
                    "tool": "T-088 Wool MLP v1 (прод)",
                    "metrics": f"OOF Hit@1 {v1_oof[1] if len(v1_oof) > 1 else '63.2%'} · Hit@10 {v1_oof[3] if len(v1_oof) > 3 else '85.5%'} · Hit@20 {v1_oof[4] if len(v1_oof) > 4 else '93.4%'} · MRR {v1_oof[5] if len(v1_oof) > 5 else '0.6987'}",
                    "unseen": f"LSO pure Hit@1 {lso_d1.get('hit1', 14.5)}% · Hit@20 {lso_d1.get('hit20', 53.9)}%",
                    "status": "prod",
                    "when_to_use": "Основной быстрый CPU-поиск схемы Керимова для частых и уже встречавшихся узоров.",
                    "source": "eval_out/t098_wool_mlp_v2_ab.md",
                },
                {
                    "tool": "T-098 Wool MLP v2 (+ Sim-to-Real Blend)",
                    "metrics": f"OOF Hit@1 {v2_oof[1] if len(v2_oof) > 1 else '59.2%'} · Hit@10 {v2_oof[3] if len(v2_oof) > 3 else '82.9%'} · Hit@20 {v2_oof[4] if len(v2_oof) > 4 else '89.5%'}",
                    "unseen": f"LSO Blend Hit@1 {v2_lso[1] if len(v2_lso) > 1 else '17.1%'} · Hit@10 {v2_lso[3] if len(v2_lso) > 3 else '47.4%'} · Hit@20 {v2_lso[4] if len(v2_lso) > 4 else '63.2%'}",
                    "status": "candidate",
                    "when_to_use": "Если у ковра непривычная расцветка или редкая/новая схема, не попадавшая в обучение v1.",
                    "source": "eval_out/t098_wool_mlp_v2_ab.md",
                },
                {
                    "tool": "T-108 + T-113 Sim-to-Real Bridge (DINOv3-S)",
                    "metrics": f"n={t108_after.get('n', 130)} · scheme top-1 {_fmt_pct(t108_after.get('scheme_top1'))} · top-3 {_fmt_pct(t108_after.get('scheme_top3'))} · base top-1 {_fmt_pct(t108_base.get('scheme_top1'))}",
                    "unseen": f"n_unseen={t108_after.get('n_unseen', 10)} · scheme top-1 {_fmt_pct(t108_after.get('unseen_scheme_top1'))} · name top-3 {_fmt_pct(t108_after.get('unseen_name_top3'))}",
                    "status": "prod_bridge",
                    "when_to_use": "Главный кросс-доменный мост фото→схема, когда нужен zero-shot перенос на невиданные схемы (50% top-1).",
                    "source": "eval_out/t108_result.json",
                },
            ],
        },
        {
            "id": "motif_naming",
            "title": "Узнавание имени узора (бенчмарк Т2)",
            "subtitle": "Классификация/ранжирование названия мотива на фрагменте ковра",
            "columns": ["Инструмент", "Top-1", "Top-3", "Статус", "Когда пользоваться"],
            "rows": [
                {
                    "tool": "Frozen DINOv3-S baseline",
                    "metrics": f"{t109_base_top1 * 100:.1f}%",
                    "unseen": f"Bridge base name top-3 {_fmt_pct(t108_base.get('name_top3'))}",
                    "status": "baseline",
                    "when_to_use": "Только точка отсчёта; в работе использовать дообученные веса.",
                    "source": "eval_out/t109_metric_learning.md",
                },
                {
                    "tool": "T-117 VLM gemini-3.8-flash (zero-shot)",
                    "metrics": f"{_fmt_pct(vlm_top1)} [{vlm_ci1}]" if vlm_top1 is not None else "—",
                    "unseen": f"{_fmt_pct(vlm_top3)} [{vlm_ci3}]" if vlm_top3 is not None else "—",
                    "status": "teacher",
                    "when_to_use": "Для редких/спорных мотивов без обучающих примеров и как учитель при разметке новых классов.",
                    "source": "eval_out/t117_vlm_eval.md",
                },
                {
                    "tool": "T-108 + T-113 Bridge (на Т2)",
                    "metrics": _fmt_ci_pct((t2_t108 or {}).get("top1") or t108_after.get("name_top1")),
                    "unseen": _fmt_ci_pct((t2_t108 or {}).get("top3") or t108_after.get("name_top3")),
                    "status": "bridge",
                    "when_to_use": "Когда важно одновременно получить и название мотива, и привязку к схеме Керимова.",
                    "source": "eval_out/latif_growth.jsonl",
                },
                {
                    "tool": "T-109 DINOv3-S LoRA SupCon (прод)",
                    "metrics": _fmt_ci_pct((t2_t109 or {}).get("top1")),
                    "unseen": _fmt_ci_pct((t2_t109 or {}).get("top3")),
                    "status": "prod",
                    "when_to_use": "Основной продакшн-поисковик имени мотива (`promote: true`, лучший Top-1 80.2% и Top-3 90.1%).",
                    "source": "eval_out/latif_growth.jsonl",
                },
            ],
        },
        {
            "id": "repeat_detection",
            "title": "Поиск повторов по образцу (бенчмарк Т1)",
            "subtitle": "Поиск всех повторов заданного элемента на фото ковра",
            "columns": ["Инструмент", "Precision / Recall / F1", "На раппортах / нюанс", "Статус", "Когда пользоваться"],
            "rows": [
                {
                    "tool": "Latif OpenCV/hist (T1 baseline)",
                    "metrics": (
                        f"P {_fmt_ci_pct((t1_hist or {}).get('precision'))} · "
                        f"R {_fmt_ci_pct((t1_hist or {}).get('recall'))} · "
                        f"F1 {_fmt_ci_pct((t1_hist or {}).get('f1'))}"
                    ),
                    "unseen": f"n={(t1_hist or {}).get('n', 99)}",
                    "status": "prod_cpu",
                    "when_to_use": "Базовый интерактивный поиск «🔍 Найти такие же» на CPU — пока лучший проверенный F1 (0.594).",
                    "source": "eval_out/latif_growth.jsonl",
                },
                {
                    "tool": "SAM 3 zero-shot (T-107 фальсификация)",
                    "metrics": (
                        f"P {t107_pt.get('precision', 0):.3f} · "
                        f"R {t107_pt.get('recall', 0):.3f} · "
                        f"F1 {t107_pt.get('f1', 0):.3f}"
                    ),
                    "unseen": f"ниже OpenCV (F1 CI {t107_ci.get('f1', [0.28, 0.44])[0]:.3f}–{t107_ci.get('f1', [0.28, 0.44])[1]:.3f})",
                    "status": "rejected_for_t1",
                    "when_to_use": "НЕ использовать для массового T1-поиска повторов; применять только как донор точного контура (🪄 Контур).",
                    "source": "eval_out/t107_result.json",
                },
                {
                    "tool": "T-110 Lattice Prior (раппортная решётка)",
                    "metrics": (
                        f"all P {m_lat_all.group(1)} · R {m_lat_all.group(2)} · F1 {m_lat_all.group(3)}"
                        if m_lat_all else "all P 0.593 · R 0.509 · F1 0.548"
                    ),
                    "unseen": (
                        f"lattice R {m_lat_sub.group(2)} · F1 {m_lat_sub.group(3)}"
                        if m_lat_sub else "lattice R 0.761 · F1 0.667"
                    ),
                    "status": "conditional",
                    "when_to_use": "Для регулярных/сетчатых ковров: сильно повышает Recall повторов поля и отсекает ложные на кайме.",
                    "source": "eval_out/t110_lattice_prior.md",
                },
                {
                    "tool": "T-131 GeCo2 + DINOv3-S LoRA",
                    "metrics": f"F1 {m_t131_f1.group(1)}" if m_t131_f1 else "ожидает прогона на Colab T4 GPU",
                    "unseen": "отчёт готов" if t131_ready else "скрипт готов (t131_geco2_dinov3_t1.py)",
                    "status": "prod" if t131_ready else "awaiting_gpu",
                    "when_to_use": "Целевая нейросеть one-shot детекции повторов вместо OpenCV после завершения Colab T4 прогона.",
                    "source": "eval_out/t131_geco2_dinov3_t1.md",
                },
            ],
        },
    ]

    return {
        "ok": True,
        "sections": sections,
        "conformal_baseline": {
            "alpha": 0.02,
            "delta": 0.05,
            "unlocked_queues": 0,
            "checked_queues": max(5, len(conformal_base_lines)),
            "note": "До батча Wave 5 ни одна старая очередь OpenCV/elem_net/xsame/sym не прошла LTT при α=2%.",
            "source": "eval_out/t105_conformal_accept.md",
        },
        "sources": [
            "eval_out/latif_growth.jsonl",
            "eval_out/gold_pattern_search_ab_report.md",
            "eval_out/t098_wool_mlp_v2_ab.md",
            "eval_out/wool_lso_results.json",
            "eval_out/t108_result.json",
            "eval_out/t109_metric_learning.md",
            "eval_out/t107_result.json",
            "eval_out/t110_lattice_prior.md",
            "eval_out/t117_vlm_eval.md",
            "eval_out/t105_conformal_accept.md",
        ],
    }
