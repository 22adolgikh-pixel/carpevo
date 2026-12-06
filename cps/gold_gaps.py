"""T-062: Gold Pool school & composition deficit analyzer for Studio filtering."""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_SCHOOLS = [
    "guba", "shirvan", "baku", "ganja", "gazakh", "karabakh", "tabriz", "nakhchivan"
]


def _is_gold_candidate(r: Dict[str, Any]) -> bool:
    if r.get("hidden") or r.get("skip"):
        return False
    if str(r.get("frame") or "").lower() not in ("", "whole"):
        return False
    return True


def compute_gold_gaps(
    d_rugs: str,
    dict_path: str = "cps/models/dictionary.json",
    min_school_target: int = 40,
) -> Dict[str, Any]:
    """Scan rug cards and dictionary compositions to find underrepresented schools and motifs."""
    school_gold: Counter[str] = Counter()
    school_all: Counter[str] = Counter()
    comp_gold: Counter[str] = Counter()
    comp_all: Counter[str] = Counter()
    candidates_by_school: Dict[str, List[str]] = {}
    candidates_by_comp: Dict[str, List[str]] = {}

    if os.path.isdir(d_rugs):
        for fname in sorted(os.listdir(d_rugs)):
            if not fname.endswith(".json"):
                continue
            rid = fname[:-5]
            try:
                with open(os.path.join(d_rugs, fname), encoding="utf-8") as f:
                    r = json.load(f)
            except Exception:
                continue
            if not _is_gold_candidate(r):
                continue
            school = str(r.get("school") or "unknown").strip().lower() or "unknown"
            comp = str(r.get("composition") or "").strip().lower()
            is_gold = bool(r.get("gold") or r.get("pool") == "gold" or r.get("license_tier") == "green")

            school_all[school] += 1
            if comp:
                comp_all[comp] += 1
            if is_gold:
                school_gold[school] += 1
                if comp:
                    comp_gold[comp] += 1
            else:
                candidates_by_school.setdefault(school, []).append(rid)
                if comp:
                    candidates_by_comp.setdefault(comp, []).append(rid)

    all_compositions: List[str] = []
    if os.path.exists(dict_path):
        try:
            with open(dict_path, encoding="utf-8") as f:
                raw_d = json.load(f)
            items = raw_d.get("items", []) if isinstance(raw_d, dict) else raw_d
            if isinstance(items, list):
                all_compositions = [
                    str(it.get("id")).lower()
                    for it in items
                    if isinstance(it, dict) and it.get("type") == "composition" and it.get("id")
                ]
        except Exception:
            pass

    deficit_schools = []
    for s in DEFAULT_SCHOOLS:
        g_cnt = school_gold.get(s, 0)
        if g_cnt < min_school_target:
            deficit_schools.append({
                "school": s,
                "gold_count": g_cnt,
                "catalog_count": school_all.get(s, 0),
                "deficit": min_school_target - g_cnt,
                "candidate_ids": candidates_by_school.get(s, [])[:50],
            })
    deficit_schools.sort(key=lambda x: (-x["deficit"], x["gold_count"]))

    deficit_comps = []
    for c in all_compositions:
        if comp_gold.get(c, 0) == 0 and comp_all.get(c, 0) > 0:
            deficit_comps.append({
                "composition": c,
                "gold_count": 0,
                "catalog_count": comp_all.get(c, 0),
                "candidate_ids": candidates_by_comp.get(c, [])[:20],
            })
    deficit_comps.sort(key=lambda x: -x["catalog_count"])

    priority_ids: List[str] = []
    seen = set()
    for ds in deficit_schools:
        for rid in ds["candidate_ids"]:
            if rid not in seen:
                seen.add(rid)
                priority_ids.append(rid)
    for dc in deficit_comps:
        for rid in dc["candidate_ids"]:
            if rid not in seen:
                seen.add(rid)
                priority_ids.append(rid)

    return {
        "deficit_schools": deficit_schools,
        "deficit_compositions": deficit_comps[:60],
        "priority_rug_ids": priority_ids[:300],
        "summary": {
            "total_deficit_schools": len(deficit_schools),
            "zero_gold_compositions_with_candidates": len(deficit_comps),
            "priority_candidates": len(priority_ids),
        },
    }
