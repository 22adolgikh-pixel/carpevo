"""T-129: Self-reminding Latif Brain (`Next-Action Engine`, 7 retrain meters, mission auto-transition)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

try:
    from . import recolor_etalons as RE
except ImportError:
    import recolor_etalons as RE
from typing import Any, Dict, List, Optional, Sequence, Tuple

CPS_DIR = Path(__file__).resolve().parent
REPO_ROOT = CPS_DIR.parent

# Canonical 7-model registry for retrain meters & Next-Action Engine
MODEL_SPECS: List[Dict[str, Any]] = [
    {
        "k": "frame",
        "name": "модель «кадр»",
        "short": "Кадр",
        "env": "CPS_RETRAIN_FRAME",
        "default_need": 200,
        "queue": "frame",
        "files": ("frame_v2.json", "frame_v2.npz", "frame_v2.pt"),
        "cmd": "python3 cps/tools/retrain_frame_v2.py",
        "server": True,
        "what": "целый / обрезан / деталь / не ковёр",
    },
    {
        "k": "quad",
        "name": "сеть углов",
        "short": "Углы",
        "env": "CPS_RETRAIN_QUAD",
        "default_need": 250,
        "queue": "quad",
        "files": ("corner_refine_v7.json", "corner_refine_v7.pt"),
        "cmd": "cps/tools/colab/corner_refine_colab.py",
        "server": False,
        "what": "уточнение 4 углов ковра",
    },
    {
        "k": "tw",
        "name": "двойники",
        "short": "Двойники",
        "env": "CPS_RETRAIN_TWINS",
        "default_need": 300,
        "queue": "tw",
        "files": ("twin_score_v1.json",),
        "cmd": "cps/tools/colab/twin_embed_colab.py",
        "server": False,
        "what": "тот же ковёр в разных источниках",
    },
    {
        "k": "scheme_match",
        "name": "мост «вырезка ↔ схема» (T-108)",
        "short": "Схема ↔ фото",
        "env": "CPS_RETRAIN_SCHEME_MATCH",
        "default_need": 80,
        "queue": "scheme_match",
        "files": ("scheme_bridge_t108.npz", "wool_mlp_bank.npz"),
        "cmd": "cps/tools/colab/t108_scheme_photo_bridge_colab.py",
        "server": False,
        "what": "связь вырезки ковра со схемой Керимова",
    },
    {
        "k": "recolor",
        "name": "калибровка SchemeFit (T-130)",
        "short": "Автораскраска",
        "env": "CPS_RETRAIN_RECOLOR",
        "default_need": 15,
        "queue": "recolor",
        "files": ("schemefit_calib_v1.json",),
        "cmd": "python3 cps/tools/calibrate_schemefit.py",
        "api": "/api/latif/calibrate_schemefit",
        "method": "POST",
        "server": True,
        "what": "калибровка порогов слияния и палитры автораскраски",
    },
    {
        "k": "name",
        "name": "имена орнаментов (T-109)",
        "short": "Имена T-109",
        "env": "CPS_RETRAIN_NAME",
        "default_need": 100,
        "queue": "name",
        "files": ("motif_names_t109.npz",),
        "cmd": "cps/tools/colab/t109_metric_learning_colab.py",
        "server": False,
        "what": "эмбеддинги DINOv3-S LoRA для названий орнаментов",
    },
    {
        "k": "sch",
        "name": "школа ковра (T-115)",
        "short": "Школа T-115",
        "env": "CPS_RETRAIN_SCH",
        "default_need": 40,
        "queue": "sch",
        "files": ("school_struct_v1.json",),
        "cmd": "python3 cps/tools/train_t115_school.py",
        "server": True,
        "what": "структурный классификатор школы ковра",
    },
]

WEIGHT_CATALOG_FILES = (
    "frame_v2.json",
    "corner_refine_v7.pt",
    "corner_refine_v7.json",
    "twin_score_v1.json",
    "scheme_bridge_t108.npz",
    "wool_mlp_bank.npz",
    "motif_names_t109.npz",
    "school_struct_v1.json",
    "schemefit_calib_v1.json",
)


def parse_ts(v: Any) -> Optional[float]:
    """Convert timestamp int/float or date string to Unix seconds."""
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if f > 0 else None
    s = str(v).strip()
    try:
        f = float(s)
        return f if f > 0 else None
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return float(time.mktime(time.strptime(s, fmt)))
        except ValueError:
            pass
    return None


def _safe_json(p: Path) -> Optional[Dict[str, Any]]:
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def load_micro_counts(micro_path: Path) -> Dict[str, Any]:
    """Read `micro.jsonl` into `{n: {kind: count}, ts: {kind: [ts, ...]}}`."""
    n: Dict[str, int] = {}
    ts: Dict[str, List[float]] = {}
    if not micro_path.exists():
        return {"n": n, "ts": ts}
    try:
        with micro_path.open("r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                try:
                    e = json.loads(s)
                except ValueError:
                    continue
                a, ty = e.get("a"), e.get("type")
                if not ty or "ctl" in e or a in ("skip", "unk", "unknown", ""):
                    continue
                n[ty] = n.get(ty, 0) + 1
                ts.setdefault(ty, []).append(float(e.get("t") or 0))
    except OSError:
        pass
    return {"n": n, "ts": ts}


def load_recolor_etalon_timestamps(paths: Sequence[Path]) -> List[float]:
    """Return deduplicated etalon timestamps across given jsonl paths (excluding empty records)."""
    fallback = max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)
    return [
        parse_ts(e.get("ts") or e.get("t")) or float(fallback)
        for e in RE.load_state(paths).records
        if e.get("rows") and e.get("palette")
    ]


def _artifact_timestamp(models_dir: Path, spec: Dict[str, Any], override_ts: Optional[float] = None) -> Tuple[Optional[float], Optional[str], bool]:
    """Return `(trained_ts, artifact_filename, present)` for a model spec."""
    if override_ts is not None and override_ts > 0:
        first_present = next((fn for fn in spec["files"] if (models_dir / fn).exists()), spec["files"][0])
        return float(override_ts), first_present, True
    for fn in spec["files"]:
        p = models_dir / fn
        if not p.exists():
            continue
        if fn.endswith(".json"):
            d = _safe_json(p) or {}
            t_val = parse_ts(d.get("trained_ts") or d.get("t") or d.get("trained"))
            if t_val:
                return t_val, fn, True
        return float(p.stat().st_mtime), fn, True
    return None, None, False


def load_schemefit_calib(models_dir: Path) -> Optional[Dict[str, Any]]:
    return _safe_json(models_dir / "schemefit_calib_v1.json")


def compute_retrain_meters(
    mc: Dict[str, Any],
    *,
    models_dir: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    overrides: Optional[Dict[str, Optional[float]]] = None,
    include_untrained: bool = True,
) -> List[Dict[str, Any]]:
    """Compute retrain meters across all 7 Latif models."""
    mdir = models_dir or (CPS_DIR / "models")
    ddir = data_dir or (REPO_ROOT / "data")
    ovr = overrides or {}

    et_paths = RE.log_paths(ddir / "recolor_etalons.jsonl")
    et_ts = load_recolor_etalon_timestamps(et_paths)

    out: List[Dict[str, Any]] = []
    ts_map = mc.get("ts") or {}
    for spec in MODEL_SPECS:
        k = spec["k"]
        need = max(1, int(os.environ.get(spec["env"], str(spec["default_need"]))))
        t0, art_file, present = _artifact_timestamp(mdir, spec, override_ts=ovr.get(k))
        if not present and not include_untrained:
            continue
        cutoff = float(t0) if t0 else 0.0
        ans_ts = [float(t) for t in (ts_map.get(k) or [])]
        new_ans = sum(1 for t in ans_ts if t > cutoff)
        if k == "recolor":
            new_et = sum(1 for t in et_ts if t > cutoff)
            new_cnt = max(new_ans, new_et)
        else:
            new_cnt = new_ans
        pct = round(min(100.0, 100.0 * new_cnt / need), 1)
        since = time.strftime("%d.%m", time.localtime(cutoff)) if cutoff > 0 else "не обучена"
        out.append({
            "k": k,
            "name": spec["name"],
            "title": spec["short"],
            "new": new_cnt,
            "done": new_cnt,
            "need": need,
            "pct": pct,
            "since": since,
            "trained_ts": cutoff if cutoff > 0 else None,
            "artifact": art_file,
            "model_present": present,
            "ready": new_cnt >= need,
            "hint": spec["what"],
        })
    return out


def _latest_weight_vs_batch(models_dir: Path, data_dir: Path) -> Tuple[Optional[str], float, float]:
    """Return `(newest_weight_file, newest_weight_mtime, batch_mtime)`."""
    newest_name: Optional[str] = None
    newest_mtime = 0.0
    for fn in WEIGHT_CATALOG_FILES:
        p = models_dir / fn
        if p.exists():
            mt = float(p.stat().st_mtime)
            if mt > newest_mtime:
                newest_mtime = mt
                newest_name = fn
    batch_p = data_dir / "wave5_batch_suggestions.json"
    batch_mtime = float(batch_p.stat().st_mtime) if batch_p.exists() else 0.0
    return newest_name, newest_mtime, batch_mtime


def _mission_state_path(data_dir: Path) -> Path:
    return data_dir / "micro_mission_state.json"


def load_mission_state(data_dir: Path) -> Dict[str, Any]:
    return _safe_json(_mission_state_path(data_dir)) or {}


def save_mission_state(data_dir: Path, state: Dict[str, Any]) -> Dict[str, Any]:
    p = _mission_state_path(data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def _schemefit_freshness(
    data_dir: Path,
    models_dir: Path,
    *,
    recolor_etalons_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Единая проверка актуальности SchemeFit по фактическому составу пригодной выборки (T-178).

    Для моделей с `dataset_fingerprint` (в `last_check` или корне файла) сверяется SHA-256
    фактической пригодной выборки по тем же правилам отбора (`verified_only`, два журнала,
    ручные раскраски, схемы, изображения, замены и отзывы). Для старых моделей без
    `dataset_fingerprint` сохраняется проверка T-176 по датам и числу образцов.
    """
    et_paths = RE.log_paths(data_dir / "recolor_etalons.jsonl")
    st = RE.load_state(et_paths)
    fallback = max((p.stat().st_mtime for p in et_paths if p.exists()), default=0.0)
    et_ts = [
        parse_ts(e.get("ts") or e.get("t")) or float(fallback)
        for e in st.records
        if e.get("rows") and e.get("palette")
    ]
    revoked_ts = [
        parse_ts(e.get("ts") or e.get("t")) or float(fallback)
        for e in getattr(st, "revoked_records", [])
    ]
    latest_et = max(et_ts) if et_ts else 0.0
    latest_rev = max(revoked_ts) if revoked_ts else 0.0
    latest_change = max(latest_et, latest_rev)

    calib = load_schemefit_calib(models_dir)
    calib_ts = parse_ts((calib or {}).get("trained_ts") or (calib or {}).get("t")) or 0.0
    if calib and not calib_ts and (models_dir / "schemefit_calib_v1.json").exists():
        calib_ts = float((models_dir / "schemefit_calib_v1.json").stat().st_mtime)

    last_check = (calib or {}).get("last_check") if isinstance((calib or {}).get("last_check"), dict) else {}
    checked_fp = last_check.get("dataset_fingerprint") or (calib or {}).get("dataset_fingerprint")

    if calib and checked_fp:
        try:
            from cps.tools import calibrate_schemefit as _CS
        except ImportError:
            from tools import calibrate_schemefit as _CS

        verified_only = bool(last_check.get("verified_only", calib.get("verified_only", False)))
        dirs = calib.get("dataset_dirs") if isinstance(calib.get("dataset_dirs"), dict) else {}

        def _dir(key: str, default_name: str) -> Path:
            raw = dirs.get(key)
            if raw:
                return Path(raw)
            return data_dir / default_name

        rect_d = _dir("rect_dir", "rug_rect")
        if not dirs.get("rect_dir") and not rect_d.exists() and (data_dir / "rect").exists():
            rect_d = data_dir / "rect"

        source_paths = last_check.get("resolved_sources") or calib.get("resolved_sources")
        if not isinstance(source_paths, dict):
            source_paths = None

        current = _CS.inspect_calibration_dataset(
            etalons_paths=et_paths,
            work_dir=_dir("work_dir", "work"),
            img_dir=_dir("img_dir", "rug_img"),
            rect_dir=rect_d,
            rugs_dir=_dir("rugs_dir", "rugs"),
            source_paths=source_paths,
            verified_only=verified_only,
        )
        et_total = recolor_etalons_count if recolor_etalons_count is not None else current["usable_count"]
        calib_fresh = current["dataset_fingerprint"] == checked_fp
        return {
            "calib": calib,
            "calib_ts": calib_ts,
            "et_ts": et_ts,
            "et_total": et_total,
            "latest_et": current["latest_usable_ts"] or latest_et,
            "latest_revoked_ts": current["latest_revoked_ts"] or latest_rev,
            "calib_fresh": calib_fresh,
            "dataset_fingerprint": current["dataset_fingerprint"],
            "checked_fingerprint": checked_fp,
            "verified_only": verified_only,
            "skip_reasons": current["skip_reasons"],
        }

    et_total = recolor_etalons_count if recolor_etalons_count is not None else len(et_ts)
    n_calib = int((calib or {}).get("n_etalons") or 0)
    count_ok = (n_calib == et_total) if et_total > 0 else (n_calib >= 0)
    calib_fresh = bool(calib) and (calib_ts >= latest_change) and count_ok
    return {
        "calib": calib,
        "calib_ts": calib_ts,
        "et_ts": et_ts,
        "et_total": et_total,
        "latest_et": latest_et,
        "latest_revoked_ts": latest_rev,
        "calib_fresh": calib_fresh,
        "dataset_fingerprint": None,
        "checked_fingerprint": None,
        "verified_only": None,
        "skip_reasons": {},
    }


def apply_mission_auto_transition(
    goals: List[Dict[str, Any]],
    *,
    data_dir: Path,
    models_dir: Path,
    mc: Dict[str, Any],
    left: Dict[str, int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """T-129 item 3: Check goal completion (e.g. 15/15 recolor) and auto-transition stage."""
    state = load_mission_state(data_dir)
    fresh = _schemefit_freshness(data_dir, models_dir)
    calib_ts = fresh["calib_ts"]
    calib_fresh = fresh["calib_fresh"]
    forced_stage2 = state.get("recolor_stage") == "recolor_verify"

    updated_goals: List[Dict[str, Any]] = []
    transitions: List[Dict[str, Any]] = []

    for g in goals:
        gid = str(g.get("id") or "")
        if gid == "recolor":
            dn = int(g.get("done") or 0)
            tgt = int(g.get("target") or 15)
            if (dn >= tgt and calib_fresh) or forced_stage2:
                since_ts = calib_ts or float(state.get("recolor_stage_ts") or 0.0)
                verify_done = sum(1 for t in (mc.get("ts") or {}).get("recolor", []) if float(t) >= since_ts)
                verify_tgt = 50
                ng = {
                    "id": "recolor_verify",
                    "queue": "recolor",
                    "label": "Проверить 50 автораскрасок в /m",
                    "unit": "проверок",
                    "done": verify_done,
                    "target": verify_tgt,
                    "pct": round(min(100.0, 100.0 * verify_done / verify_tgt), 1),
                    "left": int(left.get("recolor") or 0),
                    "stage": 2,
                    "prev_goal": "recolor",
                }
                updated_goals.append(ng)
                transitions.append({
                    "goal_id": "recolor",
                    "status": "switched",
                    "to_stage": ng["id"],
                    "label": ng["label"],
                })
                continue
            if dn >= tgt and not calib_fresh:
                g_copy = dict(g)
                g_copy["completed"] = True
                g_copy["next_action"] = {
                    "id": "calibrate_schemefit",
                    "label": "Откалибровать SchemeFit (T-130)",
                    "api": "/api/latif/calibrate_schemefit",
                    "method": "POST",
                    "cmd": "python3 cps/tools/calibrate_schemefit.py",
                }
                g_copy["next_stage"] = {
                    "id": "recolor_verify",
                    "queue": "recolor",
                    "label": "Проверить 50 автораскрасок в /m",
                    "target": 50,
                }
                updated_goals.append(g_copy)
                transitions.append({
                    "goal_id": "recolor",
                    "status": "ready_to_calibrate",
                    "action_id": "calibrate_schemefit",
                    "action_label": "Откалибровать SchemeFit (T-130)",
                    "next_stage": g_copy["next_stage"],
                })
                continue
        updated_goals.append(g)

    return updated_goals, transitions


def _colab_cell_snippet(script_path: str) -> str:
    """Build a ready-to-paste Google Colab cell for a `cps/tools/colab/*.py` script."""
    return (
        '!pip -q install -U "timm>=1.0.20" "transformers>=4.57" accelerate\n'
        '!rm -rf /content/carpevo && git clone --depth 1 -b cps-v5 https://github.com/22adolgikh-pixel/carpevo.git /content/carpevo\n'
        '!rm -rf /content/cd && git clone --depth 1 --filter=blob:none --sparse -b cps-data https://github.com/22adolgikh-pixel/carpevo.git /content/cd && cd /content/cd && git sparse-checkout set --no-cone \'/data/rugs/*\'\n'
        '%env CPS_KEY=<вставьте_ключ_из_Люди_ключ>\n'
        '%cd /content/carpevo\n'
        f'%run {script_path}'
    )


def build_next_actions(
    *,
    data_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    eval_dir: Optional[Path] = None,
    meters: Optional[List[Dict[str, Any]]] = None,
    mc: Optional[Dict[str, Any]] = None,
    left: Optional[Dict[str, int]] = None,
    recolor_etalons_count: Optional[int] = None,
    baku_shirvan_count: Optional[int] = None,
    catalog_rugs_count: Optional[int] = None,
    overrides: Optional[Dict[str, Optional[float]]] = None,
) -> Dict[str, Any]:
    """Build prioritized self-reminding Latif next actions across all 7 models & mission stages."""
    ddir = data_dir or (REPO_ROOT / "data")
    mdir = models_dir or (CPS_DIR / "models")
    _ = eval_dir or (REPO_ROOT / "eval_out")

    counts = mc if mc is not None else load_micro_counts(ddir / "micro.jsonl")
    m_list = meters if meters is not None else compute_retrain_meters(
        counts, models_dir=mdir, data_dir=ddir, overrides=overrides, include_untrained=True
    )
    left_map = left or {}
    spec_by_k = {s["k"]: s for s in MODEL_SPECS}

    fresh = _schemefit_freshness(ddir, mdir, recolor_etalons_count=recolor_etalons_count)
    et_total = fresh["et_total"]
    calib_ts = fresh["calib_ts"]
    calib_fresh = fresh["calib_fresh"]

    recolor_target = int(os.environ.get("CPS_RETRAIN_RECOLOR", "15"))
    actions: List[Dict[str, Any]] = []

    # 1. Mission recolor stage transition / SchemeFit T-130 calibration
    rc_meter = next((m for m in m_list if m["k"] == "recolor"), None)
    if et_total >= recolor_target and not calib_fresh:
        actions.append({
            "id": "calibrate_schemefit",
            "kind": "calibrate",
            "priority": 1,
            "model": "recolor",
            "title": "Откалибровать SchemeFit (T-130)",
            "detail": f"Собрано {et_total}/{recolor_target} эталонов раскраски — можно подобрать пороги LOO и перейти к проверке 50 автораскрасок.",
            "cta": "Откалибровать SchemeFit",
            "url": "/api/latif/calibrate_schemefit",
            "method": "POST",
            "cmd": "python3 cps/tools/calibrate_schemefit.py",
            "remain": 0,
            "new": et_total,
            "need": recolor_target,
            "next_stage": {
                "id": "recolor_verify",
                "queue": "recolor",
                "label": "Проверить 50 автораскрасок в /m",
                "target": 50,
            },
        })
    elif calib_fresh:
        verify_done = sum(1 for t in (counts.get("ts") or {}).get("recolor", []) if float(t) >= calib_ts)
        if verify_done < 50:
            rem_v = 50 - verify_done
            actions.append({
                "id": "stage_recolor_verify",
                "kind": "mission_stage",
                "priority": 2,
                "model": "recolor",
                "title": f"Проверить {rem_v} автораскрасок в /m (этап 2: {verify_done}/50)",
                "detail": "SchemeFit откалиброван (schemefit_calib_v1.json) — проверьте автораскраски после калибровки.",
                "cta": "Проверить в /m →",
                "url": "/m?k=recolor",
                "method": "GET",
                "remain": rem_v,
                "new": verify_done,
                "need": 50,
            })

    # 2. Threshold reached -> retrain actions
    for m in m_list:
        k = m["k"]
        if k == "recolor" and any(a["id"] == "calibrate_schemefit" for a in actions):
            continue
        if not m.get("ready"):
            continue
        sp = spec_by_k[k]
        is_calib = (k == "recolor")
        is_colab = not sp.get("server") and str(sp.get("cmd") or "").startswith("cps/tools/colab/")
        actions.append({
            "id": f"retrain_{k}",
            "kind": "retrain",
            "priority": 1,
            "model": k,
            "title": f"Порог набран — переобучить {sp['name']}",
            "detail": f"Накоплено {m['new']}/{m['need']} новых ответов (после {m['since']}).",
            "cta": "Откалибровать" if is_calib else ("Команда обучения" if sp.get("server") else "Colab скрипт"),
            "url": sp.get("api") if is_calib else None,
            "method": sp.get("method") if is_calib else None,
            "cmd": sp["cmd"],
            "colab_cell": _colab_cell_snippet(sp["cmd"]) if is_colab else None,
            "remain": 0,
            "new": m["new"],
            "need": m["need"],
        })

    # 3. Weights newer than catalog batch -> batch run action
    rugs_dir = ddir / "rugs"
    if catalog_rugs_count is None:
        catalog_rugs_count = sum(1 for _ in rugs_dir.glob("*.json")) if rugs_dir.exists() else 0
    newest_w, newest_mt, batch_mt = _latest_weight_vs_batch(mdir, ddir)
    if newest_w and catalog_rugs_count > 0 and newest_mt > batch_mt:
        actions.append({
            "id": "wave5_batch_run",
            "kind": "batch",
            "priority": 2,
            "model": "batch",
            "title": "Веса новее каталога — запустить батч-прогон",
            "detail": f"Модель {newest_w} обновлена позже последнего батча (каталог: {catalog_rugs_count} ковров).",
            "cta": "Батч-прогон",
            "url": "/api/open/wave5_batch_import",
            "method": None,
            "cmd": "python3 cps/tools/colab/run_wave5_catalog_batch.py",
            "colab_cell": _colab_cell_snippet("cps/tools/colab/run_wave5_catalog_batch.py"),
            "remain": int(catalog_rugs_count),
        })

    # 4. T-132 Focus Queue: Baku vs Shirvan
    if baku_shirvan_count is None:
        baku_shirvan_count = _estimate_baku_shirvan_count(ddir)
    if baku_shirvan_count > 0 or (mdir / "school_struct_v1.json").exists():
        cnt_txt = f"{baku_shirvan_count} спорных" if baku_shirvan_count > 0 else "фокус-очередь T-115"
        actions.append({
            "id": "focus_baku_shirvan",
            "kind": "focus",
            "priority": 2,
            "model": "sch",
            "title": f"Баку vs Ширван ({cnt_txt})",
            "detail": "Прицельная очередь /m для выравнивания путаницы Baku / Shirvan в T-115.",
            "cta": "Баку vs Ширван →",
            "url": "/m?k=sch&sch_focus=baku_shirvan",
            "method": "GET",
            "queue": "sch",
            "sch_focus": "baku_shirvan",
            "remain": int(baku_shirvan_count),
        })

    # 5. Collect more answers for models below threshold
    collect_cands: List[Dict[str, Any]] = []
    for m in m_list:
        k = m["k"]
        if m.get("ready"):
            continue
        if k == "recolor" and calib_fresh:
            continue
        sp = spec_by_k[k]
        remain = max(1, int(m["need"]) - int(m["new"]))
        q_left = left_map.get(sp["queue"])
        collect_cands.append({
            "id": f"collect_{k}",
            "kind": "collect",
            "priority": 3,
            "model": k,
            "title": f"Собрать ещё {remain} ответов: {sp['short']}",
            "detail": f"{m['new']}/{m['need']} до переобучения" + (f" · в очереди /m: {q_left}" if q_left is not None else ""),
            "cta": "В /m →",
            "url": f"/m?k={sp['queue']}",
            "method": "GET",
            "queue": sp["queue"],
            "remain": remain,
            "new": m["new"],
            "need": m["need"],
            "pct": m["pct"],
        })
    # Closest to completion first
    collect_cands.sort(key=lambda a: (-float(a.get("pct") or 0.0), a["remain"]))
    actions.extend(collect_cands)

    actions.sort(key=lambda a: (int(a.get("priority") or 9), int(a.get("remain") or 0)))

    return {
        "ok": True,
        "models_count": len(m_list),
        "ready_count": sum(1 for m in m_list if m.get("ready")),
        "meters": m_list,
        "actions": actions,
        "top_action": actions[0] if actions else None,
        "recolor_etalons": et_total,
        "recolor_target": recolor_target,
        "schemefit_calibrated": calib_fresh,
        "baku_shirvan_count": int(baku_shirvan_count),
    }


def _estimate_baku_shirvan_count(data_dir: Path) -> int:
    """Fast scan of batch suggestions or rug cards for Baku/Shirvan T-115 uncertainty."""
    bp = data_dir / "wave5_batch_suggestions.json"
    if bp.exists():
        d = _safe_json(bp) or {}
        rugs_map = d.get("rugs") if isinstance(d.get("rugs"), dict) else {}
        n = 0
        for entry in rugs_map.values():
            sug = (entry or {}).get("school_suggest") or {}
            if is_baku_shirvan_ambiguous(sug):
                n += 1
        if n > 0:
            return n
    return 0


def is_baku_shirvan_ambiguous(sug: Optional[Dict[str, Any]], max_margin: float = 0.25) -> bool:
    """Return True if a T-115 prediction dict hesitates between `baku` and `shirvan`."""
    if not isinstance(sug, dict):
        return False
    probs = dict(sug.get("probs") or {})
    top3 = sug.get("top3") or []
    for item in top3:
        if isinstance(item, dict) and item.get("school") and item.get("p") is not None:
            probs.setdefault(str(item["school"]), float(item["p"]))
    if not probs:
        return False
    ranked = sorted(probs.items(), key=lambda kv: -float(kv[1]))
    top1_sc = ranked[0][0] if len(ranked) >= 1 else ""
    top2_sc = ranked[1][0] if len(ranked) >= 2 else ""
    p_b = float(probs.get("baku") or 0.0)
    p_s = float(probs.get("shirvan") or 0.0)
    if {top1_sc, top2_sc} == {"baku", "shirvan"}:
        return True
    if p_b > 0.0 and p_s > 0.0 and (p_b + p_s) >= 0.35 and abs(p_b - p_s) <= max_margin:
        return True
    if len(ranked) >= 2 and ranked[0][0] in ("baku", "shirvan"):
        margin = float(ranked[0][1]) - float(ranked[1][1])
        if margin <= 0.15 and max(p_b, p_s) >= 0.20 and min(p_b, p_s) >= 0.12:
            return True
    return False
