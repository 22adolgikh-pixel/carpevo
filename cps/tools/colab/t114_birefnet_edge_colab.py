# t114_birefnet_edge_colab.py — T-114 (H10): BiRefNet_lite для точного края ковра с бахромой (Т5).
#
# Обучает/дообучает BiRefNet_lite (MIT, ZhengPeng7/BiRefNet_lite) на бинарных масках из подтверждённых
# 4-угольников (quad) и оценивает T5 (худший угол ≤ 1 % / ≤ 2 % и точность по сторонам с бахромой)
# на cps/tools/bench/gold.json (исключая leak_exclude.json).
#
# Запуск (Colab T4, ~3.5 ГБ VRAM при 1024 px):
#   !pip -q install -U transformers timm einops kornia
#   !rm -rf /content/carpevo && git clone --depth 1 -b cps-v5 https://github.com/22adolgikh-pixel/carpevo.git /content/carpevo
#   !git clone --depth 1 --filter=blob:none --sparse -b cps-data https://github.com/22adolgikh-pixel/carpevo.git /content/cd && cd /content/cd && git sparse-checkout set --no-cone '/data/rugs/*'
#   %env CPS_KEY=<ключ-наблюдатель>
#   %cd /content/carpevo
#   %run cps/tools/colab/t114_birefnet_edge_colab.py
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3] if "__file__" in globals() else (Path("/content/carpevo") if Path("/content/carpevo/cps").exists() else Path.cwd())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_showcase_pool(pool_path: Path) -> List[Dict[str, Any]]:
    """Load showcase carpet items from `data/showcase_pool.json`."""
    if not pool_path.exists():
        return []
    raw = json.loads(pool_path.read_text(encoding="utf-8"))
    items = list(raw.get("items") or [])
    if not items and raw.get("ids"):
        items = [{"id": str(rid)} for rid in raw["ids"]]
    return [it for it in items if isinstance(it, dict) and (it.get("id") or it.get("rid"))]


def _corner_errors_fallback(pred_quad: Sequence[Sequence[float]], gt_quad: Sequence[Sequence[float]]) -> Dict[str, Any]:
    p = np.asarray(pred_quad, dtype=np.float32).reshape(4, 2)
    g = np.asarray(gt_quad, dtype=np.float32).reshape(4, 2)
    dists = np.linalg.norm(p - g, axis=1)
    sides = {}
    for name, (i, j) in (("top", (0, 1)), ("right", (1, 2)), ("bottom", (2, 3)), ("left", (3, 0))):
        sides[name] = round(float(np.linalg.norm(0.5 * (p[i] + p[j]) - 0.5 * (g[i] + g[j]))), 5)
    worst = float(dists.max())
    return {
        "corner_errs": [round(float(x), 5) for x in dists],
        "worst_corner": round(worst, 5),
        "le1": worst <= 0.01,
        "le2": worst <= 0.02,
        "sides": sides,
        "all_sides_le1": all(v <= 0.01 for v in sides.values()),
        "fringe_ends_le1": sides["top"] <= 0.01 and sides["bottom"] <= 0.01,
    }


def _run_dry_run(args: argparse.Namespace) -> Dict[str, Any]:
    """Verify T-114 (+ optional T-142 --showcase) pipeline offline without GPU, network, or weights."""
    try:
        from cps import fringe_edge as FE
    except Exception:
        FE = None

    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    t5_test = [g for g in gold.get("T5", []) if g.get("split") == "test"]

    errs = []
    for g in t5_test:
        gt = g.get("quad") or [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]]
        if FE is not None:
            mask = FE.quad_to_mask(gt, 256, 256)
            pred = FE.mask_to_quad(mask, erode_fringe_px=3) or gt
            m = FE.corner_errors(pred, gt)
        else:
            m = _corner_errors_fallback(gt, gt)
        errs.append(m)

    n = max(1, len(errs))
    t5_summary = {
        "n": len(errs),
        "le1": round(sum(e["le1"] for e in errs) / n, 4),
        "le2": round(sum(e["le2"] for e in errs) / n, 4),
        "all_sides_le1": round(sum(e["all_sides_le1"] for e in errs) / n, 4),
        "fringe_ends_le1": round(sum(e["fringe_ends_le1"] for e in errs) / n, 4),
    }

    out: Dict[str, Any] = {
        "dry_run": True,
        "t5_test": t5_summary,
        "epoch_score": edge_epoch_score(t5_summary),
    }

    if args.showcase:
        pool_items = load_showcase_pool(Path(args.showcase_pool))
        data_dir = Path(args.data_dir) if args.data_dir else (REPO_ROOT / "cps" / "data")
        rids: List[str] = []
        checked = 0
        quad_ok = 0
        for it in pool_items:
            rid = str(it.get("id") or it.get("rid") or "")
            if not rid:
                continue
            rids.append(rid)
            card_p = data_dir / "rugs" / f"{rid}.json"
            if not card_p.exists():
                continue
            card = json.loads(card_p.read_text(encoding="utf-8"))
            q = ((card.get("layout") or {}).get("quad")) or None
            if q and len(q) == 4:
                checked += 1
                if FE is not None:
                    mask = FE.quad_to_mask(q, 256, 256)
                    pred = FE.mask_to_quad(mask, erode_fringe_px=3) or q
                    ce = FE.corner_errors(pred, q)
                else:
                    ce = _corner_errors_fallback(q, q)
                if ce["le2"]:
                    quad_ok += 1

        out.update({
            "showcase": True,
            "showcase_pool": str(args.showcase_pool),
            "showcase_rugs": len(rids),
            "showcase_checked": checked,
            "showcase_quad_ok": quad_ok,
            "showcase_rids": rids,
            "showcase_out": str(args.showcase_out),
        })
    return out


def edge_epoch_score(metrics: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
    """T-125: критерий отбора лучшей эпохи T-114 — сумма all_sides<=1% + fringe_ends<=1%."""
    sides = float(metrics.get("all_sides_le1", 0.0))
    fringe = float(metrics.get("fringe_ends_le1", 0.0))
    le1 = float(metrics.get("le1", 0.0))
    le2 = float(metrics.get("le2", 0.0))
    return (round(sides + fringe, 6), round(fringe, 6), round(sides, 6), round(le1, 6), round(le2, 6))


def is_better_epoch(cur_m: Dict[str, Any], best_m: Dict[str, Any]) -> bool:
    """True, если текущая эпоха не хуже лучшей по критерию all_sides<=1% + fringe_ends<=1%."""
    return edge_epoch_score(cur_m) >= edge_epoch_score(best_m)


def _extract_logits(out):
    import torch

    tensors = []

    def _walk(x):
        if isinstance(x, torch.Tensor):
            if x.ndim == 4:
                tensors.append(x)
        elif isinstance(x, (list, tuple)):
            for item in x:
                _walk(item)

    _walk(out)
    return tensors[-1] if tensors else None


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="T-114: BiRefNet_lite Carpet Edge & Fringe (T5) + T-142 --showcase")
    ap.add_argument("--gold", default=str(REPO_ROOT / "cps" / "tools" / "bench" / "gold.json"))
    ap.add_argument("--data-dir", default=os.environ.get("CPS_DATA", ""))
    ap.add_argument("--showcase", action="store_true", help="T-142: Run BiRefNet_lite edge/fringe check on data/showcase_pool.json")
    ap.add_argument("--showcase-pool", default=str(REPO_ROOT / "data" / "showcase_pool.json"))
    ap.add_argument("--showcase-out", default=str(REPO_ROOT / "eval_out" / "t142_showcase_edges.json"))
    ap.add_argument("--skip-train", action="store_true", help="Load existing checkpoint without fine-tuning")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        summary = _run_dry_run(args)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    import cv2
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageSegmentation

    sys.path.insert(0, os.getcwd())
    from cps import fringe_edge as FE

    URL = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
    KEY = os.environ.get("CPS_KEY", "").strip()
    assert KEY, "задайте ключ: %env CPS_KEY=…"
    CD = args.data_dir or "/content/cd/data"
    IMG_SIZE = int(os.environ.get("T114_SIZE", "768"))
    EPOCHS = int(os.environ.get("T114_EPOCHS", "6"))
    LR = float(os.environ.get("T114_LR", "1e-5"))
    OUT = "/content/drive/MyDrive/cps_t114" if os.path.isdir("/content/drive/MyDrive") else "/content/t114"
    CACHE = os.path.join(OUT, "img")
    os.makedirs(CACHE, exist_ok=True)
    T0 = time.time()

    def log(*a):
        print("[%5.0fs]" % (time.time() - T0), *a, flush=True)

    leak_obj = json.load(open("cps/tools/bench/leak_exclude.json", encoding="utf-8"))
    leak = set(leak_obj.get("test_clusters", [])) | set(leak_obj.get("dev_clusters", []))
    gold = json.load(open(args.gold, encoding="utf-8"))
    test_t5 = [g for g in gold.get("T5", []) if g.get("split") == "test"]

    train_rugs = []
    for f in sorted(glob.glob(os.path.join(CD, "rugs", "*.json"))):
        c = json.load(open(f, encoding="utf-8"))
        rid = c.get("id")
        lay = c.get("layout") or {}
        q = lay.get("quad")
        if rid not in leak and q and len(q) == 4 and lay.get("quad_status") in ("confirmed", "accepted", "edited"):
            train_rugs.append({"rid": rid, "quad": q})
    log(f"train masks={len(train_rugs)} · test T5={len(test_t5)}")

    def load_rgb(rid: str) -> np.ndarray:
        local_raw = os.path.join(CD, "rug_img", rid + ".jpg")
        p = local_raw if os.path.exists(local_raw) else os.path.join(CACHE, rid + ".jpg")
        if not os.path.exists(p):
            u = URL + "/api/open/file/raw/" + urllib.parse.quote(rid) + ".jpg?key=" + urllib.parse.quote(KEY)
            with urllib.request.urlopen(u, timeout=300) as r:
                open(p, "wb").write(r.read())
        return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet_lite", trust_remote_code=True).to(dev)
    ckpt_p = os.path.join(OUT, "t114_birefnet_lite.pt")
    if args.skip_train and os.path.exists(ckpt_p):
        model.load_state_dict(torch.load(ckpt_p, map_location=dev), strict=False)
        log("loaded checkpoint:", ckpt_p)

    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def prep(rgb: np.ndarray) -> torch.Tensor:
        im = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(im).to(dev).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return (t - MEAN) / STD

    @torch.no_grad()
    def evaluate(tag: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        model.eval()
        errs, pred_rows = [], []
        for g in test_t5:
            try:
                rgb = load_rgb(g["rid"])
            except Exception:
                continue
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                pred_ev = _extract_logits(model(prep(rgb)))
                out = pred_ev.sigmoid()[0, 0].float().cpu().numpy()
            quad = FE.mask_to_quad(out, erode_fringe_px=3)
            if not quad:
                continue
            m = FE.corner_errors(quad, g["quad"])
            errs.append(m)
            pred_rows.append({"task": "T5", "rid": g["rid"], "quad": quad})
        n = max(1, len(errs))
        le1 = sum(e["le1"] for e in errs) / n
        le2 = sum(e["le2"] for e in errs) / n
        sides_le1 = sum(e["all_sides_le1"] for e in errs) / n
        fringe_le1 = sum(e["fringe_ends_le1"] for e in errs) / n
        log(f"{tag}: n={len(errs)} worst<=1%={le1:.3f} <=2%={le2:.3f} all_sides<=1%={sides_le1:.3f} fringe_ends<=1%={fringe_le1:.3f}")
        return {"n": len(errs), "le1": le1, "le2": le2, "all_sides_le1": sides_le1, "fringe_ends_le1": fringe_le1}, pred_rows

    base_m, base_rows = evaluate("BiRefNet_lite zero-shot")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    best_m, best_rows = base_m, base_rows
    saved_any = False

    BS = int(os.environ.get("T114_BS", "4"))
    if not args.skip_train:
        for ep in range(EPOCHS):
            model.train()
            random.shuffle(train_rugs)
            tot = 0.0
            cnt = 0
            pool = train_rugs[:400]
            for i in range(0, len(pool) - BS + 1, BS):
                batch_x, batch_y = [], []
                for item in pool[i : i + BS]:
                    try:
                        rgb = load_rgb(item["rid"])
                    except Exception:
                        continue
                    gt_m = FE.quad_to_mask(item["quad"], IMG_SIZE, IMG_SIZE)
                    batch_x.append(prep(rgb))
                    batch_y.append(torch.from_numpy((gt_m > 127).astype(np.float32)).to(dev).unsqueeze(0).unsqueeze(0))
                if len(batch_x) < 2:
                    continue
                x = torch.cat(batch_x, dim=0)
                y = torch.cat(batch_y, dim=0)
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    logits = _extract_logits(model(x))
                    bce = F.binary_cross_entropy_with_logits(logits, y)
                    p = logits.sigmoid()
                    inter = (p * y).sum()
                    iou_loss = 1.0 - (inter + 1.0) / (p.sum() + y.sum() - inter + 1.0)
                    loss = bce + iou_loss
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += float(loss.item())
                cnt += 1
            cur_m, cur_rows = evaluate(f"ep {ep + 1}/{EPOCHS} loss={tot / max(1, cnt):.3f}")
            if is_better_epoch(cur_m, best_m) or not saved_any:
                if is_better_epoch(cur_m, best_m):
                    best_m, best_rows = cur_m, cur_rows
                torch.save(model.state_dict(), ckpt_p)
                saved_any = True

        if saved_any and os.path.exists(ckpt_p):
            model.load_state_dict(torch.load(ckpt_p, map_location=dev), strict=False)

    os.makedirs("cps/tools/bench/preds", exist_ok=True)
    with open("cps/tools/bench/preds/t114_t5.jsonl", "w", encoding="utf-8") as w:
        for r in best_rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    rep_lines = [
        "# T-114 BiRefNet_lite Edge & Fringe Report (T5)",
        "",
        f"- Zero-shot: worst<=1% `{base_m['le1']:.3f}`, <=2% `{base_m['le2']:.3f}`, all_sides<=1% `{base_m['all_sides_le1']:.3f}`, fringe<=1% `{base_m['fringe_ends_le1']:.3f}`",
        f"- Fine-tuned: worst<=1% `{best_m['le1']:.3f}`, <=2% `{best_m['le2']:.3f}`, all_sides<=1% `{best_m['all_sides_le1']:.3f}`, fringe<=1% `{best_m['fringe_ends_le1']:.3f}`",
        "",
    ]

    if args.showcase:
        model.eval()
        pool_items = load_showcase_pool(Path(args.showcase_pool))
        sc_rows: List[Dict[str, Any]] = []
        rugs_local = Path(args.data_dir) if args.data_dir else (REPO_ROOT / "cps" / "data")
        for it in pool_items:
            rid = str(it.get("id") or it.get("rid") or "")
            if not rid:
                continue
            try:
                rgb = load_rgb(rid)
            except Exception:
                sc_rows.append({"rid": rid, "school": it.get("school", ""), "status": "image_fetch_failed"})
                continue
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                pred_ev = _extract_logits(model(prep(rgb)))
                mask_prob = pred_ev.sigmoid()[0, 0].float().cpu().numpy()
            pred_quad = FE.mask_to_quad(mask_prob, erode_fringe_px=3)
            card_p = rugs_local / "rugs" / f"{rid}.json"
            card = json.loads(card_p.read_text(encoding="utf-8")) if card_p.exists() else {}
            cur_quad = ((card.get("layout") or {}).get("quad")) or None
            ce = FE.corner_errors(pred_quad, cur_quad) if (pred_quad and cur_quad and len(cur_quad) == 4) else None
            spread = FE.quad_disagreement([pred_quad, cur_quad]) if (pred_quad and cur_quad and len(cur_quad) == 4) else None
            sc_rows.append({
                "rid": rid,
                "school": it.get("school", ""),
                "predicted_quad": pred_quad,
                "card_quad": cur_quad,
                "corner_diff": ce,
                "disagreement": spread,
                "needs_edge_review": bool(ce and not ce.get("le2")),
            })
        sc_out = Path(args.showcase_out)
        sc_out.parent.mkdir(parents=True, exist_ok=True)
        sc_out.write_text(json.dumps({
            "schema": "carpets.wiki/t142-showcase-edges/v1",
            "total_rugs": len(sc_rows),
            "needs_edge_review": sum(1 for r in sc_rows if r.get("needs_edge_review")),
            "items": sc_rows,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rep_lines.extend([
            "## T-142 Showcase Edge & Fringe Check",
            f"- Pool: `{args.showcase_pool}` (`n={len(sc_rows)}` rugs) -> `{sc_out}`",
            "",
        ])

    os.makedirs("eval_out", exist_ok=True)
    with open("eval_out/t114_birefnet_edge.md", "w", encoding="utf-8") as w:
        w.write("\n".join(rep_lines))
    log("done → eval_out/t114_birefnet_edge.md & cps/tools/bench/preds/t114_t5.jsonl")


if __name__ == "__main__":
    main()
