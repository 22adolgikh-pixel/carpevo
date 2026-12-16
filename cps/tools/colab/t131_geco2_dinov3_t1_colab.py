# t131_geco2_dinov3_t1_colab.py — T-131: Лечение повторов Т1:
#   1. Мульти-масштабный GeCo2 (и уменьшенный SAM 3 для крупных медальонов, без OOM на T4)
#   2. Фильтрация кандидатов по физическому масштабу cps/knot_scale.py (±30%)
#   3. Реранкер эмбеддингами дообученного DINOv3 T-109 (vit_small_patch16_dinov3.lvd1689m + LoRA)
#   4. Подбор порога на dev_set.json / split=dev и честный замер на 99 группах T1 (eval_out/t131_geco2_dinov3_t1.md)
#
# Запуск в Colab (T4):
#   !pip -q install -U "transformers>=4.57" "timm>=1.0.20" accelerate
#   !git clone --depth 1 -b cps-v5 https://github.com/22adolgikh-pixel/carpevo.git /content/carpevo
#   %env CPS_KEY=<ключ-наблюдатель из Студии>
#   %cd /content/carpevo
#   %run cps/tools/colab/t131_geco2_dinov3_t1_colab.py
#
# Локальная проверка без GPU и сети:
#   python3 cps/tools/colab/t131_geco2_dinov3_t1_colab.py --dry-run
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3] if "__file__" in globals() else (Path("/content/carpevo") if Path("/content/carpevo/cps").exists() else Path.cwd())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps import repeat_ensemble as RE
from cps import repeat_rerank as RR
from cps.tools.bench import score as S


def _fetch_image(rid: str, cache_dir: Path, url: str, key: str) -> Image.Image:
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"{rid}.jpg"
    if not p.exists():
        u = f"{url.rstrip('/')}/api/open/file/raw/{urllib.parse.quote(rid)}.jpg?key={urllib.parse.quote(key)}"
        with urllib.request.urlopen(u, timeout=300) as r:
            p.write_bytes(r.read())
    return Image.open(p).convert("RGB")


def _load_rug_card(rid: str, data_dir: Optional[Path]) -> Optional[Dict[str, Any]]:
    if not data_dir:
        return None
    p = data_dir / "rugs" / f"{rid}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _fetch_card_api(rid: str, url: str, key: str) -> Optional[Dict[str, Any]]:
    u = f"{url.rstrip('/')}/api/open/card/{urllib.parse.quote(rid)}.json?key={urllib.parse.quote(key)}"
    try:
        with urllib.request.urlopen(u, timeout=60) as r:
            obj = json.loads(r.read().decode("utf-8"))
        return obj if isinstance(obj, dict) and obj.get("id") else None
    except Exception:
        return None


def load_showcase_pool(pool_path: Path) -> List[Dict[str, Any]]:
    """Load showcase carpet items from `data/showcase_pool.json`."""
    if not pool_path.exists():
        return []
    raw = json.loads(pool_path.read_text(encoding="utf-8"))
    items = list(raw.get("items") or [])
    if not items and raw.get("ids"):
        items = [{"id": str(rid)} for rid in raw["ids"]]
    return [it for it in items if isinstance(it, dict) and (it.get("id") or it.get("rid"))]


def extract_showcase_exemplars(card: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[List[float]]]:
    """Extract unique exemplar motif groups and existing boxes from a rug card."""
    marks = [m for m in (card.get("marks") or []) if isinstance(m, dict) and m.get("status") != "rejected" and isinstance(m.get("box"), (list, tuple)) and len(m["box"]) >= 4]
    existing_boxes = [[float(v) for v in m["box"][:4]] for m in marks]

    confirmed = [m for m in marks if m.get("status") == "confirmed"]
    pool = confirmed if confirmed else [m for m in marks if m.get("status") == "proposed"]

    grouped: Dict[str, Dict[str, Any]] = {}
    for m in pool:
        box = [float(v) for v in m["box"][:4]]
        gkey = str(m.get("scheme") or m.get("group") or m.get("motif") or m.get("id") or "")
        if not gkey or gkey in grouped:
            continue
        grouped[gkey] = {
            "group": gkey,
            "scheme": str(m.get("scheme") or ""),
            "motif": str(m.get("motif") or ""),
            "zone": str(m.get("zone") or "field"),
            "exemplar": box,
            "exemplar_source": "confirmed_mark" if confirmed else "proposed_mark",
        }
    return list(grouped.values()), existing_boxes


def _build_geco2_scales(img_h: int, img_w: int, exemplar_box: Sequence[float]) -> List[float]:
    base_sc, _ = RE.scale_for_geco2(img_h, img_w, exemplar_box, max_exemplar_px=72, min_scale=0.20)
    scales = sorted({
        round(max(0.18, min(1.0, base_sc * 0.75)), 3),
        round(base_sc, 3),
        round(min(1.0, base_sc * 1.35), 3),
    })
    return scales


def _sam3_maxside_for_exemplar(img_h: int, img_w: int, exemplar_box: Sequence[float]) -> int:
    """Downscale large-medallion carpets for SAM 3 to avoid T4 OOM and preserve global context."""
    ex_px = max(float(exemplar_box[2]) * img_w, float(exemplar_box[3]) * img_h)
    if ex_px >= 180:
        return 1024
    if ex_px >= 110:
        return 1280
    return 1600


def _load_t109_embedder(ckpt_path: Optional[str], dev: str):
    """Load DINOv3-S + optional T-109 LoRA checkpoint for 224x224 crop embeddings."""
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    model_name = os.environ.get("T109_MODEL", "vit_small_patch16_dinov3.lvd1689m")
    net = timm.create_model(model_name, pretrained=True, num_classes=0).to(dev).eval()

    if ckpt_path and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=dev)
        sd = state.get("state_dict") or state.get("model") or state
        # Inject matching LoRA layers if checkpoint contains `.A` / `.B`
        if any(".A" in k or ".B" in k for k in sd):
            for blk in list(getattr(net, "blocks", []))[-6:]:
                for attr in ("qkv", "proj"):
                    base = getattr(blk.attn, attr, None)
                    if isinstance(base, nn.Linear):
                        class _LoRA(nn.Module):
                            def __init__(self, b: nn.Linear, r: int = 8):
                                super().__init__()
                                self.base = b
                                self.scale = 2.0
                                self.A = nn.Parameter(torch.zeros(r, b.in_features))
                                self.B = nn.Parameter(torch.zeros(b.out_features, r))

                            def forward(self, x):
                                return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

                        setattr(blk.attn, attr, _LoRA(base).to(dev))
        net.load_state_dict(sd, strict=False)

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def embed_crops(im: Image.Image, boxes: Sequence[Sequence[float]]) -> np.ndarray:
        if not boxes:
            return np.zeros((0, 384), dtype=np.float32)
        W, H = im.size
        tensors = []
        for b in boxes:
            x0 = max(0, int(round(float(b[0]) * W)))
            y0 = max(0, int(round(float(b[1]) * H)))
            x1 = min(W, max(x0 + 4, int(round((float(b[0]) + float(b[2])) * W))))
            y1 = min(H, max(y0 + 4, int(round((float(b[1]) + float(b[3])) * H))))
            crop = im.crop((x0, y0, x1, y1)).resize((224, 224), Image.Resampling.BILINEAR)
            arr = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255.0).permute(2, 0, 1)
            tensors.append(arr)
        batch = torch.stack(tensors, dim=0).to(dev)
        batch = (batch - mean) / std
        with torch.no_grad():
            feats = net(batch)
            feats = F.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy()

    return embed_crops


def _detect_geco2_multiscale(geco2_model, im: Image.Image, exemplar_box: Sequence[float]) -> List[Dict[str, Any]]:
    import torch
    W, H = im.size
    scales = _build_geco2_scales(H, W, exemplar_box)
    by_scale: Dict[str, List[Dict[str, Any]]] = {}
    for sc in scales:
        nw, nh = max(64, int(round(W * sc))), max(64, int(round(H * sc)))
        im_s = im.resize((nw, nh), Image.Resampling.LANCZOS) if sc < 1.0 else im
        ex_px = [exemplar_box[0] * nw, exemplar_box[1] * nh, (exemplar_box[0] + exemplar_box[2]) * nw, (exemplar_box[1] + exemplar_box[3]) * nh]
        try:
            with torch.no_grad():
                out = geco2_model.predict(im_s, [ex_px])
            boxes = out.get("boxes") or []
            scores = out.get("scores") or [0.6] * len(boxes)
            items = []
            for b, s in zip(boxes, scores):
                x1, y1, x2, y2 = [float(v) for v in b]
                items.append({
                    "box": [x1 / nw, y1 / nh, max(1e-4, (x2 - x1) / nw), max(1e-4, (y2 - y1) / nh)],
                    "score": float(s),
                })
            by_scale[f"geco2_{sc}"] = items
        except Exception:
            by_scale[f"geco2_{sc}"] = []
    return RE.fuse_repeat_proposals(by_scale, iou_thr=0.45, min_votes=1)


def _detect_sam3_downscaled(sam3_model, sam3_proc, im: Image.Image, exemplar_box: Sequence[float], dev: str) -> List[Dict[str, Any]]:
    import torch
    W, H = im.size
    maxside = _sam3_maxside_for_exemplar(H, W, exemplar_box)
    k = min(1.0, maxside / max(W, H, 1))
    im_s = im.resize((max(64, round(W * k)), max(64, round(H * k))), Image.Resampling.LANCZOS) if k < 1.0 else im
    sw, sh = im_s.size
    box_px = [exemplar_box[0] * sw, exemplar_box[1] * sh, (exemplar_box[0] + exemplar_box[2]) * sw, (exemplar_box[1] + exemplar_box[3]) * sh]
    inp = sam3_proc(images=im_s, input_boxes=[[box_px]], input_boxes_labels=[[1]], return_tensors="pt").to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
        out = sam3_model(**inp)
    res = sam3_proc.post_process_instance_segmentation(
        out, threshold=0.05, mask_threshold=0.5, target_sizes=inp.get("original_sizes").tolist()
    )[0]
    dets: List[Dict[str, Any]] = []
    boxes = res.get("boxes")
    if boxes is None:
        return dets
    for b, sc in zip(boxes.float().cpu().numpy(), res["scores"].float().cpu().numpy()):
        x1, y1, x2, y2 = b
        dets.append({
            "box": [float(x1 / sw), float(y1 / sh), float((x2 - x1) / sw), float((y2 - y1) / sh)],
            "score": float(sc),
        })
    return dets


def _run_showcase_dry_run(args, best_thr: float, rng: np.random.Generator) -> Dict[str, Any]:
    """Simulate T-142 `--showcase` repeat extraction offline on `data/showcase_pool.json`."""
    pool_items = load_showcase_pool(Path(args.showcase_pool))
    data_dir = Path(args.data_dir) if args.data_dir else (REPO_ROOT / "cps" / "data")
    showcase_rids: List[str] = []
    n_groups = 0
    n_proposals = 0

    for item in pool_items:
        rid = str(item.get("id") or item.get("rid") or "")
        if not rid:
            continue
        showcase_rids.append(rid)
        card = _load_rug_card(rid, data_dir) or {"id": rid, "w": 1200, "h": 1600, "marks": []}
        w = int(card.get("w") or item.get("w") or 1200)
        h = int(card.get("h") or item.get("h") or 1600)
        ex_list, existing_boxes = extract_showcase_exemplars(card)
        if not ex_list:
            ex_list = [{
                "group": f"seed_{rid}",
                "scheme": "",
                "motif": "",
                "zone": "field",
                "exemplar": [0.35, 0.35, 0.14, 0.12],
                "exemplar_source": "synthetic_fallback",
            }]
        for ex_info in ex_list[:4]:
            n_groups += 1
            ex = ex_info["exemplar"]
            synth_rep = [round(min(0.88, max(0.05, 0.90 - ex[0] - ex[2])), 4), ex[1], ex[2], ex[3]]
            raw_geco = [
                {"box": synth_rep, "score": 0.78},
                {"box": [0.04, 0.04, min(0.85, ex[2] * 2.4), min(0.85, ex[3] * 2.4)], "score": 0.91},
            ]
            raw_sam = [{"box": [synth_rep[0] + 0.002, synth_rep[1], synth_rep[2], synth_rep[3]], "score": 0.75}]
            fused = RE.fuse_repeat_proposals({"geco2": raw_geco, "sam3": raw_sam}, iou_thr=0.45, min_votes=1)
            scale_ok = RR.filter_candidates_by_knot_scale(fused, ex, img_w=w, img_h=h, card=card, tol=args.scale_tol)
            if not scale_ok:
                continue
            ex_emb = rng.normal(size=32).astype(np.float32)
            ex_emb /= np.linalg.norm(ex_emb)
            c_embs = np.stack([ex_emb + 0.08 * rng.normal(size=32).astype(np.float32) for _ in scale_ok], axis=0)
            reranked = RR.rerank_with_dinov3(
                scale_ok, ex_emb, c_embs, det_weight=args.det_weight, emb_weight=args.emb_weight, min_sim=args.min_sim
            )
            fresh = [
                c for c in reranked
                if float(c.get("score") or 0.0) >= best_thr
                and not any(RE.box_iou(c["box"], eb) >= 0.45 for eb in existing_boxes)
            ]
            n_proposals += len(fresh)

    return {
        "showcase": True,
        "showcase_pool": str(args.showcase_pool),
        "showcase_rugs": len(showcase_rids),
        "showcase_groups": n_groups,
        "showcase_proposals": n_proposals,
        "showcase_rids": showcase_rids,
        "showcase_out": str(args.showcase_out),
    }


def _run_dry_run(args) -> Dict[str, Any]:
    """Verify full T-131 pipeline offline on gold.json + dev_set.json without GPU or network."""
    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    t1_rows = list(gold.get("T1") or [])
    dev_rows = RR.select_dev_rows(gold, Path(args.dev_set) if args.dev_set else None)
    test_rows = [r for r in t1_rows if r.get("split") == "test"]

    rng = np.random.default_rng(131)
    scored_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    for row in t1_rows:
        rid, grp = row["rid"], row["group"]
        ex = row["exemplar"]
        gts = [b for b in (row.get("targets") or row.get("boxes") or []) if RE.box_iou(b, ex) < 0.5]
        # Synthetic multi-scale candidates: true repeats + scale outlier + false-positive different motif
        raw_geco = [{"box": [b[0], b[1], b[2], b[3]], "score": 0.72} for b in gts]
        raw_geco.append({"box": [0.05, 0.05, min(0.9, ex[2] * 2.2), min(0.9, ex[3] * 2.2)], "score": 0.88})  # scale outlier (> +30%)
        raw_geco.append({"box": [0.78, 0.78, ex[2], ex[3]], "score": 0.65})  # same scale, wrong motif
        raw_sam = [{"box": [b[0] + 0.003, b[1], b[2], b[3]], "score": 0.68} for b in gts]

        fused = RE.fuse_repeat_proposals({"geco2": raw_geco, "sam3": raw_sam}, iou_thr=0.45, min_votes=1)
        scale_ok = RR.filter_candidates_by_knot_scale(fused, ex, img_w=1000, img_h=1200, tol=args.scale_tol)

        # Synthetic DINOv3 T-109 embeddings: true repeats align with exemplar, wrong motif orthogonal
        ex_emb = rng.normal(size=32).astype(np.float32)
        ex_emb /= np.linalg.norm(ex_emb)
        c_embs = []
        for cand in scale_ok:
            is_gt = any(RE.box_iou(cand["box"], g) >= 0.5 for g in gts)
            if is_gt:
                v = ex_emb + 0.12 * rng.normal(size=32).astype(np.float32)
            else:
                v = rng.normal(size=32).astype(np.float32)
                v = v - np.dot(v, ex_emb) * ex_emb  # orthogonal negative
            c_embs.append(v)
        c_emb_arr = np.stack(c_embs, axis=0) if c_embs else np.zeros((0, 32), dtype=np.float32)

        reranked = RR.rerank_with_dinov3(
            scale_ok, ex_emb, c_emb_arr, det_weight=args.det_weight, emb_weight=args.emb_weight, min_sim=args.min_sim
        )
        scored_by_key[(rid, grp)] = reranked

    best_thr, dev_metrics = RR.tune_threshold_on_dev(dev_rows, scored_by_key)
    preds = [
        {
            "task": "T1",
            "rid": r["rid"],
            "group": r["group"],
            "boxes": [it["box"] for it in scored_by_key.get((r["rid"], r["group"]), []) if float(it.get("score") or 0.0) >= best_thr],
        }
        for r in t1_rows
    ]
    res = S.score(gold, {"T1": preds}, "test", ["T1"])["T1"]
    out: Dict[str, Any] = {
        "dry_run": True,
        "test_groups": len(test_rows),
        "dev_groups": len(dev_rows),
        "dev_best_threshold": best_thr,
        "dev_metrics": dev_metrics,
        "test_point": res["point"],
        "scale_tol": args.scale_tol,
    }
    if getattr(args, "showcase", False):
        out.update(_run_showcase_dry_run(args, best_thr, rng))
    return out


def main():
    ap = argparse.ArgumentParser(description="T-131: Multi-scale GeCo2/SAM3 + knot_scale + DINOv3 T-109 reranker for T1")
    ap.add_argument("--gold", default=str(REPO_ROOT / "cps" / "tools" / "bench" / "gold.json"))
    ap.add_argument("--dev-set", default=str(REPO_ROOT / "cps" / "tools" / "bench" / "dev_set.json"))
    ap.add_argument("--t109-ckpt", default=os.environ.get("T109_CKPT", ""))
    ap.add_argument("--detector", choices=("both", "geco2", "sam3"), default="both")
    ap.add_argument("--scale-tol", type=float, default=0.30)
    ap.add_argument("--det-weight", type=float, default=0.45)
    ap.add_argument("--emb-weight", type=float, default=0.55)
    ap.add_argument("--min-sim", type=float, default=0.20)
    ap.add_argument("--data-dir", default=os.environ.get("CPS_DATA", ""))
    ap.add_argument("--out-pred", default=str(REPO_ROOT / "cps" / "tools" / "bench" / "preds" / "t131_t1.jsonl"))
    ap.add_argument("--out-report", default=str(REPO_ROOT / "eval_out" / "t131_geco2_dinov3_t1.md"))
    ap.add_argument("--showcase", action="store_true", help="T-142: Run calibrated repeat detection on data/showcase_pool.json")
    ap.add_argument("--showcase-pool", default=str(REPO_ROOT / "data" / "showcase_pool.json"))
    ap.add_argument("--showcase-out", default=str(REPO_ROOT / "eval_out" / "t142_showcase_repeats.json"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        summary = _run_dry_run(args)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    url = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
    key = os.environ.get("CPS_KEY", "").strip()
    if "key=" in key:
        key = urllib.parse.parse_qs(urllib.parse.urlparse(key).query).get("key", [""])[0] or key.split("key=")[-1]
    assert key, "задайте ключ: %env CPS_KEY=…"

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path("/content/drive/MyDrive/cps_t131") if Path("/content/drive/MyDrive").is_dir() else Path("/content/t131")
    cache_dir = out_dir / "img"
    data_dir = Path(args.data_dir) if args.data_dir else (REPO_ROOT / "cps" / "data" if (REPO_ROOT / "cps" / "data").exists() else None)

    geco2_model = None
    if args.detector in ("both", "geco2"):
        try:
            from geco2 import GeCo2  # jerpelhan/GECO2
            geco2_model = GeCo2.from_pretrained("jerpelhan/GECO2").to(dev).eval()
        except Exception as e:
            print(f"[T-131] GeCo2 unavailable ({e}); continuing with available detector", flush=True)

    sam3_model = sam3_proc = None
    if args.detector in ("both", "sam3"):
        try:
            from transformers import Sam3Model, Sam3Processor
            s3_name = os.environ.get("S3_MODEL", "facebook/sam3")
            sam3_model = Sam3Model.from_pretrained(s3_name, token=os.environ.get("HF_TOKEN")).to(dev).eval()
            sam3_proc = Sam3Processor.from_pretrained(s3_name, token=os.environ.get("HF_TOKEN"))
        except Exception as e:
            print(f"[T-131] SAM 3 unavailable ({e}); continuing with available detector", flush=True)

    embed_crops = _load_t109_embedder(args.t109_ckpt or None, dev=dev)

    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    t1_rows = list(gold.get("T1") or [])
    dev_rows = RR.select_dev_rows(gold, Path(args.dev_set) if args.dev_set else None)
    test_rows = [r for r in t1_rows if r.get("split") == "test"]

    scored_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    t0 = time.time()
    for idx, row in enumerate(t1_rows):
        rid, grp = row["rid"], row["group"]
        ex = row["exemplar"]
        im = _fetch_image(rid, cache_dir, url, key)
        W, H = im.size
        card = _load_rug_card(rid, data_dir)

        props: Dict[str, List[Dict[str, Any]]] = {}
        if geco2_model is not None:
            props["geco2"] = _detect_geco2_multiscale(geco2_model, im, ex)
        if sam3_model is not None and sam3_proc is not None:
            props["sam3"] = _detect_sam3_downscaled(sam3_model, sam3_proc, im, ex, dev=dev)

        fused = RE.fuse_repeat_proposals(props, iou_thr=0.45, min_votes=1) if props else []
        scale_ok = RR.filter_candidates_by_knot_scale(fused, ex, img_w=W, img_h=H, card=card, tol=args.scale_tol)
        if scale_ok:
            all_embs = embed_crops(im, [ex] + [c["box"] for c in scale_ok])
            ex_emb, cand_embs = all_embs[0], all_embs[1:]
            reranked = RR.rerank_with_dinov3(
                scale_ok,
                ex_emb,
                cand_embs,
                det_weight=args.det_weight,
                emb_weight=args.emb_weight,
                min_sim=args.min_sim,
            )
        else:
            reranked = []
        scored_by_key[(rid, grp)] = reranked
        if (idx + 1) % 10 == 0:
            print(f"[{time.time() - t0:5.0f}s] {idx + 1}/{len(t1_rows)} · cands={len(reranked)}", flush=True)

    best_thr, dev_agg = RR.tune_threshold_on_dev(dev_rows, scored_by_key)
    preds = [
        {
            "task": "T1",
            "rid": r["rid"],
            "group": r["group"],
            "boxes": [it["box"] for it in scored_by_key.get((r["rid"], r["group"]), []) if float(it.get("score") or 0.0) >= best_thr],
        }
        for r in t1_rows
    ]

    out_pred = Path(args.out_pred)
    out_pred.parent.mkdir(parents=True, exist_ok=True)
    with out_pred.open("w", encoding="utf-8") as w:
        for p in preds:
            w.write(json.dumps(p, ensure_ascii=False) + "\n")

    res = S.score(gold, {"T1": preds}, "test", ["T1"])["T1"]
    pt = res["point"]
    ci = res["ci95"]

    rep_lines = [
        "# T-131 Multi-Scale GeCo2/SAM3 + knot_scale + DINOv3 T-109 Reranker (T1)",
        "",
        f"- Dev tuned threshold (`split=dev` + `{args.dev_set}`): `{best_thr}` (`dev F1={dev_agg['f1']:.3f}`)",
        f"- Frozen T1 Test (`n={len(test_rows)}` groups): `precision={pt['precision']:.3f}` `[{ci['precision'][0]:.3f}–{ci['precision'][1]:.3f}]`, "
        f"`recall={pt['recall']:.3f}` `[{ci['recall'][0]:.3f}–{ci['recall'][1]:.3f}]`, "
        f"`F1={pt['f1']:.3f}` `[{ci['f1'][0]:.3f}–{ci['f1'][1]:.3f}]`",
        f"- Scale filter: `cps/knot_scale.py` (`±{int(args.scale_tol * 100)}%`)",
        f"- Reranker: `DINOv3 T-109` (`det_weight={args.det_weight}`, `emb_weight={args.emb_weight}`, `min_sim={args.min_sim}`)",
        "",
    ]

    if args.showcase:
        pool_items = load_showcase_pool(Path(args.showcase_pool))
        sc_rows: List[Dict[str, Any]] = []
        total_new_props = 0
        for it in pool_items:
            rid = str(it.get("id") or it.get("rid") or "")
            if not rid:
                continue
            card = _load_rug_card(rid, data_dir) or _fetch_card_api(rid, url, key) or {"id": rid, "marks": []}
            ex_list, existing_boxes = extract_showcase_exemplars(card)
            if not ex_list:
                sc_rows.append({"rid": rid, "school": it.get("school", ""), "status": "no_exemplars", "proposals": []})
                continue
            im = _fetch_image(rid, cache_dir, url, key)
            W, H = im.size
            rug_props: List[Dict[str, Any]] = []
            for ex_info in ex_list:
                ex = ex_info["exemplar"]
                props: Dict[str, List[Dict[str, Any]]] = {}
                if geco2_model is not None:
                    props["geco2"] = _detect_geco2_multiscale(geco2_model, im, ex)
                if sam3_model is not None and sam3_proc is not None:
                    props["sam3"] = _detect_sam3_downscaled(sam3_model, sam3_proc, im, ex, dev=dev)
                fused = RE.fuse_repeat_proposals(props, iou_thr=0.45, min_votes=1) if props else []
                scale_ok = RR.filter_candidates_by_knot_scale(fused, ex, img_w=W, img_h=H, card=card, tol=args.scale_tol)
                if not scale_ok:
                    continue
                all_embs = embed_crops(im, [ex] + [c["box"] for c in scale_ok])
                reranked = RR.rerank_with_dinov3(
                    scale_ok, all_embs[0], all_embs[1:], det_weight=args.det_weight, emb_weight=args.emb_weight, min_sim=args.min_sim
                )
                for cand in reranked:
                    if float(cand.get("score") or 0.0) < best_thr:
                        continue
                    if any(RE.box_iou(cand["box"], eb) >= 0.45 for eb in existing_boxes):
                        continue
                    rug_props.append({
                        "group": ex_info["group"],
                        "scheme": ex_info["scheme"],
                        "motif": ex_info["motif"],
                        "zone": ex_info["zone"],
                        "box": cand["box"],
                        "score": round(float(cand.get("score") or 0.0), 4),
                        "cos_sim": round(float(cand.get("cos_sim") or 0.0), 4),
                        "status": "proposed",
                        "source": "t142_t131_showcase",
                    })
            total_new_props += len(rug_props)
            sc_rows.append({"rid": rid, "school": it.get("school", ""), "exemplars": len(ex_list), "proposals": rug_props})
        sc_out = Path(args.showcase_out)
        sc_out.parent.mkdir(parents=True, exist_ok=True)
        sc_out.write_text(json.dumps({
            "schema": "carpets.wiki/t142-showcase-repeats/v1",
            "threshold": best_thr,
            "total_rugs": len(sc_rows),
            "total_proposals": total_new_props,
            "items": sc_rows,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rep_lines.extend([
            "## T-142 Showcase Repeats",
            f"- Pool: `{args.showcase_pool}` (`n={len(sc_rows)}` rugs, clean new proposals: `{total_new_props}`) -> `{sc_out}`",
            "",
        ])

    rep_p = Path(args.out_report)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text("\n".join(rep_lines), encoding="utf-8")
    print("Wrote", out_pred, "and", rep_p)


if __name__ == "__main__":
    main()
