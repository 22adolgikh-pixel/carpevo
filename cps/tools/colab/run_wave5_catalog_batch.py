#!/usr/bin/env python3
"""T-125: Unified Colab T4 batch runner & CPU bank exporter for Wave 5.

What it does:
  1. Exports compact CPU banks:
       - `cps/models/scheme_bridge_t108.npz` (`T-108+T-113` DINOv3-S bridge, 8 D8 rotations, float16)
       - `cps/models/motif_names_t109.npz`   (`T-109` DINOv3-S + LoRA SupCon k-NN bank, float16)
  2. Runs all rectified carpets through `T-108+T-113`, `T-109`, and `T-115` (with full DINOv3 embeddings).
  3. Writes `wave5_batch_suggestions.json` (+ `wave5_dinov3_embs.npz`) and optionally uploads to server
     via `POST /api/open/wave5_batch_import` or imports locally with `--import`.

Colab T4 launch:
    %env CPS_KEY=<observer-key>
    %env CPS_UP_KEY=<upload-key>
    %cd /content/carpevo
    !python3 cps/tools/colab/run_wave5_catalog_batch.py --upload
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3] if "__file__" in globals() else (Path("/content/carpevo") if Path("/content/carpevo/cps").exists() else Path.cwd())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CPS_DIR = REPO_ROOT / "cps"
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))

RECT_OK = ("confirmed", "accepted", "edited")


def _d8_np(im, k: int):
    import numpy as np

    im = np.rot90(im, k % 4)
    return np.ascontiguousarray(im[:, ::-1] if k >= 4 else im)


def _crop_square(rgb, box: List[float], margin: float = 0.15, size: int = 224):
    import cv2
    import numpy as np

    H, W = rgb.shape[:2]
    x, y, w, h = [float(v) for v in box]
    x0 = int(max(0, (x - margin * w) * W))
    y0 = int(max(0, (y - margin * h) * H))
    x1 = int(min(W, (x + w * (1 + margin)) * W))
    y1 = int(min(H, (y + h * (1 + margin)) * H))
    c = rgb[y0 : max(y1, y0 + 2), x0 : max(x1, x0 + 2)]
    s = max(c.shape[:2])
    can = np.full((s, s, 3), 255, np.uint8)
    can[(s - c.shape[0]) // 2 : (s - c.shape[0]) // 2 + c.shape[0], (s - c.shape[1]) // 2 : (s - c.shape[1]) // 2 + c.shape[1]] = c
    return cv2.resize(can, (size, size), interpolation=cv2.INTER_AREA)


def _load_schemes(work_dir: Path, bundle_path: Path) -> Dict[str, Dict[str, Any]]:
    from cps import scheme_dino as SD

    schemes: Dict[str, Dict[str, Any]] = {}
    if work_dir.exists():
        for f in sorted(work_dir.glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            mat = d.get("matrix") or {}
            rows = mat.get("rows") or []
            pal = d.get("palette") or []
            im = SD.render(rows, pal)
            if im is None:
                continue
            meta = d.get("meta") or {}
            fid = str(d.get("id") or f.stem)
            schemes[fid] = {
                "id": fid,
                "img": im,
                "w": int(mat.get("w") or (len(rows[0]) if rows else 0)),
                "h": int(mat.get("h") or len(rows)),
                "motif": str(meta.get("concept_id") or meta.get("motif") or ""),
                "name": str(meta.get("name_az") or ""),
                "family": str(meta.get("family_id") or fid),
            }
    if bundle_path.exists():
        try:
            raw = json.loads(bundle_path.read_text(encoding="utf-8"))
            items = raw.get("items") if isinstance(raw, dict) and "items" in raw else (raw.get("schemes", raw) if isinstance(raw, dict) else raw)
            iterable = items.values() if isinstance(items, dict) else (items if isinstance(items, list) else [])
            for s in iterable:
                if not isinstance(s, dict) or not s.get("id"):
                    continue
                fid = str(s["id"])
                if fid in schemes:
                    continue
                mat = s.get("matrix") or s
                rows = mat.get("rows") or []
                pal = mat.get("palette") or s.get("palette") or []
                im = SD.render(rows, pal)
                if im is None:
                    continue
                schemes[fid] = {
                    "id": fid,
                    "img": im,
                    "w": int(mat.get("w") or (len(rows[0]) if rows else 0)),
                    "h": int(mat.get("h") or len(rows)),
                    "motif": str(s.get("motif") or ""),
                    "name": str(s.get("name") or ""),
                    "family": str(s.get("family_id") or fid),
                }
        except Exception:
            pass
    return schemes


def _resolve_t108_net(ckpt_path: Optional[Path], model_name: str, dev: str):
    import timm
    import torch

    net = timm.create_model(model_name, pretrained=True, num_classes=0).to(dev)
    if ckpt_path and ckpt_path.exists():
        sd = torch.load(str(ckpt_path), map_location=dev)
        net.load_state_dict(sd, strict=False)
    net.eval()
    return net


def _inject_lora(net, last_n_blocks: int = 6, r: int = 8) -> int:
    import math
    import torch
    import torch.nn as nn

    class _LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
            super().__init__()
            self.base = base
            self.scale = alpha / max(1, rank)
            self.A = nn.Parameter(torch.empty(rank, base.in_features))
            self.B = nn.Parameter(torch.zeros(base.out_features, rank))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        def forward(self, x):
            return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    for p in net.parameters():
        p.requires_grad = False
    n_inj = 0
    for blk in list(getattr(net, "blocks", []))[-last_n_blocks:]:
        for attr in ("qkv", "proj"):
            base = getattr(blk.attn, attr, None)
            if isinstance(base, nn.Linear):
                setattr(blk.attn, attr, _LoRALinear(base, rank=r, alpha=float(2 * r)))
                n_inj += 1
    return n_inj


def _resolve_t109_net(ckpt_path: Optional[Path], model_name: str, dev: str, lora_blocks: int = 6, lora_r: int = 8):
    import timm
    import torch

    net = timm.create_model(model_name, pretrained=True, num_classes=0).to(dev)
    _inject_lora(net, last_n_blocks=lora_blocks, r=lora_r)
    if ckpt_path and ckpt_path.exists():
        sd = torch.load(str(ckpt_path), map_location=dev)
        net.load_state_dict(sd, strict=False)
    net.to(dev).eval()
    return net


def _embed_batch(net, ims: List[Any], dev: str, bs: int = 64):
    import numpy as np
    import timm
    import torch
    import torch.nn.functional as F

    if not ims:
        return np.zeros((0, 384), dtype=np.float32)
    cfg = timm.data.resolve_data_config({}, model=net)
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(ims), bs):
            arr = np.stack(ims[i : i + bs])
            t = (torch.from_numpy(arr).to(dev).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                z = F.normalize(net(t).float(), dim=-1).cpu().numpy()
            out.append(z)
    return np.concatenate(out, axis=0)


def export_scheme_bridge_bank(net, schemes: Dict[str, Dict[str, Any]], out_path: Path, dev: str) -> Path:
    import numpy as np

    sids = sorted(schemes)
    n = len(sids)
    if n == 0:
        raise RuntimeError("No schemes loaded for scheme_bridge_t108.npz export")
    rot_banks = []
    for k in range(8):
        ims = [_d8_np(schemes[s]["img"], k) for s in sids]
        rot_banks.append(_embed_batch(net, ims, dev))
    bank = np.stack(rot_banks, axis=1).astype(np.float16)  # [N, 8, D]
    wh = np.array([[schemes[s]["w"], schemes[s]["h"]] for s in sids], dtype=np.int32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        bank=bank,
        ids=np.array(sids),
        wh=wh,
        motifs=np.array([schemes[s]["motif"] for s in sids]),
        families=np.array([schemes[s]["family"] for s in sids]),
        engine=np.array("scheme_bridge_t108"),
    )
    return out_path


def export_motif_names_bank(
    net_t109,
    cards: List[Dict[str, Any]],
    img_loader,
    out_path: Path,
    dev: str,
) -> Path:
    import numpy as np

    crops, motifs, names, schemes, rids = [], [], [], [], []
    for c in cards:
        rid = str(c.get("id") or "")
        named = [m for m in (c.get("marks") or []) if m.get("status") == "confirmed" and m.get("motif")]
        if not named:
            continue
        try:
            rgb = img_loader(rid)
        except Exception:
            continue
        for m in named:
            box = m.get("box")
            if not isinstance(box, list) or len(box) != 4:
                continue
            crops.append(_crop_square(rgb, box))
            mot = str(m["motif"])
            motifs.append(mot)
            names.append(str(m.get("motif_text") or mot))
            schemes.append(str(m.get("scheme") or ""))
            rids.append(rid)
    embs = _embed_batch(net_t109, crops, dev).astype(np.float16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        embs=embs,
        motifs=np.array(motifs),
        names=np.array(names),
        schemes=np.array(schemes),
        rids=np.array(rids),
        engine=np.array("motif_names_t109"),
    )
    return out_path


def run_batch(args: argparse.Namespace) -> Dict[str, Any]:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir) if args.work_dir else (data_dir / "work")
    if not work_dir.exists():
        work_dir = CPS_DIR / "data" / "work"
    bundle_path = CPS_DIR / "pixel_schemes_bundle_v2.json"

    t108_bank_out = Path(args.t108_bank_out)
    t109_bank_out = Path(args.t109_bank_out)
    out_json = out_dir / "wave5_batch_suggestions.json"
    out_embs = out_dir / "wave5_dinov3_embs.npz"

    rugs_dir = data_dir / "rugs"
    if args.dry_run:
        n_cards = len(list(rugs_dir.glob("*.json"))) if rugs_dir.exists() else 0
        summary = {
            "ok": True,
            "dry_run": True,
            "data_dir": str(data_dir),
            "work_dir": str(work_dir),
            "cards_found": n_cards,
            "t108_bank_out": str(t108_bank_out),
            "t109_bank_out": str(t109_bank_out),
            "out_json": str(out_json),
            "out_embs": str(out_embs),
            "stages": ["export_t108_bank", "export_t109_bank", "rectify_and_embed", "t115_school", "t108_scheme", "t109_motif", "package_and_upload"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary

    import cv2
    import numpy as np
    import torch
    from cps import knot_scale as KS
    from cps import rug_rect
    from cps import school_struct as SS
    from cps import wool_scheme_search as WSS

    cps_url = (args.cps_url or os.environ.get("CPS_URL", "https://studio.carpets.wiki")).rstrip("/")
    cps_key = (args.cps_key or os.environ.get("CPS_KEY", "")).strip()
    cache_dir = out_dir / "img_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def load_rgb(rid: str) -> np.ndarray:
        local_candidates = [data_dir / "rug_img" / f"{rid}.jpg", cache_dir / f"{rid}.jpg"]
        p = next((c for c in local_candidates if c.exists()), None)
        if p is None:
            if not cps_key:
                raise RuntimeError(f"Image {rid} not cached and CPS_KEY not set")
            p = cache_dir / f"{rid}.jpg"
            u = f"{cps_url}/api/open/file/raw/{urllib.parse.quote(rid)}.jpg?key={urllib.parse.quote(cps_key)}"
            with urllib.request.urlopen(u, timeout=300) as r:
                p.write_bytes(r.read())
        bgr = cv2.imread(str(p))
        if bgr is None:
            raise RuntimeError(f"Failed to read {p}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    cards = [json.loads(Path(f).read_text(encoding="utf-8")) for f in sorted(glob.glob(str(rugs_dir / "*.json")))]
    rect_cards = [
        c for c in cards
        if not c.get("dup_of") and not c.get("hidden")
        and (c.get("layout") or {}).get("quad")
        and len((c.get("layout") or {}).get("quad")) == 4
        and (c.get("layout") or {}).get("quad_status") in RECT_OK
    ]
    if args.limit > 0:
        rect_cards = rect_cards[: args.limit]

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = args.model
    net_t108 = _resolve_t108_net(Path(args.t108_ckpt) if args.t108_ckpt else None, model_name, dev)
    net_t109 = _resolve_t109_net(Path(args.t109_ckpt) if args.t109_ckpt else None, model_name, dev)

    if not args.skip_export:
        schemes = _load_schemes(work_dir, bundle_path)
        export_scheme_bridge_bank(net_t108, schemes, t108_bank_out, dev)
        export_motif_names_bank(net_t109, cards, load_rgb, t109_bank_out, dev)

    if args.export_banks_only:
        return {"ok": True, "t108_bank": str(t108_bank_out), "t109_bank": str(t109_bank_out)}

    searcher = WSS.WoolSchemeSearcher(bank_path=t108_bank_out)
    searcher.load()
    motif_bank = WSS.MotifNamesBank(bank_path=t109_bank_out)
    motif_bank.load()

    # Build/load T-115 classifier with full DINOv3 embeddings
    t115_model_path = Path(args.t115_model)
    clf_t115: Optional[SS.SchoolStructClassifier] = None
    if t115_model_path.exists():
        clf_t115 = SS.SchoolStructClassifier.from_dict(json.loads(t115_model_path.read_text(encoding="utf-8")))

    rug_embs: Dict[str, np.ndarray] = {}
    suggestions: Dict[str, Dict[str, Any]] = {}

    # First pass: compute full carpet DINOv3 embeddings on rectified rugs
    rect_imgs: Dict[str, np.ndarray] = {}
    for c in rect_cards:
        rid = str(c["id"])
        try:
            rgb = load_rgb(rid)
            quad = c["layout"]["quad"]
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            rect_bgr = rug_rect.rectify(bgr, quad, side=800)
            rect_rgb = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB)
            rect_imgs[rid] = rect_bgr
            rug_im = cv2.resize(rect_rgb, (224, 224), interpolation=cv2.INTER_AREA)
            rug_embs[rid] = _embed_batch(net_t108, [rug_im], dev)[0]
        except Exception:
            continue

    # If T-115 model doesn't exist or doesn't include full DINOv3 dims, train a fresh full-embedding T-115 on known schools
    emb_dim = len(next(iter(rug_embs.values()))) if rug_embs else 384
    need_train_t115 = clf_t115 is None or (clf_t115.scaler_mean_ is not None and len(clf_t115.scaler_mean_) < emb_dim)
    if need_train_t115 and len(rug_embs) >= 14:
        X_tr, y_tr = [], []
        vocab = sorted({m.get("motif") for c in rect_cards for m in (c.get("marks") or []) if m.get("motif")})[:120]
        for c in rect_cards:
            rid = str(c["id"])
            sch = (c.get("school") or "").strip()
            if sch in SS.SCHOOLS_MAIN and rid in rug_embs:
                X_tr.append(SS.extract_structural_features(c, image_bgr=rect_imgs.get(rid), motif_vocab=vocab, emb=rug_embs[rid]))
                y_tr.append(sch)
        if len(set(y_tr)) >= 2:
            clf_t115 = SS.SchoolStructClassifier(proto_weight=0.25).fit(np.stack(X_tr), y_tr, motif_vocab=vocab)

    for c in rect_cards:
        rid = str(c["id"])
        entry: Dict[str, Any] = {}
        if clf_t115 is not None and rid in rug_embs:
            x = SS.extract_structural_features(c, image_bgr=rect_imgs.get(rid), motif_vocab=clf_t115.motif_vocab, emb=rug_embs[rid])
            need_d = len(clf_t115.scaler_mean_) if clf_t115.scaler_mean_ is not None else len(x)
            if len(x) < need_d:
                x = np.pad(x, (0, need_d - len(x)))
            elif len(x) > need_d:
                x = x[:need_d]
            pred = clf_t115.predict(x)
            entry["school_suggest"] = {
                "school": pred["school"],
                "confidence": pred["confidence"],
                "top3": pred["top3"],
                "probs": pred["probs"],
                "why": f"T-115 DINOv3 + структура ({round(pred['confidence'] * 100)}%)",
                "source": "t115_batch_dinov3",
            }

        marks_out: Dict[str, Any] = {}
        marks = [m for m in (c.get("marks") or []) if m.get("status") != "rejected" and isinstance(m.get("box"), list) and len(m["box"]) == 4]
        if marks and rid in rect_imgs:
            try:
                rect_bgr_m = rect_imgs[rid]
                rect_rgb_m = cv2.cvtColor(rect_bgr_m, cv2.COLOR_BGR2RGB)
                rH, rW = rect_rgb_m.shape[:2]
                quad_m = (c.get("layout") or {}).get("quad")
                scale_info = KS.compute_rug_px_per_knot(c, rW, rH, work_dir=str(work_dir))
                for m in marks:
                    mid = str(m.get("id") or "")
                    if not mid:
                        continue
                    box = m["box"]
                    cspace = m.get("coord_space") or "raw"
                    rbox = (
                        m["rect_box"]
                        if (isinstance(m.get("rect_box"), list) and len(m["rect_box"]) == 4)
                        else (rug_rect.raw_box_to_rect_box(box, quad_m) if (cspace == "raw" and quad_m) else box)
                    )
                    crop = rug_rect.crop_from_rect(rect_rgb_m, rbox, coord_space="rect")
                    m_hint: Dict[str, Any] = {}
                    if not m.get("scheme") and searcher.available():
                        e108 = _embed_batch(net_t108, [crop], dev)
                        aspect = (float(rbox[2]) * rW) / max(float(rbox[3]) * rH, 1.0)
                        est = None
                        if scale_info.get("has_scale"):
                            kx = float(scale_info.get("kx") or scale_info["px_per_knot"])
                            ky = float(scale_info.get("ky") or scale_info["px_per_knot"])
                            est = {"w": float(rbox[2]) * rW / max(kx, 1e-6), "h": float(rbox[3]) * rH / max(ky, 1e-6), "level": 0}
                        scands = searcher.search_from_emb(e108, aspect=aspect, est=est, zone=m.get("zone"), limit=3)
                        if scands:
                            m_hint["scheme_cands"] = scands
                    if not m.get("motif") and motif_bank.available():
                        e109 = _embed_batch(net_t109, [crop], dev)
                        mcands = motif_bank.predict_from_emb(e109, limit=3)
                        if mcands:
                            m_hint["motif_cands"] = mcands
                    if m_hint:
                        marks_out[mid] = m_hint
            except Exception:
                pass
        if marks_out:
            entry["marks"] = marks_out
        if entry:
            suggestions[rid] = entry

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "v": 1,
        "t": int(time.time()),
        "models": {"t108": model_name, "t109": model_name, "t115": "school_struct_dinov3"},
        "rugs": suggestions,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    if rug_embs:
        rids_k = sorted(rug_embs)
        np.savez_compressed(out_embs, rids=np.array(rids_k), embs=np.stack([rug_embs[k] for k in rids_k]).astype(np.float16))

    if args.upload:
        up_key = (os.environ.get("CPS_UP_KEY") or cps_key).strip()
        if not up_key:
            raise RuntimeError("--upload requires CPS_UP_KEY or CPS_KEY")
        u = f"{cps_url}/api/open/wave5_batch_import?key={urllib.parse.quote(up_key)}"
        req = urllib.request.Request(u, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=300) as resp:
            print("Server upload response:", resp.read().decode("utf-8"))

    return {"ok": True, "rugs_processed": len(rect_cards), "suggestions": len(suggestions), "out_json": str(out_json)}


def main() -> None:
    ap = argparse.ArgumentParser(description="T-125 Wave 5 Colab Batch Runner & Bank Exporter")
    ap.add_argument("--dry-run", action="store_true", help="Print plan and validate paths without GPU/network")
    ap.add_argument("--import", dest="import_path", default="", help="Local CLI import of wave5_batch_suggestions.json into --data-dir")
    ap.add_argument("--data-dir", default=os.environ.get("CPS_DATA", str(CPS_DIR / "data")))
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "eval_out" / "wave5_batch"))
    ap.add_argument("--model", default="vit_small_patch16_dinov3.lvd1689m")
    ap.add_argument("--t108-ckpt", default="/content/drive/MyDrive/cps_t108/t108_dinov3s_bridge.pt")
    ap.add_argument("--t109-ckpt", default="/content/drive/MyDrive/cps_t109/t109_dinov3s_lora.pt")
    ap.add_argument("--t115-model", default=str(CPS_DIR / "models" / "school_struct_v1.json"))
    ap.add_argument("--t108-bank-out", default=str(CPS_DIR / "models" / "scheme_bridge_t108.npz"))
    ap.add_argument("--t109-bank-out", default=str(CPS_DIR / "models" / "motif_names_t109.npz"))
    ap.add_argument("--cps-url", default="")
    ap.add_argument("--cps-key", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--export-banks-only", action="store_true")
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    if args.import_path:
        from cps.wave5_batch_import import import_batch_suggestions

        payload = json.loads(Path(args.import_path).read_text(encoding="utf-8"))
        res = import_batch_suggestions(payload, args.data_dir, apply_to_rugs=True)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    run_batch(args)


if __name__ == "__main__":
    main()
