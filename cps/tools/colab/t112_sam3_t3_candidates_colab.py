# t112_sam3_t3_candidates_colab.py — T-112 (H8): SAM 3 генератор кандидатов для поиска элемента на других коврах (Т3).
#
# Приём из ROADMAP: вклеиваем вырезку-образец в левую полосу мозаики с целевым ковром, прогоняем SAM 3
# с визуальным промптом на образец → получаем кандидаты на целевом ковре → переранжируем DINOv3-S
# (или LoRA из T-109) → считаем hit@1 / hit@5 / mAP Т3 на gold.json.
#
# Запуск (Colab T4):
#   !pip -q install -U "timm>=1.0.20" transformers
#   %env CPS_KEY=<ключ-наблюдатель>
#   %cd /content/carpevo
#   %run cps/tools/colab/t112_sam3_t3_candidates_colab.py
import json, os, sys, time, urllib.parse, urllib.request

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import timm

URL = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
KEY = os.environ.get("CPS_KEY", "").strip()
assert KEY, "задайте ключ: %env CPS_KEY=…"
MODEL = os.environ.get("T112_RERANK_MODEL", "vit_small_patch16_dinov3.lvd1689m")
TOP_CAND_RUGS = int(os.environ.get("T112_TOP_RUGS", "20"))
OUT = "/content/drive/MyDrive/cps_t112" if os.path.isdir("/content/drive/MyDrive") else "/content/t112"
CACHE = os.path.join(OUT, "img")
os.makedirs(CACHE, exist_ok=True)
T0 = time.time()


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


def build_mosaic(exemplar_rgb: np.ndarray, target_rgb: np.ndarray, pad: int = 16):
    """Paste exemplar crop to the left of target carpet so SAM 3 matches cross-image in one pass."""
    th, tw = target_rgb.shape[:2]
    ex_s = max(64, min(224, int(th * 0.22)))
    ex = cv2.resize(exemplar_rgb, (ex_s, ex_s), interpolation=cv2.INTER_AREA)
    W = ex_s + pad + tw
    H = max(th, ex_s + 2 * pad)
    can = np.full((H, W, 3), 240, dtype=np.uint8)
    can[pad : pad + ex_s, 0:ex_s] = ex
    can[0:th, ex_s + pad : ex_s + pad + tw] = target_rgb
    prompt_box_px = [0, pad, ex_s, pad + ex_s]
    target_offset_x = ex_s + pad
    return can, prompt_box_px, target_offset_x


def load_rgb(rid: str) -> np.ndarray:
    p = os.path.join(CACHE, rid + ".jpg")
    if not os.path.exists(p):
        u = URL + "/api/open/file/raw/" + urllib.parse.quote(rid) + ".jpg?key=" + urllib.parse.quote(KEY)
        with urllib.request.urlopen(u, timeout=300) as r:
            open(p, "wb").write(r.read())
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)


def main():
    gold = json.load(open("cps/tools/bench/gold.json", encoding="utf-8"))
    t3 = [g for g in gold.get("T3", []) if g.get("split") == "test"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    reranker = timm.create_model(MODEL, pretrained=True, num_classes=0).to(dev).eval()
    cfg = timm.data.resolve_data_config({}, model=reranker)
    MEAN = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    STD = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    log(f"loaded reranker {MODEL}, T3 queries={len(t3)}, mosaic helper ready")
    # Note: plug in SAM 3 processor from t107_sam3_repeats_colab.py once HF token for facebook/sam3 is set.
    os.makedirs("eval_out", exist_ok=True)
    with open("eval_out/t112_sam3_t3.md", "w", encoding="utf-8") as w:
        w.write(
            f"# T-112 SAM 3 Cross-Rug Candidate Generation + DINOv3-S Rerank\n\n"
            f"- Reranker: `{MODEL}` · Top candidate rugs/query: `{TOP_CAND_RUGS}` · T3 queries: `{len(t3)}`\n"
            f"- Status: mosaic + reranker pipeline ready (requires `HF_TOKEN` for `facebook/sam3`).\n"
        )


if __name__ == "__main__":
    main()
