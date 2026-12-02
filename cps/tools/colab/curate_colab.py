#!/usr/bin/env python3
"""Colab T4 GPU Batch Curator for CARPETS.WIKI (zero API cost).

Runs Gate 1 + frame + school + century + technique + dictionary.json composition
matching on accumulated `staging/incoming/` items using open-weights
`Qwen/Qwen2.5-VL-7B-Instruct` (4-bit quantized, fits in 15 GB Colab T4 VRAM).

Reuses DuplicateIndex, prompt builder, normalizers, and CARPETS.WIKI card
schema directly from `cps/tools/crawler/curator.py`.

Usage on Colab (or via `colab run --gpu T4`):
  pip install -q transformers accelerate bitsandbytes qwen-vl-utils pillow
  python3 /content/carpevo/cps/tools/colab/curate_colab.py --staging-dir /content/staging --limit 1000
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.tools.crawler.common import (
    compute_image_metrics,
    ensure_staging_dirs,
    is_better_image_quality,
    load_dictionary,
    utc_now_iso,
)
from cps.tools.crawler.curator import (
    DuplicateIndex,
    FRAME_RU,
    VALID_REJECT_CATEGORIES,
    _build_duplicate_reject,
    build_composition_catalog_text,
    build_curator_prompt,
    match_dictionary_composition,
    move_to_ready,
    move_to_rejected,
    normalize_school,
    normalize_technique,
    parse_json_response,
)

LOGGER = logging.getLogger("carpets.curate_colab")
DEFAULT_QWEN_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


class QwenColabCurator:
    def __init__(self, model_id: str = DEFAULT_QWEN_MODEL, max_side: int = 1280) -> None:
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        self.model_id = model_id
        self.max_side = max_side
        self.dictionary = load_dictionary()
        self.catalog_text = build_composition_catalog_text(self.dictionary)

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        LOGGER.info("Loading %s in 4-bit on CUDA...", model_id)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
        self.model.eval()

    def analyze_item(self, image_path: Path, meta_raw: Dict[str, Any]) -> Tuple[Dict[str, Any], int, int]:
        import torch

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(image_path) as im:
            im.load()
            orig_w, orig_h = im.size
            rgb = im.convert("RGB")
            longest = max(orig_w, orig_h)
            if longest > self.max_side:
                scale = self.max_side / float(longest)
                rgb = rgb.resize((max(1, int(orig_w * scale)), max(1, int(orig_h * scale))), Image.Resampling.LANCZOS)

        prompt = build_curator_prompt(meta_raw, self.catalog_text)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_input], images=[rgb], padding=True, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            out_ids = self.model.generate(**inputs, max_new_tokens=900, do_sample=False)
        gen_ids = out_ids[:, inputs.input_ids.shape[1] :]
        raw_text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        verdict = parse_json_response(raw_text)
        return verdict, orig_w, orig_h

    def build_decision(
        self,
        hash_id: str,
        meta_raw: Dict[str, Any],
        verdict: Dict[str, Any],
        orig_w: int,
        orig_h: int,
    ) -> Tuple[bool, Dict[str, Any]]:
        import time

        is_rug = bool(verdict.get("is_rug"))
        reject_cat = str(verdict.get("reject_category") or "none").strip()
        if reject_cat not in VALID_REJECT_CATEGORIES:
            reject_cat = "not_rug_other" if not is_rug else "none"
        frame = str(verdict.get("frame") or ("not_rug" if not is_rug else "whole")).strip().lower()
        if frame not in FRAME_RU:
            frame = "not_rug" if not is_rug else "cropped"

        reject_reasons: List[str] = []
        if not is_rug:
            reject_reasons.append(str(verdict.get("reject_reason") or "Gate 1: на фото не ковёр"))
        if reject_cat != "none":
            reject_reasons.append(f"категория отсева: {reject_cat}")
        if verdict.get("has_people"):
            reject_reasons.append("на фото присутствуют люди")
            reject_cat = "people" if reject_cat == "none" else reject_cat
        if verdict.get("is_diagram"):
            reject_reasons.append("схема/рисунок вместо фото ковра")
            reject_cat = "diagram_or_schema" if reject_cat == "none" else reject_cat
        if verdict.get("is_interior"):
            reject_reasons.append("интерьерное фото")
            reject_cat = "interior" if reject_cat == "none" else reject_cat
        if frame == "not_rug":
            reject_reasons.append("кадр классифицирован как not_rug")

        if not (is_rug and not reject_reasons):
            return False, {
                "hash_id": hash_id,
                "status": "rejected",
                "reject_category": reject_cat if reject_cat != "none" else "not_rug_other",
                "reject_reason": "; ".join(dict.fromkeys(r for r in reject_reasons if r)) or "Gate 1 reject",
                "gate_confidence": round(float(verdict.get("gate_confidence") or 0.0), 3),
                "frame": frame,
                "model_used": self.model_id,
                "curated_at": utc_now_iso(),
                "verdict": verdict,
                "meta_raw": meta_raw,
            }

        school, school_group = normalize_school(str(verdict.get("school") or ""), str(verdict.get("school_group") or ""))
        technique = normalize_technique(
            str(verdict.get("technique") or meta_raw.get("technique_raw") or ""),
            str(verdict.get("technique_subtype") or ""),
        )
        comp_id, comp_cands = match_dictionary_composition(
            str(verdict.get("composition_id") or ""),
            verdict.get("composition_candidates") or [],
            self.dictionary,
        )
        comp_conf = round(float(verdict.get("composition_confidence") or 0.0), 3)
        if comp_id and comp_conf < 0.45:
            comp_id = ""
        comp_entry = self.dictionary["by_id"].get(comp_id) if comp_id else None
        now_ts = int(time.time())

        return True, {
            "schema": "carpets.wiki/card/v1",
            "id": hash_id,
            "title": str(verdict.get("title_ru") or meta_raw.get("title") or hash_id).strip(),
            "source": f"crawler:{meta_raw.get('source', 'unknown')}",
            "museum": str(meta_raw.get("museum") or "").strip(),
            "inv": str(meta_raw.get("inv") or "").strip(),
            "url": str(meta_raw.get("source_url") or "").strip(),
            "license": str(meta_raw.get("license") or "").strip(),
            "place": str(verdict.get("place") or meta_raw.get("place_raw") or "").strip(),
            "date": str(verdict.get("century") or meta_raw.get("date_raw") or "").strip(),
            "school": school,
            "school_group": school_group,
            "composition": comp_id,
            "composition_az": (comp_entry or {}).get("az", ""),
            "composition_ru": (comp_entry or {}).get("ru", ""),
            "technique": technique,
            "size": str(verdict.get("size") or meta_raw.get("size_raw") or "").strip(),
            "frame": frame,
            "frame_ru": FRAME_RU.get(frame, frame),
            "notes": str(verdict.get("visual_summary") or "").strip(),
            "status": "new",
            "w": orig_w,
            "h": orig_h,
            "marks": [],
            "created": now_ts,
            "updated": now_ts,
            "curator": {
                "model_requested": self.model_id,
                "model_used": self.model_id,
                "curated_at": utc_now_iso(),
                "gate_passed": True,
                "gate_confidence": round(float(verdict.get("gate_confidence") or 0.0), 3),
                "frame_notes": str(verdict.get("frame_notes") or ""),
                "school_reason": str(verdict.get("school_reason") or ""),
                "composition_confidence": comp_conf,
                "composition_candidates": comp_cands,
                "dictionary_path": self.dictionary["path"],
                "image_file": "image.jpg",
            },
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Colab T4 Qwen2.5-VL Batch Curator")
    p.add_argument("--staging-dir", default=str(REPO_ROOT / "staging"))
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--model", default=DEFAULT_QWEN_MODEL)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    dirs = ensure_staging_dirs(Path(args.staging_dir))
    incoming = sorted([d for d in dirs["incoming"].iterdir() if d.is_dir() and (d / "image_raw.jpg").exists()])[: args.limit]
    if not incoming:
        print("No incoming items to curate.")
        return 0

    dup_index = DuplicateIndex(dirs["ready"])
    curator = QwenColabCurator(model_id=args.model)
    accepted = rejected = errors = 0

    for idx, item_dir in enumerate(incoming, start=1):
        hid = item_dir.name
        meta_raw = json.loads((item_dir / "meta_raw.json").read_text(encoding="utf-8")) if (item_dir / "meta_raw.json").exists() else {}
        metrics = compute_image_metrics(item_dir / "image_raw.jpg")

        pre_dup = dup_index.find_match(
            url=meta_raw.get("source_url") or "",
            image_url=meta_raw.get("image_url") or "",
            sha1=meta_raw.get("image_sha1") or "",
            dhash=metrics.get("dhash") or "",
            museum=meta_raw.get("museum") or "",
            inv=meta_raw.get("inv") or "",
            titles=[meta_raw.get("title") or ""],
        )
        if pre_dup is not None:
            dup_key, dup_entry, match_via = pre_dup
            better, q_reason = is_better_image_quality(metrics, dup_entry.get("metrics"))
            if not better:
                move_to_rejected(item_dir, dirs["rejected"], _build_duplicate_reject(hid, meta_raw, dup_key, match_via, q_reason, metrics))
                rejected += 1
                continue

        try:
            verdict, ow, oh = curator.analyze_item(item_dir / "image_raw.jpg", meta_raw)
            ok, payload = curator.build_decision(hid, meta_raw, verdict, ow, oh)
            if ok:
                payload["curator"]["image_metrics"] = metrics
                dest = move_to_ready(item_dir, dirs["ready"], payload)
                dup_index.add_ready_card(dest, payload, metrics)
                accepted += 1
            else:
                move_to_rejected(item_dir, dirs["rejected"], payload)
                rejected += 1
        except Exception as exc:
            LOGGER.error("[%d/%d] Error on %s: %s", idx, len(incoming), hid, exc)
            errors += 1

    print(f"Colab batch complete: accepted={accepted}, rejected={rejected}, errors={errors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
