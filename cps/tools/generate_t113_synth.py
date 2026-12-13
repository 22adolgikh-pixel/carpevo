"""T-113: Generate ~20,000 domain-randomized woven carpet crops from all 1,183 Kerimov schemes.

    python3 -m cps.tools.generate_t113_synth \
        --bundle cps/pixel_schemes_bundle_v2.json \
        --out-dir eval_out/t113_synth_v3 \
        --per-scheme 18 --size 224 --workers 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from cps import wool_synth as WS


def _render_one_scheme(task: Tuple[Dict[str, Any], int, int, str, int]) -> List[Dict[str, Any]]:
    item, per_scheme, out_size, img_dir, base_seed = task
    sid = str(item.get("id") or "")
    rows = item.get("rows") or []
    if not sid or not rows:
        return []
    mat = WS.rows_to_matrix(rows, w=item.get("w"), h=item.get("h"))
    pal = item.get("palette") or None
    records: List[Dict[str, Any]] = []
    for k in range(per_scheme):
        seed = (base_seed * 1315423911 + hash((sid, k))) & 0x7FFFFFFF
        img, meta = WS.render_synth_v3_crop(
            mat,
            pal,
            out_size=out_size,
            seed=seed,
            d8_k=k % 8,
            return_meta=True,
        )
        fname = f"{sid}_{k:02d}.jpg"
        fpath = os.path.join(img_dir, fname)
        Image.fromarray(img, mode="RGB").save(fpath, format="JPEG", quality=92)
        records.append({
            "scheme_id": sid,
            "name_az": (item.get("name_az") or item.get("name") or "").strip(),
            "school": item.get("school") or "",
            "file": fname,
            "seed": seed,
            **meta,
        })
    return records


def generate_dataset(
    *,
    bundle_path: str = "cps/pixel_schemes_bundle_v2.json",
    out_dir: str = "eval_out/t113_synth_v3",
    per_scheme: int = 18,
    out_size: int = 224,
    limit: Optional[int] = None,
    workers: int = 1,
    seed: int = 2026,
) -> Dict[str, Any]:
    t0 = time.time()
    bundle = json.load(open(bundle_path, encoding="utf-8"))
    items = bundle.get("items") or []
    if limit is not None and limit > 0:
        items = items[:limit]

    img_dir = os.path.join(out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    tasks = [(it, per_scheme, out_size, img_dir, seed) for it in items]

    all_records: List[Dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for recs in ex.map(_render_one_scheme, tasks):
                all_records.extend(recs)
    else:
        for t in tasks:
            all_records.extend(_render_one_scheme(t))

    manifest_path = os.path.join(out_dir, "manifest.jsonl")
    with open(manifest_path, "w", encoding="utf-8") as w:
        for r in all_records:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    elapsed = round(time.time() - t0, 2)
    return {
        "schemes": len(items),
        "crops": len(all_records),
        "manifest": manifest_path,
        "elapsed_s": elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="cps/pixel_schemes_bundle_v2.json")
    ap.add_argument("--out-dir", default="eval_out/t113_synth_v3")
    ap.add_argument("--per-scheme", type=int, default=18)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    summary = generate_dataset(
        bundle_path=a.bundle,
        out_dir=a.out_dir,
        per_scheme=a.per_scheme,
        out_size=a.size,
        limit=a.limit,
        workers=a.workers,
        seed=a.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
