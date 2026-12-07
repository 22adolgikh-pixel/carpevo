"""T-030 Colab GPU / High-RAM Batch 8K PBR Carpet Renderer (`cps/tools/colab/t030_8k_pbr_colab.py`).

Run in Google Colab to batch-render assembled Gold Pool carpet matrices into
true 8K (7680px) Albedo + Normal + Roughness + Height PBR texture sets.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cps.pbr_pile_render import PBRRenderConfig, save_pbr_bundle


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch 8K PBR wool pile renderer (T-030)")
    ap.add_argument("--input", required=True, help="Path to assembled scheme JSON (rows + palette)")
    ap.add_argument("--out", default="eval_out/pbr_8k_out", help="Output directory")
    ap.add_argument("--long-side", type=int, default=7680, help="Target long side in px (default 7680 = 8K)")
    ap.add_argument("--age", type=float, default=0.15, help="Antique patina factor 0..1")
    ap.add_argument("--fringe", action="store_true", help="Add procedural warp fringe (saçaq)")
    args = ap.parse_args()

    scheme = json.loads(Path(args.input).read_text(encoding="utf-8"))
    cfg = PBRRenderConfig(
        target_long_side=args.long_side,
        age=args.age,
        add_selvedge=True,
        add_fringe=args.fringe,
    )
    t0 = time.time()
    res = save_pbr_bundle(scheme, Path(args.out), cfg=cfg)
    dt = time.time() - t0
    print(json.dumps({"elapsed_s": round(dt, 2), **res}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
