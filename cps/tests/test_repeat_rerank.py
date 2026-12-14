"""Unit tests for T-131: knot_scale ±30% filter, DINOv3 T-109 reranker, and --dry-run pipeline."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

CPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CPS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps import repeat_rerank as RR


class TestRepeatRerankT131(unittest.TestCase):
    def test_knot_scale_30pct_filter_keeps_valid_and_rotated_drops_outliers(self):
        ex = [0.20, 0.20, 0.10, 0.15]  # 100 x 150 px on 1000 x 1000
        card = {
            "id": "r_test",
            "knots_10cm_width": 40,
            "knots_10cm_length": 40,
            "size": "200x200 cm",
        }
        cands = [
            {"box": [0.50, 0.20, 0.11, 0.14], "score": 0.70},   # +10% / -7% -> OK
            {"box": [0.50, 0.50, 0.15, 0.10], "score": 0.68},   # 90-deg rotated -> OK
            {"box": [0.10, 0.10, 0.03, 0.04], "score": 0.90},   # tiny noise (< -30%) -> drop
            {"box": [0.30, 0.30, 0.25, 0.35], "score": 0.92},   # huge (> +30%) -> drop
        ]
        kept = RR.filter_candidates_by_knot_scale(cands, ex, img_w=1000, img_h=1000, card=card, tol=0.30)
        self.assertEqual(len(kept), 2)
        self.assertTrue(all(c["scale_ok"] for c in kept))
        self.assertAlmostEqual(kept[0]["box"][2], 0.11)
        self.assertAlmostEqual(kept[1]["box"][2], 0.15)

    def test_dinov3_t109_reranker_promotes_matching_motif(self):
        ex_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        cands = [
            {"box": [0.10, 0.10, 0.10, 0.10], "score": 0.90},  # high detector score, wrong motif
            {"box": [0.50, 0.50, 0.10, 0.10], "score": 0.62},  # moderate detector score, matching motif
            {"box": [0.70, 0.70, 0.10, 0.10], "score": 0.80},  # negative similarity -> filtered by min_sim
        ]
        cand_embs = np.array([
            [0.10, 0.99, 0.0, 0.0],   # cos ~ 0.10
            [0.98, 0.15, 0.0, 0.0],   # cos ~ 0.988
            [-0.50, 0.86, 0.0, 0.0],  # cos < 0
        ], dtype=np.float32)
        ranked = RR.rerank_with_dinov3(cands, ex_emb, cand_embs, det_weight=0.45, emb_weight=0.55, min_sim=0.05)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["box"], [0.50, 0.50, 0.10, 0.10])
        self.assertGreater(ranked[0]["cos_sim"], 0.95)
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])

    def test_colab_script_dry_run_exits_cleanly(self):
        script = REPO_ROOT / "cps" / "tools" / "colab" / "t131_geco2_dinov3_t1_colab.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        import json
        out = json.loads(proc.stdout)
        self.assertTrue(out["dry_run"])
        self.assertEqual(out["test_groups"], 99)
        self.assertGreaterEqual(out["dev_groups"], 17)
        self.assertGreater(out["test_point"]["f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
