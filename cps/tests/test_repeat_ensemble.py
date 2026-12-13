"""Unit tests for T-111: GeCo2 + SAM 3 repeat ensemble (WBF voting & medallion scaling)."""
from __future__ import annotations

import unittest

from cps import repeat_ensemble as RE


class TestRepeatEnsembleT111(unittest.TestCase):
    def test_medallion_downscale_for_geco2(self):
        # Large 240px medallion on 1000x1000 carpet -> scaled down so exemplar <= 72px
        sc, (nw, nh) = RE.scale_for_geco2(1000, 1000, [0.3, 0.3, 0.24, 0.24], max_exemplar_px=72)
        self.assertLessEqual(sc, 0.31)
        self.assertLessEqual(0.24 * nw, 74)
        # Small 40px motif -> kept at scale 1.0
        sc2, _ = RE.scale_for_geco2(1000, 1000, [0.1, 0.1, 0.04, 0.04], max_exemplar_px=72)
        self.assertEqual(sc2, 1.0)

    def test_wbf_voting_ranks_consensus_first(self):
        sam3 = [
            {"box": [0.10, 0.10, 0.12, 0.12], "score": 0.78},
            {"box": [0.60, 0.60, 0.12, 0.12], "score": 0.85},  # SAM 3 only (FP)
        ]
        geco2 = [
            {"box": [0.11, 0.10, 0.12, 0.12], "score": 0.74},  # agrees with SAM 3!
        ]
        fused = RE.fuse_repeat_proposals({"sam3": sam3, "geco2": geco2}, iou_thr=0.45, min_votes=1)
        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0]["votes"], 2)
        self.assertEqual(fused[0]["sources"], ["geco2", "sam3"])
        self.assertGreater(fused[0]["score"], fused[1]["score"])


if __name__ == "__main__":
    unittest.main()
