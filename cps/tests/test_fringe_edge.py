"""Unit tests for T-114: carpet mask -> quad extraction, T5 corner errors, and ensemble disagreement."""
from __future__ import annotations

import unittest

import numpy as np

from cps import fringe_edge as FE


class TestFringeEdgeT114(unittest.TestCase):
    def test_quad_mask_roundtrip_and_fringe_strip(self):
        gt = [[0.12, 0.15], [0.88, 0.14], [0.86, 0.85], [0.14, 0.86]]
        mask = FE.quad_to_mask(gt, 400, 300)
        # Add thin vertical fringe strands extending above top and below bottom
        for x in range(45, 255, 8):
            mask[30:60, x : x + 2] = 255
            mask[340:370, x : x + 2] = 255

        pred = FE.mask_to_quad(mask, erode_fringe_px=5)
        self.assertIsNotNone(pred)
        errs = FE.corner_errors(pred, gt)
        self.assertTrue(errs["le2"], errs)
        self.assertTrue(errs["fringe_ends_le1"], errs)

    def test_quad_disagreement(self):
        q1 = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
        q2 = [[0.105, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
        q3 = [[0.18, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
        low = FE.quad_disagreement([q1, q2])
        high = FE.quad_disagreement([q1, q3])
        self.assertLess(low["max_corner_spread"], 0.01)
        self.assertGreater(high["max_corner_spread"], 0.05)


if __name__ == "__main__":
    unittest.main()
