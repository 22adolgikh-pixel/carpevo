"""Unit tests for T-030 8K PBR Wool Pile Renderer (`cps/pbr_pile_render.py`)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from cps.pbr_pile_render import PBRRenderConfig, render_pbr_maps, save_pbr_bundle


class TestPBRPileRenderT030(unittest.TestCase):
    def test_renders_all_four_pbr_maps_with_exact_geometry(self):
        mat = np.array([
            [0, 0, 1, 1, 0, 0],
            [0, 1, 2, 2, 1, 0],
            [0, 1, 2, 2, 1, 0],
            [0, 0, 1, 1, 0, 0],
        ], dtype=np.int32)
        pal = ["#1f3152", "#a62c28", "#efe6d2"]
        cfg = PBRRenderConfig(px_per_knot=12, add_selvedge=True, add_fringe=True, age=0.2)
        out = render_pbr_maps(mat, pal, cfg=cfg, strip_knots=2)

        for key in ("albedo", "normal", "roughness", "height"):
            self.assertIn(key, out)
        # Fringe adds 3*pk top and 3*pk bottom -> total H = 4*12 + 2*(3*12) = 120
        self.assertEqual(out["albedo"].shape, (120, 72, 3))
        self.assertEqual(out["normal"].shape, (120, 72, 3))
        self.assertEqual(out["roughness"].shape, (120, 72))
        self.assertEqual(out["height"].shape, (120, 72))
        # Normal Z channel should predominantly face upwards (>128)
        self.assertGreater(float(out["normal"][:, :, 2].mean()), 180.0)

    def test_save_pbr_bundle_writes_maps_and_blender_script(self):
        with tempfile.TemporaryDirectory() as td:
            sch = {"w": 4, "h": 4, "rows": ["1111", "1221", "1221", "1111"], "palette": ["#000000", "#a62c28", "#efe6d2"]}
            res = save_pbr_bundle(sch, Path(td) / "pbr", cfg=PBRRenderConfig(px_per_knot=8))
            for k in ("albedo", "normal", "roughness", "height", "blender_script"):
                self.assertTrue(Path(res["files"][k]).exists(), k)


if __name__ == "__main__":
    unittest.main()
