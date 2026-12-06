import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import border_rapport as BR


class TestBorderRapport(unittest.TestCase):
    def test_segment_stripes_synthetic(self):
        # 100x400 strip: guard (0..18), main (18..82), guard (82..100)
        strip = np.zeros((100, 400, 3), dtype=np.uint8)
        strip[:18, :, :] = [20, 40, 200]    # red guard
        strip[18:82, :, :] = [210, 200, 180]  # cream main
        strip[82:, :, :] = [120, 30, 30]    # blue guard
        stripes = BR.segment_stripes(strip)
        roles = [s["role"] for s in stripes]
        self.assertIn("main", roles)
        main = next(s for s in stripes if s["role"] == "main")
        self.assertGreaterEqual(main["height_px"], 50)

    def test_find_1d_period_synthetic(self):
        # Repeating pattern every 32 px across 320 px width
        h, w, T = 40, 320, 32
        unit = np.zeros((h, T, 3), dtype=np.uint8)
        unit[:, :, :] = [40, 50, 160]
        unit[8:32, 6:26, :] = [220, 220, 210]
        unit[14:26, 12:20, :] = [30, 40, 120]
        band = np.tile(unit, (1, w // T, 1))
        rap = BR.find_1d_period(band)
        self.assertTrue(rap["found"])
        self.assertLessEqual(abs(rap["period_px"] - T), 2)
        self.assertGreaterEqual(rap["confidence"], 0.6)

    def test_assemble_4sided_svg(self):
        unit = {
            "w": 4,
            "h": 4,
            "pal": [".", "#a02020", "#102040"],
            "rows": [".11.", "1221", "1221", ".11."],
        }
        svg = BR.assemble_4sided_svg(unit, rug_w=400, rug_h=600, border_depth=60)
        self.assertIn("<svg", svg)
        self.assertIn('id="border-top"', svg)
        self.assertIn('id="clip-right"', svg)
        self.assertIn('rotate(90)', svg)
        self.assertIn('rotate(180)', svg)
        self.assertIn('rotate(270)', svg)


if __name__ == "__main__":
    unittest.main()
