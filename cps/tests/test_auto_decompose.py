import unittest
import numpy as np

from cps.auto_decompose import auto_decompose_carpet


class TestAutoDecomposeT101(unittest.TestCase):
    def test_detects_medallion_and_border_seed(self):
        H, W = 240, 180
        rgb = np.full((H, W, 3), (235, 225, 200), dtype=np.uint8)
        # Outer border band
        rgb[:32, :, :] = (140, 35, 30)
        rgb[-32:, :, :] = (140, 35, 30)
        rgb[:, :28, :] = (140, 35, 30)
        rgb[:, -28:, :] = (140, 35, 30)
        # Central dark medallion inside field
        rgb[90:150, 60:120, :] = (25, 40, 85)

        res = auto_decompose_carpet(rgb)
        self.assertGreaterEqual(len(res["items"]), 2)
        zones = {it["zone"] for it in res["items"]}
        self.assertIn("medallion", zones)
        self.assertIn("border", zones)
        self.assertLess(res["elapsed_ms"], 3000.0)


if __name__ == "__main__":
    unittest.main()
