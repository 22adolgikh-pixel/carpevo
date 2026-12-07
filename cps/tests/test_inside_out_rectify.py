import unittest
import numpy as np

from cps.inside_out_rectify import straighten_by_field_curves


class TestInsideOutRectify(unittest.TestCase):
    def test_straightens_bowed_vertical_rails(self):
        H, W = 120, 100
        img = np.full((H, W, 3), 220, dtype=np.uint8)
        # Create a wavy inner border line along x_left(y) and x_right(y)
        ys = np.arange(H, dtype=np.float32)
        bow = 6.0 * np.sin(np.pi * ys / (H - 1))
        for y in range(H):
            xl = int(round(20 + bow[y]))
            xr = int(round(80 - bow[y]))
            img[y, xl - 1 : xl + 2] = [30, 30, 120]
            img[y, xr - 1 : xr + 2] = [30, 30, 120]

        # Provide 24 station curves along field vertical span [15..105] matching bowed rails
        st = np.linspace(15, 105, 24)
        st_bow = 6.0 * np.sin(np.pi * st / (H - 1))
        fld = {
            "w": W,
            "h": H,
            "curves": {
                "left": (20.0 + st_bow).tolist(),
                "right": (20.0 + st_bow).tolist(),  # right is distance from right edge
                "top": [15.0] * 24,
                "bot": [15.0] * 24,
            },
        }
        out, meta = straighten_by_field_curves(img, fld, strength=1.0)
        self.assertTrue(meta["applied"])
        self.assertGreater(meta["max_shift_px"], 2.0)
        # Check variance of left dark border x-position in central rows before vs after
        xs_before = [int(np.argmin(img[y, :40, 0])) for y in range(20, 100)]
        xs_after = [int(np.argmin(out[y, :40, 0])) for y in range(20, 100)]
        self.assertLess(np.std(xs_after), np.std(xs_before) * 0.55)

    def test_preserves_landscape_and_trims_fringe_aspect(self):
        H, W = 120, 180
        img = np.full((H, W, 3), 210, dtype=np.uint8)
        fld = {
            "w": W,
            "h": H,
            "curves": {
                "left": [25.0] * 24,
                "right": [25.0] * 24,
                "top": [10.0] * 24,
                "bot": [28.0] * 24,
            },
        }
        out, meta = straighten_by_field_curves(img, fld, strength=0.85, card={"size": "120×195 см"})
        self.assertTrue(meta["applied"])
        oh, ow = out.shape[:2]
        self.assertGreater(ow, oh, "Landscape carpet must remain landscape (W > H)")
        self.assertEqual(ow, W)
        self.assertIn("passport_", meta["aspect_meta"]["reason"])


if __name__ == "__main__":
    unittest.main()
