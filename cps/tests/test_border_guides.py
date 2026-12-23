import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import border_guides as BG


def _make_strip(h: int = 80, w: int = 400) -> np.ndarray:
    strip = np.full((h, w, 3), (40, 45, 140), dtype=np.uint8)
    # 1. Тонкая сплошная линия (y=12..15)
    strip[12:16, :, :] = (230, 230, 225)
    # 2. Пунктирная/точечная линия (y=30..36, период 12 px)
    for x in range(0, w, 12):
        strip[30:36, x : min(w, x + 6), :] = (240, 240, 235)
        strip[30:36, x + 6 : min(w, x + 12), :] = (20, 20, 25)
    # 3. Граница широких полос (y=56..80)
    strip[56:, :, :] = (160, 90, 40)
    return strip


class TestBorderGuides(unittest.TestCase):
    def test_detect_thin_dashed_and_boundary(self):
        strip = _make_strip()
        res = BG.detect_side_guides(strip, "top", lambda s, y0, y1: [100, y0, 500, y1])
        self.assertEqual(res["status"], "ok")
        kinds = [g["kind"] for g in res["guides"]]
        self.assertIn("thin_line", kinds)
        self.assertIn("dashed_line", kinds)
        self.assertIn("band_boundary", kinds)
        for g in res["guides"]:
            self.assertFalse(g["has_gap"])
            self.assertGreaterEqual(g["confidence"], 0.5)

    def test_broken_line_reports_gap(self):
        strip = np.full((60, 400, 3), (40, 45, 140), dtype=np.uint8)
        # Линия присутствует только на первых 50% ширины (разрыв на правой половине)
        strip[24:28, :200, :] = (240, 240, 230)
        res = BG.detect_side_guides(strip, "top", lambda s, y0, y1: [0, y0, 400, y1], n_segments=8)
        self.assertEqual(res["status"], "ok")
        self.assertTrue(any(g["has_gap"] for g in res["guides"]))
        g_gap = next(g for g in res["guides"] if g["has_gap"])
        self.assertLess(g_gap["continuity"], 0.75)
        self.assertGreater(len(g_gap["gap_segments"]), 0)

    def test_empty_and_small_strips(self):
        flat = np.full((60, 300, 3), 120, dtype=np.uint8)
        res_flat = BG.detect_side_guides(flat, "left", lambda s, y0, y1: [y0, 0, y1, 300])
        self.assertEqual(res_flat["status"], "no_guides_found")
        self.assertEqual(res_flat["guides"], [])

        tiny = np.zeros((8, 12, 3), dtype=np.uint8)
        res_tiny = BG.detect_side_guides(tiny, "bot", lambda s, y0, y1: [0, y0, 12, y1])
        self.assertEqual(res_tiny["status"], "no_guides_found")

    def test_corner_exclusion_and_4side_rect_mapping(self):
        rect = np.full((600, 400, 3), (35, 45, 140), dtype=np.uint8)
        # Рисуем рамку тонкой линии на расстоянии 24 px от каждого края
        rect[24:28, :, :] = (235, 235, 225)
        rect[572:576, :, :] = (235, 235, 225)
        rect[:, 24:28, :] = (235, 235, 225)
        rect[:, 372:376, :] = (235, 235, 225)
        # Добавляем шум только в углах (должен быть исключён)
        rect[0:60, 0:60, :] = (0, 255, 0)
        rect[0:60, 340:400, :] = (0, 255, 0)

        out = BG.detect_rug_guides(rect, rug_id="synth_4side", rect_version="v1", field_bounds={"ix": 0.15, "iy": 0.10})
        self.assertEqual(out["status"], "ok")
        for side in ("top", "bot", "left", "right"):
            self.assertGreaterEqual(len(out["sides"][side]["guides"]), 1)

        top_c = out["sides"]["top"]["guides"][0]["center_px"]
        bot_c = out["sides"]["bot"]["guides"][0]["center_px"]
        left_c = out["sides"]["left"]["guides"][0]["center_px"]
        right_c = out["sides"]["right"]["guides"][0]["center_px"]
        self.assertAlmostEqual(top_c, 26.0, delta=2.0)
        self.assertAlmostEqual(bot_c, 574.0, delta=2.0)
        self.assertAlmostEqual(left_c, 26.0, delta=2.0)
        self.assertAlmostEqual(right_c, 374.0, delta=2.0)

        vis = BG.render_guides_overlay(rect, out)
        self.assertEqual(vis.shape, rect.shape)


if __name__ == "__main__":
    unittest.main()
