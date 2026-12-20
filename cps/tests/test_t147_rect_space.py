import unittest

import numpy as np

from cps import rug_rect


def _iou(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


class TestT147RectSpace(unittest.TestCase):
    def test_identity_quad_roundtrip(self):
        quad = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        box = [0.22, 0.31, 0.18, 0.24]
        rbox = rug_rect.raw_box_to_rect_box(box, quad)
        back = rug_rect.rect_box_to_raw_box(rbox, quad)
        self.assertGreaterEqual(_iou(box, rbox), 0.999)
        self.assertGreaterEqual(_iou(box, back), 0.999)

    def test_perspective_quad_projection_and_crop(self):
        # Trapezoidal quad (carpet photographed at an angle)
        quad = [[0.15, 0.10], [0.85, 0.14], [0.94, 0.92], [0.06, 0.88]]
        # Center of quad in raw space should map near (0.5, 0.5) in rect space
        raw_center_box = [0.45, 0.45, 0.10, 0.10]
        rbox = rug_rect.raw_box_to_rect_box(raw_center_box, quad)
        cx = rbox[0] + rbox[2] / 2.0
        cy = rbox[1] + rbox[3] / 2.0
        self.assertAlmostEqual(cx, 0.5, delta=0.06)
        self.assertAlmostEqual(cy, 0.5, delta=0.06)

        back = rug_rect.rect_box_to_raw_box(rbox, quad)
        self.assertGreaterEqual(_iou(raw_center_box, back), 0.75)

        img = np.full((300, 240, 3), 120, dtype=np.uint8)
        crop_raw = rug_rect.crop_from_rect(img, raw_center_box, quad=quad, coord_space="raw", size=128)
        crop_rect = rug_rect.crop_from_rect(img, rbox, coord_space="rect", size=128)
        self.assertEqual(crop_raw.shape, (128, 128, 3))
        self.assertEqual(crop_rect.shape, (128, 128, 3))

    def test_remap_rect_box_on_quad_edit(self):
        old_quad = [[0.10, 0.10], [0.90, 0.10], [0.90, 0.90], [0.10, 0.90]]
        # User shifts top edge inward by 0.05 on Step 1
        new_quad = [[0.10, 0.15], [0.90, 0.15], [0.90, 0.90], [0.10, 0.90]]
        # A motif at y=0.5 in old_rect corresponds to y=0.5 in raw, which is (0.5-0.15)/0.75 = 0.4667 in new_rect
        rbox_old = [0.40, 0.45, 0.20, 0.10]
        rbox_new = rug_rect.remap_rect_box_on_quad_edit(rbox_old, old_quad, new_quad)
        cy_new = rbox_new[1] + rbox_new[3] / 2.0
        self.assertAlmostEqual(cy_new, (0.50 - 0.15) / 0.75, delta=0.01)

    def test_sync_marks_rect_boxes_raw_and_rect_inputs(self):
        q1 = [[0.10, 0.10], [0.90, 0.10], [0.90, 0.90], [0.10, 0.90]]
        q2 = [[0.10, 0.15], [0.90, 0.15], [0.90, 0.90], [0.10, 0.90]]
        marks = [
            {"id": "m_raw", "box": [0.42, 0.46, 0.16, 0.08]},
            {"id": "m_rect", "rect_box": [0.40, 0.45, 0.20, 0.10], "coord_space": "rect"},
        ]
        rug_rect.sync_marks_rect_boxes(marks, q1)
        self.assertEqual(marks[0]["quad_sig"], rug_rect.quad_signature(q1))
        self.assertEqual(len(marks[0]["rect_box"]), 4)
        # m_rect converted to raw convention + rect_box stored
        self.assertEqual(marks[1]["coord_space"], "raw")
        self.assertAlmostEqual(marks[1]["box"][0], 0.10 + 0.40 * 0.80, delta=0.01)

        # Now user edits quad q1 -> q2: m_raw keeps raw box & refreshes rect_box automatically
        raw_before = list(marks[0]["box"])
        rug_rect.sync_marks_rect_boxes(marks, q2, old_quad=q1)
        self.assertEqual(marks[0]["box"], raw_before)
        self.assertEqual(marks[0]["quad_sig"], rug_rect.quad_signature(q2))
        self.assertNotEqual(marks[0]["rect_box"], rug_rect.raw_box_to_rect_box(raw_before, q1))


if __name__ == "__main__":
    unittest.main()
