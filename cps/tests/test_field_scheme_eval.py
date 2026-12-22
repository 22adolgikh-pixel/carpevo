import unittest
import numpy as np
from cps.tools.field_scheme_eval import field_bounds, project, match, foreground


class FieldTest(unittest.TestCase):
    def test_straight_insets(self):
        curves = {"top": [10] * 5, "bot": [20] * 5, "left": [20] * 5, "right": [30] * 5}
        layout = {"field": dict(w=100, h=100, curves=curves)}
        rect = field_bounds(layout, (200, 200))
        self.assertEqual(rect, (40, 20, 140, 160))
        self.assertEqual(project([0, 0, 1, 1], rect, (200, 200)), [0.2, 0.1, 0.5, 0.7])
        curves["left"][1] = 28
        with self.assertRaises(ValueError):
            field_bounds(layout, (200, 200))

    def test_only_one_hit_per_mark(self):
        box = [0.1, 0.1, 0.3, 0.3]
        self.assertEqual(match([box, box], {"a": box}), {"a": 1})

    def test_background(self):
        im = np.array([[8, 9, 11, 12, 13, 65, 77, 155]], np.uint8)
        mask, _ = foreground(im)
        self.assertEqual(mask.tolist(), [[0, 0, 0, 0, 0, 255, 255, 255]])
