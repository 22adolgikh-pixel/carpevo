import os
import sys
import unittest

CPS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CPS_DIR not in sys.path:
    sys.path.insert(0, CPS_DIR)

import zone_search as ZS


class TestZoneSearchT041(unittest.TestCase):
    def test_scheme_zone(self):
        self.assertEqual(ZS.scheme_zone("t1_f1", {"name": "Ana haşiyə"}, (40, 40)), "border")
        self.assertEqual(ZS.scheme_zone("t1_f2", {"name": "Mədaxil zəncirə"}, (20, 20)), "border")
        self.assertEqual(ZS.scheme_zone("t1_f3", {"name": "Buta"}, (120, 30)), "border")
        self.assertEqual(ZS.scheme_zone("t1_f4", {"name": "Göl"}, (40, 40)), "field")
        self.assertEqual(ZS.scheme_zone("t1_f5", {"name": "Ulduz"}, (30, 30), role="border"), "border")

    def test_detect_box_zone_with_field_curves(self):
        r = {
            "layout": {
                "quad": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                "field": {
                    "w": 1000,
                    "h": 1000,
                    "curves": {
                        "top": [150.0, 150.0],
                        "bot": [150.0, 150.0],
                        "left": [150.0, 150.0],
                        "right": [150.0, 150.0],
                    },
                },
            }
        }
        # Центр (0.5, 0.5) — внутри поля
        self.assertEqual(ZS.detect_box_zone(r, [0.4, 0.4, 0.2, 0.2]), "field")
        # Центр (0.05, 0.5) — в левой кайме
        self.assertEqual(ZS.detect_box_zone(r, [0.02, 0.4, 0.06, 0.2]), "border")
        # Центр (0.5, 0.92) — в нижней кайме
        self.assertEqual(ZS.detect_box_zone(r, [0.4, 0.88, 0.2, 0.08]), "border")

    def test_detect_box_zone_heuristic(self):
        r = {"layout": {}}
        # Вытянутая полоса у верхнего края
        self.assertEqual(ZS.detect_box_zone(r, [0.2, 0.03, 0.4, 0.08]), "border")
        # Квадрат в центре без layout.field
        self.assertIsNone(ZS.detect_box_zone(r, [0.4, 0.4, 0.2, 0.2]))

    def test_zone_factor(self):
        self.assertGreater(ZS.zone_factor("border", "border"), ZS.zone_factor("border", "field"))
        self.assertEqual(ZS.zone_factor("field", "field"), 1.0)
        self.assertEqual(ZS.zone_factor(None, "border"), 1.0)


if __name__ == "__main__":
    unittest.main()
