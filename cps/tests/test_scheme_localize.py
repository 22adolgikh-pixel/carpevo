import json
import unittest
from pathlib import Path

import numpy as np

from cps.tools.scheme_localize import decode, locate


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter or 1)


class SchemeLocalizeTests(unittest.TestCase):
    def test_decode_bank_record_when_available(self):
        root = Path(__file__).resolve().parents[2]
        path = root / "cps" / "pixel_schemes_bundle_v2.json"
        if not path.exists():
            path = root / "bank.json"
        if not path.exists():
            self.skipTest("bank.json is absent")
        bank = json.loads(path.read_text(encoding="utf8"))
        records = bank["items"] if isinstance(bank, dict) else bank
        record = next((r for r in records if isinstance(r, dict)), None)
        if record is None:
            self.skipTest("bank.json has no records")
        image = decode(record)
        self.assertEqual(image.ndim, 2)
        self.assertGreater(image.size, 0)

    def test_exact_grid(self):
        record = dict(rows=[".12", "21."], w=3, h=2)
        self.assertEqual(decode(record).tolist(), [[0, 255, 96], [96, 255, 0]])
        with self.assertRaises(ValueError):
            decode(dict(record, w=4))

    def test_region_score_ignores_color_assignment(self):
        from cps.tools.scheme_regions import region_map

        template = np.array([[0, 1, 2], [2, 1, 0], [1, 2, 0]], dtype=np.uint8)
        for palette in ([2, 120, 230], [250, 30, 90]):
            photo = np.array(palette, dtype=np.uint8)[template]
            self.assertAlmostEqual(
                float(region_map(photo, template)[0, 0]), 1.0, places=5
            )

    def test_constant_template_is_empty(self):
        self.assertEqual(
            locate(np.full((32, 32), 9, np.uint8), np.zeros((256, 256), np.uint8)), []
        )

    def test_localizes_asymmetric_planted_template(self):
        rng = np.random.default_rng(37)
        template = rng.integers(0, 256, (32, 32), dtype=np.uint8)
        template[:7, :13] //= 3
        photo = rng.integers(0, 40, (256, 256), dtype=np.uint8)
        target = (137, 81, 32, 32)
        x, y, w, h = target
        photo[y : y + h, x : x + w] = template
        expected = (x / 256, y / 256, w / 256, h / 256)
        boxes = locate(template, photo, limit=40)
        self.assertTrue(boxes)
        self.assertGreaterEqual(max(iou(expected, box) for box in boxes[:10]), 0.5)


if __name__ == "__main__":
    unittest.main()
