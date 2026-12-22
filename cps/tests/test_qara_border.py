import json
from pathlib import Path
from unittest import TestCase
from xml.etree import ElementTree as ET
from cps.tools.qara_plate import plate


class BorderTest(TestCase):
    def setUp(self):
        self.data = json.loads(
            (
                Path(__file__).resolve().parents[1] / "experiments/qara_border.json"
            ).read_bytes()
        )

    def test_layers(self):
        c = self.data["cuts"]
        self.assertEqual(len(c), 9)
        self.assertEqual((c[0], c[-1]), (0, 1))
        self.assertAlmostEqual(c[5] - c[4], 0.4555)
        for depth in self.data["depths"]:
            self.assertAlmostEqual(
                sum((b - a) * depth for a, b in zip(c, c[1:])), depth
            )

    def test_repeat_lengths(self):
        for r in self.data["periods"]:
            self.assertEqual(r["inner"]["px"], r["outer"]["px"])
        for rows in self.data["tiles"].values():
            self.assertTrue(all(len(r) == len(rows[0]) for r in rows))
            self.assertTrue(set("".join(rows)) <= set("01234"))

    def test_svg(self):
        svg = ET.fromstring(plate(self.data))
        ids = [v.attrib["id"] for v in svg.iter() if "id" in v.attrib]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(any(v.tag.endswith("image") for v in svg.iter()))
