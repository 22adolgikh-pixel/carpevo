"""Unit tests for clean vector `<path>` SVG + JSON export (`T-007`)."""
from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from cps.vector_export import (
    export_pattern_vector,
    extract_color_loops,
    legacy_rect_svg,
    parse_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_PATH = REPO_ROOT / "cps" / "pixel_schemes_bundle_v2.json"
REPORT_PATH = REPO_ROOT / "eval_out" / "vector_export_report.md"


class TestVectorExport(unittest.TestCase):
    def test_hollow_square_extracts_outer_and_hole_loops(self) -> None:
        item = {
            "id": "hollow-test",
            "name": "Бута",
            "palette": ["#ffffff", "#b8402f"],
            "rows": [
                "11111",
                "1...1",
                "1...1",
                "1...1",
                "11111",
            ],
        }
        loops = extract_color_loops(parse_matrix(item["rows"]), 1)
        self.assertEqual(len(loops), 2, "Hollow square must produce 2 closed loops (outer + hole)")

        svg, pat = export_pattern_vector(item)
        root = ET.fromstring(svg)
        self.assertEqual(root.attrib["data-slug"], "hollow-test")
        paths = root.findall(".//{http://www.w3.org/2000/svg}path")
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0].attrib.get("fill-rule"), "evenodd")
        self.assertEqual(root.findall(".//{http://www.w3.org/2000/svg}rect"), [])

        self.assertEqual(pat["schema"], "carpets.wiki/pattern/v1")
        self.assertEqual(pat["palette"][0]["dye_id"], "qirmizi")
        self.assertIn("az", pat["palette"][0]["dye_names"])
        self.assertIn("en", pat["palette"][0]["dye_names"])
        self.assertIn("ru", pat["palette"][0]["dye_names"])

        # Smooth option produces valid XML with cubic/linear path
        svg_smooth, pat_smooth = export_pattern_vector(item, smooth=True)
        ET.fromstring(svg_smooth)
        self.assertTrue(pat_smooth["geometry"]["smooth"])

    def test_20_reference_patterns_size_reduction_and_schema(self) -> None:
        bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
        items = bundle["items"][:20]
        self.assertEqual(len(items), 20)

        tot_rect = 0
        tot_path = 0
        for item in items:
            grid = parse_matrix(item["rows"])
            pal = item.get("palette") or ["#ffffff", "#1a1a1a"]
            rect_svg = legacy_rect_svg(grid, pal)
            path_svg, pat_json = export_pattern_vector(item)

            root = ET.fromstring(path_svg)
            self.assertEqual(root.attrib["data-slug"], item["id"])
            self.assertGreaterEqual(len(root.findall(".//{http://www.w3.org/2000/svg}path")), 1)
            self.assertEqual(root.findall(".//{http://www.w3.org/2000/svg}rect"), [])

            for lang in ("az", "en", "ru"):
                self.assertTrue(pat_json["names"][lang], f"Missing {lang} name for {item['id']}")
            self.assertGreaterEqual(len(pat_json["palette"]), 1)

            tot_rect += len(rect_svg.encode("utf-8"))
            tot_path += len(path_svg.encode("utf-8"))

        ratio = tot_rect / max(1, tot_path)
        self.assertGreaterEqual(ratio, 3.0, f"Expected >=3x size reduction vs <rect>, got {ratio:.2f}x")

    def test_ab_report_exists(self) -> None:
        if not REPORT_PATH.exists():
            self.skipTest("eval_out/ is gitignored in clean CI checkouts")
        text = REPORT_PATH.read_text(encoding="utf-8")
        self.assertIn("3.96", text)


if __name__ == "__main__":
    unittest.main()


class TestNeutralColourNamesT033(unittest.TestCase):
    def test_no_dye_claims_in_en(self):
        from cps import vector_export as ve
        banned = ("madder", "indigo", "cochineal", "tannin", "weld", "saffron", "walnut", "cornelian")
        for did, name in ve._COLOR_EN.items():
            self.assertFalse(any(b in name for b in banned), (did, name))
        dyes = ve.load_dyes_catalog()
        self.assertEqual({d["id"] for d in dyes} - set(ve._COLOR_EN), set())
