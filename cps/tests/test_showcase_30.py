"""Automated editorial audit tests for the 30 Phase-1 showcase cards (`T-011`)."""
from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from cps.schema_v2 import validate_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]
SHOWCASE_PATH = REPO_ROOT / "data" / "showcase_30.json"
SOURCES_PATH = REPO_ROOT / "data" / "sources.json"


class TestShowcase30(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = json.loads(SHOWCASE_PATH.read_text(encoding="utf-8"))
        self.known_sources = {
            s["id"] for s in json.loads(SOURCES_PATH.read_text(encoding="utf-8"))["sources"]
        }

    def test_30_cards_pass_schema_v2_and_editorial_audit(self) -> None:
        self.assertEqual(validate_bundle(self.bundle), [])
        carpets = self.bundle["carpets"]
        motifs = self.bundle["motifs"]
        self.assertEqual(len(carpets), 15)
        self.assertEqual(len(motifs), 15)

        karabakh_multi = [
            c
            for c in carpets
            if len(c["attributions"]) >= 2
            and any(a.get("school_slug") == "qarabag" for a in c["attributions"])
        ]
        self.assertGreaterEqual(len(karabakh_multi), 3, "Need >=3 Karabakh carpets with multi-attribution")

        for c in carpets:
            for lang in ("az", "en", "ru"):
                self.assertTrue((c["title"].get(lang) or "").strip())
            self.assertGreaterEqual(len(c["attributions"]), 1)
            for a in c["attributions"]:
                self.assertIn(a["source_id"], self.known_sources)
            for m in c["physical"]["media"]:
                self.assertTrue(m["publishable"])
                self.assertNotEqual(m["license"].lower(), "restricted")

    def test_all_15_patterns_have_downloadable_svg_and_json(self) -> None:
        for m in self.bundle["motifs"]:
            for lang in ("az", "en", "ru"):
                self.assertTrue((m["names"].get(lang) or "").strip())
                self.assertTrue((m["description"].get(lang) or "").strip())
            self.assertGreaterEqual(len(m["attributions"]), 1)
            for a in m["attributions"]:
                self.assertIn(a["source_id"], self.known_sources)

            svg_file = REPO_ROOT / m["svg_path"]
            json_file = REPO_ROOT / m["json_path"]
            self.assertTrue(svg_file.exists(), f"Missing SVG {svg_file}")
            self.assertTrue(json_file.exists(), f"Missing JSON {json_file}")

            root = ET.fromstring(svg_file.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(root.findall(".//{http://www.w3.org/2000/svg}path")), 1)
            pat = json.loads(json_file.read_text(encoding="utf-8"))
            self.assertEqual(pat["schema"], "carpets.wiki/pattern/v1")


if __name__ == "__main__":
    unittest.main()
