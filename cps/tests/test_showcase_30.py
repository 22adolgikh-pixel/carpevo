"""Automated editorial audit tests for the 30 Phase-1 showcase cards (`T-011`)."""
from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from cps.provenance_check import check_bundle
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

        # Honesty rules (T-013): no script-made "verified", no unpaged book citations,
        # no duplicates, every carpet traceable to its museum record.
        self.assertEqual(check_bundle(self.bundle), [])
        for c in carpets:
            self.assertIn(c["status"], ("draft", "review"), "script must not publish cards")
            for lang in ("az", "en", "ru"):
                self.assertTrue((c["title"].get(lang) or "").strip())
            self.assertGreaterEqual(len(c["attributions"]), 1)
            for a in c["attributions"]:
                self.assertIn(a["source_id"], self.known_sources)
                self.assertNotEqual(a["status"], "verified", "only an editor sets verified")
                self.assertTrue((a.get("page_or_inv") or "").startswith("http"))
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
                self.assertTrue((a.get("page_or_inv") or "").strip(), "pattern must cite table/figure")
            self.assertNotRegex(m["names"]["en"], "[\u0400-\u04FF]")
            # Kerimov: own redrawn vector, citation embedded in the file (decision 2026-12-02).
            self.assertNotIn(m["id"], self.bundle["publication_blocked"]["motifs"])

            svg_file = REPO_ROOT / m["svg_path"]
            json_file = REPO_ROOT / m["json_path"]
            self.assertTrue(svg_file.exists(), f"Missing SVG {svg_file}")
            self.assertTrue(json_file.exists(), f"Missing JSON {json_file}")

            root = ET.fromstring(svg_file.read_text(encoding="utf-8"))
            desc = root.find("{http://www.w3.org/2000/svg}desc")
            self.assertIsNotNone(desc, "redrawn SVG must carry the source citation")
            self.assertIn("Kerimov", desc.text)
            self.assertGreaterEqual(len(root.findall(".//{http://www.w3.org/2000/svg}path")), 1)
            pat = json.loads(json_file.read_text(encoding="utf-8"))
            self.assertEqual(pat["schema"], "carpets.wiki/pattern/v1")


if __name__ == "__main__":
    unittest.main()


class TestShowcaseTitlesT027(unittest.TestCase):
    def test_titles_localized_draft(self):
        import json
        from pathlib import Path
        b = json.loads((Path(__file__).resolve().parents[2] / "data" / "showcase_30.json").read_text(encoding="utf-8"))
        for c in b["carpets"]:
            t = c["title"]
            self.assertNotEqual(t["az"], t["en"], c["id"])
            self.assertNotEqual(t["ru"], t["en"], c["id"])
            self.assertEqual(c.get("translation_status"), "draft", c["id"])
            # the museum's own wording is preserved verbatim in the attribution quote
            self.assertIn(t["en"], c["attributions"][0]["interpretation"]["en"])


class TestKerimovVolumeT034(unittest.TestCase):
    """The showcase credit says "Vol. I (1961)". That is only true while every tNN_fNN scheme in the bundle comes
    from the volume-I scans. Guard it, so a future volume II/III import cannot silently get a vol. I citation."""

    def test_every_kerimov_scheme_is_volume_one(self):
        import json
        import re
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        book_map = json.loads((root / "cps" / "tools" / "kerimov_fix" / "book_map.json").read_text(encoding="utf-8"))
        self.assertEqual(book_map["source"], "kerimov_vol1_patterns")
        items = json.loads((root / "cps" / "pixel_schemes_bundle_v2.json").read_text(encoding="utf-8"))["items"]
        kerimov = re.compile(r"^t\d+_f\d+$")
        other = [x["id"] for x in items if not kerimov.match(str(x["id"]))]
        # non-Kerimov items (magazine crops, later imports) must never be eligible for the Kerimov credit
        from cps.tools import build_showcase_30 as bs
        for pid in bs.SHOWCASE_PATTERN_IDS:
            self.assertRegex(pid, kerimov)
            self.assertNotIn(pid, other)
        # volume II/III imports must use another id prefix; fail loudly if the bundle gets a table beyond vol. I
        tables = [int(x["table"]) for x in items if kerimov.match(str(x["id"])) and str(x.get("table") or "").isdigit()]
        self.assertLessEqual(max(tables), 239, "table numbers beyond the vol. I legend (1-239): new volume imported?")
