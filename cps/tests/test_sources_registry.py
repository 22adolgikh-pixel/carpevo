"""Unit tests for `data/sources.json` and `data/public_showcase_index.json` (`T-003`)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from cps.schema_v2 import validate_entity

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCES_PATH = REPO_ROOT / "data" / "sources.json"
SHOWCASE_PATH = REPO_ROOT / "data" / "public_showcase_index.json"


class TestSourcesRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.sources_doc = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
        self.showcase_doc = json.loads(SHOWCASE_PATH.read_text(encoding="utf-8"))
        self.sources_by_id = {s["id"]: s for s in self.sources_doc["sources"]}

    def test_all_sources_valid_schema_v2(self) -> None:
        self.assertGreaterEqual(len(self.sources_by_id), 49)
        for sid, src in self.sources_by_id.items():
            errs = validate_entity(src)
            self.assertEqual(errs, [], f"Invalid source {sid}: {errs}")

    def test_100_percent_public_items_have_valid_source_id(self) -> None:
        public_items = self.showcase_doc["public_items"]
        self.assertEqual(self.showcase_doc["ready_cards_total"], 51)
        self.assertGreaterEqual(len(public_items), 51 + 684)

        ready_items = [x for x in public_items if x["origin"] == "ready_cards"]
        museum_items = [x for x in public_items if x["origin"] == "museum_photos"]
        self.assertEqual(len(ready_items), 51)
        self.assertEqual(len(museum_items), 684)

        for item in public_items:
            sid = item.get("source_id")
            self.assertIn(sid, self.sources_by_id, f"Broken source_id {sid!r} on {item['id']}")
            self.assertTrue(item.get("publishable"), f"Non-publishable item in public_items: {item['id']}")
            self.assertTrue(
                self.sources_by_id[sid]["publishable"],
                f"Item {item['id']} links to non-publishable source {sid}",
            )

    def test_gans_ruedin_strictly_non_publishable_and_excluded(self) -> None:
        gans_src = self.sources_by_id.get("src:gans_ruedin_1986")
        self.assertIsNotNone(gans_src)
        self.assertFalse(gans_src["publishable"])
        self.assertEqual(gans_src["license"], "restricted")

        public_origins = {x["origin"] for x in self.showcase_doc["public_items"]}
        self.assertNotIn("gans_ruedin_1986", public_origins)
        gans_excluded = [
            x for x in self.showcase_doc["excluded_items"] if x["origin"] == "gans_ruedin_1986"
        ]
        self.assertEqual(len(gans_excluded), 160)
        self.assertTrue(all(x["publishable"] is False for x in gans_excluded))


if __name__ == "__main__":
    unittest.main()
