"""Unit tests for Data Schema v2 (`T-001`): validation, SQLite round-trip, and v1 compatibility."""
from __future__ import annotations

import copy
import json
import sqlite3
import unittest
from pathlib import Path

from cps.schema_v2 import (
    SCHEMA_PATH,
    carpet_to_open_card_v1,
    dictionary_v1_to_motif,
    export_bundle,
    init_db,
    motif_to_dictionary_v1,
    search_entities,
    upsert_bundle,
    validate_bundle,
    validate_entity,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "carpets_v2_sample10.json"
DICT_PATH = REPO_ROOT / "cps" / "models" / "dictionary.json"


class TestSchemaV2(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    def test_json_schema_file_is_valid_json(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(schema["$id"], "https://carpets.wiki/schemas/entity_v2.schema.json")
        self.assertIn("carpetEntity", schema["$defs"])

    def test_sample_10_carpets_and_karabakh_multi_attribution(self) -> None:
        errs = validate_bundle(self.bundle)
        self.assertEqual(errs, [], f"Unexpected validation errors: {errs}")
        carpets = self.bundle["carpets"]
        self.assertEqual(len(carpets), 10)
        multi_karabakh = [
            c
            for c in carpets
            if len(c["attributions"]) >= 2
            and any(a.get("school_slug") == "qarabag" for a in c["attributions"])
        ]
        self.assertGreaterEqual(len(multi_karabakh), 2, "Need >=2 Karabakh carpets with 2+ attributions")

    def test_negative_rules_enforced(self) -> None:
        # 1. Cyrillic in az field must fail
        bad_az = copy.deepcopy(self.bundle["motifs"][0])
        bad_az["names"]["az"] = "Аждаха"
        self.assertTrue(any("Latin script only" in e for e in validate_entity(bad_az)))

        # 2. Carpet without attributions must fail
        no_attr = copy.deepcopy(self.bundle["carpets"][0])
        no_attr["attributions"] = []
        self.assertTrue(any("attributions" in e for e in validate_entity(no_attr)))

        # 3. Unknown source_id must fail referential check
        bad_src = copy.deepcopy(self.bundle)
        bad_src["carpets"][0]["attributions"][0]["source_id"] = "src:nonexistent_book"
        self.assertTrue(any("unknown source" in e for e in validate_bundle(bad_src)))

        # 4. publishable=true with restricted license must fail
        bad_lic = copy.deepcopy(self.bundle["carpets"][0])
        bad_lic["physical"]["media"][0]["license"] = "restricted"
        bad_lic["physical"]["media"][0]["publishable"] = True
        self.assertTrue(any("publishable=true incompatible" in e for e in validate_entity(bad_lic)))

    def test_sqlite_roundtrip_and_cross_lingual_search(self) -> None:
        conn = sqlite3.connect(":memory:")
        init_db(conn)
        upsert_bundle(conn, self.bundle)

        exported = export_bundle(conn)
        self.assertEqual(validate_bundle(exported), [])
        self.assertEqual(len(exported["carpets"]), 10)

        # Cross-lingual diacritic-insensitive search
        hits_qarabag = search_entities(conn, "Qarabag")
        hits_karabakh_ru = search_entities(conn, "Карабах")
        self.assertIn(("school", "school:qarabag"), hits_qarabag)
        self.assertIn(("school", "school:qarabag"), hits_karabakh_ru)

        hits_sirvan = search_entities(conn, "Sirvan")
        self.assertIn(("school", "school:quba_sirvan"), hits_sirvan)

        hits_buta = search_entities(conn, "бута")
        self.assertIn(("motif", "motif:buta"), hits_buta)

    def test_backward_compat_dictionary_v1(self) -> None:
        raw = json.loads(DICT_PATH.read_text(encoding="utf-8"))
        items = raw["items"]
        self.assertGreater(len(items), 1000)
        for item in items[:50]:
            m = dictionary_v1_to_motif(item)
            self.assertEqual(validate_entity(m), [], f"Failed converting dictionary item {item['id']}")
            back = motif_to_dictionary_v1(m)
            self.assertEqual(back["id"], m["slug"])
            self.assertIn("az", back)
            self.assertIn("en", back)
            self.assertIn("ru", back)

    def test_backward_compat_open_card_v1(self) -> None:
        card_v1 = carpet_to_open_card_v1(self.bundle["carpets"][0])
        self.assertEqual(card_v1["schema"], "carpets.wiki/card/v1")
        self.assertEqual(card_v1["school"], "qarabag")
        self.assertEqual(card_v1["license"], "CC0")
        self.assertEqual(card_v1["v2"]["attributions_count"], 3)


if __name__ == "__main__":
    unittest.main()
