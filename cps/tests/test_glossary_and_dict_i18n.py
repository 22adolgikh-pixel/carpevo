"""Unit tests for `ops/GLOSSARY.md` and `cps/models/dictionary.json` i18n (`T-002`)."""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from cps.schema_v2 import dictionary_v1_to_motif, validate_entity
from cps.tools.migrate_dictionary_i18n import load_glossary_map

REPO_ROOT = Path(__file__).resolve().parents[2]
DICT_PATH = REPO_ROOT / "cps" / "models" / "dictionary.json"
GLOSSARY_PATH = REPO_ROOT / "ops" / "GLOSSARY.md"

_CYR_RE = re.compile(r"[\u0400-\u04FF]")
_TURKISH_STOP_RE = re.compile(r"\b(hal[ıi]|d[üu][ğg][üu]m)\b", re.IGNORECASE)


class TestGlossaryAndDictionaryI18n(unittest.TestCase):
    def test_glossary_has_100_plus_terms_and_no_turkish_stopwords(self) -> None:
        terms = load_glossary_map(GLOSSARY_PATH)
        self.assertGreaterEqual(len(terms), 100, f"Expected >=100 terms in GLOSSARY.md, got {len(terms)}")
        for slug, (az_v, en_v, ru_v, status) in terms.items():
            self.assertTrue(az_v, f"Empty az in glossary for {slug}")
            self.assertTrue(en_v, f"Empty en in glossary for {slug}")
            self.assertTrue(ru_v, f"Empty ru in glossary for {slug}")
            self.assertIn(status, ("verified", "draft"), f"Invalid status for {slug}: {status}")
            self.assertFalse(_CYR_RE.search(az_v), f"Cyrillic in az column for {slug}: {az_v}")
            self.assertFalse(
                _TURKISH_STOP_RE.search(az_v),
                f"Turkish stop-word in az column for {slug}: {az_v}",
            )

    def test_dictionary_100_percent_i18n_and_az_latin(self) -> None:
        data = json.loads(DICT_PATH.read_text(encoding="utf-8"))
        items = data.get("items") or []
        self.assertGreaterEqual(len(items), 1060)

        for item in items:
            cid = item["id"]
            az_v = (item.get("az") or "").strip()
            en_v = (item.get("en") or "").strip()
            ru_v = (item.get("ru") or "").strip()

            self.assertTrue(az_v, f"Missing az for {cid}")
            self.assertTrue(en_v, f"Missing en for {cid}")
            self.assertTrue(ru_v, f"Missing ru for {cid}")

            # az and en must not contain Cyrillic; az must not contain Turkish stop-words
            self.assertFalse(_CYR_RE.search(az_v), f"Cyrillic in az for {cid}: {az_v}")
            self.assertFalse(_CYR_RE.search(en_v), f"Cyrillic in en for {cid}: {en_v}")
            self.assertFalse(
                _TURKISH_STOP_RE.search(az_v),
                f"Turkish stop-word in az for {cid}: {az_v}",
            )

            # Localized structure + honest status (`verified` only from glossary, `auto` from concepts/curated, `draft` translit)
            self.assertIn(item.get("translation_status"), ("verified", "auto", "draft"), f"Bad status for {cid}")
            names_i18n = item.get("names_i18n")
            self.assertIsInstance(names_i18n, dict, f"Missing names_i18n dict for {cid}")
            self.assertEqual(names_i18n.get("az"), az_v)
            self.assertEqual(names_i18n.get("en"), en_v)
            self.assertEqual(names_i18n.get("ru"), ru_v)

            # Backward compatibility: `names` must remain a list of strings for cps/rugs.py
            self.assertIsInstance(item.get("names"), list, f"`names` must remain a list for {cid}")

    def test_all_dictionary_items_valid_in_schema_v2(self) -> None:
        items = json.loads(DICT_PATH.read_text(encoding="utf-8"))["items"]
        for item in items:
            motif = dictionary_v1_to_motif(item)
            errs = validate_entity(motif)
            self.assertEqual(errs, [], f"Schema v2 validation failed for {item['id']}: {errs}")


if __name__ == "__main__":
    unittest.main()
