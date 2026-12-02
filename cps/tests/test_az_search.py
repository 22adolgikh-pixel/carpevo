"""Unit tests for cross-lingual search `cps/az_search.py` and `cps/az_search.js` (`T-005`)."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from cps.az_search import az_search_key, expand_search_keys, matches_query, search_records

REPO_ROOT = Path(__file__).resolve().parents[2]
DICT_PATH = REPO_ROOT / "cps" / "models" / "dictionary.json"
JS_PATH = REPO_ROOT / "cps" / "az_search.js"

# >= 30 cross-lingual pairs (query_a, query_b) that must match the same entity / equivalence group
CROSS_LINGUAL_PAIRS = [
    ("xalca", "xalça"),
    ("xalca", "carpet"),
    ("xalça", "ковёр"),
    ("Sirvan", "Şirvan"),
    ("Şirvan", "Ширван"),
    ("Sirvan", "Shirvan"),
    ("Buta", "бута"),
    ("Buta", "boteh"),
    ("Qarabag", "Qarabağ"),
    ("Qarabag", "Karabakh"),
    ("Qarabağ", "Карабах"),
    ("Gəncə", "Gence"),
    ("Gəncə", "Ganja"),
    ("Gəncə", "Гянджа"),
    ("Qazax", "Gazakh"),
    ("Qazax", "Kazak"),
    ("Qazax", "Газах"),
    ("Bakı", "Baku"),
    ("Bakı", "Баку"),
    ("Təbriz", "Tabriz"),
    ("Təbriz", "Тебриз"),
    ("Şuşa", "Shusha"),
    ("Şuşa", "Шуша"),
    ("Əjdaha", "Ejdaha"),
    ("Əjdaha", "Dragon"),
    ("Əjdaha", "Аждаха"),
    ("Ağac", "Agac"),
    ("Ağac", "Tree"),
    ("Ağac", "Агадж"),
    ("Quş", "Qus"),
    ("Quş", "Bird"),
    ("Çiçək", "Cicek"),
    ("Çiçək", "Flower"),
    ("Haşiyə", "Hasiye"),
    ("Haşiyə", "Border"),
    ("İlmə", "ilme"),
    ("İlmə", "ILME"),
    ("İlmə", "ılme"),
    ("İrəvan", "Iravan"),
    ("İrəvan", "İREVAN"),
    ("İslimi", "islimi"),
    ("İslimi", "ISLIMI"),
    ("Şirvan", "SIRVAN"),
    ("Şirvan", "şırvan"),
]


class TestAzSearch(unittest.TestCase):
    def test_at_least_30_cross_lingual_pairs(self) -> None:
        self.assertGreaterEqual(len(CROSS_LINGUAL_PAIRS), 30)
        for q1, q2 in CROSS_LINGUAL_PAIRS:
            v1 = set(expand_search_keys(q1))
            v2 = set(expand_search_keys(q2))
            self.assertTrue(
                bool(v1 & v2),
                f"Expected cross-lingual overlap between {q1!r} ({v1}) and {q2!r} ({v2})",
            )

    def test_i_case_folding_consistency(self) -> None:
        self.assertEqual(az_search_key("İlmə"), az_search_key("ilmə"))
        self.assertEqual(az_search_key("İlmə"), az_search_key("ILME"))
        self.assertEqual(az_search_key("İlmə"), az_search_key("ılme"))
        self.assertEqual(az_search_key("ŞİRVAɴ".replace("ɴ", "N")), az_search_key("şirvan"))
        self.assertEqual(az_search_key("Bakı"), az_search_key("BAKI"))

    def test_search_real_dictionary_entities(self) -> None:
        items = json.loads(DICT_PATH.read_text(encoding="utf-8"))["items"]
        checks = [
            ("buta", "buta"),
            ("бута", "buta"),
            ("Buta", "buta"),
            ("Qarabag", "qarabag"),
            ("Karabakh", "qarabag"),
            ("Карабах", "qarabag"),
            ("Sirvan", "shirvan"),
            ("Şirvan", "shirvan"),
            ("Ширван", "shirvan"),
            ("Gəncə", "gence"),
            ("Ganja", "gence"),
            ("Bakı", "baki"),
            ("Baku", "baki"),
        ]
        for query, expected_id in checks:
            hits = search_records(items, query, limit=25)
            hit_ids = {h["id"] for h in hits}
            self.assertIn(expected_id, hit_ids, f"Query {query!r} did not find {expected_id!r} in {hit_ids}")

    def test_js_module_syntax_and_python_parity(self) -> None:
        samples = sorted({s for pair in CROSS_LINGUAL_PAIRS for s in pair})
        node = shutil.which("node")
        if node:
            subprocess.run([node, "--check", str(JS_PATH)], check=True)
            script = (
                "const az = require(process.argv[1]);\n"
                "const samples = JSON.parse(process.argv[2]);\n"
                "const out = {};\n"
                "for (const s of samples) {\n"
                "  out[s] = { key: az.azSearchKey(s), exp: az.expandSearchKeys(s) };\n"
                "}\n"
                "console.log(JSON.stringify(out));\n"
            )
            proc = subprocess.run(
                [node, "-e", script, str(JS_PATH), json.dumps(samples, ensure_ascii=False)],
                check=True,
                capture_output=True,
                text=True,
            )
            js_res = json.loads(proc.stdout)
        else:
            from playwright.sync_api import sync_playwright

            js_code = JS_PATH.read_text(encoding="utf-8")
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page()
                page.add_script_tag(content=js_code)
                js_res = page.evaluate(
                    """(samples) => {
                        const out = {};
                        for (const s of samples) {
                            out[s] = {
                                key: window.AzSearch.azSearchKey(s),
                                exp: window.AzSearch.expandSearchKeys(s)
                            };
                        }
                        return out;
                    }""",
                    samples,
                )
                browser.close()

        for s in samples:
            self.assertEqual(js_res[s]["key"], az_search_key(s), f"Key mismatch for {s!r}")
            self.assertEqual(js_res[s]["exp"], expand_search_keys(s), f"Expand mismatch for {s!r}")


if __name__ == "__main__":
    unittest.main()
