import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import scheme_classes as SC


class T(unittest.TestCase):
    def test_table_loaded(self):
        it = SC.items()
        self.assertGreater(len(it), 700)
        self.assertTrue(all(k in SC.KEYS for v in it.values() for k in v), "в таблице класс вне списка CLASSES")

    def test_by_figure(self):
        its = {"buta": ["buta", "vegetal"], "gul": ["geometric"], "none": []}
        by = {"buta": [{"id": "f1"}, {"id": "f2"}], "gul": [{"id": "f2"}], "none": [{"id": "f3"}], "zzz": [{"id": "f4"}]}
        r = SC.by_figure(by, its)
        self.assertEqual(r["f1"], ["vegetal", "buta"])           # порядок CLASSES
        self.assertEqual(r["f2"], ["vegetal", "buta", "geometric"])
        self.assertNotIn("f3", r); self.assertNotIn("f4", r)

    def test_payload_counts(self):
        p = SC.payload({"a": [{"id": "f1"}, {"id": "f2"}]}, {"a": ["bird"]})
        self.assertEqual([c["k"] for c in p["classes"]], ["bird"])
        self.assertEqual(p["classes"][0]["c"], 2)
        self.assertEqual(p["fig"], {"f1": ["bird"], "f2": ["bird"]})

    def test_real_dictionary_ids(self):
        import json
        ids = {d["id"] for d in json.load(open(os.path.join(SC.HERE, "models", "dictionary.json"), encoding="utf-8"))["items"]}
        hit = sum(1 for k in SC.items() if k in ids)
        self.assertGreater(hit / len(SC.items()), 0.9, "id классов не совпадают с id словаря")


if __name__ == "__main__":
    unittest.main()
