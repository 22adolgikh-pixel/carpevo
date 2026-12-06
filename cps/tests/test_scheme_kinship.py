import unittest

from cps.scheme_kinship import build_kinship_index


class TestSchemeKinshipT049(unittest.TestCase):
    def test_bw_color_pair_and_tags(self):
        rows = [
            "........",
            "..1111..",
            ".122221.",
            ".122221.",
            ".122221.",
            ".122221.",
            "..1111..",
            "........",
        ]
        s_bw = {
            "id": "s_bw",
            "name": "Октагон",
            "w": 8,
            "h": 8,
            "rows": rows,
            "palette": ["#ffffff", "#111111", "#888888"],
        }
        s_col = {
            "id": "s_col",
            "name": "Октагон цветной",
            "w": 8,
            "h": 8,
            "rows": rows,
            "palette": ["#efe6d2", "#223656", "#a83228"],
        }
        idx = build_kinship_index([s_bw, s_col], sim_threshold=0.90)
        self.assertEqual(idx["scheme_count"], 2)
        self.assertEqual(idx["bw_color_pair_count"], 1)
        self.assertIn("bw", idx["tags_by_id"]["s_bw"])
        self.assertIn("color", idx["tags_by_id"]["s_col"])
        self.assertIn("octagon", idx["tags_by_id"]["s_bw"])
        self.assertIn("sym_4", idx["tags_by_id"]["s_bw"])
        self.assertTrue(idx["kinship"]["s_bw"][0]["cross_bw_color"])


if __name__ == "__main__":
    unittest.main()
