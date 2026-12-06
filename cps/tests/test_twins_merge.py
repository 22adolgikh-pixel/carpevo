import unittest

from cps.twins_merge import filter_master_rows, merge_twin_clusters, score_rug_master_quality


class TestTwinsMergeT047(unittest.TestCase):
    def test_selects_highest_quality_master(self):
        cards = {
            "rug_low": {"id": "rug_low", "frame": "whole", "w": 600, "h": 800, "layout": {}},
            "rug_best": {
                "id": "rug_best",
                "frame": "whole",
                "w": 2000,
                "h": 3000,
                "layout": {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "field": {"nofield": True}},
                "marks": [{"box": [0.1, 0.1, 0.2, 0.2]}],
            },
            "rug_mid": {
                "id": "rug_mid",
                "frame": "whole",
                "w": 1500,
                "h": 2000,
                "layout": {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]]},
            },
        }
        tiers = {"rug_low": "yellow", "rug_best": "green", "rug_mid": "green"}
        res = merge_twin_clusters(cards, [("rug_low", "rug_mid"), ("rug_mid", "rug_best")], tier_by_id=tiers)
        self.assertEqual(res["cluster_count"], 1)
        self.assertEqual(res["clusters"][0]["master_id"], "rug_best")
        self.assertEqual(set(res["hidden_duplicates"]), {"rug_low", "rug_mid"})
        self.assertEqual(res["canonical_map"]["rug_low"], "rug_best")

        rows = [{"id": "rug_low"}, {"id": "rug_best"}, {"id": "rug_other"}]
        kept = filter_master_rows(rows, set(res["hidden_duplicates"]))
        self.assertEqual([r["id"] for r in kept], ["rug_best", "rug_other"])


if __name__ == "__main__":
    unittest.main()
