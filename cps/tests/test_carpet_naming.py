import json
import unittest
from pathlib import Path

from cps.carpet_naming import build_carpet_display_names


class TestCarpetNamingT050(unittest.TestCase):
    def test_mask_and_preserves_passport_fields(self):
        cards = [
            {
                "id": "azr_kuba_chichi19",
                "school": "guba",
                "composition": "chichi",
                "img": "azr_kuba_chichi19.jpg",
                "source_id": "src:kerimov_vol1",
            },
            {
                "id": "aic_21010",
                "school": "karabakh",
                "type": "prayer",
                "img": "aic_21010.jpg",
                "source_id": "src:aic",
            },
        ]
        res = build_carpet_display_names(cards)
        c1 = res["azr_kuba_chichi19"]
        self.assertTrue(c1["display_code"].startswith("QUB-"))
        self.assertIn("Quba · ", c1["display_title"]["az"])
        self.assertIn("Куба · ", c1["display_title"]["ru"])
        self.assertEqual(c1["original_filename"], "azr_kuba_chichi19.jpg")
        self.assertEqual(c1["source_id"], "src:kerimov_vol1")

        c2 = res["aic_21010"]
        self.assertTrue(c2["display_code"].startswith("QAR-"))
        self.assertIn("Namazlıq", c2["display_title"]["az"])

    def test_uniqueness_across_all_local_cards(self):
        cards_dir = Path("eval_out/_frame_retrain/cards/rugs")
        if not cards_dir.exists():
            return
        cards = [json.loads(p.read_text(encoding="utf-8")) for p in list(cards_dir.glob("*.json"))[:500]]
        res = build_carpet_display_names(cards)
        codes = [v["display_code"] for v in res.values()]
        self.assertEqual(len(codes), len(set(codes)))


if __name__ == "__main__":
    unittest.main()
