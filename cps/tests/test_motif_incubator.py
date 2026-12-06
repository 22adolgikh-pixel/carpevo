import unittest
import numpy as np

from cps.motif_incubator import build_incubator_queue, synthesize_draft_scheme_from_crops


class TestMotifIncubatorT044(unittest.TestCase):
    def test_queue_filtering_and_priority(self):
        clusters = [
            {"id": "c1", "role": "field_motif", "n_rugs": 2, "reps": [{"rid": "r1", "s": 0.9}] * 6},
            {"id": "c2", "role": "field_motif", "n_rugs": 5, "reps": [{"rid": f"r{i}", "s": 0.92} for i in range(6)]},
            {"id": "c3", "role": "border", "n_rugs": 8, "reps": [{"rid": f"r{i}", "s": 0.95} for i in range(10)]},
            {"id": "c4", "role": "field_motif", "n_rugs": 10, "reps": [{"rid": f"r{i}", "s": 0.88} for i in range(12)]},
        ]
        q = build_incubator_queue(clusters, min_examples=5, min_rugs=3)
        self.assertEqual([x["cluster_id"] for x in q], ["c4", "c2"])

    def test_synthesize_consensus_draft(self):
        crops = []
        for noise in (-4, 0, 4):
            im = np.full((32, 32, 3), 230 + noise, dtype=np.uint8)
            im[8:24, 8:24] = [165 + noise, 45, 38]
            im[12:20, 12:20] = [30, 45, 90]
            crops.append(im)
        draft = synthesize_draft_scheme_from_crops(crops, target_w=16, target_h=16, n_colors=3, cluster_id="zs_test")
        self.assertEqual(draft["w"], 16)
        self.assertEqual(draft["h"], 16)
        self.assertEqual(len(draft["rows"]), 16)
        self.assertEqual(len(draft["palette"]), 3)


if __name__ == "__main__":
    unittest.main()
