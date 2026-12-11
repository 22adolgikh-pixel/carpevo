"""T-106: TypiClust берёт типичных из неразмеченных кластеров, margin — около 0,5, бенчмарк исключён."""
import unittest

import numpy as np

from cps import active_queue as aq


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.eye(8)[:4] * 10
    E = np.concatenate([c + rng.normal(0, 1, (30, 8)) for c in centers])
    return E


class TestActiveQueue(unittest.TestCase):
    def test_typiclust_covers_unlabeled_clusters_first(self):
        E = blobs()
        labeled = np.zeros(120, bool)
        labeled[:30] = True  # первый кластер уже размечен
        order = aq.typiclust_order(E, labeled, budget=3, n_clusters=4)
        self.assertEqual(len(order), 3)
        self.assertTrue(all(i >= 30 for i in order))
        self.assertEqual(len({i // 30 for i in order}), 3)  # по одному из каждого неразмеченного

    def test_margin_and_mix(self):
        probs = {"a": 0.5, "b": 0.9, "c": 0.45, "d": 0.05}
        self.assertEqual(aq.margin_order(probs)[:2], ["a", "c"])
        mixed = aq.mix_easy(["h1", "h2", "h3", "h4", "h5", "h6"], ["e1", "e2"], 0.3)
        self.assertIn("e1", mixed)
        self.assertEqual(mixed[0], "h1")

    def test_plan_excludes_bench(self):
        E = blobs()
        ids = [f"r{i}" for i in range(120)]
        p = aq.plan(ids, E, [False] * 120, 0, budget=10, exclude={"r0", "r1", "r2"})
        self.assertEqual(p["mode"], "typiclust")
        self.assertFalse({"r0", "r1", "r2"} & set(p["order"]))

    def test_reorder_stable(self):
        cards = [{"rid": "x"}, {"rid": "y"}, {"rid": "z"}]
        self.assertEqual([c["rid"] for c in aq.reorder(cards, {"z": 0})], ["z", "x", "y"])

    def test_bench_exclude_file(self):
        self.assertGreater(len(aq.bench_exclude()), 50)


if __name__ == "__main__":
    unittest.main()
