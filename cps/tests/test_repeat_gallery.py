import unittest
from cps.tools.repeat_gallery import policies, distinct, summarize, rerank_top_ten


def hit(x, y, score=0.75, size=0.06):
    return dict(score=score, box=[x, y, size, size])


class GalleryTests(unittest.TestCase):
    def test_single_and_close_duplicates(self):
        rows = [hit(0.2, 0.1), hit(0.201, 0.1), hit(0.198, 0.1)]
        self.assertEqual(len(distinct(rows)), 1)
        self.assertEqual(policies(rows), dict(best=0.75, mean3=0.75, periodic=0.75))

    def test_diagonal_and_order(self):
        rows = [hit(0.2, 0.2, 0.78), hit(0.5, 0.5), hit(0.35, 0.35)]
        self.assertGreater(policies(rows)["periodic"], 0.78)
        self.assertEqual(policies(rows), policies(rows[::-1]))

    def test_irregular_or_weak(self):
        for end in (hit(0.6, 0.3), hit(0.6, 0.1, 0.3), hit(0.6, 0.1, size=0.13)):
            scores = policies([hit(0.2, 0.1), hit(0.4, 0.1), end])
            self.assertEqual(scores["periodic"], scores["best"])

    def test_reorder_only_within_first_ten(self):
        original = {str(i): i for i in range(1, 15)}
        flipped = {g: 15 - r for g, r in original.items()}
        result = rerank_top_ten(original, flipped)
        self.assertEqual(result["10"], 1)
        self.assertEqual(result["1"], 10)
        self.assertEqual(result["11"], 11)
        self.assertEqual(set(original.values()), set(result.values()))
        self.assertEqual(original["1"], 1)

    def test_empty_gallery_fails(self):
        with self.assertRaises(ValueError):
            summarize([], {})
