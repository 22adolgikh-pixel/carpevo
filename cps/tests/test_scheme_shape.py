"""T-039 п.3/п.5: форма схемы по матрице и соседи «≈ похожие»."""
import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import scheme_shape as SS


def grid(f, n=31):
    c = n // 2
    return ["".join("1" if f(x - c, y - c, c) else "." for x in range(n)) for y in range(n)]


SQUARE = grid(lambda x, y, c: True)
RHOMB = grid(lambda x, y, c: abs(x) + abs(y) <= c)
ROUND = grid(lambda x, y, c: x * x + y * y <= c * c)
CROSS = grid(lambda x, y, c: abs(x) <= c // 4 or abs(y) <= c // 4)
BAND = ["1" * 60] * 8
BIRD = ["....11......", "...1111.....", "..111111111.", "1111111.....", "..11..11....", "..1....1...."]


class T(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(SS.shape_of(SQUARE), "square")
        self.assertEqual(SS.shape_of(RHOMB), "rhomb")
        self.assertEqual(SS.shape_of(ROUND), "round")
        self.assertEqual(SS.shape_of(CROSS), "cross")
        self.assertEqual(SS.shape_of(BAND), "band")
        self.assertEqual(SS.shape_of(BIRD), "other")
        self.assertEqual(SS.shape_of([]), "other")

    def test_neighbors_rotation(self):
        rot = ["".join(r[i] for r in RHOMB) for i in range(len(RHOMB[0]))]   # тот же ромб, транспонирован
        nn = SS.neighbors([("a", RHOMB), ("b", rot), ("c", BAND), ("d", BIRD)], k=3)
        self.assertEqual(nn["a"][0][0], "b")
        self.assertTrue(all(0 <= s <= 1 for _, s in nn["a"]))
        self.assertNotIn("a", [i for i, _ in nn["a"]])


if __name__ == "__main__":
    unittest.main()
