"""T-039 п.3/п.5: форма схемы по матрице и соседи «≈ похожие»."""
import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tempfile
import numpy as np
import scheme_shape as SS
import scheme_dino as SD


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

    def test_blend_with_dino(self):
        rot = ["".join(r[i] for r in RHOMB) for i in range(len(RHOMB[0]))]
        items = [("a", RHOMB), ("b", rot), ("c", BAND), ("d", BIRD), ("e", ROUND)]
        e1, e2 = np.eye(8, dtype=np.float32)[0], np.eye(8, dtype=np.float32)[1]
        dino = {"a": e1, "c": e1, "b": e2, "d": e2, "e": e2}          # отпечатки говорят: a похожа на c, а силуэт — на b
        base = SS.neighbors(items, k=4)
        self.assertEqual(base["a"][0][0], "b")
        mix = SS.neighbors(items, k=4, dino=dino, w=0.9)
        self.assertEqual(mix["a"][0][0], "c")
        self.assertTrue(all(0 <= s <= 1 for _, s in mix["a"]))
        s = [x for _, x in mix["a"]]; self.assertEqual(s, sorted(s, reverse=True))   # «%» убывают вместе с местом
        self.assertNotIn("a", [i for i, _ in mix["a"]])

    def test_blend_fallback(self):
        rot = ["".join(r[i] for r in RHOMB) for i in range(len(RHOMB[0]))]
        items = [("a", RHOMB), ("b", rot), ("c", BAND), ("d", BIRD)]
        self.assertEqual(SS.neighbors(items, k=3, dino={}), SS.neighbors(items, k=3))           # пусто — чистый силуэт
        self.assertEqual(SS.neighbors(items, k=3, dino={"a": np.ones(4, np.float32)}), SS.neighbors(items, k=3))   # одного отпечатка мало
        part = SS.neighbors(items, k=3, dino={"a": np.eye(4, dtype=np.float32)[0], "c": np.eye(4, dtype=np.float32)[0]}, w=0.5)
        self.assertEqual(set(part), {"a", "b", "c", "d"})                  # схемы без отпечатка остаются в выдаче

    def test_scheme_dino_cache(self):
        pal = ["#ffffff", "#1a1a1a", "#b8b8b8"]
        im = SD.render(RHOMB, pal); self.assertEqual(im.shape, (224, 224, 3))
        self.assertIsNone(SD.render([], pal))
        calls = []
        def emb(ims):
            calls.append(len(ims)); return np.stack([np.r_[float(im[:, :, 0].mean()), np.ones(SD.DIM - 1)] for im in ims])
        with tempfile.TemporaryDirectory() as d:
            items = [("a", RHOMB, pal), ("b", ROUND, pal), ("c", BIRD, pal)]
            v, n, e = SD.update(d, items, emb, chunk=2)
            self.assertEqual((len(v), n, e), (3, 3, 0)); self.assertEqual(calls, [2, 1])
            self.assertAlmostEqual(float(np.linalg.norm(v["a"])), 1.0, places=3)
            v2, n2, _ = SD.update(d, items, emb); self.assertEqual(n2, 0); self.assertEqual(calls, [2, 1])   # ничего не менялось — сеть не вызывается
            v3, n3, _ = SD.update(d, [("a", RHOMB, pal), ("b", SQUARE, pal)], emb); self.assertEqual(n3, 1)    # b изменилась, c исчезла
            self.assertEqual(sorted(v3), ["a", "b"]); self.assertEqual(sorted(SD.load(d)[0]), ["a", "b"])
            v4, n4, _ = SD.update(d, [("x", RHOMB, pal), ("y", ROUND, pal), ("z", SQUARE, pal)], emb, limit=2); self.assertEqual(n4, 2)


if __name__ == "__main__":
    unittest.main()
