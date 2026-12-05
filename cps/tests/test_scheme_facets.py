import json, os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import scheme_facets as F


def rows_from(m, ch="1"):
    return ["".join(ch if v else "." for v in r) for r in m]


def grid(n, fn):
    return [[fn(x, y) for x in range(n)] for y in range(n)]


class T(unittest.TestCase):
    def test_size_and_aspect(self):
        self.assertEqual([F.size_class(m, 3) for m in (8, 20, 33, 60, 120)], ["s1", "s2", "s3", "s4", "s5"])
        self.assertEqual(F.asp_class(30, 30), "sq"); self.assertEqual(F.asp_class(20, 40), "tall")
        self.assertEqual(F.asp_class(40, 20), "wide"); self.assertEqual(F.asp_class(100, 20), "band")

    def test_templates(self):
        n = 41; c = n // 2
        d = F.classify(rows_from(grid(n, lambda x, y: abs(x - c) + abs(y - c) <= c)))
        self.assertEqual((d["shape"], d["sym"]), ("diamond", "sym4"))
        d = F.classify(rows_from(grid(n, lambda x, y: (x - c) ** 2 + (y - c) ** 2 <= c * c)))
        self.assertEqual(d["shape"], "round")
        d = F.classify(rows_from(grid(n, lambda x, y: abs(x - c) <= 5 or abs(y - c) <= 5)))
        self.assertEqual(d["shape"], "cross")
        d = F.classify(["1" * 30] * 16)
        self.assertEqual(d["shape"], "rect"); self.assertEqual(d["asp"], "wide")

    def test_symmetry_kinds(self):
        n = 40
        rt = F.classify(rows_from(grid(n, lambda x, y: x <= y)))
        self.assertEqual(rt["sym"], "none")
        tri = F.classify(rows_from(grid(n, lambda x, y: abs(x - 20) <= y // 2)))
        self.assertEqual(tri["sym"], "symv")
        self.assertEqual(tri["shape"], "tri")

    def test_background_colour(self):
        # сплошной фон «0», фигура «1» — фигура берётся как «не фон»
        n = 31; c = 15
        rows = ["".join("1" if abs(x - c) + abs(y - c) <= c - 3 else "0" for x in range(n)) for y in range(n)]
        self.assertEqual(F.classify(rows)["shape"], "diamond")

    def test_fill(self):
        n = 40
        line = F.classify(rows_from(grid(n, lambda x, y: (x in (0, n - 1) or y in (0, n - 1)))))
        self.assertEqual(line["fill"], "open")
        self.assertEqual(F.classify(["1" * 20] * 20)["fill"], "solid")

    def test_empty_and_payload(self):
        self.assertIsNone(F.classify([]))
        p = F.payload({"a": F.classify(["1" * 10] * 10), "b": None})
        self.assertEqual(p["keys"], F.KEYS); self.assertEqual(list(p["fig"]), ["a"])
        self.assertTrue(all(sum(o["c"] for o in f["o"]) == 1 for f in p["facets"]))

    def test_real_bundle(self):
        p = os.path.join(F.__file__.rsplit("/", 1)[0], "pixel_schemes_bundle_v2.json")
        if not os.path.exists(p): self.skipTest("нет пакета схем")
        items = json.load(open(p, encoding="utf-8"))["items"][:150]
        res = [F.classify(x["rows"], x["w"], x["h"]) for x in items]
        self.assertTrue(all(res))
        shapes = {r["shape"] for r in res}
        self.assertGreaterEqual(len(shapes), 6, "силуэты почти не различаются")
        self.assertLess(sum(1 for r in res if r["shape"] == "jag") / len(res), 0.5, "одна категория проглотила всё")


if __name__ == "__main__":
    unittest.main()
