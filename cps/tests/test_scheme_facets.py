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

    def test_symmetry_of_templates(self):
        n = 41; c = n // 2
        d = F.classify(rows_from(grid(n, lambda x, y: abs(x - c) + abs(y - c) <= c)))
        self.assertEqual(d["sym"], "sym4")
        d = F.classify(rows_from(grid(n, lambda x, y: abs(x - c) <= 5 or abs(y - c) <= 5)))
        self.assertEqual(d["sym"], "sym4")
        d = F.classify(["1" * 30] * 16)
        self.assertEqual(d["asp"], "wide"); self.assertEqual(d["fill"], "solid")

    def test_symmetry_kinds(self):
        n = 40
        rt = F.classify(rows_from(grid(n, lambda x, y: x <= y)))
        self.assertEqual(rt["sym"], "none")
        tri = F.classify(rows_from(grid(n, lambda x, y: abs(x - 20) <= y // 2)))
        self.assertEqual(tri["sym"], "symv")

    def test_background_colour(self):
        # сплошной фон «0», фигура «1» — фигура берётся как «не фон», симметрия считается по ней
        n = 31; c = 15
        rows = ["".join("1" if abs(x - c) + abs(y - c) <= c - 3 else "0" for x in range(n)) for y in range(n)]
        self.assertEqual(F.classify(rows)["sym"], "sym4")

    def test_fill(self):
        n = 40
        line = F.classify(rows_from(grid(n, lambda x, y: (x in (0, n - 1) or y in (0, n - 1)))))
        self.assertEqual(line["fill"], "open")
        self.assertEqual(F.classify(["1" * 20] * 20)["fill"], "solid")

    def test_complexity_parts(self):
        self.assertEqual(F.classify(["1" * 10] * 10)["cx"], "cx1")                      # одно пятно
        dots = ["".join("1" if (x % 3 == 0 and y % 3 == 0) else "." for x in range(60)) for y in range(60)]
        d = F.classify([r.replace("1", "11")[:60] for r in dots])
        self.assertEqual(d["cx"], "cx3")                                                # сотни отдельных пятен
        big = F.classify(["1" * 90] * 90); small = F.classify(["1" * 9] * 9)
        self.assertEqual(big["cx"], small["cx"], "сложность не должна зависеть от масштаба")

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
        for k in ("sym", "fill", "asp", "size"):
            self.assertGreaterEqual(len({r[k] for r in res}), 3, k + " почти не различает схемы")
        self.assertLess(sum(1 for r in res if r["sym"] == "none") / len(res), 0.7)


if __name__ == "__main__":
    unittest.main()
