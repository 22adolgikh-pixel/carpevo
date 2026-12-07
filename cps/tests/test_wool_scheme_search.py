import time
import unittest
import numpy as np

from cps.wool_scheme_search import WoolSchemeSearcher


class TestWoolSchemeSearch(unittest.TestCase):
    def test_bank_loads_and_searches_fast_pure_numpy(self):
        searcher = WoolSchemeSearcher()
        self.assertTrue(searcher.available(), "wool_mlp_bank.npz must exist")
        self.assertTrue(searcher.load())
        self.assertEqual(searcher.bank.shape[0], 1183)
        self.assertEqual(searcher.bank.shape[2], 256)

        # Synthetic 768-dim DINOv3-S embedding (4 rotations)
        rng = np.random.default_rng(7)
        q768 = rng.normal(size=(4, 768)).astype(np.float32)
        q768 /= np.linalg.norm(q768, axis=-1, keepdims=True)

        proj = searcher.encode_photo(q768)
        self.assertEqual(proj.shape, (4, 256))
        norms = np.linalg.norm(proj, axis=-1)
        np.testing.assert_allclose(norms, np.ones(4, dtype=np.float32), atol=1e-5)

        t0 = time.time()
        res = searcher.search_from_emb(
            q768,
            aspect=1.2,
            est={"w": 24.0, "h": 20.0, "level": 1},
            zone="field",
            limit=10,
            dedup_family=True,
        )
        dt_ms = (time.time() - t0) * 1000.0
        self.assertEqual(len(res), 10)
        self.assertLess(dt_ms, 250.0)
        # Ensure strict B&W<->color family deduplication
        fams = [r["family_id"] for r in res]
        self.assertEqual(len(fams), len(set(fams)))
        # Ensure scores sorted descending
        scores = [r["score"] for r in res]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_suggest_for_shape_hint_and_elem_name_hook(self):
        from cps.wool_scheme_search import suggest_for_shape_hint

        class DummyEE:
            @staticmethod
            def available(role="match"):
                return True

            @staticmethod
            def small(img, role="match"):
                return img

            @staticmethod
            def emb_rot(img, box, role="match"):
                rng = np.random.default_rng(11)
                e = rng.normal(size=(8, 768)).astype(np.float32)
                e /= np.linalg.norm(e, axis=-1, keepdims=True)
                return e

        img = np.zeros((100, 120, 3), dtype=np.uint8)
        smeta = {"t50_f09": {"name": "Göl", "motif": "gol", "done": True}}
        out = suggest_for_shape_hint(img, [0.2, 0.2, 0.3, 0.3], smeta, limit=5, ee_mod=DummyEE)
        self.assertIsNotNone(out)
        self.assertEqual(len(out), 5)
        self.assertEqual(out[0]["engine"], "wool_mlp")

        # Verify elem_name.suggest integrates wool_scheme_search on 768-dim q8 (when cv2 is available)
        try:
            from cps import elem_name as EN
        except ImportError:
            EN = None
        if EN is not None:
            q8 = DummyEE.emb_rot(img, [0.2, 0.2, 0.3, 0.3])
            bank = {
                "U": [],
                "V8": np.zeros((0, 8, 768), dtype=np.float32),
                "S": [{"id": out[0]["id"], "lab": "gol", "img": "/out/x.png"}],
                "SV": np.zeros((1, 768), dtype=np.float32),
            }
            sug = EN.suggest(bank, q8=q8, k=3)
            self.assertEqual(len(sug), 1)
            self.assertEqual(sug[0][0], "gol")
            self.assertGreater(sug[0][1], 0.0)


if __name__ == "__main__":
    unittest.main()
