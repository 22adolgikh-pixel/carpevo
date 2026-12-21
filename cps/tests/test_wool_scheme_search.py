import time
import unittest
import numpy as np

from cps.wool_scheme_search import (
    DEFAULT_BANK_PATH,
    MotifNamesBank,
    WoolSchemeSearcher,
    pool_query_embeddings,
)


class TestWoolSchemeSearch(unittest.TestCase):
    def test_bank_loads_and_searches_fast_pure_numpy(self):
        # Default searcher resolves to scheme_bridge_t108.npz (1293, 8, 384)
        default_searcher = WoolSchemeSearcher()
        self.assertTrue(default_searcher.available(), "scheme bank must exist")
        self.assertTrue(default_searcher.load())
        self.assertEqual(default_searcher.bank.shape, (1293, 8, 384))
        self.assertEqual(default_searcher.engine_name, "scheme_bridge_t108")

        rng = np.random.default_rng(7)
        q384 = rng.normal(size=(4, 384)).astype(np.float32)
        q384 /= np.linalg.norm(q384, axis=-1, keepdims=True)
        res_t108 = default_searcher.search_from_emb(q384, aspect=1.2, zone="field", limit=5)
        self.assertEqual(len(res_t108), 5)
        self.assertEqual(res_t108[0]["engine"], "scheme_bridge_t108")

        # Explicit wool_mlp_bank.npz (1183, 6, 256) with 768-d ResidualProjector
        searcher = WoolSchemeSearcher(bank_path=DEFAULT_BANK_PATH)
        self.assertTrue(searcher.available(), "wool_mlp_bank.npz must exist")
        self.assertTrue(searcher.load())
        self.assertEqual(searcher.bank.shape, (1183, 6, 256))
        self.assertEqual(searcher.engine_name, "wool_mlp")

        # Synthetic 768-dim DINOv3-S embedding (4 rotations)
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

    def test_multi_repeat_pooling_and_motif_centering(self):
        rng = np.random.default_rng(19)
        a = rng.normal(size=(4, 384)).astype(np.float32)
        b = rng.normal(size=(4, 384)).astype(np.float32)
        pooled = pool_query_embeddings([a, b])
        self.assertEqual(pooled.shape, (4, 384))
        np.testing.assert_allclose(np.linalg.norm(pooled, axis=-1), np.ones(4, dtype=np.float32), atol=1e-5)

        searcher = WoolSchemeSearcher()
        self.assertTrue(searcher.load())
        res_mr = searcher.search_from_emb(a, extra_embs=[b], limit=5)
        self.assertEqual(len(res_mr), 5)

        mb = MotifNamesBank()
        if mb.available():
            self.assertTrue(mb.load())
            self.assertIsNotNone(mb.bank_mean)
            q1 = mb.embs[0]
            q2 = mb.embs[1] if len(mb.embs) > 1 else mb.embs[0]
            preds = mb.predict_from_emb(q1, extra_embs=[q2], center=True, limit=3)
            self.assertGreaterEqual(len(preds), 1)
            self.assertEqual(preds[0]["engine"], "motif_names_t109")

    def test_zone_weight_defaults_off_and_respects_opt_in(self):
        searcher = WoolSchemeSearcher(bank_path=DEFAULT_BANK_PATH)
        self.assertTrue(searcher.load())
        # Use a bank vector from an elongated field motif mislabeled as border (e.g. t104_f04)
        idx = searcher.ids.index("t104_f04")
        self.assertEqual(searcher.zones[idx], "border")
        # Build a synthetic query close to t104_f04 in bank space by using random 768-d
        # and verifying zone_weight=0.0 matches zone=None while zone_weight=1.0 applies penalty
        rng = np.random.default_rng(29)
        q768 = rng.normal(size=(2, 768)).astype(np.float32)
        q768 /= np.linalg.norm(q768, axis=-1, keepdims=True)
        res_none = {r["id"]: r["score"] for r in searcher.search_from_emb(q768, zone=None, limit=1183, dedup_family=False)}
        res_def = {r["id"]: r["score"] for r in searcher.search_from_emb(q768, zone="field", limit=1183, dedup_family=False)}
        res_full = {r["id"]: r["score"] for r in searcher.search_from_emb(q768, zone="field", zone_weight=1.0, limit=1183, dedup_family=False)}
        self.assertAlmostEqual(res_def["t104_f04"], res_none["t104_f04"], places=4)
        self.assertLess(res_full["t104_f04"], res_none["t104_f04"] * 0.6)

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
