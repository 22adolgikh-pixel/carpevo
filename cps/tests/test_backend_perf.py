import json
import os
import sys
import tempfile
import types
import unittest

CPS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CPS_DIR not in sys.path:
    sys.path.insert(0, CPS_DIR)

# Allow importing cloud.py even in minimal environments without fastapi installed.
# T-026: the stub is used only if the real fastapi is missing, and is removed
# right after importing cloud, so other tests (test_public_pages) see the real module.
try:
    import fastapi  # noqa: F401
    import cloud  # noqa: E402
except ImportError:
    _saved = {k: sys.modules.get(k) for k in ("fastapi", "fastapi.responses")}
    fastapi_stub = types.ModuleType("fastapi")
    fastapi_stub.Request = object
    responses_stub = types.ModuleType("fastapi.responses")
    responses_stub.HTMLResponse = object
    responses_stub.JSONResponse = object
    sys.modules["fastapi"] = fastapi_stub
    sys.modules["fastapi.responses"] = responses_stub
    try:
        import cloud  # noqa: E402
    finally:
        for _k, _v in _saved.items():
            if _v is None:
                sys.modules.pop(_k, None)
            else:
                sys.modules[_k] = _v
import auto_decisions  # noqa: E402


class TestAutoDecisions(unittest.TestCase):
    def test_corner_auto_ok_threshold(self):
        self.assertTrue(auto_decisions.corner_auto_ok({"smax": 0.0019}))
        self.assertTrue(auto_decisions.corner_auto_ok({"smax": 0.0020}))
        self.assertFalse(auto_decisions.corner_auto_ok({"smax": 0.0021}))
        self.assertFalse(auto_decisions.corner_auto_ok(None))
        self.assertFalse(auto_decisions.corner_auto_ok({}))

    def test_prepend_field_cand_with_and_without_field_net(self):
        fake_img = types.SimpleNamespace(shape=(200, 100, 3))
        heur = [{"depth": 15, "p": 0.8}, {"depth": 20, "p": 0.6}]

        # Fallback when field_net is unavailable
        stub_off = types.ModuleType("field_net")
        stub_off.available = lambda: False
        sys.modules["field_net"] = stub_off
        try:
            self.assertEqual(auto_decisions.prepend_field_cand(fake_img, heur), heur)

            # Prepends cand0 when field_net predicts a border
            stub_on = types.ModuleType("field_net")
            stub_on.available = lambda: True
            stub_on.predict = lambda img, tta=True, n_pts=48: {
                "has_border": True,
                "prob": 0.94,
                "smax_pct": 0.85,
                "src": "field_net_v1",
                "curves": {
                    "top": [10.0] * n_pts,
                    "bot": [10.0] * n_pts,
                    "left": [10.0] * n_pts,
                    "right": [10.0] * n_pts,
                },
            }
            sys.modules["field_net"] = stub_on
            res = auto_decisions.prepend_field_cand(fake_img, heur, max_total=3)
            self.assertEqual(len(res), 3)
            self.assertEqual(res[0]["src"], "field_net_v1")
            self.assertEqual(res[0]["depth"], 10)
            self.assertEqual(res[1:], heur)
        finally:
            sys.modules.pop("field_net", None)

    def test_export_human_decisions(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "r1.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "id": "r1",
                    "quad": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
                    "quad_src": "hand",
                    "updated": 100,
                    "layout": {"field": {"src": "hand", "t": 200, "curves": {"top": [10]}}},
                    "marks": [{"status": "confirmed"}, {"status": "proposed"}, {"status": "rejected"}],
                }, f)
            out = auto_decisions.export_human_decisions(d)
            self.assertEqual(out["scanned"], 1)
            self.assertEqual(len(out["field_hand"]), 1)
            self.assertEqual(len(out["quad_human"]), 1)
            self.assertEqual(out["marks_verified"], 2)


class TestCloudCachingAndRateLimit(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_data = cloud.DATA
        self._orig_users = cloud.USERS
        self._orig_secret = cloud.SECRET
        cloud.DATA = self._tmp.name
        cloud.USERS = os.path.join(self._tmp.name, "users.json")
        cloud.SECRET = os.path.join(self._tmp.name, "auth_secret")
        with cloud._cache_lock:
            cloud._users_cache["sig"] = None
            cloud._users_cache["data"] = {}
            cloud._secret_cache["val"] = None
        cloud._fails.clear()

    def tearDown(self):
        cloud.DATA = self._orig_data
        cloud.USERS = self._orig_users
        cloud.SECRET = self._orig_secret
        with cloud._cache_lock:
            cloud._users_cache["sig"] = None
            cloud._users_cache["data"] = {}
            cloud._secret_cache["val"] = None
        cloud._fails.clear()
        self._tmp.cleanup()

    def test_users_cache_returns_isolated_copies_and_invalidates_on_save(self):
        cloud._save({"alice": {"role": "admin", "last_seen": 0}})
        u1 = cloud._load()
        self.assertEqual(u1["alice"]["role"], "admin")
        # Mutating returned copy must not corrupt cached record
        u1["alice"]["role"] = "viewer"
        u2 = cloud._load()
        self.assertEqual(u2["alice"]["role"], "admin")

        # Updating on disk invalidates cache on next _load()
        cloud._save({"alice": {"role": "editor", "last_seen": 123}})
        u3 = cloud._load()
        self.assertEqual(u3["alice"]["role"], "editor")

    def test_secret_cached_in_memory(self):
        s1 = cloud._secret()
        self.assertTrue(len(s1) >= 32)
        os.remove(cloud.SECRET)
        # Cached secret remains available without re-reading disk
        s2 = cloud._secret()
        self.assertEqual(s1, s2)

    def test_rate_ok_prunes_expired_ips(self):
        cloud._fails["1.2.3.4"] = [1.0, 2.0]  # expired
        cloud._fails["5.6.7.8"] = [1e12]      # future/fresh
        self.assertTrue(cloud._rate_ok("1.2.3.4"))
        self.assertNotIn("1.2.3.4", cloud._fails)
        self.assertIn("5.6.7.8", cloud._fails)


if __name__ == "__main__":
    unittest.main()
