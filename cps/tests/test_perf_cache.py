"""Unit tests for Wave 6 T-133: Studio & /m end-to-end caching and prefetch."""
from __future__ import annotations

import builtins
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

CPS_DIR = Path(__file__).resolve().parents[1]
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))


def _make_perf_app(td: str):
    os.environ["CPS_NO_SCHED"] = "1"
    data_dir = Path(td) / "data"
    work_dir = Path(td) / "work"
    rugs_dir = data_dir / "rugs"
    img_dir = data_dir / "rug_img"
    rect_dir = data_dir / "rug_rect"
    out_dir = data_dir / "out"
    for p in (data_dir, work_dir, rugs_dir, img_dir, rect_dir, out_dir):
        p.mkdir(parents=True, exist_ok=True)

    im = Image.new("RGB", (200, 260), (140, 40, 35))
    im.save(img_dir / "rug_p1.jpg", format="JPEG")

    (rugs_dir / "rug_p1.json").write_text(json.dumps({
        "id": "rug_p1",
        "title": "Perf Test Rug",
        "w": 200,
        "h": 260,
        "updated": 1000,
        "auto": {"frame": "whole", "conf": 0.9},
        "layout": {
            "quad": [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]],
            "quad_status": "confirmed",
        },
        "marks": [
            {
                "id": "m1",
                "box": [0.2, 0.2, 0.2, 0.2],
                "zone": "field",
                "status": "confirmed",
                "group": "g1",
            }
        ],
    }), encoding="utf-8")

    import rugs
    app = FastAPI()
    with mock.patch.object(rugs.threading, "Thread"):
        rugs.install(app, str(data_dir), str(work_dir))
    return app, data_dir, rugs_dir, rect_dir


class TestPerfCache(unittest.TestCase):
    def test_load_mtime_cache_isolation_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _, rugs_dir, _ = _make_perf_app(td)
            internals = app.state._rugs_internals
            load = internals["load"]
            save = internals["save"]
            internals["rug_cache"].clear()
            target_path = os.path.realpath(rugs_dir / "rug_p1.json")

            real_open = builtins.open
            open_calls = []

            def counting_open(file, *args, **kwargs):
                if isinstance(file, (str, os.PathLike)) and os.path.realpath(os.fspath(file)) == target_path:
                    open_calls.append(file)
                return real_open(file, *args, **kwargs)

            with mock.patch("builtins.open", side_effect=counting_open):
                r1 = load("rug_p1")
                self.assertIsNotNone(r1)
                self.assertEqual(len(open_calls), 1)

                # Cache hit should not open the file again
                r2 = load("rug_p1")
                self.assertEqual(len(open_calls), 1)
                self.assertEqual(r2["title"], "Perf Test Rug")

                # Mutating returned dict must NOT corrupt cached copy
                r2["title"] = "MUTATED_IN_CALLER"
                r2["marks"].append({"id": "fake"})
                r3 = load("rug_p1")
                self.assertEqual(len(open_calls), 1)
                self.assertEqual(r3["title"], "Perf Test Rug")
                self.assertEqual(len(r3["marks"]), 1)

            # save(r) updates/invalidates cache safely
            r3["title"] = "Saved Title"
            save(r3)
            with mock.patch("builtins.open", side_effect=counting_open):
                open_calls.clear()
                r4 = load("rug_p1")
                self.assertEqual(r4["title"], "Saved Title")
                self.assertEqual(len(open_calls), 0)

            # External modification on disk (different size/mtime) invalidates cache
            new_doc = json.loads((rugs_dir / "rug_p1.json").read_text(encoding="utf-8"))
            new_doc["title"] = "External Disk Update With Extra Length"
            (rugs_dir / "rug_p1.json").write_text(json.dumps(new_doc), encoding="utf-8")
            st = os.stat(target_path)
            os.utime(target_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))

            with mock.patch("builtins.open", side_effect=counting_open):
                open_calls.clear()
                r5 = load("rug_p1")
                self.assertEqual(len(open_calls), 1)
                self.assertEqual(r5["title"], "External Disk Update With Extra Length")

            # Deleting rug via API clears cache and returns None
            client = TestClient(app)
            dres = client.delete("/api/rugs/rug_p1")
            self.assertEqual(dres.status_code, 200)
            self.assertIsNone(load("rug_p1"))

    def test_micro_jsonl_incremental_tail_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, data_dir, _, _ = _make_perf_app(td)
            internals = app.state._rugs_internals
            mcounts = internals["mcounts"]
            mstats = internals["mstats"]
            fra_done = internals["fra_done"]
            micro_path = data_dir / "micro.jsonl"
            now_ts = int(time.time())

            # Empty / missing file
            self.assertEqual(mcounts()["n"], {})
            self.assertEqual(mstats("alice")["total"], 0)
            self.assertEqual(fra_done(), {})

            line1 = json.dumps({"t": now_ts, "u": "alice", "type": "frame", "rid": "rug_p1", "a": "whole", "aud": 1}) + "\n"
            line2 = json.dumps({"t": now_ts, "u": "alice", "type": "quad", "rid": "rug_p1", "a": "ok", "ctl": True}) + "\n"
            micro_path.write_text(line1 + line2, encoding="utf-8")

            c1 = mcounts()
            self.assertEqual(c1["n"].get("frame"), 1)
            self.assertNotIn("quad", c1["n"])  # ctl entries are excluded from _mcounts
            s1 = mstats("alice")
            self.assertEqual(s1["total"], 2)
            self.assertEqual(s1["today"], 2)
            self.assertEqual(s1["ctl"], 1)
            self.assertEqual(s1["acc"], 100)
            self.assertIn(("alice", "rug_p1"), fra_done())

            # Unchanged file must not even be opened
            real_open = builtins.open
            target_micro = os.path.realpath(micro_path)
            micro_reads = []

            def spy_open(file, *args, **kwargs):
                fh = real_open(file, *args, **kwargs)
                if isinstance(file, (str, os.PathLike)) and os.path.realpath(os.fspath(file)) == target_micro:
                    seeks = []
                    orig_seek = fh.seek

                    def rec_seek(pos, whence=0):
                        seeks.append(pos)
                        return orig_seek(pos, whence)

                    fh.seek = rec_seek
                    micro_reads.append(seeks)
                return fh

            with mock.patch("builtins.open", side_effect=spy_open):
                _ = mcounts()
                _ = mstats("alice")
                _ = fra_done()
                self.assertEqual(len(micro_reads), 0)

            # Append 1 new line -> must seek to previous byte offset, not re-parse from 0
            expected_off = len((line1 + line2).encode("utf-8"))
            line3 = json.dumps({"t": now_ts, "u": "bob", "type": "marks", "rid": "rug_p1", "a": "done"}) + "\n"
            with micro_path.open("a", encoding="utf-8") as f:
                f.write(line3)

            with mock.patch("builtins.open", side_effect=spy_open):
                c2 = mcounts()
                self.assertEqual(c2["n"].get("frame"), 1)
                self.assertEqual(c2["n"].get("marks"), 1)
                self.assertEqual(len(micro_reads), 1)
                self.assertIn(expected_off, micro_reads[0])

            self.assertEqual(mstats("bob")["total"], 1)
            self.assertEqual(mstats("alice")["total"], 2)

            # Truncation -> resets and parses from byte 0
            micro_path.write_text(line3, encoding="utf-8")
            c3 = mcounts()
            self.assertEqual(c3["n"], {"marks": 1})
            self.assertEqual(mstats("alice")["total"], 0)
            self.assertEqual(mstats("bob")["total"], 1)
            self.assertEqual(fra_done(), {})

            # In-place rewrite with LARGER different content -> head/tail check detects rewrite
            rewritten = (
                json.dumps({"t": now_ts, "u": "carol", "type": "sch", "rid": "rug_p1", "a": "baku"}) + "\n"
                + json.dumps({"t": now_ts, "u": "carol", "type": "sch", "rid": "rug_p2", "a": "shirvan"}) + "\n"
                + json.dumps({"t": now_ts, "u": "carol", "type": "sch", "rid": "rug_p3", "a": "guba"}) + "\n"
            )
            micro_path.write_text(rewritten, encoding="utf-8")
            c4 = mcounts()
            self.assertEqual(c4["n"], {"sch": 3})
            self.assertEqual(mstats("bob")["total"], 0)
            self.assertEqual(mstats("carol")["total"], 3)

    def test_image_cache_headers_etag_and_304(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _, _, rect_dir = _make_perf_app(td)
            client = TestClient(app)

            # /rugrect/{rid}.jpg
            r1 = client.get("/rugrect/rug_p1.jpg?t=100")
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.headers.get("cache-control"), "public, max-age=3600")
            etag1 = r1.headers.get("etag")
            self.assertTrue(etag1)

            r1_304 = client.get("/rugrect/rug_p1.jpg?t=100", headers={"If-None-Match": etag1})
            self.assertEqual(r1_304.status_code, 304)
            self.assertEqual(r1_304.headers.get("cache-control"), "public, max-age=3600")
            self.assertEqual(r1_304.headers.get("etag"), etag1)

            # Different ?t= produces a different ETag
            r2 = client.get("/rugrect/rug_p1.jpg?t=200")
            self.assertEqual(r2.status_code, 200)
            self.assertNotEqual(r2.headers.get("etag"), etag1)

            # Changing file mtime changes ETag
            rect_file = rect_dir / "rug_p1.jpg"
            st = os.stat(rect_file)
            os.utime(rect_file, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
            r3 = client.get("/rugrect/rug_p1.jpg?t=100")
            self.assertEqual(r3.status_code, 200)
            self.assertNotEqual(r3.headers.get("etag"), etag1)

            # /rugthumb/{rid}.jpg (rectified branch & raw=1 branch)
            t1 = client.get("/rugthumb/rug_p1.jpg?t=100")
            self.assertEqual(t1.status_code, 200)
            self.assertEqual(t1.headers.get("cache-control"), "public, max-age=3600")
            tetag1 = t1.headers.get("etag")
            self.assertTrue(tetag1)

            t1_304 = client.get("/rugthumb/rug_p1.jpg?t=100", headers={"If-None-Match": tetag1})
            self.assertEqual(t1_304.status_code, 304)

            t2 = client.get("/rugthumb/rug_p1.jpg?t=200")
            self.assertEqual(t2.status_code, 200)
            self.assertNotEqual(t2.headers.get("etag"), tetag1)

            traw = client.get("/rugthumb/rug_p1.jpg?raw=1&t=100")
            self.assertEqual(traw.status_code, 200)
            self.assertEqual(traw.headers.get("cache-control"), "public, max-age=3600")
            self.assertNotEqual(traw.headers.get("etag"), tetag1)

    def test_mission_ttl_cache_and_answer_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _, _, _ = _make_perf_app(td)
            client = TestClient(app)
            internals = app.state._rugs_internals

            from cps import latif_next_actions as LNA
            build_calls = 0
            orig_build = LNA.build_next_actions

            def spy_build(*args, **kwargs):
                nonlocal build_calls
                build_calls += 1
                return orig_build(*args, **kwargs)

            with mock.patch.object(LNA, "build_next_actions", side_effect=spy_build):
                m1 = client.get("/api/micro/mission?rect_only=1")
                self.assertEqual(m1.status_code, 200)
                self.assertEqual(build_calls, 1)

                # Second call within TTL hits cache
                m2 = client.get("/api/micro/mission?rect_only=1")
                self.assertEqual(m2.status_code, 200)
                self.assertEqual(build_calls, 1)
                self.assertEqual(m2.json()["me"]["total"], 0)

                # Different rect_only parameter misses cache
                m_all = client.get("/api/micro/mission?rect_only=0")
                self.assertEqual(m_all.status_code, 200)
                self.assertEqual(build_calls, 2)

                # /api/micro/answer invalidates mission cache
                ans = client.post("/api/micro/answer", json={
                    "type": "frame",
                    "rid": "rug_p1",
                    "a": "whole",
                })
                self.assertEqual(ans.status_code, 200)
                self.assertEqual(len(internals["mission_cache"]), 0)

                m3 = client.get("/api/micro/mission?rect_only=1")
                self.assertEqual(m3.status_code, 200)
                self.assertEqual(build_calls, 3)
                self.assertEqual(m3.json()["me"]["total"], 1)

                # TTL expiration triggers recompute
                entry = next(iter(internals["mission_cache"].values()))
                entry["t"] -= 60.0
                m4 = client.get("/api/micro/mission?rect_only=1")
                self.assertEqual(m4.status_code, 200)
                self.assertEqual(build_calls, 4)

    def test_frontend_prefetch_hooks_present(self) -> None:
        idx_html = (CPS_DIR / "index.html").read_text(encoding="utf-8")
        m_html = (CPS_DIR / "m.html").read_text(encoding="utf-8")
        self.assertIn("function rugPrefetchNext(", idx_html)
        self.assertIn("rugPrefetchNext(r.id)", idx_html)
        self.assertIn("function prefetchNextCards()", m_html)
        self.assertIn("prefetchNextCards", m_html)

    def test_rug_thumb_direct_warp_without_full_rect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, data_dir, rugs_dir, rect_dir = _make_perf_app(td)
            # Use a perspective quad so rectified thumb differs visibly from raw thumb
            im = Image.new("RGB", (240, 320), (30, 30, 30))
            for y in range(40, 280):
                for x in range(30, 210):
                    im.putpixel((x, y), (180, 50, 40) if (x + y) % 20 < 10 else (230, 210, 170))
            im.save(data_dir / "rug_img" / "rug_p1.jpg", format="JPEG")
            card = json.loads((rugs_dir / "rug_p1.json").read_text(encoding="utf-8"))
            card["layout"] = {
                "quad": [[0.10, 0.08], [0.92, 0.14], [0.88, 0.92], [0.08, 0.86]],
                "quad_status": "confirmed",
            }
            (rugs_dir / "rug_p1.json").write_text(json.dumps(card), encoding="utf-8")
            self.assertFalse((rect_dir / "rug_p1.jpg").exists())

            client = TestClient(app)
            r_rect_th = client.get("/rugthumb/rug_p1.jpg")
            r_raw_th = client.get("/rugthumb/rug_p1.jpg?raw=1")
            self.assertEqual(r_rect_th.status_code, 200)
            self.assertEqual(r_raw_th.status_code, 200)
            self.assertFalse((rect_dir / "rug_p1.jpg").exists())
            self.assertTrue((data_dir / "rug_thumbs" / "rug_p1.r.jpg").exists())
            self.assertNotEqual(r_rect_th.content, r_raw_th.content)

    def test_health_endpoints_are_async(self) -> None:
        import inspect
        import health
        with tempfile.TemporaryDirectory() as td:
            app = FastAPI()
            with mock.patch.object(health.threading, "Thread"):
                health.install(app, td)
            by_path = {r.path: r.endpoint for r in app.routes if hasattr(r, "path") and hasattr(r, "endpoint")}
            self.assertTrue(inspect.iscoroutinefunction(by_path["/api/health"]))
            self.assertTrue(inspect.iscoroutinefunction(by_path["/api/open/health_log"]))

    def test_showcase_pool_ttl_cache_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            work_dir = Path(td) / "work"
            rugs_dir = data_dir / "rugs"
            for p in (data_dir, work_dir, rugs_dir):
                p.mkdir(parents=True, exist_ok=True)
            (rugs_dir / "rug_s1.json").write_text(json.dumps({
                "id": "rug_s1",
                "title": "Showcase Cache Test",
                "school": "guba",
                "w": 1200,
                "h": 1600,
                "frame": "whole",
                "layout": {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "quad_status": "confirmed"},
            }), encoding="utf-8")
            import studio_extensions as SE
            import showcase_pool as SHP
            app = FastAPI()
            SE.install_extensions(app, str(data_dir), str(work_dir))
            client = TestClient(app)

            calls = 0
            orig_view = SHP.get_showcase_pool_view

            def spy_view(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig_view(*args, **kwargs)

            with mock.patch.object(SHP, "get_showcase_pool_view", side_effect=spy_view):
                r1 = client.get("/api/showcase/pool")
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(calls, 1)

                r2 = client.get("/api/showcase/pool")
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(calls, 1)

                r_g = client.get("/api/showcase/pool?school=guba")
                self.assertEqual(r_g.status_code, 200)
                self.assertEqual(calls, 2)

                post = client.post("/api/showcase/pool", json={"action": "add", "rid": "rug_s1"})
                self.assertEqual(post.status_code, 200)
                calls_after_post = calls

                r3 = client.get("/api/showcase/pool")
                self.assertEqual(r3.status_code, 200)
                self.assertEqual(calls, calls_after_post + 1)
                self.assertEqual(r3.json()["total"], 1)


if __name__ == "__main__":
    unittest.main()
