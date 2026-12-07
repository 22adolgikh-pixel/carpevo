import glob
import importlib.util
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CARPETSITE_DIR = REPO_ROOT / "cps" / "deploy" / "carpetsite"

try:
    import fastapi  # noqa: F401
    import itsdangerous  # noqa: F401
    import jinja2  # noqa: F401
    from fastapi.testclient import TestClient

    HAS_FULL_DEPS = True
except ImportError:
    HAS_FULL_DEPS = False


class TestCarpetsiteBuildAndTemplates(unittest.TestCase):
    def test_01_templates_have_no_unprefixed_root_urls(self):
        for p in sorted(glob.glob(str(CARPETSITE_DIR / "app" / "templates" / "*.html"))):
            txt = Path(p).read_text(encoding="utf-8")
            hits = re.findall(r'(?:href|src|action)=["\']/(?!/|{{P}})[^"\']*|url\(/[^)]*', txt)
            self.assertEqual(hits, [], f"Unprefixed root URLs in {p}: {hits}")

        base_txt = (CARPETSITE_DIR / "app" / "templates" / "base.html").read_text(encoding="utf-8")
        self.assertIn("Noto+Sans", base_txt)
        self.assertIn("Noto+Serif", base_txt)
        self.assertIn("<nav>", base_txt)
        self.assertIn("cwToggleTheme()", base_txt)
        concepts_txt = (CARPETSITE_DIR / "app" / "templates" / "concepts.html").read_text(encoding="utf-8")
        self.assertIn('<aside class="facets">', concepts_txt)
        css_txt = (CARPETSITE_DIR / "app" / "static" / "style.css").read_text(encoding="utf-8")
        self.assertIn("-apple-system", css_txt)
        self.assertIn("Georgia", css_txt)
        self.assertIn('data-theme="dark"', css_txt)
        self.assertIn("invert(1) hue-rotate(180deg)", css_txt)

    def test_02_build_db_from_repo_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            data_dir = td / "data"
            d_json = td / "d.json"
            s_json = td / "s.json"
            data_json = td / "DATA.json"

            subprocess.run(
                [
                    "sh",
                    "-c",
                    f'gunzip -c "{REPO_ROOT}/site/proto/inputs/site_data.json.gz" > "{d_json}" && '
                    f'gunzip -c "{REPO_ROOT}/site/proto/inputs/schemes_db_full.json.gz" > "{s_json}"',
                ],
                check=True,
            )
            subprocess.run(
                [sys.executable, str(CARPETSITE_DIR / "tools" / "dump_data.py"), str(d_json), str(s_json), str(data_json)],
                cwd=str(REPO_ROOT / "site" / "proto"),
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    str(CARPETSITE_DIR / "tools" / "build_db.py"),
                    str(data_json),
                    str(REPO_ROOT / "site" / "model" / "sources" / "museum_photos" / "thumbs"),
                    str(data_dir),
                ],
                check=True,
            )
            db_path = data_dir / "content.db"
            self.assertTrue(db_path.is_file())
            conn = sqlite3.connect(str(db_path))
            concepts_cnt = conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
            schemes_cnt = conn.execute("SELECT COUNT(*) FROM schemes").fetchone()[0]
            conn.close()
            self.assertGreaterEqual(concepts_cnt, 1000)
            self.assertGreaterEqual(schemes_cnt, 1100)


@unittest.skipUnless(HAS_FULL_DEPS, "jinja2 and itsdangerous required for full TestClient run")
class TestCarpetsiteWikiPrefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        td = Path(cls._tmp.name)
        cls.data_dir = td / "data"
        d_json = td / "d.json"
        s_json = td / "s.json"
        data_json = td / "DATA.json"

        subprocess.run(
            [
                "sh",
                "-c",
                f'gunzip -c "{REPO_ROOT}/site/proto/inputs/site_data.json.gz" > "{d_json}" && '
                f'gunzip -c "{REPO_ROOT}/site/proto/inputs/schemes_db_full.json.gz" > "{s_json}"',
            ],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(CARPETSITE_DIR / "tools" / "dump_data.py"), str(d_json), str(s_json), str(data_json)],
            cwd=str(REPO_ROOT / "site" / "proto"),
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(CARPETSITE_DIR / "tools" / "build_db.py"),
                str(data_json),
                str(REPO_ROOT / "site" / "model" / "sources" / "museum_photos" / "thumbs"),
                str(cls.data_dir),
            ],
            check=True,
        )

        cls._prev_env = {
            k: os.environ.get(k)
            for k in ("CARPET_DATA", "CARPET_PASSWORD", "CARPET_ROOT_PATH", "CARPET_AUTOSYNC_HOURS", "CARPET_COOKIE_SECURE")
        }
        os.environ["CARPET_DATA"] = str(cls.data_dir)
        os.environ["CARPET_PASSWORD"] = "testpass123"
        os.environ["CARPET_ROOT_PATH"] = "/wiki"
        os.environ["CARPET_AUTOSYNC_HOURS"] = "0"
        os.environ["CARPET_COOKIE_SECURE"] = "0"

        sys.path.insert(0, str(CARPETSITE_DIR))
        spec = importlib.util.spec_from_file_location("carpetsite_app_main", str(CARPETSITE_DIR / "app" / "main.py"))
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        mod.__package__ = "app"
        spec.loader.exec_module(mod)
        cls.app = mod.app
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls):
        for k, v in cls._prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        cls._tmp.cleanup()

    def test_01_health_and_auth_redirect_with_prefix(self):
        self.assertEqual(self.client.get("/healthz").text, "ok")
        r = self.client.get("/", follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        self.assertTrue(r.headers["location"].startswith("/wiki/login?next="))

        rl = self.client.get("/login")
        self.assertEqual(rl.status_code, 200)
        self.assertIn('href="/wiki/static/style.css"', rl.text)
        self.assertIn('action="/wiki/login"', rl.text)
        self.assertEqual(self.client.get("/static/style.css").status_code, 200)

    def test_02_login_pages_and_no_unprefixed_links(self):
        bad = self.client.post("/login", data={"password": "wrong", "next": "/wiki/concepts"}, follow_redirects=False)
        self.assertEqual(bad.status_code, 303)
        self.assertIn("/wiki/login?bad=1", bad.headers["location"])

        ok = self.client.post("/login", data={"password": "testpass123", "next": "/wiki/concepts"}, follow_redirects=False)
        self.assertEqual(ok.status_code, 303)
        self.assertEqual(ok.headers["location"], "/wiki/concepts")

        tok = ok.cookies.get("cw_session")
        self.assertTrue(tok)
        self.client.cookies.set("cw_session", tok)

        for route in ("/", "/concepts", "/concept/buta", "/schools", "/school/qarabag", "/schemes", "/photos", "/sources", "/books", "/review", "/notes", "/progress", "/search?q=buta"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route {route} failed")
            unprefixed = re.findall(r'(?:href|src|action)=["\']/(?!wiki(?:/|["\'])|/)[^"\']*', resp.text)
            self.assertEqual(unprefixed, [], f"Unprefixed URLs on {route}: {unprefixed}")

        note_resp = self.client.post("/concept/buta/note", data={"text": "Test note"}, follow_redirects=False)
        self.assertEqual(note_resp.status_code, 303)
        self.assertEqual(note_resp.headers["location"], "/wiki/concept/buta#notes")
        self.assertIn("Test note", self.client.get("/concept/buta").text)


if __name__ == "__main__":
    unittest.main()
