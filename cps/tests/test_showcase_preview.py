import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cps.tools import build_public_from_showcase as bridge
from cps.showcase_preview import candidates


class TestShowcase(unittest.TestCase):
    def setUp(self):
        self.url = "https://commons.wikimedia.org/wiki/File:Example.jpg"
        self.row = dict(id="c", status="review", url=self.url, license="CC0")
        self.card = dict(rid="x", status="review", publish_mode="open_photo",
                         description=dict(az="Xalça", en="Carpet", ru="Ковёр"),
                         physical=dict(media=[dict(url=self.url, license="cc0",
                                                   publishable=True, kind="photo")]))

    def match(self, **changes):
        return candidates({"carpets": [dict(self.card, **changes)]}, [self.row], {"x"})

    def test_selected(self):
        self.assertEqual(self.match()["c"][1]["az"], "Xalça")
        self.assertFalse(candidates({"carpets": [self.card]}, [self.row], set()))

    def test_twins_and_published(self):
        self.assertFalse(self.match(publish_mode="open_twin"))
        self.assertFalse(self.match(status="published"))
        self.row["status"] = "published"
        self.assertFalse(self.match())

    def test_ambiguous_and_license(self):
        self.assertFalse(candidates({"carpets": [self.card]}, [self.row]*2, {"x"}))
        self.assertFalse(candidates({"carpets": [self.card]*2}, [self.row], {"x"}))
        self.row["license"] = "CC BY 4.0"
        self.assertFalse(self.match())
        self.assertFalse(bridge._normalize_open_license("false"))
        self.assertFalse(bridge._normalize_open_license("not public domain"))

    def test_language(self):
        self.assertFalse(self.match(description=dict(az="Ковёр", en="Carpet", ru="Ковёр")))
        self.assertFalse(self.match(description=dict(az="Xalça")))

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "sources.json"
            src.write_text(json.dumps([{"id":"src:first","source_type":"museum_catalog"},
                                       {"id":"src:crawler_wikimedia","source_type":"archive"}]))
            dest = root / "out.json"
            def run(url, title):
                rug = dict(id="x", url=url, title=title, license="CC0")
                (root / "x.json").write_text(json.dumps(rug))
                with patch.object(bridge.SP, "get_showcase_pool_view",
                                  return_value={"items":[self.card]}):
                    return bridge.build_showcase_public_bundle(
                        rugs_dir=root, sources_path=src, out_json=dest, out_md=root/"out.md")
            self.assertTrue(run(self.url, "Xalça")["ok"])
            old = dest.read_bytes()
            self.assertEqual(json.loads(old)["sources"][0]["id"], "src:crawler_wikimedia")
            bad = run("https://example.org/", "Ковёр")
            self.assertFalse(bad["ok"])
            self.assertEqual(len(bad["errors"]), 2)
            self.assertEqual(json.loads(Path(bad["out_json"]).read_text())["carpets"][0]["attributions"], [])
            self.assertEqual(dest.read_bytes(), old)
