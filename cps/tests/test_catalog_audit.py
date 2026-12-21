import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from cps.carpetpedia_db import CarpetpediaDB
from cps.provenance_check import catalog_source, check_bundle, media_license
from cps.showcase_pool import _public_publish_mode, find_open_twin_ids
from cps.tools.element_index import build, search


class CatalogTests(unittest.TestCase):
    def test_credit_and_missing_twin(self):
        self.assertEqual(media_license("CC BY-SA 3.0 · Author"), "cc by-sa 3.0")
        for bad in ["CC BY-NC 4.0", "not public domain", "CC0 · closed", ""]:
            self.assertFalse(media_license(bad))
        self.assertFalse(_public_publish_mode({"id":"met_2","license":"closed"}, True)[0])
        self.assertFalse(find_open_twin_ids({"same_ok":{"met_1":True}}))

    def test_source_validation(self):
        url = "https://commons.wikimedia.org/wiki/File:X.jpg"
        self.assertEqual(catalog_source(url), "src:crawler_wikimedia")
        self.assertFalse(catalog_source("https://commons.wikimedia.org/"))
        card = {"id":"a", "title":{"az":"Ковёр"}, "attributions":[
            {"source_id":"src:ahm_kovry", "page_or_inv":url}]}
        errors = check_bundle({"entity_type":"showcase_export", "carpets":[card],
                               "sources":[{"id":"src:ahm_kovry"}]})
        self.assertEqual(len(errors), 2)

    def test_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = CarpetpediaDB(Path(tmp)/"test.sqlite")
            db.bootstrap_from_repo()
            with db.connect() as conn:
                row = conn.execute("SELECT id,url FROM carpets WHERE url LIKE 'https://commons.wikimedia.org/wiki/File:%' AND status='review' LIMIT 1").fetchone()
                self.assertIsNotNone(row)
                attrs = [{"source_id":"src:wikimedia_commons","source_url":row["url"],"status":s}
                         for s in ("hypothesis","verified")]
                conn.execute("UPDATE carpets SET attrs_json=? WHERE id=?", (json.dumps(attrs),row["id"]))
            self.assertGreaterEqual(db.repair_catalog_refs(), 1)
            self.assertEqual(db.repair_catalog_refs(), 0)
            result = json.loads(db.get_carpet(row["id"])["attrs_json"])
            self.assertEqual(result[0]["source_id"], "src:crawler_wikimedia")
            self.assertEqual(result[1], attrs[1])

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp)/"bank.json"
            bank.write_text('[{"id":"a"}]')
            archive = Path(tmp)/"cards.zip"
            with ZipFile(archive, "w") as z:
                for rid in ("1","2"):
                    marks = [{"scheme":s,"status":"confirmed"} for s in ("a","a","unknown","")]
                    marks.append({"scheme":"a","status":"rejected"})
                    z.writestr("rugs/"+rid+".json", json.dumps({"id":rid,"marks":marks}))
            db = sqlite3.connect(":memory:")
            stats = build(db, archive, bank)
            self.assertEqual(stats["confirmed"],8)
            self.assertEqual(stats["unknown"],{"unknown":2})
            self.assertEqual(search(db,"1"),[("2",1,"a")])
            with ZipFile(archive, "w"):
                pass
            with self.assertRaises(ValueError):
                build(db,archive,bank)
            self.assertEqual(search(db,"1"),[("2",1,"a")])
            db.close()
