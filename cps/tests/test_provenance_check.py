"""Unit tests for anti-fabrication checks (`T-013`)."""
from __future__ import annotations

import copy
import unittest

from cps.provenance_check import check_bundle

SRC = [
    {"id": "src:book", "source_type": "book", "publishable": False},
    {"id": "src:museum", "source_type": "museum_catalog", "publishable": True},
]


def _carpet(cid, inv="1", url="https://img/1.jpg", attrs=None, status="review", lic="CC0"):
    return {
        "id": cid, "status": status, "title": {"az": "x", "en": "Carpet", "ru": "x"},
        "physical": {"holding_institution": "Museum", "inventory_number": inv,
                     "media": [{"url": url, "license": lic, "publishable": True}]},
        "attributions": attrs if attrs is not None else [
            {"source_id": "src:museum", "page_or_inv": "https://m/1", "status": "hypothesis"}],
    }


class TestProvenance(unittest.TestCase):
    def _b(self, carpets=(), motifs=(), blocked=()):
        return {"sources": SRC, "carpets": list(carpets), "motifs": list(motifs),
                "publication_blocked": {"motifs": list(blocked)}}

    def test_clean_bundle_passes(self):
        self.assertEqual(check_bundle(self._b([_carpet("carpet:a")])), [])

    def test_book_without_page_fails(self):
        c = _carpet("carpet:a")
        c["attributions"].append({"source_id": "src:book", "status": "hypothesis"})
        self.assertTrue(any("without page" in e for e in check_bundle(self._b([c]))))

    def test_museum_without_record_fails(self):
        c = _carpet("carpet:a", attrs=[{"source_id": "src:museum", "status": "hypothesis"}])
        self.assertTrue(any("record URL" in e for e in check_bundle(self._b([c]))))

    def test_published_needs_verified(self):
        c = _carpet("carpet:a", status="published")
        self.assertTrue(any("editor-verified" in e for e in check_bundle(self._b([c]))))
        c["attributions"][0]["status"] = "verified"
        self.assertEqual(check_bundle(self._b([c])), [])

    def test_missing_or_closed_license_fails(self):
        for lic in ("", "restricted", "All rights reserved"):
            errs = check_bundle(self._b([_carpet("carpet:a", lic=lic)]))
            self.assertTrue(any("license" in e for e in errs), lic)

    def test_duplicates_fail(self):
        errs = check_bundle(self._b([_carpet("carpet:a"), _carpet("carpet:b")]))
        self.assertTrue(any("duplicate" in e for e in errs))

    def test_cyrillic_in_en_fails(self):
        c = _carpet("carpet:a")
        c["title"]["en"] = "Нaharustu"
        self.assertTrue(any("Cyrillic" in e for e in check_bundle(self._b([c]))))

    def test_restricted_motif_must_be_blocked(self):
        m = {"id": "motif:m", "names": {"az": "m", "en": "m", "ru": "м"},
             "attributions": [{"source_id": "src:book", "page_or_inv": "Table 1", "is_primary": True}]}
        self.assertTrue(any("publication_blocked" in e for e in check_bundle(self._b(motifs=[m]))))
        self.assertEqual(check_bundle(self._b(motifs=[copy.deepcopy(m)], blocked=["motif:m"])), [])

    def test_redrawn_svg_from_derived_publishable_source_allowed(self):
        b = self._b(motifs=[{"id": "motif:m", "names": {"az": "m", "en": "m", "ru": "м"}, "svg_path": "x.svg",
                             "attributions": [{"source_id": "src:book", "page_or_inv": "Table 1", "is_primary": True}]}])
        b["sources"] = [dict(SRC[0], derived_publishable=True), SRC[1]]
        self.assertEqual(check_bundle(b), [])
        del b["motifs"][0]["svg_path"]
        self.assertTrue(any("redrawn" in e for e in check_bundle(b)))


if __name__ == "__main__":
    unittest.main()
