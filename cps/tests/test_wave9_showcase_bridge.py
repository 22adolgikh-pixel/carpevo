"""Unit tests for Wave 9: T-149 (derived_reconstruction + open_twin) & T-152 (showcase->public exporter)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

CPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CPS_DIR.parent
for p in (str(REPO_ROOT), str(CPS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cps import provenance_check as PC
from cps import showcase_pool as SP
from cps.tools import build_public_from_showcase as BP


class TestWave9ShowcaseBridge(unittest.TestCase):
    def test_t149_provenance_derived_reconstruction_rules(self) -> None:
        base_bundle = {
            "sources": [{"id": "src:azcm", "source_type": "museum_catalog", "publishable": False}],
            "publication_blocked": {"motifs": []},
            "motifs": [],
            "carpets": [
                {
                    "id": "c_valid_rec",
                    "status": "review",
                    "title": {"az": "Çələbi", "en": "Chelebi", "ru": "Челеби"},
                    "physical": {
                        "media": [{
                            "derived_reconstruction": True,
                            "svg_path": "data/showcase/reconstructions/c.svg",
                            "license": "cc by-sa 4.0",
                            "publishable": False,
                        }]
                    },
                    "attributions": [{"source_id": "src:azcm", "page_or_inv": "inv-72", "status": "review"}],
                }
            ],
        }
        self.assertEqual(PC.check_bundle(base_bundle), [])

        bad_no_asset = json.loads(json.dumps(base_bundle))
        bad_no_asset["carpets"][0]["physical"]["media"] = [{"derived_reconstruction": True, "publishable": False}]
        self.assertTrue(any("svg_path or asset_path" in e for e in PC.check_bundle(bad_no_asset)))

        bad_ext_url = json.loads(json.dumps(base_bundle))
        bad_ext_url["carpets"][0]["physical"]["media"][0]["url"] = "https://example.com/closed.jpg"
        bad_ext_url["carpets"][0]["physical"]["media"][0]["publishable"] = True
        self.assertTrue(any("external photo url" in e for e in PC.check_bundle(bad_ext_url)))

    def test_t149_find_open_twin_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            (rd / "cm_open_1.json").write_text(
                json.dumps({"id": "cm_open_1", "license": "CC BY-SA 3.0", "url": "https://commons.wikimedia.org/wiki/File:X.jpg"}),
                encoding="utf-8",
            )
            (rd / "azcm_closed_twin.json").write_text(
                json.dumps({"id": "azcm_closed_twin", "license": "Нац. музей ковра (только анализ)"}),
                encoding="utf-8",
            )
            rug = {
                "id": "azcm_main",
                "same_ok": {
                    "cm_open_1": {"ok": True},
                    "azcm_closed_twin": {"ok": True},
                    "wikimedia_File_Unloaded_jpg": {"ok": True},
                    "rejected_twin": {"ok": False},
                },
            }
            twins = SP.find_open_twin_ids(rug, rugs_dir=rd)
            # Unloaded/missing twin JSONs must NOT be assumed open by filename prefix
            self.assertEqual(twins, ["cm_open_1"])

    def test_t152_export_showcase_public_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dd = root / "data"
            rd = dd / "rugs"
            rd.mkdir(parents=True)
            (dd / "showcase_pool.json").write_text(json.dumps({
                "items": [
                    {"rid": "cm_open", "pilot": True},
                    {"rid": "azcm_closed", "pilot": False},
                ]
            }), encoding="utf-8")
            (rd / "cm_open.json").write_text(json.dumps({
                "id": "cm_open",
                "title": "Garagashli rug",
                "school": "guba",
                "license": "CC BY-SA 3.0",
                "url": "https://commons.wikimedia.org/wiki/File:Garagashli.jpg",
                "w": 1200, "h": 1800, "frame": "whole",
                "layout": {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "quad_status": "confirmed"},
            }), encoding="utf-8")
            (rd / "azcm_closed.json").write_text(json.dumps({
                "id": "azcm_closed",
                "title": "Çələbi",
                "school": "karabakh",
                "source_id": "src:ahm_kovry",
                "inv": "inv-72",
                "license": "Нац. музей ковра (только анализ)",
                "w": 1200, "h": 1800, "frame": "whole",
                "layout": {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "quad_status": "confirmed"},
            }), encoding="utf-8")

            res = BP.build_showcase_public_bundle(
                data_dir=dd,
                rugs_dir=rd,
                sources_path=REPO_ROOT / "data" / "sources.json",
                out_json=root / "out.json",
                out_md=root / "out.md",
            )
            self.assertTrue(res["ok"], f"provenance errors: {res['errors']}")
            out = json.loads((root / "out.json").read_text(encoding="utf-8"))
            self.assertEqual(len(out["carpets"]), 2)
            for c in out["carpets"]:
                self.assertEqual(c["status"], "review")
                self.assertEqual(c["attributions"][0]["status"], "review")
            by_rid = {c["rid"]: c for c in out["carpets"]}
            self.assertEqual(by_rid["cm_open"]["publish_mode"], "open_photo")
            self.assertEqual(by_rid["azcm_closed"]["publish_mode"], "reconstruction_2_5d")
            self.assertTrue(by_rid["azcm_closed"]["physical"]["media"][0]["derived_reconstruction"])


if __name__ == "__main__":
    unittest.main()
