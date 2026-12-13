"""Unit tests for T-113: Synth v3 domain-randomized woven carpet crop synthesizer."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from cps import wool_synth as WS
from cps.tools import generate_t113_synth as G113


class TestWoolSynthV3T113(unittest.TestCase):
    def test_bw_and_polychrome_crops_from_real_bundle(self):
        bundle = json.load(open("cps/pixel_schemes_bundle_v2.json", encoding="utf-8"))
        items = bundle["items"]
        self.assertGreaterEqual(len(items), 1000)

        # Pick a B/W scheme and a polychrome scheme
        bw = next(it for it in items if len(it.get("palette") or []) <= 3 and it.get("rows"))
        poly = next(it for it in items if len(it.get("palette") or []) >= 4 and it.get("rows"))

        for it in (bw, poly):
            mat = WS.rows_to_matrix(it["rows"], w=it.get("w"), h=it.get("h"))
            im1, meta1 = WS.render_synth_v3_crop(mat, it.get("palette"), out_size=224, seed=101, return_meta=True)
            im2, meta2 = WS.render_synth_v3_crop(mat, it.get("palette"), out_size=224, seed=101, return_meta=True)
            im3, _ = WS.render_synth_v3_crop(mat, it.get("palette"), out_size=224, seed=202, return_meta=True)

            self.assertEqual(im1.shape, (224, 224, 3))
            self.assertEqual(im1.dtype, np.uint8)
            # Determinism with same seed
            np.testing.assert_array_equal(im1, im2)
            self.assertEqual(meta1, meta2)
            # Diversity across seeds
            diff = float(np.abs(im1.astype(np.float32) - im3.astype(np.float32)).mean())
            self.assertGreater(diff, 8.0)

    def test_generate_dataset_cli_subset_and_speed(self):
        with tempfile.TemporaryDirectory() as td:
            t0 = time.time()
            res = G113.generate_dataset(
                bundle_path="cps/pixel_schemes_bundle_v2.json",
                out_dir=td,
                per_scheme=4,
                out_size=224,
                limit=5,
                workers=1,
                seed=77,
            )
            dt = time.time() - t0
            self.assertEqual(res["schemes"], 5)
            self.assertEqual(res["crops"], 20)
            manifest = Path(res["manifest"]).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(manifest), 20)
            first = json.loads(manifest[0])
            self.assertTrue((Path(td) / "img" / first["file"]).exists())
            # 20 crops should render comfortably in a few seconds on CPU
            self.assertLess(dt, 15.0, f"too slow: {dt:.2f}s for 20 crops")


if __name__ == "__main__":
    unittest.main()
