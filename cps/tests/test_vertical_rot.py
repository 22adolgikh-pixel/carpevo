import json
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from cps.tools import migrate_vertical_rot as mvr


def _make_horiz_rug(rid, w=1200, h=700, **extra):
    r = {
        "id": rid,
        "w": w,
        "h": h,
        "layout": {
            "quad": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
            "quad_status": "confirmed",
        },
        "marks": [],
    }
    for k, v in extra.items():
        if k == "field":
            r["layout"]["field"] = v
        elif k == "rot":
            r["layout"]["rot"] = v
        else:
            r[k] = v
    return r


class TestVerticalRot(unittest.TestCase):
    def test_rot_keep_never_rotated(self):
        rot_keep = mvr.load_rot_keep()
        self.assertGreater(len(rot_keep), 0)
        for rid in sorted(rot_keep):
            r = _make_horiz_rug(rid)
            status, updated, _ = mvr.migrate_rug_dict(r, rot_keep)
            self.assertEqual(status, "skip_rot_keep", msg=f"{rid} must stay untouched")
            self.assertIsNone(updated)
            self.assertNotIn("rot", r["layout"])

    def test_box_and_pt_90cw_exact_and_4x_identity(self):
        pt = [0.23, 0.41]
        self.assertEqual(mvr.rot_pt_90cw(pt), [round(1.0 - 0.41, 6), 0.23])
        p4 = pt
        for _ in range(4):
            p4 = mvr.rot_pt_90cw(p4)
        self.assertAlmostEqual(p4[0], pt[0], places=6)
        self.assertAlmostEqual(p4[1], pt[1], places=6)

        box = [0.12, 0.25, 0.30, 0.18]
        rbox = mvr.rot_box_90cw(box)
        self.assertAlmostEqual(rbox[0], 1.0 - 0.25 - 0.18, places=6)
        self.assertAlmostEqual(rbox[1], 0.12, places=6)
        self.assertAlmostEqual(rbox[2], 0.18, places=6)
        self.assertAlmostEqual(rbox[3], 0.30, places=6)

        # Verify corners match exact point transform
        x, y, w, h = box
        corners = [mvr.rot_pt_90cw([x, y]), mvr.rot_pt_90cw([x + w, y]),
                   mvr.rot_pt_90cw([x + w, y + h]), mvr.rot_pt_90cw([x, y + h])]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        self.assertAlmostEqual(rbox[0], min(xs), places=6)
        self.assertAlmostEqual(rbox[1], min(ys), places=6)
        self.assertAlmostEqual(rbox[2], max(xs) - min(xs), places=6)
        self.assertAlmostEqual(rbox[3], max(ys) - min(ys), places=6)

        b4 = box
        for _ in range(4):
            b4 = mvr.rot_box_90cw(b4)
        for a, b in zip(box, b4):
            self.assertAlmostEqual(a, b, places=6)

    def test_field_curves_and_nodes_and_quad_90cw_exact(self):
        # Asymmetric curves so any wrong reversal or side swap fails immediately
        curves = {
            "top": [10.0, 20.0, 30.0],
            "bot": [40.0, 50.0, 60.0],
            "left": [70.0, 80.0, 90.0],
            "right": [100.0, 110.0, 120.0],
        }
        rot_cv = mvr.rot_field_curves_90cw(curves)
        self.assertEqual(rot_cv["top"], [90.0, 80.0, 70.0])     # reversed(left)
        self.assertEqual(rot_cv["right"], [10.0, 20.0, 30.0])   # top
        self.assertEqual(rot_cv["bot"], [120.0, 110.0, 100.0])  # reversed(right)
        self.assertEqual(rot_cv["left"], [40.0, 50.0, 60.0])    # bot

        # 4x roundtrip is exact identity
        cv4 = curves
        for _ in range(4):
            cv4 = mvr.rot_field_curves_90cw(cv4)
        self.assertEqual(cv4, curves)

        # Nodes v2 transform & 4x roundtrip
        nodes = {
            "v": 2,
            "mode": "smooth",
            "c": [[0.10, 0.12], [0.88, 0.14], [0.86, 0.90], [0.11, 0.89]],
            "top": [[0.45, 0.13]],
            "bot": [[0.52, 0.895]],
            "left": [[0.105, 0.30], [0.108, 0.70]],
            "right": [[0.87, 0.60]],
        }
        field = {
            "curves": curves,
            "nodes": nodes,
            "quad": [[0.10, 0.12], [0.88, 0.14], [0.86, 0.90], [0.11, 0.89]],
            "w": 1200,
            "h": 700,
            "t": 1794800000,
        }
        r = _make_horiz_rug(
            "test_horiz_field",
            field=field,
            marks=[{
                "id": "m1",
                "box": [0.20, 0.30, 0.10, 0.15],
                "rect_box": [0.125, 0.25, 0.125, 0.1875],
            }],
        )
        raw_box_before = list(r["marks"][0]["box"])
        status, updated, detail = mvr.migrate_rug_dict(r, set())
        self.assertEqual(status, "rotate")
        self.assertTrue(detail["field_transformed"])
        self.assertEqual(detail["rbox_transformed"], 1)
        self.assertEqual(updated["layout"]["rot"], 90)
        self.assertEqual(updated["layout"]["field"]["w"], 700)
        self.assertEqual(updated["layout"]["field"]["h"], 1200)
        self.assertEqual(updated["layout"]["field"]["curves"], rot_cv)
        # Old BL [0.11, 0.89] becomes new TL [1 - 0.89, 0.11] = [0.11, 0.11]
        self.assertEqual(updated["layout"]["field"]["nodes"]["c"][0], [0.11, 0.11])
        self.assertEqual(updated["layout"]["field"]["quad"][0], [0.11, 0.11])
        # Top nodes come from old left nodes rotated and sorted by x
        self.assertEqual(
            updated["layout"]["field"]["nodes"]["top"],
            [[0.3, 0.108], [0.7, 0.105]],
        )
        # Raw box untouched, rect_box rotated
        self.assertEqual(updated["marks"][0]["box"], raw_box_before)
        self.assertEqual(
            updated["marks"][0]["rect_box"],
            mvr.rot_box_90cw([0.125, 0.25, 0.125, 0.1875]),
        )

        # Idempotent: re-running migration on updated dict changes nothing
        status2, updated2, _ = mvr.migrate_rug_dict(updated, set())
        self.assertEqual(status2, "skip_explicit_rot")
        self.assertIsNone(updated2)

        # 4x roundtrip on field nodes & quad
        f4 = field
        for _ in range(4):
            f4 = mvr.rot_layout_field_90cw(f4)
        self.assertEqual(f4["w"], field["w"])
        self.assertEqual(f4["h"], field["h"])
        self.assertEqual(f4["curves"], field["curves"])
        self.assertEqual(f4["quad"], field["quad"])
        self.assertEqual(f4["nodes"]["c"], field["nodes"]["c"])
        self.assertEqual(f4["nodes"]["top"], field["nodes"]["top"])
        self.assertEqual(f4["nodes"]["left"], field["nodes"]["left"])

    def test_already_vertical_field_not_double_rotated(self):
        field = {
            "curves": {
                "top": [50.0, 50.0],
                "bot": [60.0, 60.0],
                "left": [70.0, 70.0],
                "right": [80.0, 80.0],
            },
            "w": 700,
            "h": 1200,
            "t": mvr.T_ROT + 1000,
        }
        r = _make_horiz_rug("test_post_trot_vert_field", field=field)
        status, updated, detail = mvr.migrate_rug_dict(r, set())
        self.assertEqual(status, "rotate")
        self.assertFalse(detail["field_transformed"])
        self.assertEqual(detail["field_kind"], "vertical_already")
        self.assertEqual(updated["layout"]["rot"], 90)
        self.assertEqual(updated["layout"]["field"], field)

    def test_edge_fix_flagged_and_skipped(self):
        r = _make_horiz_rug(
            "test_ef",
            edge_fix={"top": [0.0, 0.0, 0.01], "bot": [0.0, 0.0, 0.0], "left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0], "rot": 0},
        )
        status, updated, detail = mvr.migrate_rug_dict(r, set())
        self.assertEqual(status, "flagged")
        self.assertIsNone(updated)
        self.assertIn("edge_fix_rot0", detail["reasons"])

    def test_aspect_mismatch_flagged_and_skipped(self):
        # Portrait raw image with heavily tilted quad (matches kerimov_vol3_p028_1 pattern)
        r = {
            "id": "test_tilt",
            "w": 481,
            "h": 863,
            "layout": {
                "quad": [[0.0071, 0.10027], [0.99677, 0.10161], [0.9958, 0.89111], [0.01, 0.99]],
                "quad_status": "confirmed",
            },
            "marks": [],
        }
        status, updated, detail = mvr.migrate_rug_dict(r, set())
        self.assertEqual(status, "flagged")
        self.assertIsNone(updated)
        self.assertTrue(any("aspect_mismatch" in x for x in detail["reasons"]))

    def test_end_to_end_apply_idempotent_and_rect_regen(self):
        tmp = tempfile.mkdtemp(prefix="test_vrot_")
        try:
            rugs_dir = os.path.join(tmp, "rugs")
            rect_dir = os.path.join(tmp, "rug_rect")
            img_dir = os.path.join(tmp, "rug_img")
            os.makedirs(rugs_dir)
            os.makedirs(rect_dir)
            os.makedirs(img_dir)

            # 1) Normal horizontal rug with stale horizontal rug_rect jpg + local source img
            r_ok = _make_horiz_rug(
                "r_ok",
                marks=[{"id": "m1", "box": [0.2, 0.3, 0.1, 0.1], "rect_box": [0.125, 0.25, 0.125, 0.125]}],
            )
            with open(os.path.join(rugs_dir, "r_ok.json"), "w", encoding="utf-8") as f:
                json.dump(r_ok, f)
            cv2.imwrite(os.path.join(img_dir, "r_ok.jpg"), np.full((700, 1200, 3), 180, np.uint8))
            cv2.imwrite(os.path.join(rect_dir, "r_ok.jpg"), np.full((583, 1000, 3), 180, np.uint8))

            # 2) rot_keep rug
            keep_id = "azcm_66"
            with open(os.path.join(rugs_dir, f"{keep_id}.json"), "w", encoding="utf-8") as f:
                json.dump(_make_horiz_rug(keep_id), f)

            # Dry run changes nothing
            s_dry = mvr.run_migration(rugs_dir, rect_dir, img_dir, apply=False)
            self.assertEqual(s_dry["rotated"], 1)
            self.assertEqual(s_dry["skip_rot_keep"], 1)
            self.assertEqual(s_dry["stale_rect_found"], ["r_ok"])
            with open(os.path.join(rugs_dir, "r_ok.json"), encoding="utf-8") as f:
                r_after_dry = json.load(f)
            self.assertNotIn("rot", r_after_dry["layout"])

            # Apply rotates r_ok, leaves azcm_66 untouched, regenerates vertical rug_rect jpg
            s_app = mvr.run_migration(rugs_dir, rect_dir, img_dir, apply=True)
            self.assertEqual(s_app["rotated"], 1)
            self.assertEqual(s_app["stale_rect_removed"], ["r_ok"])
            self.assertEqual(s_app["stale_rect_regenerated"], ["r_ok"])
            im_new = cv2.imread(os.path.join(rect_dir, "r_ok.jpg"))
            self.assertIsNotNone(im_new)
            self.assertGreater(im_new.shape[0], im_new.shape[1])  # vertical!
            with open(os.path.join(rugs_dir, f"{keep_id}.json"), encoding="utf-8") as f:
                r_keep_after = json.load(f)
            self.assertNotIn("rot", r_keep_after["layout"])

            # Second run is 100% idempotent (0 rugs rotated)
            s_re = mvr.run_migration(rugs_dir, rect_dir, img_dir, apply=True)
            self.assertEqual(s_re["rotated"], 0)
            self.assertEqual(s_re["skip_explicit_rot"], 1)
            self.assertEqual(s_re["skip_rot_keep"], 1)
            self.assertEqual(s_re["stale_rect_found"], [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
