"""Unit tests for T-144: Hybrid T1 Repeat Search (Hi-Res tiling, lattice+symmetry fusion,
zone filter, px/knot filter, multi-exemplar DINOv3 reranker over variants, and 0.60/0.80 tiering).
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

CPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CPS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))

from cps import repeat_rerank as RR
from cps import rug_match as RM


def _make_hires_carpet_with_small_motifs(W: int = 1800, H: int = 2400, el: int = 26):
    rng = np.random.default_rng(144)
    # Textured wool-like background so 900px blur smears tiny motifs while Hi-Res keeps details
    bg_noise = rng.normal(0, 12.0, (H, W, 3)).astype(np.float32)
    img = np.clip(np.full((H, W, 3), (45.0, 38.0, 120.0), np.float32) + bg_noise, 0, 255).astype(np.uint8)
    pts = np.array([[max(2, el // 8), max(2, el // 8)], [int(el * 0.78), int(el * 0.2)], [int(el * 0.85), int(el * 0.7)], [int(el * 0.42), int(el * 0.88)], [max(2, el // 8), int(el * 0.62)]], np.int32)
    boxes = []
    step_y = max(el * 5, int(H * 0.14))
    step_x = max(el * 5, int(W * 0.16))
    for y in range(int(H * 0.22), int(H * 0.78) - el, step_y):
        for x in range(int(W * 0.22), int(W * 0.78) - el, step_x):
            m = np.full((el, el, 3), (45, 38, 120), np.uint8)
            cv2.fillPoly(m, [pts], (210, 190, 70))
            cv2.circle(m, (el // 2, el // 2), max(2, el // 7), (30, 140, 40), -1)
            cv2.line(m, (el // 4, el // 4), (el * 3 // 4, el * 3 // 4), (160, 50, 50), 1)
            m = np.rot90(m, int(rng.integers(4)))
            img[y : y + el, x : x + el] = m
            boxes.append([x / W, y / H, el / W, el / H])
    # Border distractor copy of same motif at top-left border (outside field)
    bx0, by0 = max(10, int(W * 0.05)), max(10, int(H * 0.04))
    img[by0 : by0 + el, bx0 : bx0 + el] = img[int(boxes[0][1] * H) : int(boxes[0][1] * H) + el, int(boxes[0][0] * W) : int(boxes[0][0] * W) + el]
    border_box = [bx0 / W, by0 / H, el / W, el / H]
    return cv2.GaussianBlur(img, (0, 0), 0.5), boxes, border_box


class TestHybridRepeatsT144(unittest.TestCase):
    def test_hires_tiled_finds_small_elements_that_900px_cap_misses(self) -> None:
        W, H, el = 2000, 2800, 22
        rng = np.random.default_rng(144)
        bg = np.clip(np.full((H, W, 3), (45.0, 38.0, 120.0), np.float32) + rng.normal(0, 8.0, (H, W, 3)), 0, 255).astype(np.uint8)
        targets = []
        distractors = []
        idx = 0
        for y in range(420, 2300, 200):
            for x in range(300, 1700, 200):
                m = np.full((el, el, 3), (45, 38, 120), np.uint8)
                # Same outer silhouette & yellow color for both, differing only in fine inner cross vs ring
                cv2.rectangle(m, (2, 2), (el - 3, el - 3), (210, 190, 70), -1)
                if idx % 3 == 0:
                    cv2.line(m, (4, 4), (el - 5, el - 5), (30, 30, 160), 2)
                    cv2.line(m, (el - 5, 4), (4, el - 5), (30, 30, 160), 2)
                    targets.append([x / W, y / H, el / W, el / H])
                else:
                    cv2.circle(m, (el // 2, el // 2), 5, (30, 30, 160), -1)
                    distractors.append([x / W, y / H, el / W, el / H])
                bg[y : y + el, x : x + el] = m
                idx += 1
        img = cv2.GaussianBlur(bg, (0, 0), 0.4)
        ex = targets[0]
        gts = targets[1:]

        def _stats(cands):
            tp = sum(
                any(
                    b[0] <= x["box"][0] + x["box"][2] * 0.5 <= b[0] + b[2]
                    and b[1] <= x["box"][1] + x["box"][3] * 0.5 <= b[1] + b[3]
                    for x in cands
                )
                for b in gts
            )
            prec = tp / max(1, len(cands))
            rec = tp / max(1, len(gts))
            f1 = 2 * prec * rec / max(1e-8, prec + rec)
            tp_scores = [
                x["score"] for x in cands
                if any(b[0] <= x["box"][0] + x["box"][2] * 0.5 <= b[0] + b[2] and b[1] <= x["box"][1] + x["box"][3] * 0.5 <= b[1] + b[3] for b in gts)
            ]
            fp_scores = [
                x["score"] for x in cands
                if not any(b[0] <= x["box"][0] + x["box"][2] * 0.5 <= b[0] + b[2] and b[1] <= x["box"][1] + x["box"][3] * 0.5 <= b[1] + b[3] for b in gts)
            ]
            return tp, prec, rec, f1, (min(tp_scores) if tp_scores else 0.0), (max(fp_scores) if fp_scores else 0.0)

        old_cands = RM.find_repeats(img, ex, boxes=[ex], limit=80, algo="v1")
        hires_cands = RM.find_repeats(img, ex, boxes=[ex], limit=80, algo="hires")
        v2_cands = RM.find_repeats(img, ex, boxes=[ex], limit=80, algo="v2")
        hyb_res = RR.find_hybrid_repeats(img, ex, boxes=[ex], limit=80, mutation_thr=0.60)

        _, _, _, old_f1, old_tp_min, old_fp_max = _stats(old_cands)
        h_tp, _, h_r, _, h_tp_min, h_fp_max = _stats(hires_cands)
        v2_tp, _, v2_r, _, v2_tp_min, v2_fp_max = _stats(v2_cands)
        hyb_tp, hyb_p, hyb_r, hyb_f1, _, _ = _stats(hyb_res["confident"])

        self.assertGreaterEqual(h_r, 0.95, f"hires missed small detailed repeats: {h_tp}/{len(gts)}")
        self.assertGreaterEqual(v2_r, 0.95)
        self.assertGreater(h_tp_min - h_fp_max, 0.25, f"Hi-Res must separate targets ({h_tp_min:.3f}) from distractors ({h_fp_max:.3f}), v1 gap={old_tp_min - old_fp_max:.3f}")
        self.assertGreater(v2_tp_min - v2_fp_max, 0.25)
        self.assertLess(old_tp_min - old_fp_max, 0.05)
        self.assertGreater(hyb_f1, old_f1 + 0.30, f"Hybrid ({hyb_f1:.3f}) must beat 900px v1 ({old_f1:.3f}) on 22px motifs")
        self.assertTrue(all(c.get("source") == "hires_cv" and c.get("scale_s") == 1.0 for c in hires_cands))

    def test_zone_filter_separates_field_and_border(self) -> None:
        card_curves = {
            "id": "r_zone_test",
            "layout": {
                "field": {
                    "curves": {"left": [180, 180], "right": [180, 180], "top": [150, 150], "bot": [150, 150]},
                    "w": 1000,
                    "h": 1000,
                }
            },
        }
        card_bounds = {
            "id": "r_bounds_test",
            "layout": {
                "rings": ["border", "field"],
                "bounds": [{"ix": 0.18, "iy": 0.15}],
            },
        }
        cands = [
            {"box": [0.40, 0.40, 0.08, 0.08], "score": 0.90},  # inside field
            {"box": [0.05, 0.50, 0.08, 0.08], "score": 0.92},  # inside left border
            {"box": [0.88, 0.05, 0.08, 0.08], "score": 0.85},  # inside corner border
        ]

        for card in (card_curves, card_bounds):
            kept_f, drop_f = RR.filter_candidates_by_zone(cands, [[0.30, 0.30, 0.08, 0.08]], card=card)
            self.assertEqual(len(kept_f), 1)
            self.assertEqual(drop_f, 2)
            self.assertEqual(kept_f[0]["zone"], "field")

            kept_b, drop_b = RR.filter_candidates_by_zone(cands, [[0.06, 0.30, 0.08, 0.08]], card=card)
            self.assertEqual(len(kept_b), 2)
            self.assertEqual(drop_b, 1)
            self.assertTrue(all(c["zone"] == "border" for c in kept_b))

            kept_any, drop_any = RR.filter_candidates_by_zone(cands, [[0.30, 0.30, 0.08, 0.08]], card=card, anyzone=True)
            self.assertEqual(len(kept_any), 3)
            self.assertEqual(drop_any, 0)

    def test_hybrid_fusion_lattice_symmetry_zone_and_scale(self) -> None:
        img, field_boxes, border_box = _make_hires_carpet_with_small_motifs(W=1400, H=1800, el=28)
        card = {
            "id": "r_hyb",
            "w": 1400,
            "h": 1800,
            "knots_10cm_width": 40,
            "knots_10cm_length": 40,
            "size": "140x180 cm",
            "layout": {
                "rings": ["border", "field"],
                "bounds": [{"ix": 0.16, "iy": 0.14}],
            },
        }
        res = RR.find_hybrid_repeats(
            img,
            field_boxes[0],
            card=card,
            exemplar_zone="field",
            limit=100,
            mutation_thr=0.60,
        )
        cands = res["cands"]
        self.assertGreater(len(cands), 10)
        # Border distractor outside field must be dropped by zone filter
        for c in cands:
            b = c["box"]
            self.assertFalse(
                abs(b[0] - border_box[0]) < 0.02 and abs(b[1] - border_box[1]) < 0.02,
                f"Border distractor leaked into field repeat results: {c}",
            )
            self.assertIn(c["tier"], ("confident", "mutation"))
            if c["score"] >= 0.80:
                self.assertEqual(c["tier"], "confident")
                self.assertTrue(c["sure"])
            else:
                self.assertEqual(c["tier"], "mutation")
                self.assertFalse(c["sure"])
                self.assertTrue(c["possible_mutation"])

        self.assertGreaterEqual(res["stats"]["zone_dropped"], 1)
        self.assertEqual(res["stats"]["confident_count"], len(res["confident"]))
        self.assertEqual(res["stats"]["mutation_count"], len(res["mutations"]))

    def test_multi_exemplar_dinov3_max_across_variants_and_tier_split(self) -> None:
        # 2 exemplars: primary + mutated colorway/detail variant
        ex_embs = np.array([
            [1.0, 0.0, 0.0, 0.0],  # m_primary
            [0.0, 1.0, 0.0, 0.0],  # m_variant (color/detail mutation)
        ], dtype=np.float32)
        cands = [
            {"box": [0.10, 0.10, 0.10, 0.10], "score": 0.85, "votes": 2},  # matches m_primary + multi-source -> confident >=0.80
            {"box": [0.30, 0.30, 0.10, 0.10], "score": 0.78, "votes": 1},  # matches m_variant! -> confident >=0.80
            {"box": [0.50, 0.50, 0.10, 0.10], "score": 0.58, "votes": 1},  # moderate mutation -> 0.60..0.80
            {"box": [0.70, 0.70, 0.10, 0.10], "score": 0.45, "votes": 1},  # wrong motif -> <0.60 dropped
        ]
        cand_embs = np.array([
            [0.97, 0.10, 0.0, 0.0],
            [0.10, 0.99, 0.0, 0.0],
            [0.74, 0.20, 0.64, 0.0],
            [0.10, 0.10, 0.98, 0.0],
        ], dtype=np.float32)

        ranked = RR.rerank_multi_exemplar(
            cands,
            ex_embs,
            cand_embs,
            ref_ids=["m_primary", "m_variant"],
            det_weight=0.42,
            emb_weight=0.58,
            vote_bonus=0.06,
        )
        tiered = RR.split_repeat_tiers(ranked, confident_thr=0.80, mutation_thr=0.60)
        self.assertEqual(len(tiered["confident"]), 2)
        self.assertEqual(len(tiered["mutations"]), 1)
        self.assertEqual(len(tiered["cands"]), 3)

        by_ref = {c["ref"]: c for c in tiered["confident"]}
        self.assertIn("m_primary", by_ref)
        self.assertIn("m_variant", by_ref)
        self.assertGreaterEqual(by_ref["m_variant"]["cos_sim"], 0.95)
        self.assertEqual(tiered["mutations"][0]["tier"], "mutation")
        self.assertTrue(tiered["mutations"][0]["possible_mutation"])

    def test_studio_api_rug_repeats_endpoint_returns_hybrid_tiers(self) -> None:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import rugs as RUGS

        img, field_boxes, border_box = _make_hires_carpet_with_small_motifs(W=1200, H=1600, el=24)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            data_dir = td_p / "data"
            work_dir = td_p / "work"
            (data_dir / "rugs").mkdir(parents=True)
            (data_dir / "rug_img").mkdir(parents=True)
            work_dir.mkdir(parents=True)

            rid = "t144_studio_test"
            cv2.imwrite(str(data_dir / "rug_img" / f"{rid}.jpg"), img)
            card = {
                "id": rid,
                "title": "T-144 Studio Hybrid Test",
                "w": 1200,
                "h": 1600,
                "layout": {
                    "quad": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                    "quad_status": "confirmed",
                    "rings": ["border", "field"],
                    "bounds": [{"ix": 0.16, "iy": 0.14}],
                },
                "marks": [
                    {
                        "id": "m_seed",
                        "box": field_boxes[0],
                        "zone": "field",
                        "group": "g_main",
                        "status": "confirmed",
                        "scheme": "t01_f01",
                    },
                    {
                        "id": "m_var",
                        "box": field_boxes[1],
                        "zone": "field",
                        "group": "g_main",
                        "variant": "color",
                        "status": "confirmed",
                        "scheme": "t01_f01",
                    },
                ],
            }
            (data_dir / "rugs" / f"{rid}.json").write_text(json.dumps(card), encoding="utf-8")

            app = FastAPI()
            RUGS.install(app, str(data_dir), str(work_dir))
            client = TestClient(app)

            resp = client.post(f"/api/rugs/{rid}/repeats", json={"mark": "m_seed"})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertTrue(body["hybrid"])
            self.assertIn("confident", body)
            self.assertIn("mutations", body)
            self.assertGreater(len(body["cands"]), 5)
            self.assertEqual(body["confident_count"], len(body["confident"]))
            self.assertEqual(body["mutation_count"], len(body["mutations"]))
            for c in body["cands"]:
                self.assertIn("tier", c)
                self.assertIn("sources", c)
                self.assertFalse(
                    abs(c["box"][0] - border_box[0]) < 0.02 and abs(c["box"][1] - border_box[1]) < 0.02,
                    "Border distractor should be filtered by zone filter in Studio API",
                )


if __name__ == "__main__":
    unittest.main()
