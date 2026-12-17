"""Unit tests for Wave 7 Showcase Pipeline: T-140, T-141, T-142."""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CPS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps.tools import gemini_showcase_enrich as GSE
from cps.tools import select_showcase_rugs as SSR


def _make_card(
    rid: str,
    school: str,
    *,
    w: int = 1400,
    h: int = 2000,
    frame: str = "whole",
    qs: str = "confirmed",
    has_field: bool = True,
    has_bands: bool = False,
    schemes: int = 5,
    extra: dict | None = None,
) -> dict:
    marks = []
    for i in range(schemes):
        marks.append({
            "id": f"m_{rid}_{i}",
            "box": [0.2 + 0.08 * (i % 4), 0.2 + 0.12 * (i // 4), 0.08, 0.08],
            "zone": "field",
            "motif": f"gul_{i % 3}",
            "motif_text": f"Gül {i % 3}",
            "scheme": f"t01_f{i + 1:02d}",
            "status": "confirmed",
        })
    lay: dict = {
        "quad": [[0.02, 0.02], [0.98, 0.02], [0.98, 0.98], [0.02, 0.98]],
        "quad_status": qs,
        "rings": ["border", "field"] if has_bands else ["field"],
        "bounds": [{"ix": 0.14, "iy": 0.10}] if has_bands else [],
    }
    if has_field:
        lay["field"] = {"curves": {"top": [120, 120], "bot": [1080, 1080], "left": [100, 100], "right": [700, 700]}, "w": 800, "h": 1200}
    card = {
        "id": rid,
        "title": f"Test {school} carpet {rid}",
        "school": school,
        "composition": "pirebedil",
        "frame": frame,
        "w": w,
        "h": h,
        "license": "CC0",
        "layout": lay,
        "marks": marks,
    }
    if extra:
        card.update(extra)
    return card


class TestShowcaseSelectionT140(unittest.TestCase):
    def test_generated_showcase_pool_and_report_meet_criteria(self) -> None:
        pool_path = REPO_ROOT / "data" / "showcase_pool.json"
        rep_path = REPO_ROOT / "eval_out" / "t140_showcase_candidates.md"
        self.assertTrue(pool_path.exists(), "data/showcase_pool.json must exist")
        self.assertTrue(rep_path.exists(), "eval_out/t140_showcase_candidates.md must exist")

        pool = json.loads(pool_path.read_text(encoding="utf-8"))
        items = pool.get("items") or []
        auto_items = [it for it in items if it.get("added_by") != "studio"]
        self.assertGreaterEqual(len(auto_items), 14)
        self.assertLessEqual(len(auto_items), 20)
        self.assertGreaterEqual(len(items), len(auto_items))
        self.assertEqual(len(pool.get("pilot_ids") or []), 4)

        pilot_schools = {it["school"] for it in auto_items if it.get("pilot")}
        self.assertEqual(len(pilot_schools), 4, "Top-4 pilots must represent 4 distinct schools")

        by_school: dict[str, int] = {}
        ids_set = {it["id"] for it in auto_items}
        for it in auto_items:
            by_school[it["school"]] = by_school.get(it["school"], 0) + 1
            self.assertGreaterEqual(it["min_side"], 1000)
            self.assertEqual(it["frame"], "whole")
            m = it["metrics"]
            self.assertIn(m["quad_status"], ("confirmed", "accepted", "edited"))
            self.assertTrue(m["has_field_curves"] or m["has_bands"], it["id"])
            for twin in it.get("same_ok") or []:
                self.assertNotIn(twin, ids_set, f"Twin duplicate {twin} leaked with {it['id']}")

        self.assertEqual(set(by_school.keys()), set(SSR.TARGET_SCHOOLS))
        for sch, cnt in by_school.items():
            self.assertGreaterEqual(cnt, 2, f"School {sch} has < 2 rugs")
            self.assertLessEqual(cnt, 3, f"School {sch} has > 3 rugs")

        rep = rep_path.read_text(encoding="utf-8")
        self.assertIn("Топ-4 пилотных", rep)
        for pid in pool["pilot_ids"]:
            self.assertIn(pid, rep)

    def test_synthetic_selection_filters_defects_and_deduplicates_twins(self) -> None:
        cards = []
        for sch in SSR.TARGET_SCHOOLS:
            cards.append(_make_card(f"{sch}_best", sch, w=1600, h=2200, schemes=12, has_field=True, has_bands=True))
            cards.append(_make_card(f"{sch}_second", sch, w=1200, h=1800, schemes=6, has_field=True))
            cards.append(_make_card(f"{sch}_third", sch, w=1100, h=1600, schemes=3, has_bands=True, has_field=False))

        # Defect cards that must NEVER be selected even with high scheme counts
        cards.append(_make_card("guba_frag", "guba", schemes=99, extra={"fragment": True}))
        cards.append(_make_card("guba_bag", "guba", schemes=99, extra={"title": "Antique xurcun saddle bag"}))
        cards.append(_make_card("guba_lowres", "guba", w=700, h=900, schemes=99))
        cards.append(_make_card("guba_noquad", "guba", schemes=99, qs="proposed"))
        cards.append(_make_card("guba_nofield", "guba", schemes=99, has_field=False, has_bands=False))
        cards.append(_make_card("guba_twin_dup", "guba", w=1500, h=2100, schemes=11, extra={"same_ok": {"guba_best": {"ok": True}}}))
        cards[0]["same_ok"] = {"guba_twin_dup": {"ok": True}}

        # Coarse ganja-gazakh card explicitly tagged to Ganja via school_why
        cards.append(
            _make_card(
                "ganja_coarse_ok",
                "ganja-gazakh",
                w=1400,
                h=2000,
                schemes=20,
                has_bands=True,
                extra={"title": "Samukh rug, XVIII c", "cat": {"school_why": "категория Wikimedia: Gəncə carpet school"}},
            )
        )

        with tempfile.TemporaryDirectory() as td:
            pool = SSR.select_balanced_showcase(
                cards,
                data_dir=Path(td),
                models_dir=Path(td),
                target_total=20,
                min_per_school=2,
                max_per_school=3,
            )
        picked = set(pool["ids"])
        self.assertEqual(len(picked), 20)
        for bad in ("guba_frag", "guba_bag", "guba_lowres", "guba_noquad", "guba_nofield", "guba_twin_dup"):
            self.assertNotIn(bad, picked)
        self.assertIn("ganja_coarse_ok", picked)
        self.assertEqual(len(pool["pilot_ids"]), 4)
        self.assertEqual(len({it["school"] for it in pool["items"] if it["pilot"]}), 4)

    def test_api_mode_loads_and_selects_from_server(self) -> None:
        cards_by_id = {}
        listing_rows = []
        for sch in SSR.TARGET_SCHOOLS:
            for idx in (1, 2):
                rid = f"api_{sch}_{idx}"
                cards_by_id[rid] = _make_card(rid, sch, schemes=4 - idx)
                listing_rows.append({"id": rid, "school": sch, "quad": True})

        def _fake_fetch(url: str):
            if "/api/open/rugs" in url:
                return {"total": len(listing_rows), "rugs": listing_rows}
            for rid, card in cards_by_id.items():
                if f"/api/open/card/{rid}.json" in url:
                    return card
            return {}

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_json = td_p / "pool.json"
            out_rep = td_p / "rep.md"
            with mock.patch.object(SSR, "_fetch_api_json", side_effect=_fake_fetch):
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = SSR.main([
                    "--api",
                    "--url", "https://example.test",
                    "--key", "k123",
                    "--rugs-dir", str(td_p / "empty_rugs"),
                    "--data-dir", str(td_p),
                    "--models-dir", str(td_p),
                    "--target", "14",
                    "--out-json", str(out_json),
                    "--out-report", str(out_rep),
                ])
            self.assertEqual(rc, 0)
            pool = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(pool["summary"]["total_rugs"], 14)
            self.assertEqual(pool["source"], "api:https://example.test")
            self.assertTrue(out_rep.exists())


class TestGeminiShowcaseEnrichT141(unittest.TestCase):
    def test_parse_response_enforces_t013_draft_and_cleans_box_2d(self) -> None:
        raw_reply = """```json
        {
          "showcase_desc": {
            "status": "verified",
            "verified": true,
            "az": {
              "field_type": "Medalyonlu ara sahə",
              "medallions": "Üç şaquli göl",
              "borders": "Ana haşiyə və iki köməkçi zolaq",
              "palette": "Tünd göy, qırmızı, fil sümüyü",
              "features": "Zərif həndəsi konturlar",
              "summary": "Quba məktəbinə aid klassik kompozisiya."
            },
            "en": {
              "field_type": "Medallion field",
              "medallions": "Three axial medallions",
              "borders": "Main border with guard stripes",
              "palette": "Indigo, madder red, ivory",
              "features": "Crisp geometric outlines текст кириллица",
              "summary": "Classic Guba carpet layout."
            },
            "ru": {
              "field_type": "Медальонное поле",
              "medallions": "Три осевых гёля",
              "borders": "Главная кайма и две узкие полосы",
              "palette": "Индиго, мареновый красный, слоновая кость",
              "features": "Чёткий геометрический контур",
              "summary": "Классическая композиция губинской школы."
            }
          },
          "missing_motifs": [
            {"label": "already_marked", "zone": "field", "size_tier": "medium", "box_2d": [200, 200, 300, 300], "confidence": 0.95},
            {"label": "central_gol", "zone": "medallion", "size_tier": "large", "box_2d": [380, 340, 620, 660], "confidence": 0.91},
            {"label": "duplicate_gol_overlap", "zone": "medallion", "size_tier": "large", "box_2d": [385, 345, 615, 655], "confidence": 0.80},
            {"label": "border_s_motif", "zone": "ana_hashiye", "size_tier": "medium", "box_2d": [30, 120, 120, 220], "confidence": 0.84},
            {"label": "tiny_noise", "zone": "field", "size_tier": "medium", "box_2d": [100, 100, 105, 105], "confidence": 0.99}
          ]
        }
        ```"""
        existing = [{"id": "m1", "box": [0.20, 0.20, 0.10, 0.10], "status": "confirmed"}]
        parsed = GSE.parse_gemini_showcase_response(
            raw_reply,
            model_id="gemini-3.8-flash",
            existing_marks=existing,
            img_w=1200,
            img_h=1800,
        )
        desc = parsed["showcase_desc"]
        self.assertEqual(desc["status"], "draft")
        self.assertFalse(desc["verified"])
        self.assertTrue(desc["needs_human_review"])
        self.assertIsInstance(desc["az"], str)
        self.assertIsInstance(desc["en"], str)
        self.assertIsInstance(desc["ru"], str)
        self.assertTrue(desc["structured"]["en"].get("t013_cyrillic_warning"))
        self.assertNotRegex(desc["structured"]["en"]["features"], r"[Ѐ-ӿ]")
        self.assertNotRegex(desc["en"], r"[Ѐ-ӿ]")

        cands = parsed["candidates"]
        self.assertEqual(len(cands), 2)
        labels = [c["label"] for c in cands]
        self.assertEqual(labels, ["central_gol", "border_s_motif"])
        self.assertEqual(cands[0]["box"], [0.34, 0.38, 0.32, 0.24])
        self.assertEqual(cands[1]["zone"], "border")
        self.assertEqual(cands[1]["status"], "proposed")
        self.assertEqual(parsed["dropped_reasons"].get("overlap_existing_mark"), 1)
        self.assertEqual(parsed["dropped_reasons"].get("self_nms"), 1)
        self.assertEqual(parsed["dropped_reasons"].get("invalid_box_2d"), 1)

    def test_cross_check_with_scheme_bank_and_cost_calculation(self) -> None:
        rgb = np.zeros((1000, 1000, 3), dtype=np.uint8)
        card = {"id": "r_t141", "w": 1000, "h": 1000, "knots_10cm_width": 40, "knots_10cm_length": 40, "size": "50x50 cm"}
        cands = [{"label": "manqal", "zone": "field", "size_tier": "large", "box": [0.30, 0.30, 0.12, 0.10], "confidence": 0.9, "status": "proposed"}]

        def _mock_suggest(_bgr, _box, _sm, _est, _zone):
            return [
                {"id": "t99_bad_scale", "name": "TooBig", "motif": "big", "kw": 120, "kh": 120, "score": 0.99, "engine": "scheme_bridge_t108"},
                {"id": "t57_f01", "name": "Manqal", "motif": "manqal", "kw": 24, "kh": 20, "score": 0.87, "engine": "scheme_bridge_t108"},
            ]

        checked = GSE.cross_check_candidates_with_latif(rgb, cands, card, suggest_fn=_mock_suggest)
        self.assertTrue(checked[0]["scheme_bank_checked"])
        self.assertEqual(checked[0]["scheme"], "t57_f01")
        self.assertEqual(checked[0]["motif"], "manqal")
        self.assertEqual(checked[0]["est_knots_wh"], [24.0, 20.0])

        cost = GSE.estimate_cost_usd(72389, 11941, 44485, model_id="gemini-3.8-flash", batch=False)
        self.assertAlmostEqual(cost["cost_usd_standard"], 0.2659, places=4)
        self.assertAlmostEqual(cost["cost_usd_batch"], 0.133, places=3)

    def test_apply_to_rugs_saves_draft_and_cli_dry_run(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "cps" / "tools" / "gemini_showcase_enrich.py"), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        pool_count = len(json.loads((REPO_ROOT / "data" / "showcase_pool.json").read_text(encoding="utf-8")).get("items") or [])
        out = json.loads(proc.stdout)
        self.assertTrue(out["dry_run"])
        self.assertEqual(out["pool_rugs"], pool_count)
        self.assertTrue(out["all_desc_draft"])
        self.assertLess(out["projected_20_rugs"]["cost_usd_standard"], 2.0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rugs_dir = td_p / "rugs"
            rect_dir = td_p / "rug_rect"
            img_dir = td_p / "rug_img"
            rugs_dir.mkdir()
            rect_dir.mkdir()
            img_dir.mkdir()

            from PIL import Image
            Image.new("RGB", (400, 600), (140, 30, 30)).save(rect_dir / "r1.jpg")
            (rugs_dir / "r1.json").write_text(json.dumps(_make_card("r1", "guba")), encoding="utf-8")
            pool_p = td_p / "pool.json"
            pool_p.write_text(json.dumps({"items": [{"id": "r1", "school": "guba", "pilot": True}]}), encoding="utf-8")

            def _mock_infer(_bytes, _prompt):
                return json.dumps({
                    "showcase_desc": {"status": "verified", "az": {"summary": "Az"}, "en": {"summary": "En"}, "ru": {"summary": "Ru"}},
                    "missing_motifs": [{"label": "boteh", "zone": "field", "size_tier": "medium", "box_2d": [500, 500, 620, 620], "confidence": 0.85}],
                }), {"input": 1500, "output": 300, "thinking": 500}

            out_json = td_p / "enrich.json"
            out_cand = td_p / "cands.json"
            out_rep = td_p / "rep.md"
            GSE.run_enrichment(
                pool_path=pool_p,
                rugs_dir=rugs_dir,
                rect_dir=rect_dir,
                img_dir=img_dir,
                bundle_path=td_p / "missing_bundle.json",
                apply_to_rugs=True,
                add_proposed_marks=True,
                out_json=out_json,
                out_candidates=out_cand,
                out_report=out_rep,
                infer_fn=_mock_infer,
            )
            saved_card = json.loads((rugs_dir / "r1.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_card["showcase_desc"]["status"], "draft")
            self.assertFalse(saved_card["showcase_desc"]["verified"])
            self.assertEqual(saved_card["marks"][-1]["status"], "proposed")
            cand_pack = json.loads(out_cand.read_text(encoding="utf-8"))
            self.assertEqual(cand_pack["status"], "proposed")
            self.assertEqual(cand_pack["total"], 1)


class TestColabShowcaseT142(unittest.TestCase):
    def test_t131_colab_showcase_dry_run(self) -> None:
        script = REPO_ROOT / "cps" / "tools" / "colab" / "t131_geco2_dinov3_t1_colab.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--dry-run", "--showcase"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        pool_count = len(json.loads((REPO_ROOT / "data" / "showcase_pool.json").read_text(encoding="utf-8")).get("items") or [])
        out = json.loads(proc.stdout)
        self.assertTrue(out["dry_run"])
        self.assertTrue(out["showcase"])
        self.assertEqual(out["test_groups"], 99)
        self.assertEqual(out["showcase_rugs"], pool_count)
        self.assertGreater(out["showcase_groups"], 0)
        self.assertGreater(out["showcase_proposals"], 0)

    def test_t114_colab_showcase_dry_run(self) -> None:
        script = REPO_ROOT / "cps" / "tools" / "colab" / "t114_birefnet_edge_colab.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--dry-run", "--showcase"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        pool_count = len(json.loads((REPO_ROOT / "data" / "showcase_pool.json").read_text(encoding="utf-8")).get("items") or [])
        out = json.loads(proc.stdout)
        self.assertTrue(out["dry_run"])
        self.assertTrue(out["showcase"])
        self.assertEqual(out["t5_test"]["n"], 30)
        self.assertEqual(out["showcase_rugs"], pool_count)
        self.assertGreaterEqual(out["showcase_checked"], 20)
        self.assertLessEqual(out["showcase_checked"], pool_count)


class TestSmartVlmShowcaseT146(unittest.TestCase):
    def test_borderline_school_arbitration_t013_draft_and_flash_comparison(self) -> None:
        from cps.tools import smart_vlm_showcase as SVS

        card_baku = _make_card("r_baku", "baku")
        card_guba = _make_card("r_guba", "guba")
        self.assertTrue(SVS.is_borderline_school_case(card_baku, {"school": "baku"}))
        self.assertTrue(SVS.is_borderline_school_case(card_guba, {"school": "ganja", "raw_school": "ganja-gazakh"}))
        self.assertFalse(SVS.is_borderline_school_case(card_guba, {"school": "guba", "raw_school": "guba"}))

        raw_reply = json.dumps({
            "school_arbitration": {
                "vlm_school": "shirvan",
                "alternative_school": "baku",
                "verdict": "reclassify_suggested",
                "confidence": 0.88,
                "diagnostic_features": ["Crisp diagonal field lattice", "Maraza-style stepped medallions", "Kufic main border"],
                "reasoning_ru": "Чёткая диагональная решётка поля и куфическая кайма ближе к Ширвану.",
                "reasoning_en": "Diagonal field lattice and Kufic border point to Shirvan кириллица.",
            },
            "showcase_desc": {
                "status": "verified",
                "az": {"field_type": "Şəbəkəli ara sahə", "summary": "Şirvan üslubunda xalça."},
                "en": {"field_type": "Lattice field", "summary": "Crisp Shirvan lattice текст."},
                "ru": {"field_type": "Решётчатое поле", "summary": "Ковёр ширванской школы."},
            },
            "missing_motifs": [
                {"label": "matched_gol", "zone": "field", "size_tier": "large", "complexity": "medium", "box_2d": [400, 400, 560, 560], "confidence": 0.90},
                {"label": "complex_peacock", "zone": "field", "size_tier": "small", "complexity": "complex", "box_2d": [220, 620, 310, 710], "confidence": 0.86},
            ],
        })
        parsed = SVS.parse_smart_vlm_response(
            raw_reply,
            model_id="gemini-3.8-pro",
            assigned_school="baku",
            raw_school="baku",
            existing_marks=[],
            img_w=1200,
            img_h=1600,
        )
        arb = parsed["school_arbitration"]
        self.assertEqual(arb["vlm_school"], "shirvan")
        self.assertTrue(arb["disagrees"])
        self.assertTrue(arb["is_contested_pair"])
        self.assertNotRegex(arb["reasoning_en"], r"[Ѐ-ӿ]")

        desc = parsed["showcase_desc"]
        self.assertEqual(desc["status"], "draft")
        self.assertFalse(desc["verified"])
        self.assertNotRegex(desc["en"], r"[Ѐ-ӿ]")

        flash_item = {
            "rid": "r_baku",
            "candidates": [
                {"label": "flash_gol", "box": [0.40, 0.40, 0.16, 0.16]},
                {"label": "flash_only_border", "box": [0.05, 0.05, 0.08, 0.08]},
            ],
        }
        cmp_res = SVS.compare_with_t141_flash(parsed["candidates"], flash_item, iou_thr=0.40)
        self.assertEqual(cmp_res["matched_flash"], 1)
        self.assertEqual(cmp_res["new_vs_flash"], 1)
        self.assertEqual(cmp_res["complex_new"], 1)
        self.assertEqual(cmp_res["flash_only"], 1)

    def test_smart_vlm_dry_run_and_mocked_pipeline(self) -> None:
        from cps.tools import smart_vlm_showcase as SVS
        from PIL import Image

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "cps" / "tools" / "smart_vlm_showcase.py"), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        pool_count = len(json.loads((REPO_ROOT / "data" / "showcase_pool.json").read_text(encoding="utf-8")).get("items") or [])
        self.assertTrue(out["dry_run"])
        self.assertEqual(out["pool_rugs"], pool_count)
        self.assertTrue(out["all_desc_draft"])
        self.assertGreater(out["arbitration_summary"]["contested_pairs"], 0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rugs_dir = td_p / "rugs"
            rect_dir = td_p / "rug_rect"
            img_dir = td_p / "rug_img"
            rugs_dir.mkdir()
            rect_dir.mkdir()
            img_dir.mkdir()
            Image.new("RGB", (600, 900), (120, 40, 40)).save(rect_dir / "r_baku.jpg")
            (rugs_dir / "r_baku.json").write_text(json.dumps(_make_card("r_baku", "baku")), encoding="utf-8")
            pool_p = td_p / "pool.json"
            pool_p.write_text(json.dumps({"items": [{"id": "r_baku", "school": "baku", "pilot": True}]}), encoding="utf-8")
            t141_p = td_p / "t141.json"
            t141_p.write_text(json.dumps({"items": [{"rid": "r_baku", "candidates": [{"label": "flash_box", "box": [0.05, 0.05, 0.10, 0.10]}]}]}), encoding="utf-8")

            def _mock_infer(_bytes, _prompt):
                return SVS._mock_smart_vlm_response({"id": "r_baku", "school": "baku"}, {"school": "baku"}), {"input": 1200, "output": 500, "thinking": 400, "provider": "gemini", "model": "gemini-3.8-pro"}

            out_json = td_p / "t146.json"
            out_cands = td_p / "t146_cands.json"
            out_rep = td_p / "t146.md"
            payload = SVS.run_smart_vlm_showcase(
                pool_path=pool_p,
                rugs_dir=rugs_dir,
                rect_dir=rect_dir,
                img_dir=img_dir,
                bundle_path=td_p / "missing_bundle.json",
                t141_json_path=t141_p,
                provider="gemini",
                model_id="gemini-3.8-pro",
                out_json=out_json,
                out_candidates=out_cands,
                out_report=out_rep,
                infer_fn=_mock_infer,
            )
            self.assertEqual(payload["processed_rugs"], 1)
            self.assertTrue(payload["all_desc_draft"])
            self.assertTrue(out_rep.exists())
            rep_txt = out_rep.read_text(encoding="utf-8")
            self.assertIn("Арбитраж спорных школ", rep_txt)
            self.assertIn("r_baku", rep_txt)
            self.assertTrue(out_json.exists())
            self.assertTrue(out_cands.exists())


if __name__ == "__main__":
    unittest.main()
