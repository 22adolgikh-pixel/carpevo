"""Unit tests for Wave 6 T-136 ('Сверка узоров' cross-catalog reconciliation)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

CPS_DIR = Path(__file__).resolve().parents[1]
if str(CPS_DIR) not in sys.path:
    sys.path.insert(0, str(CPS_DIR))


def _make_reconcile_app(td: str):
    os.environ["CPS_NO_SCHED"] = "1"
    data_dir = Path(td) / "data"
    work_dir = Path(td) / "work"
    rugs_dir = data_dir / "rugs"
    for p in (data_dir, work_dir, rugs_dir):
        p.mkdir(parents=True, exist_ok=True)

    (work_dir / "t99_f01.json").write_text(json.dumps({
        "id": "t99_f01",
        "meta": {"name_az": "Buta", "translation": "Бута", "motif": "buta", "border": False},
        "palette": ["#f5f0e6", "#a62c28"],
        "matrix": {"w": 4, "h": 4, "rows": ["0110", "1111", "1111", "0110"]},
    }), encoding="utf-8")

    (work_dir / "t02_b01.json").write_text(json.dumps({
        "id": "t02_b01",
        "meta": {"name_az": "Zəncir", "translation": "Цепочка", "motif": "chain", "border": True},
        "palette": ["#f5f0e6", "#1f3152"],
        "matrix": {"w": 4, "h": 4, "rows": ["1111", "1001", "1001", "1111"]},
    }), encoding="utf-8")

    (data_dir / "motif_dict.json").write_text(json.dumps({
        "items": [
            {"id": "buta", "az": "Buta", "ru": "Бута"},
            {"id": "chain", "az": "Zəncir", "ru": "Цепочка"},
            {"id": "medallion", "az": "Göl", "ru": "Медальон"},
        ]
    }), encoding="utf-8")

    (rugs_dir / "rug_a.json").write_text(json.dumps({
        "id": "rug_a",
        "title": "Shirvan 1890",
        "school": "shirvan",
        "marks": [
            {
                "id": "m1",
                "box": [0.1, 0.1, 0.3, 0.3],
                "zone": "field",
                "status": "confirmed",
                "certainty": "sure",
                "motif": "buta",
                "scheme": "t99_f01",
                "score": 0.92,
            },
            {
                "id": "m2",
                "box": [0.02, 0.02, 0.2, 0.12],
                "zone": "border",
                "status": "confirmed",
                "certainty": "sure",
                "motif": "chain",
                "scheme": "t02_b01",
                "score": 0.88,
            },
            {
                "id": "m_rej",
                "box": [0.5, 0.5, 0.6, 0.6],
                "zone": "field",
                "status": "rejected",
                "motif": "buta",
                "scheme": "t99_f01",
            },
        ],
    }), encoding="utf-8")

    (rugs_dir / "rug_b.json").write_text(json.dumps({
        "id": "rug_b",
        "title": "Quba 1905",
        "school": "guba",
        "marks": [
            {
                "id": "m3",
                "box": [0.2, 0.2, 0.4, 0.4],
                "zone": "field",
                "status": "proposed",
                "certainty": "unsure",
                "motif": "buta",
                "scheme_cands": [{"id": "t99_f01", "score": 0.81}],
            },
            {
                "id": "m4",
                "box": [0.3, 0.3, 0.7, 0.7],
                "zone": "medallion",
                "status": "confirmed",
                "certainty": "sure",
                "motif": "abbasi",
            },
        ],
    }), encoding="utf-8")

    # Hidden / dup rugs must be excluded
    (rugs_dir / "rug_hidden.json").write_text(json.dumps({
        "id": "rug_hidden",
        "hidden": "bad",
        "marks": [{"id": "mh", "box": [0.1, 0.1, 0.2, 0.2], "zone": "field", "scheme": "t99_f01", "status": "confirmed"}],
    }), encoding="utf-8")

    saved_calls = []

    def fake_save(rug_obj: dict) -> None:
        rid = str(rug_obj.get("id") or "")
        saved_calls.append(rid)
        (rugs_dir / f"{rid}.json").write_text(json.dumps(rug_obj, ensure_ascii=False), encoding="utf-8")

    import studio_extensions as SE
    app = FastAPI()
    app.state._rugs_internals = {"save": fake_save}
    SE.install_extensions(app, str(data_dir), str(work_dir))
    return app, rugs_dir, saved_calls


class TestMotifReconcile(unittest.TestCase):
    def test_reconcile_grouping_filters_and_disputes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _, _ = _make_reconcile_app(td)
            client = TestClient(app)

            r_all = client.get("/api/motifs/reconcile")
            self.assertEqual(r_all.status_code, 200)
            body = r_all.json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["counts"], {"all": 3, "field": 2, "border": 1, "dispute": 1})

            by_key = {g["key"]: g for g in body["groups"]}
            self.assertIn("scheme:t99_f01", by_key)
            self.assertIn("scheme:t02_b01", by_key)
            self.assertIn("motif:abbasi", by_key)

            g_buta = by_key["scheme:t99_f01"]
            self.assertEqual(g_buta["total_crops"], 2)  # rejected and hidden excluded
            self.assertEqual(g_buta["rug_count"], 2)
            self.assertEqual(g_buta["confirmed_count"], 1)
            self.assertEqual(g_buta["proposed_count"], 1)
            self.assertTrue(g_buta["has_dispute"])
            self.assertIn("/api/patterns/t99_f01/pbr_preview.png", g_buta["pbr_img"])
            self.assertEqual(g_buta["scheme_img"], "/out/t99_f01_x12.png")

            r_border = client.get("/api/motifs/reconcile?zone=border")
            self.assertEqual(r_border.status_code, 200)
            self.assertEqual([g["key"] for g in r_border.json()["groups"]], ["scheme:t02_b01"])

            r_disp = client.get("/api/motifs/reconcile?zone=dispute")
            self.assertEqual(r_disp.status_code, 200)
            self.assertEqual([g["key"] for g in r_disp.json()["groups"]], ["scheme:t99_f01"])

            r_q = client.get("/api/motifs/reconcile?q=Аббаси")
            self.assertEqual(r_q.status_code, 200)
            self.assertEqual([g["key"] for g in r_q.json()["groups"]], ["motif:abbasi"])

    def test_reconcile_confirm_and_detach_actions_persist(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, rugs_dir, saved_calls = _make_reconcile_app(td)
            client = TestClient(app)

            # Confirm proposed mark m3 on rug_b using candidate scheme t99_f01
            r_ok = client.post("/api/motifs/reconcile/action", json={
                "rid": "rug_b",
                "mark_id": "m3",
                "action": "confirm",
            })
            self.assertEqual(r_ok.status_code, 200, r_ok.text)
            m3 = r_ok.json()["mark"]
            self.assertEqual(m3["status"], "confirmed")
            self.assertEqual(m3["certainty"], "sure")
            self.assertEqual(m3["scheme"], "t99_f01")
            self.assertEqual(saved_calls[-1], "rug_b")

            # After confirming, dispute count drops to 0
            r_after = client.get("/api/motifs/reconcile").json()
            self.assertEqual(r_after["counts"]["dispute"], 0)

            # Detach scheme from m1 on rug_a
            r_det = client.post("/api/motifs/reconcile/action", json={
                "rid": "rug_a",
                "mark_id": "m1",
                "action": "detach",
            })
            self.assertEqual(r_det.status_code, 200, r_det.text)
            self.assertEqual(r_det.json()["mark"]["scheme"], "")
            saved_a = json.loads((rugs_dir / "rug_a.json").read_text(encoding="utf-8"))
            m1_saved = next(m for m in saved_a["marks"] if m["id"] == "m1")
            self.assertEqual(m1_saved["scheme"], "")

            # Bulk action (confirm), then detach one back to proposed to test purge_proposed
            r_bulk = client.post("/api/motifs/reconcile/bulk", json={
                "action": "confirm",
                "items": [{"rid": "rug_a", "mark_id": "m1", "scheme": "t01_f01"}],
            })
            self.assertEqual(r_bulk.status_code, 200)
            self.assertEqual(r_bulk.json()["updated"], 1)
            client.post("/api/motifs/reconcile/action", json={"rid": "rug_a", "mark_id": "m1", "action": "detach"})

            # Add a proposed mark on rug_a to verify purge_proposed removes only proposed marks
            ra = json.loads((rugs_dir / "rug_a.json").read_text(encoding="utf-8"))
            ra["marks"].append({"id": "m_prop", "box": [0.1, 0.1, 0.2, 0.2], "zone": "other", "status": "proposed"})
            (rugs_dir / "rug_a.json").write_text(json.dumps(ra), encoding="utf-8")

            # Purge proposed: dry_run first, then real purge (keeps confirmed marks)
            p_dry = client.post("/api/motifs/reconcile/purge_proposed", json={"mode": "all_proposed", "dry_run": True})
            self.assertEqual(p_dry.status_code, 200)
            self.assertTrue(p_dry.json()["dry_run"])
            self.assertGreaterEqual(p_dry.json()["removed_proposed"], 1)
            kept_before = p_dry.json()["kept_confirmed"]
            self.assertGreaterEqual(kept_before, 1)

            p_real = client.post("/api/motifs/reconcile/purge_proposed", json={"mode": "all_proposed", "dry_run": False})
            self.assertEqual(p_real.status_code, 200)
            self.assertFalse(p_real.json()["dry_run"])
            self.assertEqual(p_real.json()["removed_proposed"], p_dry.json()["removed_proposed"])
            self.assertEqual(p_real.json()["kept_confirmed"], kept_before)

            p_after = client.post("/api/motifs/reconcile/purge_proposed", json={"mode": "all_proposed", "dry_run": True})
            self.assertEqual(p_after.json()["removed_proposed"], 0)
            self.assertEqual(p_after.json()["kept_confirmed"], kept_before)

            # Invalid action -> 400; missing rug -> 404
            self.assertEqual(
                client.post("/api/motifs/reconcile/action", json={"rid": "rug_a", "mark_id": "m1", "action": "bogus"}).status_code,
                400,
            )
            self.assertEqual(
                client.post("/api/motifs/reconcile/action", json={"rid": "no_such", "mark_id": "m1", "action": "confirm"}).status_code,
                404,
            )

    def test_studio_html_has_reconcile_section_and_actions(self) -> None:
        html = (CPS_DIR / "index.html").read_text(encoding="utf-8")
        for token in (
            'id="tab-reconcile"',
            "d.id='rcnScr'",
            "async function rcnOpen()",
            "/api/motifs/reconcile",
            "/api/motifs/reconcile/action",
            "/api/motifs/reconcile/bulk",
            'id="rcnBulkBar"',
            'class="rcn-chk"',
            "['all','Все',",
            "['field','Поле',",
            "['border','Кайма',",
            "['dispute','Спорные',",
            "✓ подтвердить склейку",
            "✗ отцепить схему",
            "🎨 раскрасить",
            "↗ открыть ковёр",
        ):
            self.assertIn(token, html, f"missing T-136 token in cps/index.html: {token}")


if __name__ == "__main__":
    unittest.main()
