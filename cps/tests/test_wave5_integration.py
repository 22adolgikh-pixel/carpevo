"""Unit tests for Wave 5 T-124 (Studio/Passport integration of T-108+T-113, T-109, T-115) & T-125 (batch import + T-114 epoch fix)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

CPS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CPS_DIR.parent


class TestWave5Integration(unittest.TestCase):
    def test_scheme_bridge_t108_and_motif_names_t109_with_fallback(self) -> None:
        from cps import wool_scheme_search as WSS

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bridge_p = td_p / "scheme_bridge_t108.npz"
            motif_p = td_p / "motif_names_t109.npz"

            # 1. Missing bridge bank -> falls back cleanly to wool_mlp_bank.npz
            s_missing = WSS.WoolSchemeSearcher(bank_path=bridge_p, fallback_path=WSS.DEFAULT_BANK_PATH)
            self.assertTrue(s_missing.available())
            q768 = np.random.RandomState(1).randn(4, 768).astype(np.float32)
            res_fb = s_missing.search_from_emb(q768, limit=3)
            self.assertEqual(len(res_fb), 3)
            self.assertEqual(res_fb[0]["engine"], "wool_mlp")

            # 2. Present 384-d scheme_bridge_t108.npz -> uses scheme_bridge_t108 for 384-d queries,
            #    and falls back cleanly to wool_mlp_bank.npz for 768-d queries!
            bank_384 = np.zeros((2, 2, 384), dtype=np.float16)
            bank_384[0, :, 0] = 1.0
            bank_384[1, :, 1] = 1.0
            np.savez_compressed(
                bridge_p,
                bank=bank_384,
                ids=np.array(["s_alpha", "s_beta"]),
                wh=np.array([[20, 20], [30, 30]], dtype=np.int32),
                motifs=np.array(["buta", "ulduz"]),
                families=np.array(["f1", "f2"]),
                engine=np.array("scheme_bridge_t108"),
            )
            s_bridge = WSS.WoolSchemeSearcher(bank_path=bridge_p, fallback_path=WSS.DEFAULT_BANK_PATH)
            q384 = np.zeros((1, 384), dtype=np.float32)
            q384[0, 1] = 1.0
            res_b = s_bridge.search_from_emb(q384, limit=2)
            self.assertEqual(res_b[0]["id"], "s_beta")
            self.assertEqual(res_b[0]["engine"], "scheme_bridge_t108")

            # Incompatible 768-d query gracefully falls back to wool_mlp_bank.npz
            res_cross = s_bridge.search_from_emb(q768, limit=2)
            self.assertEqual(res_cross[0]["engine"], "wool_mlp")

            # 3. MotifNamesBank T-109
            mb_empty = WSS.MotifNamesBank(bank_path=motif_p)
            self.assertFalse(mb_empty.available())
            self.assertEqual(mb_empty.predict_from_emb(q384), [])

            embs = np.zeros((3, 384), dtype=np.float16)
            embs[0, 0] = 1.0
            embs[1, 0] = 1.0
            embs[2, 1] = 1.0
            np.savez_compressed(
                motif_p,
                embs=embs,
                motifs=np.array(["buta", "buta", "ulduz"]),
                names=np.array(["Buta", "Buta", "Ulduz"]),
                schemes=np.array(["s_alpha", "s_alpha", "s_beta"]),
            )
            mb = WSS.MotifNamesBank(bank_path=motif_p)
            self.assertTrue(mb.available())
            q_buta = np.zeros((1, 384), dtype=np.float32)
            q_buta[0, 0] = 1.0
            preds = mb.predict_from_emb(q_buta, limit=2)
            self.assertEqual(preds[0]["motif"], "buta")
            self.assertEqual(preds[0]["engine"], "motif_names_t109")

    def test_passport_has_t115_school_suggest_hook(self) -> None:
        html = (CPS_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn("/school_suggest", html)
        self.assertIn("rgT115Sch", html)
        self.assertIn("motifs_t109", html)

    def test_wave5_batch_import_endpoint_and_cli(self) -> None:
        from cps import studio_extensions
        from cps.tools.colab import run_wave5_catalog_batch

        # Dry run via CLI
        res = subprocess.run(
            [sys.executable, str(CPS_DIR / "tools" / "colab" / "run_wave5_catalog_batch.py"), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        dry_json = json.loads(res.stdout)
        self.assertTrue(dry_json["dry_run"])
        self.assertIn("export_t108_bank", dry_json["stages"])

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            work_dir = Path(td) / "work"
            rugs_dir = data_dir / "rugs"
            data_dir.mkdir(); work_dir.mkdir(); rugs_dir.mkdir()
            (rugs_dir / "r_b1.json").write_text(json.dumps({
                "id": "r_b1",
                "w": 600,
                "h": 900,
                "marks": [{"id": "mk1", "box": [0.2, 0.2, 0.2, 0.2], "status": "confirmed"}],
            }), encoding="utf-8")

            app = FastAPI()
            studio_extensions.install_extensions(app, str(data_dir), str(work_dir), d_rugs=str(rugs_dir))
            client = TestClient(app)

            payload = {
                "rugs": {
                    "r_b1": {
                        "school_suggest": {
                            "school": "karabakh",
                            "confidence": 0.91,
                            "top3": [{"school": "karabakh", "p": 0.91}],
                            "why": "T-115 DINOv3 + структура (91%)",
                            "source": "t115_batch_dinov3",
                        },
                        "marks": {
                            "mk1": {
                                "scheme_cands": [{"id": "t14_f02", "motif": "buta", "score": 0.88}],
                                "motif_cands": [{"motif": "buta", "name": "Buta", "score": 0.93}],
                            }
                        },
                    }
                }
            }
            r_imp = client.post("/api/open/wave5_batch_import", json=payload)
            self.assertEqual(r_imp.status_code, 200)
            self.assertEqual(r_imp.json()["rugs_updated"], 1)
            self.assertEqual(r_imp.json()["marks_updated"], 1)

            # /school_suggest now serves the imported T-115 DINOv3 batch prediction
            r_sg = client.get("/api/rugs/r_b1/school_suggest")
            self.assertEqual(r_sg.status_code, 200)
            sg = r_sg.json()
            self.assertTrue(sg["batch"])
            self.assertEqual(sg["school"], "karabakh")
            self.assertEqual(sg["source"], "t115_batch_dinov3")

            # CLI --import path also works
            pkg_file = Path(td) / "pkg.json"
            pkg_file.write_text(json.dumps(payload), encoding="utf-8")
            subprocess.check_call([
                sys.executable,
                str(CPS_DIR / "tools" / "colab" / "run_wave5_catalog_batch.py"),
                "--import",
                str(pkg_file),
                "--data-dir",
                str(data_dir),
            ])
            rug_saved = json.loads((rugs_dir / "r_b1.json").read_text(encoding="utf-8"))
            self.assertEqual(rug_saved["marks"][0]["scheme_cands"][0]["id"], "t14_f02")

    def test_t114_epoch_selection_criterion(self) -> None:
        from cps.tools.colab import t114_birefnet_edge_colab as T114

        zero_shot = {"le1": 0.72, "le2": 0.80, "all_sides_le1": 0.60, "fringe_ends_le1": 0.60}
        ep_better_sides = {"le1": 0.70, "le2": 0.90, "all_sides_le1": 0.767, "fringe_ends_le1": 0.833}
        ep_worse_sides = {"le1": 0.73, "le2": 0.85, "all_sides_le1": 0.62, "fringe_ends_le1": 0.60}

        # Epoch maximizing all_sides<=1% + fringe_ends<=1% must win over slightly higher worst<=1%
        self.assertTrue(T114.is_better_epoch(ep_better_sides, zero_shot))
        self.assertTrue(T114.is_better_epoch(ep_better_sides, ep_worse_sides))
        self.assertFalse(T114.is_better_epoch(ep_worse_sides, ep_better_sides))


if __name__ == "__main__":
    unittest.main()
