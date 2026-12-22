"""T-156: браузерный сценарий ревизии раскрасок на временной копии и синтетических данных.

Нужны playwright и Chromium (или CPS_CHROME=/путь/к/chrome); без них тест пропускается.
CPS_SHOTS=<папка> — сохранить снимки экрана.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

CPS_DIR = Path(__file__).resolve().parents[1]
SHOTS = os.environ.get("CPS_SHOTS")


def make_data(data: Path, n: int = 10) -> None:
    for d in (data / "rugs", data / "rug_img", data / "work"):
        d.mkdir(parents=True, exist_ok=True)
    (data / "work" / "t01_f01.json").write_text(json.dumps({
        "id": "t01_f01", "meta": {"name_az": "Buta"}, "palette": ["#f5f0e6", "#9a2b25", "#1f3152"],
        "matrix": {"w": 8, "h": 8, "rows": ["00111100", "01122110", "11222211", "12222221",
                                             "12222221", "11222211", "01122110", "00111100"]}}), encoding="utf-8")
    rgb = np.full((600, 600, 3), (165, 48, 42), np.uint8)
    rgb[180:420, 180:420] = (31, 49, 82)
    rgb[260:340, 260:340] = (230, 220, 200)
    Image.fromarray(rgb).save(data / "rug_img" / "r1.jpg", quality=95)
    marks = [{"id": f"m{i}", "box": [0.2 + i * 0.005, 0.2, 0.55, 0.55], "zone": "field",
              "status": "confirmed", "scheme": "t01_f01"} for i in range(n)]
    (data / "rugs" / "r1.json").write_text(json.dumps({
        "id": "r1", "title": "Synthetic", "w": 1600, "h": 1200, "frame": "whole",
        "layout": {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "quad_status": "confirmed"},
        "marks": marks}), encoding="utf-8")


def _launch(pw):
    exe = os.environ.get("CPS_CHROME")
    return pw.chromium.launch(**({"executable_path": exe, "args": ["--no-sandbox"]} if exe else {}))


class RecolorReviewUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from playwright.sync_api import sync_playwright
            cls.pw = sync_playwright().start()
            cls.br = _launch(cls.pw)
        except Exception as e:  # noqa: BLE001
            raise unittest.SkipTest(f"нет браузера: {e}")
        cls.tmp = Path(tempfile.mkdtemp(prefix="t156_ui_"))
        app = cls.tmp / "cps"
        shutil.copytree(CPS_DIR, app, ignore=shutil.ignore_patterns(
            "tests", "__pycache__", "data", "rug_lib", "rug_img", "rugs", "rug_thumbs"))
        cls.data = app / "data"
        make_data(cls.data)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cls.url = f"http://127.0.0.1:{port}/"
        env = {**os.environ, "CPS_RUGS_TEST": "1", "CPS_PASSWORD": "", "CPS_GITHUB_TOKEN": "",
               "CPS_NO_SCHED": "1", "CPS_MOTIF_FAKE": "1", "CPS_SAM": "0", "CPS_VLM_MOCK": "1"}
        cls.log = open(cls.tmp / "server.log", "w")
        cls.srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend:app", "--port", str(port)],
                                   cwd=app, env=env, stdout=cls.log, stderr=subprocess.STDOUT)
        for _ in range(120):
            try:
                urllib.request.urlopen(cls.url + "api/rugs", timeout=5).read()
                break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        else:
            raise RuntimeError("сервер не запустился")

    @classmethod
    def tearDownClass(cls):
        cls.br.close()
        cls.pw.stop()
        cls.srv.terminate()
        cls.srv.wait(10)
        cls.log.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def shot(self, pg, name):
        if SHOTS:
            Path(SHOTS).mkdir(parents=True, exist_ok=True)
            pg.screenshot(path=f"{SHOTS}/{name}.png")

    def open_tab(self, pg):
        pg.goto(self.url)
        pg.wait_for_function("typeof rcnOpen==='function'")
        pg.wait_for_timeout(1200)
        pg.evaluate("(async()=>{RCN.tab='recolors';await rcnOpen();})()")
        pg.wait_for_selector("#rcnRcGood")

    def etalons(self):
        p = self.data / "recolor_etalons.jsonl"
        return p.read_text(encoding="utf-8").split("\n")[:-1] if p.exists() else []

    def count(self, pg, key):
        return pg.locator(f'[data-rcs="{key}"]').inner_text().split("(")[1].rstrip(")")

    def test_flow(self):
        errors = []
        pg = self.br.new_page(viewport={"width": 1500, "height": 900})
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("dialog", lambda d: d.accept())
        card = (self.data / "rugs" / "r1.json").read_bytes()
        self.open_tab(pg)
        self.assertEqual(self.count(pg, "pending"), "10")
        self.assertTrue(pg.locator("#rcnRcGood").is_disabled())

        boxes = pg.locator(".rcn-chk")
        for i in range(7):
            boxes.nth(i).check()
        self.assertIn("(7)", pg.locator("#rcnRcGood").inner_text())
        self.shot(pg, "01_selected_7_of_10")
        pg.click("#rcnRcGood")
        pg.wait_for_function("document.querySelector('[data-rcs=accepted]').textContent.includes('(7)')")
        self.assertEqual(self.count(pg, "pending"), "3")
        self.assertEqual(self.etalons(), [])
        self.assertEqual((self.data / "rugs" / "r1.json").read_bytes(), card)
        self.shot(pg, "02_three_left")

        self.open_tab(pg)  # F5
        self.assertEqual((self.count(pg, "pending"), self.count(pg, "accepted")), ("3", "7"))
        pg.keyboard.press("Control+z")  # отмена без мыши
        pg.wait_for_function("document.querySelector('[data-rcs=pending]').textContent.includes('(10)')")

        pg.locator(".rcncrop").first.focus()
        pg.keyboard.press("f")
        pg.wait_for_function("document.querySelector('[data-rcs=fix]').textContent.includes('(1)')")

        for lang, word in (("az", "Gözləyir"), ("en", "Pending"), ("ru", "Ожидают")):
            pg.select_option("#langSel", lang)
            pg.wait_for_function(f"document.querySelector('[data-rcs=pending]').textContent.includes('{word}')")
            self.shot(pg, f"03_lang_{lang}")

        pg.set_viewport_size({"width": 390, "height": 740})
        pg.wait_for_timeout(500)
        self.shot(pg, "04_small_screen")
        self.assertLessEqual(pg.evaluate("Math.max(...[...document.querySelectorAll('#rcnBulkBar button')].map(b=>b.getBoundingClientRect().right))"), 390)
        btn = pg.locator('[data-rc-act="accept"]').first
        btn.scroll_into_view_if_needed()
        box = btn.bounding_box()
        self.assertTrue(box and box["x"] >= 0 and box["x"] + box["width"] <= 390, box)
        pg.set_viewport_size({"width": 1500, "height": 900})

        # редактор: «Сохранить» — палитра проекта, «В эталон» — отдельно
        pg.locator("[data-rc-edit]").first.click()
        pg.wait_for_selector("#rcRefBtn")
        self.shot(pg, "05_editor")
        pg.click("#rcSaveBtn")
        pg.wait_for_function("document.getElementById('rcStatusNote').textContent.includes('Палитра проекта')")
        self.assertEqual(self.etalons(), [])
        styled = [m for m in json.loads((self.data / "rugs" / "r1.json").read_text(encoding="utf-8"))["marks"]
                  if m.get("recolor")]
        self.assertEqual([m["recolor"]["purpose"] for m in styled], ["style"])
        pg.click("#rcRefBtn")
        pg.wait_for_function("document.getElementById('rcStatusNote').textContent.includes('эталоны')")
        self.assertEqual(len(self.etalons()), 1)
        pg.click("#mClose")
        pg.click("#mClose") if pg.locator("#mClose").is_visible() else None

        self.open_tab(pg)
        pg.click('[data-rcs="etalon"]')
        pg.wait_for_selector("[data-rc-revoke]")
        self.shot(pg, "06_reference_tab")
        pg.click("[data-rc-revoke]")
        pg.wait_for_function("document.querySelector('[data-rcs=etalon]').textContent.includes('(0)')")
        self.assertEqual(len(self.etalons()), 2)

        m = self.br.new_page(viewport={"width": 390, "height": 800})
        m.on("pageerror", lambda e: errors.append(str(e)))
        m.goto(self.url + "m?k=recolor")
        m.wait_for_selector("#rcOk", timeout=20000)
        self.shot(m, "07_phone")
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
