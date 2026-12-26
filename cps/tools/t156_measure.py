#!/usr/bin/env python3
"""T-156: замер «до/после» на синтетической копии. Боевые данные не читает и не пишет.

    python cps/tools/t156_measure.py <путь к папке cps нужной версии>

Один и тот же сценарий для старого и нового кода: «положительно оценить 7 из 10 пар»,
затем «сохранить раскраску в карточке», затем «один эталон из редактора».
"""
import json
import os
import sys
import tempfile
from pathlib import Path

cps = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(cps), str(cps / "tools")]
os.environ["CPS_NO_SCHED"] = "1"

import numpy as np  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

import calibrate_schemefit as CS  # noqa: E402
import rugs  # noqa: E402
import showcase_pool as SHP  # noqa: E402

try:
    import recolor_etalons as RE  # есть только в новой версии
except ImportError:
    RE = None

ROWS, PAL = ["0110", "1221", "1221", "0110"], ["#f5f0e6", "#9a2b25", "#1f3152"]
root = Path(tempfile.mkdtemp())
data, work = root / "data", root / "work"
for d in (data / "rugs", data / "rug_img", data / "out", work):
    d.mkdir(parents=True)
(work / "t01_f01.json").write_text(json.dumps({"id": "t01_f01", "palette": PAL, "matrix": {"w": 4, "h": 4, "rows": ROWS}}))
rgb = np.full((600, 600, 3), (165, 48, 42), np.uint8)
rgb[180:420, 180:420] = (31, 49, 82)
Image.fromarray(rgb).save(data / "rug_img" / "r1.jpg", quality=95)
marks = [{"id": f"m{i}", "box": [0.2 + i * 0.005, 0.2, 0.55, 0.55], "zone": "field", "status": "confirmed",
          "scheme": "t01_f01"} for i in range(10)]
rug_path = data / "rugs" / "r1.json"
rug_path.write_text(json.dumps({"id": "r1", "title": "S", "w": 1600, "h": 1200, "frame": "whole",
                                "layout": {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "quad_status": "confirmed"},
                                "marks": marks}))
app = FastAPI()
rugs.install(app, str(data), str(work))
c = TestClient(app)
log = data / "recolor_etalons.jsonl"


def rug():
    return json.loads(rug_path.read_text(encoding="utf-8"))


def calibrator():
    keys = {(r["rid"], r["mark_id"]) for r in CS.load_etalons_multi([log])}
    decided = RE.load_state([log]).decided if RE else set()
    keys |= {(r["rid"], r["mark_id"]) for r in CS._scan_rugs_manual_recolors(data / "rugs")} - decided
    return len(keys)


def step5():
    kw = dict(rid="r1", etalon_rids=SHP.load_recolor_etalon_rids(data))
    if RE:
        kw["decided_pairs"] = SHP.load_recolor_decided_pairs(data)
    return next(x for x in SHP.evaluate_rug_checklist(rug(), **kw)["checklist"] if x["key"] == "recolor_pbr")["done"]


def measure():
    m = c.get("/api/micro/mission").json()
    return {"строк_JSONL": len([x for x in log.read_text(encoding="utf-8").split("\n") if x]) if log.exists() else 0,
            "меток_с_recolor": sum(1 for x in rug()["marks"] if x.get("recolor")),
            "набор_калибратора": calibrator(),
            "очередь_/m": m["left"]["recolor"],
            "счётчик_миссии": next(g for g in m["goals"] if g["id"] == "recolor")["done"],
            "шаг5_витрины": step5()}


out = {"0 начало": measure()}
items = c.get("/api/revision/recolors", params={"status": "pending", "rect_hires": 0}).json()["items"][:7]
if RE:
    res = c.post("/api/revision/recolors/review", json={"batch": "measure", "action": "quick.accept", "items": [
        {k: i[k] for k in ("rid", "mark_id", "scheme", "ver")} for i in items]})
else:
    res = c.post("/api/revision/recolors/bulk", json={"action": "etalon", "items": [
        {"rid": i["rid"], "mark_id": i["mark_id"], "scheme": i["scheme"],
         "palette": i["preview"]["palette"], "rows": i["preview"]["rows"]} for i in items]})
assert res.status_code == 200, res.text
out["1 положительная оценка 7 из 10"] = measure()

r = rug()
r["marks"][7]["recolor"] = {"palette": PAL, "rows": ROWS}
assert c.post("/api/rugs/r1", json={"marks": r["marks"]}).status_code == 200
out["2 + раскраска m7 сохранена в карточке"] = measure()

res = c.post("/api/rugs/r1/recolor_save", json={"mark_id": "m8", "scheme": "t01_f01", "palette": PAL,
                                               "rows": ROWS, "box": marks[8]["box"], "verified": True})
assert res.status_code == 200, res.text
out["3 + один эталон из редактора (m8)"] = measure()
print(json.dumps(out, ensure_ascii=False, indent=1))
