"""T-157: модель проекта реконструкции — координаты, версии, отмена, устаревание, API."""
import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recon  # noqa: E402

META = {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "w": 1000, "h": 1600, "fix_t": 0}
LAYOUT = {"field": {"curves": {"left": [50, 50], "right": [50], "top": [60], "bot": [60]}, "w": 500, "h": 600},
          "bands": {"cuts": [0.5], "rings": ["minor", "main"]}}


def make(**kw):
    rect = recon.rect_info(META)
    return recon.apply_action(None, {"action": "create", "base_rev": 0}, rid="r", rect=rect, layout=LAYOUT, user="u"), rect


def act(p, rect, action, layout=LAYOUT, **kw):
    return recon.apply_action(p, {"action": action, "base_rev": p["rev"], **kw}, rid="r", rect=rect, layout=layout, user="u")


def test_frame_in_rect_pixels():
    p, _ = make()
    assert p["frame"]["field"] == [100, 160, 800, 1280]
    assert p["frame"]["bands"][0] == {"id": "b0", "ring": "minor", "outer": [0, 0, 1000, 1600], "inner": [50, 80, 900, 1440]}


def test_axes_are_independent_and_roundtrip():
    p, rect = make()
    p = act(p, rect, "scale", scale={"x": {"period_px": 60, "cells_per_period": 6}, "y": {"px_per_cell": 12, "confirmed": True}})
    assert (p["scale"]["x"]["px_per_cell"], p["scale"]["x"]["status"]) == (10, "conditional")
    assert p["scale"]["y"]["status"] == "confirmed"
    assert recon.px_to_cell(p, 200, 400) == [10, 20]
    assert recon.cell_to_px(p, 10, 20) == [200, 400]


def test_knots_need_two_confirmed_axes():
    p, rect = make()
    with pytest.raises(recon.ReconError):
        act(p, rect, "scale", scale={"x": {"px_per_cell": 10}, "y": {"px_per_cell": 10, "confirmed": True},
                                     "knots": {"x_per_cell": 1, "y_per_cell": 1, "confirmed": True}})


@pytest.mark.parametrize("bad", [-1, 0, "nan", "inf", "x"])
def test_bad_numbers_rejected(bad):
    p, rect = make()
    with pytest.raises(recon.ReconError):
        act(p, rect, "scale", scale={"x": {"px_per_cell": bad}})


def test_t165_import_is_never_confirmed():
    p, rect = make()
    contract = {"version": "t165_scale_v1", "image_size_px": [1000, 1600],
                "axes": {"x": {"period_px": 80, "cells_per_period": 8, "px_per_cell": 10, "status": "confirmed"},
                         "y": {"period_px": None}}}
    p = act(p, rect, "import_t165", contract=contract)
    assert p["scale"]["x"]["status"] == "conditional" and p["scale"]["y"]["status"] == "undefined"
    with pytest.raises(recon.ReconError):
        act(p, rect, "import_t165", contract=dict(contract, image_size_px=[500, 800]))


def test_changed_rect_keeps_project_until_explicit_refresh():
    p, rect = make()
    p = act(p, rect, "scale", scale={"x": {"px_per_cell": 10}})
    moved = recon.rect_info(dict(META, quad=[[0.1, 0], [1, 0], [1, 1], [0, 1]]))
    assert recon.stale_flags(p, moved, LAYOUT) == {"rect": True, "layout": False}
    with pytest.raises(recon.ReconError) as e:
        act(p, moved, "scale", scale={"x": {"px_per_cell": 11}})
    assert e.value.code == "rect_changed"
    q = act(p, moved, "refresh")
    assert q["rect"]["key"] == moved["key"] and q["scale"]["x"]["px_per_cell"] is None
    back = act(q, moved, "undo")
    assert back["rect"] == p["rect"] and back["scale"] == p["scale"]


def test_stale_revision_is_rejected():
    p, rect = make()
    with pytest.raises(recon.ReconError) as e:
        recon.apply_action(p, {"action": "undo", "base_rev": 0}, rid="r", rect=rect, layout=LAYOUT, user="u")
    assert e.value.code == "conflict"


def test_api_persists_and_leaves_card_untouched(tmp_path):
    rug = {"id": "r", "layout": LAYOUT}
    before = json.dumps(rug)
    app = FastAPI()
    recon.install(app, str(tmp_path), lambda rid: rug if rid == "r" else None, lambda rid: META, lambda req: "u")
    c = TestClient(app)
    assert c.get("/api/rugs/r/recon").json()["project"] is None
    assert not (tmp_path / "recon").exists()                       # открытие вкладки ничего не пишет
    assert c.post("/api/rugs/r/recon", json={"action": "create", "base_rev": 0}).status_code == 200
    d = c.get("/api/rugs/r/recon").json()
    assert d["project"]["rev"] == 1 and d["stale"] == {"rect": False, "layout": False}
    assert c.post("/api/rugs/r/recon", json={"action": "create", "base_rev": 0}).status_code == 409
    assert c.get("/api/rugs/zz/recon").status_code == 404
    assert json.dumps(rug) == before
    (tmp_path / "recon" / "r.json").write_text("{")                # битый файл не затирается
    assert c.post("/api/rugs/r/recon", json={"action": "create", "base_rev": 0}).status_code == 500
    assert (tmp_path / "recon" / "r.json").read_text() == "{"
