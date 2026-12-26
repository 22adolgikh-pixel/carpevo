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
    assert p["frame"]["bands"][0] == {"id": "b0", "ring": "minor", "outer": [0, 0, 1000, 1600], "inner": [50, 80, 900, 1440],
                                     "sides": {"top": [0, 80], "right": [950, 1000], "bottom": [1520, 1600], "left": [0, 50]}}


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


def contract(rect, **kw):
    """Настоящий ответ build_scale_contract из PR #61 @ 2496136: X — 10/30 px, конфликт поля, ручная фиксация."""
    c = json.loads((Path(__file__).parent / "fixtures" / "t165_contract_conflict.json").read_text())
    c.update(rect_version=rect["key"], **kw)
    return c


@pytest.mark.parametrize("change,code", [({"rug_id": "other"}, "contract_rug"), ({"rug_id": None}, "contract_rug"),
                                         ({"rect_version": "obsolete"}, "contract_rect"), ({"rect_version": None}, "contract_rect"),
                                         ({"image_size_px": [500, 800]}, "size_mismatch"), ({"axes": {"x": 1}}, "bad_contract"),
                                         ({"field_check": {"v": float("nan")}}, "bad_contract")])
def test_foreign_or_broken_contract_changes_nothing(change, code):
    p, rect = make()
    before = json.dumps(p)
    c = contract(rect)
    c.update(change)
    with pytest.raises(recon.ReconError) as e:
        act(p, rect, "import_t165", contract=c)
    assert e.value.code == code and json.dumps(p) == before


def test_t165_variants_conflict_lock_survive_import_manual_save_and_undo():
    p, rect = make()
    c = contract(rect)
    q = act(p, rect, "import_t165", contract=c)
    assert q["scale"]["t165"] == c                                   # всё происхождение как есть
    assert [o["period_px"] for o in q["scale"]["t165"]["axes"]["x"]["options"]] == [10, 30]
    assert q["scale"]["t165"]["field_check"]["field_conflict"] and q["scale"]["t165"]["manual_lock"]["locked"]
    assert q["scale"]["x"]["status"] == "undefined" and q["scale"]["x"]["px_per_cell"] is None   # не среднее 20
    assert q["scale"]["y"]["status"] == "conditional" and q["scale"]["y"]["px_per_cell"] == 3     # фиксация не подтверждает
    m = act(q, rect, "scale", scale={"x": {"px_per_cell": 2, "confirmed": True}, "y": {"px_per_cell": 3}})
    assert m["scale"]["source"] == "manual" and m["scale"]["t165"] == c
    assert act(m, rect, "undo")["scale"] == q["scale"]
    assert "t165" not in act(q, rect, "undo")["scale"]


def test_import_never_changes_confirmed_axis_or_knots():
    p, rect = make()
    ax = {"px_per_cell": 7, "confirmed": True}
    p = act(p, rect, "scale", scale={"x": ax, "y": ax, "knots": {"x_per_cell": 1, "y_per_cell": 1, "confirmed": True}})
    q = act(p, rect, "import_t165", contract=contract(rect))
    assert (q["scale"]["x"], q["scale"]["y"], q["scale"]["knots"]) == (p["scale"]["x"], p["scale"]["y"], p["scale"]["knots"])
    assert q["scale"]["t165"]["axes"]["x"]["side_conflict"]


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
    imported = contract(d["rect"])
    assert c.post("/api/rugs/r/recon", json={"action": "import_t165", "base_rev": 1, "contract": imported}).status_code == 200
    assert c.get("/api/rugs/r/recon").json()["project"]["scale"]["t165"] == imported
    assert c.post("/api/rugs/r/recon", json=[1]).status_code == 400
    assert c.get("/api/rugs/zz/recon").status_code == 404
    assert json.dumps(rug) == before
    (tmp_path / "recon" / "r.json").write_text("{")                # битый файл не затирается
    assert c.post("/api/rugs/r/recon", json={"action": "create", "base_rev": 0}).status_code == 500
    assert (tmp_path / "recon" / "r.json").read_text() == "{"
