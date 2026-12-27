"""T-179: постоянные ID полос, v1 → v2, чтение новой версии, отмена по общему списку ключей, копия."""
import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

CPS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CPS), str(CPS / "tools")]
import recon  # noqa: E402
import recon_backup as RB  # noqa: E402

META = {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "w": 1000, "h": 1600, "fix_t": 0}
RECT = recon.rect_info(META)


def layout(cuts, margins=(50, 50, 60, 60)):
    left, right, top, bot = margins
    return {"field": {"curves": {"left": [left], "right": [right], "top": [top], "bot": [bot]}, "w": 500, "h": 600},
            "bands": {"cuts": list(cuts), "rings": ["minor"] * (len(cuts) + 1)}}


def act(p, action, lay, rect=RECT, **kw):
    return recon.apply_action(p, {"action": action, "base_rev": p["rev"] if p else 0, **kw},
                              rid="r", rect=rect, layout=lay, user="u")


def ids(p):
    return [b["id"] for b in p["frame"]["bands"]]


def test_side_geometry_is_half_open_rect_px():
    p = act(None, "create", layout([0.5], margins=(50, 100, 60, 30)))
    s = p["frame"]["bands"][0]["sides"]
    assert set(s) == set(recon.SIDES)
    assert s == {"top": [0, 80], "bottom": [1560, 1600], "left": [0, 50], "right": [900, 1000]}
    inner = p["frame"]["bands"][1]["sides"]
    assert inner["top"] == [80, 160] and inner["right"] == [800, 900]     # hi внешней = lo следующей


@pytest.mark.parametrize("before,after,kept,gone", [
    ([0.5], [0.25, 0.5], {2: "b1"}, {"b0"}),                 # разделили внешнюю: внутренняя сохраняет ID
    ([0.5], [0.5, 0.75], {0: "b0"}, {"b1"}),                 # разделили внутреннюю
    ([0.3, 0.6], [0.6], {1: "b2"}, {"b0", "b1"}),            # слили две внешние
    ([0.3, 0.6], [0.35, 0.6], {0: "b0", 1: "b1", 2: "b2"}, set()),   # подвинули границу
    ([0.3, 0.6], [0.3, 0.6], {0: "b0", 1: "b1", 2: "b2"}, set()),
])
def test_band_ids_survive_divider_changes(before, after, kept, gone):
    p = act(None, "create", layout(before))
    q = act(p, "refresh", layout(after))
    assert {i: ids(q)[i] for i in kept} == kept
    assert set(q["retired"]) == gone and not gone & set(ids(q))
    fresh = [i for n, i in enumerate(ids(q)) if n not in kept]
    assert not set(fresh) & set(ids(p))                      # новые полосы не берут старые ID


def test_ids_survive_field_redraw_and_are_never_reused():
    p = act(None, "create", layout([0.5]))
    q = act(p, "refresh", layout([0.5], margins=(70, 70, 90, 90)))
    assert ids(q) == ids(p) and not q["retired"]
    q = act(q, "refresh", layout([0.25, 0.5], margins=(70, 70, 90, 90)))
    first = set(ids(q))
    back = act(q, "undo", layout([0.5]))
    again = act(back, "refresh", layout([0.75, 0.9]))
    assert not (set(ids(again)) - {"b0", "b1"}) & first


def test_undo_restores_every_state_key_and_refresh_keeps_guides():
    p = act(None, "create", layout([0.5]))
    p["guides"] = [{"id": "g1", "side": "top", "lo": 10, "hi": 12, "band_id": "b0", "locked": True,
                    "rect_key": RECT["key"]}]
    p["candidates"] = {"rect_key": RECT["key"], "items": [{"id": "c1"}]}
    q = act(p, "refresh", layout([0.25, 0.5]))
    assert q["guides"] == p["guides"] and q["guides"][0]["band_id"] == "b0" and "b0" in q["retired"]
    moved = recon.rect_info(dict(META, quad=[[0.1, 0], [1, 0], [1, 1], [0, 1]]))
    m = act(q, "refresh", layout([0.25, 0.5]), rect=moved)
    assert m["guides"] == p["guides"] and m["candidates"] is None
    back = act(act(m, "undo", layout([0.5])), "undo", layout([0.5]))
    assert {k: back[k] for k in recon.STATE_KEYS} == {k: p[k] for k in recon.STATE_KEYS}
    assert back["history"] == [] and set(q["history"][0]) == set(recon.STATE_KEYS)


def v1(lay):
    """Файл, каким его писал #66."""
    p = act(None, "create", lay)
    p = act(p, "scale", lay, scale={"x": {"px_per_cell": 10}})
    for state in [p, *p["history"]]:
        for n, b in enumerate(state["frame"]["bands"]):
            b.pop("sides")
            b["id"] = f"b{n}"
        for k in ("guides", "candidates", "retired"):
            state.pop(k)
    p.pop("next_band")
    p["v"] = 1
    return p


def api(data, lay):
    app = FastAPI()
    recon.install(app, str(data), lambda rid: {"id": rid, "layout": lay}, lambda rid: META, lambda req: "u")
    return TestClient(app)


def test_v1_opens_without_write_then_saves_v2_and_survives_backup(tmp_path):
    lay, data = layout([0.5]), tmp_path / "data"
    (data / "recon").mkdir(parents=True)
    path = data / "recon" / "r.json"
    path.write_text(json.dumps(v1(lay)))
    before = path.read_bytes()
    c = api(data, lay)
    d = c.get("/api/rugs/r/recon").json()
    assert d["project"]["v"] == recon.VERSION and [b["id"] for b in d["project"]["frame"]["bands"]] == ["b0", "b1"]
    assert d["stale"] == {"rect": False, "layout": False} and d["can_undo"] and not d["readonly"]
    assert path.read_bytes() == before
    d = c.post("/api/rugs/r/recon", json={"action": "undo", "base_rev": 2}).json()
    saved = json.loads(path.read_text())
    assert saved["v"] == recon.VERSION and saved["next_band"] == 2 and saved["rev"] == 3
    RB.snapshot(data, tmp_path / "copy")
    target = Path(RB.restore(tmp_path / "copy", tmp_path / "new")["data"])
    assert (target / "recon" / "r.json").read_bytes() == path.read_bytes()
    assert api(target, lay).get("/api/rugs/r/recon").json()["project"] == d["project"]


@pytest.mark.parametrize("version", [recon.VERSION + 1, "3", None])
def test_newer_version_is_read_only(tmp_path, version):
    (tmp_path / "recon").mkdir()
    path = tmp_path / "recon" / "r.json"
    path.write_text(json.dumps({"v": version, "rid": "r", "rev": 7, "future": {"x": 1}, "history": []}))
    before = path.read_bytes()
    c = api(tmp_path, layout([0.5]))
    d = c.get("/api/rugs/r/recon").json()
    assert d["readonly"] and d["project"]["future"] == {"x": 1}
    for action in ("undo", "refresh", "scale", "create"):
        r = c.post("/api/rugs/r/recon", json={"action": action, "base_rev": 7, "scale": {}})
        assert r.status_code == 409 and r.json()["code"] == "newer_version"
    assert path.read_bytes() == before


def test_backup_rejects_v2_without_state_keys(tmp_path):
    p = act(None, "create", layout([0.5]))
    path = tmp_path / "r.json"
    path.write_text(json.dumps(p))
    RB.check_project(path)
    path.write_text(json.dumps({k: v for k, v in p.items() if k != "guides"}))
    with pytest.raises(RuntimeError):
        RB.check_project(path)
