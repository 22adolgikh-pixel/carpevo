"""T-158: кандидаты детектора в проекте — проверки контракта, ручные правки, повторный поиск, отмена."""
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

CPS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CPS)]
import border_guides  # noqa: E402
import recon  # noqa: E402

META = {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "w": 400, "h": 600, "fix_t": 0}
RECT = recon.rect_info(META)
LAYOUT = {"field": {"curves": {"left": [50], "right": [80], "top": [60], "bot": [60]}, "w": 400, "h": 600},
          "bands": {"cuts": [0.5], "rings": ["minor", "main"]}}
FIELD = [50, 60, 270, 480]


def image():
    img = np.full((600, 400, 3), 60, np.uint8)
    for d in (20, 40):                      # сплошные линии на глубине 20 и 40 px от края по всем сторонам
        for sl in (np.s_[d:d + 4, :], np.s_[600 - d - 4:600 - d, :], np.s_[:, d:d + 4], np.s_[:, 400 - d - 4:400 - d]):
            img[sl] = (230, 230, 230)
    img[60:540, 50:320] = (30, 90, 160)
    return img


def contract(**kw):
    c = border_guides.detect_rug_guides(image(), rug_id="r", rect_version=RECT["key"],
                                        field_bounds={"ix": 80 / 400, "iy": 60 / 600})
    c.update(kw)
    return c


def act(p, action, rect=RECT, **kw):
    return recon.apply_action(p, {"action": action, "base_rev": p["rev"] if p else 0, **kw},
                              rid="r", rect=rect, layout=LAYOUT, user="u")


def found():
    return act(act(None, "create"), "search", contract=contract())


def lines(p, side):
    return [c for c in p["candidates"]["items"] if c["side"] == side]


@pytest.mark.parametrize("change,code", [({"rug_id": "x"}, "contract_rug"), ({"rect_version": "old"}, "contract_rect"),
                                         ({"image_size_px": [800, 1200]}, "size_mismatch"),
                                         ({"version": "demo"}, "bad_contract"), ({"sides": {"top": 1}}, "bad_contract")])
def test_foreign_or_broken_result_is_rejected(change, code):
    p = act(None, "create")
    with pytest.raises(recon.ReconError) as e:
        act(p, "search", contract=contract(**change))
    assert e.value.code == code


def test_candidates_use_half_open_rect_px_and_stay_in_the_border():
    p = found()
    assert {c["side"] for c in p["candidates"]["items"]} == set(recon.SIDES)
    m = recon._margins(p["frame"], 400, 600)
    for c in p["candidates"]["items"]:
        assert c["lo"] < c["hi"]
        assert recon._in_border(c["side"], (c["lo"] + c["hi"]) / 2, m, 400, 600, 2), c
    assert any(abs((c["lo"] + c["hi"]) / 2 - 578) <= 3 for c in lines(p, "bottom"))     # нижняя — не «bot»


def test_edits_survive_repeat_search_and_undo():
    p = found()
    a, b = lines(p, "top")[:2]
    p = act(p, "guide_accept", id=a["id"])
    p = act(p, "guide_delete", id=b["id"])
    p = act(p, "guide_add", side="left", pos=10)
    moved = lines(p, "right")[0]
    p = act(p, "guide_move", id=moved["id"], pos=(moved["lo"] + moved["hi"]) / 2 - 10)
    before = p["guides"]
    again = act(p, "search", contract=contract())
    assert again["guides"] == before
    for g in before:
        for seg in (g, g["origin"]):
            if seg:
                assert not any(abs((c["lo"] + c["hi"] - seg["lo"] - seg["hi"]) / 2) <= recon.SAME_LINE_PX
                               for c in lines(again, g["side"]))
    assert [g["removed"] for g in again["guides"]] == [False, True, False, False]
    back = act(again, "undo")
    assert back["candidates"] == p["candidates"] and back["guides"] == before


def test_lock_and_ids():
    p = act(act(None, "create"), "guide_add", side="top", pos=10)
    gid = p["guides"][0]["id"]
    assert p["guides"][0]["band_id"] == p["frame"]["bands"][0]["id"] and p["guides"][0]["a0"] == FIELD[0]
    p = act(p, "guide_lock", id=gid, locked=True)
    for action, kw in (("guide_move", {"pos": 12}), ("guide_delete", {})):
        with pytest.raises(recon.ReconError) as e:
            act(p, action, id=gid, **kw)
        assert e.value.code == "locked"
    p = act(act(p, "guide_lock", id=gid, locked=False), "guide_delete", id=gid)
    assert p["guides"] == []
    assert act(p, "guide_add", side="top", pos=10)["guides"][0]["id"] != gid


@pytest.mark.parametrize("kw", [{"side": "top", "pos": 300}, {"side": "bot", "pos": 10},
                                {"side": "left", "pos": "x"}, {"side": "top", "pos": float("nan")}])
def test_bad_manual_line(kw):
    with pytest.raises(recon.ReconError):
        act(act(None, "create"), "guide_add", **kw)


def test_after_rect_change_old_lines_can_only_be_deleted():
    p = act(act(None, "create"), "guide_add", side="top", pos=10)
    moved = recon.rect_info(dict(META, quad=[[0.1, 0], [1, 0], [1, 1], [0, 1]]))
    with pytest.raises(recon.ReconError) as e:
        act(p, "guide_add", rect=moved, side="top", pos=20)
    assert e.value.code == "rect_changed"
    p = act(p, "refresh", rect=moved)
    with pytest.raises(recon.ReconError) as e:
        act(p, "guide_move", rect=moved, id="g0", pos=20)
    assert e.value.code == "old_guide"
    assert act(p, "guide_delete", rect=moved, id="g0")["guides"] == []


def test_server_searches_its_own_image(tmp_path):
    app, img = FastAPI(), image()
    recon.install(app, str(tmp_path), lambda rid: {"id": rid, "layout": LAYOUT}, lambda rid: META,
                  lambda req: "u", lambda rid: img)
    c = TestClient(app)
    c.post("/api/rugs/r/recon", json={"action": "create", "base_rev": 0})
    d = c.post("/api/rugs/r/recon", json={"action": "search", "base_rev": 1, "contract": {"version": "evil"}}).json()
    assert d["project"]["candidates"]["items"]
    assert c.get("/api/rugs/r/recon").json()["project"]["candidates"] == d["project"]["candidates"]
    img = img[:300]
    r = c.post("/api/rugs/r/recon", json={"action": "search", "base_rev": 2})
    assert r.status_code == 409 and r.json()["code"] == "no_image"
