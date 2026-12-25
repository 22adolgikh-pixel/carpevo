"""T-160: схемы на центральном поле — копия схемы, экземпляры, палитра, симметрия и повтор, отмена, v4 → v5."""
import itertools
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
import recon_field as F  # noqa: E402
import recon_schemes  # noqa: E402

META = {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "w": 400, "h": 600, "fix_t": 0}
RECT = recon.rect_info(META)
LAYOUT = {"field": {"curves": {"left": [50], "right": [50], "top": [60], "bot": [60]}, "w": 400, "h": 600},
          "bands": {"cuts": [0.5], "rings": ["minor", "main"]}}          # поле 50…350 × 60…540, центр 200, 300
SCHEMES = {"a": {"id": "a", "rows": ["1..2", ".11", "1"], "w": 4, "h": 3, "palette": ["#FFFFFF", "#000000", "#ff0000"],
                 "name": "А", "name_az": "", "source": "книга", "local": True}}


def act(p, action, rect=RECT, layout=LAYOUT, **kw):
    return recon.apply_action(p, {"action": action, "base_rev": p["rev"] if p else 0, **kw},
                              rid="r", rect=rect, layout=layout, user="u", scheme=lambda i: SCHEMES.get(i))


def place(p=None, **kw):
    g = {"x": 100, "y": 100, "sx": 5, "sy": 4, **kw}
    return act(p or act(None, "create"), "field_place", scheme="a", items=[g])


def fails(p, code, action, **kw):
    before = json.dumps(p)
    with pytest.raises(recon.ReconError) as e:
        act(p, action, **kw)
    assert e.value.code == code, e.value
    assert json.dumps(p) == before


def geom(x):
    return tuple(x[k] for k in F.GEOM)


def by_place(p):
    return {(x["k"], x["m"]): x for x in p["field_items"]}


def test_source_copy_instances_and_palettes_are_separate():
    original = json.dumps(SCHEMES)
    p = place(place(), x=200)
    assert len(p["field_sources"]) == 1 and len(p["field_items"]) == 2
    s, (a, b) = p["field_sources"][0], p["field_items"]
    assert s["rows"] == ["1..2", ".11.", "1..."] and s["palette"] == ["#ffffff", "#000000", "#ff0000"]
    q = act(p, "field_update", id=a["id"], palette=["#111111", "#222222", "#333333"])
    assert q["field_items"][0]["palette"][0] == "#111111" and q["field_items"][1]["palette"] is None
    assert q["field_sources"] == p["field_sources"] and json.dumps(SCHEMES) == original
    q = act(q, "field_update", id=a["id"], palette=None)
    assert q["field_items"][0]["palette"] is None
    fails(p, "bad_link", "field_update", id=a["id"], palette=["#111111"])


def test_scheme_changed_in_studio_does_not_change_the_project():
    p = place()
    old = SCHEMES["a"]
    try:
        SCHEMES["a"] = dict(old, rows=["2222", "2222", "2222"])
        q = place(p, x=200)
    finally:
        SCHEMES["a"] = old
    assert [s["rows"][0] for s in q["field_sources"]] == ["1..2", "2222"]
    assert q["field_items"][0]["source"] != q["field_items"][1]["source"]


@pytest.mark.parametrize("angle,size", [(0, (20, 12)), (90, (15, 16)), (180, (20, 12)), (270, (15, 16))])
def test_cell_size_belongs_to_rug_axes(angle, size):
    p = place(angle=angle)
    assert F.size(p["field_items"][0], p["field_sources"][0]) == size


def picture(item, src):
    """Клетки экземпляра на ковре: (x, y) центра клетки → знак. Эталон порядка «отразить, потом повернуть»."""
    out, (w, h) = {}, F.size(item, src)
    for r, row in enumerate(src["rows"]):
        for c, ch in enumerate(row):
            u, v = c + .5 - src["w"] / 2, r + .5 - src["h"] / 2
            if item["flip"]:
                u = -u
            for _ in range(item["angle"] // 90):
                u, v = -v, u
            out[round(item["x"] + w / 2 + u * item["sx"], 3), round(item["y"] + h / 2 + v * item["sy"], 3)] = ch
    return out


@pytest.mark.parametrize("angle,flip", list(itertools.product((0, 90, 180, 270), (0, 1))))
def test_pair_is_a_true_mirror_image(angle, flip):
    p = place(angle=angle, flip=flip)
    p = act(p, "field_set", id=p["field_items"][0]["id"], axis="both")
    x, src = by_place(p), p["field_sources"][0]
    base = picture(x[0, 0], src)
    assert picture(x[0, 1], src) == {(round(400 - a, 3), b): c for (a, b), c in base.items()}
    assert picture(x[0, 2], src) == {(a, round(600 - b, 3)): c for (a, b), c in base.items()}
    assert picture(x[0, 3], src) == {(round(400 - a, 3), round(600 - b, 3)): c for (a, b), c in base.items()}


@pytest.mark.parametrize("alt,axis,angle", list(itertools.product((False, True), F.AXES, (0, 90))))
def test_member_and_base_are_inverse(alt, axis, angle):
    src = {"w": 4, "h": 3}
    rule = {"axis": axis, "count": 4, "dx": 7, "dy": 90, "alt": alt, "ax": 190, "ay": 310}
    base = {"x": 80, "y": 90, "sx": 5, "sy": 4, "angle": angle, "flip": 1}
    for k, m in itertools.product(range(4), range(4)):
        assert F.base_of(F.member(base, src, rule, k, m), src, rule, k, m) == base


def test_repeat_with_pairs_edit_all_edit_one_and_return():
    p = place()
    p = act(p, "field_set", id="p1", axis="v", count=3, dx=0, dy=120)
    assert len(p["field_items"]) == 6 and len(p["field_sets"]) == 1
    x = by_place(p)
    assert [x[k, 0]["y"] for k in range(3)] == [100, 220, 340] and x[2, 1]["x"] == 280 and x[2, 1]["flip"] == 1
    # правка отражённого экземпляра для всей связи: исходный сдвигается зеркально
    q = act(p, "field_update", id=x[1, 1]["id"], scope="set", x=270)
    y = by_place(q)
    assert all(y[k, 0]["x"] == 110 and y[k, 1]["x"] == 270 for k in range(3))
    # правка одного: остальные на месте, следующая общая правка его не двигает
    one = y[2, 0]["id"]
    r = act(q, "field_update", id=one, x=120, y=350)
    assert by_place(r)[2, 0]["own"] and all(geom(by_place(r)[key]) == geom(v) for key, v in y.items() if key != (2, 0))
    r = act(r, "field_update", id=y[0, 0]["id"], scope="set", sx=6)
    assert by_place(r)[2, 0]["x"] == 120 and by_place(r)[2, 0]["sx"] == 5 and by_place(r)[1, 1]["sx"] == 6
    r = act(r, "field_update", id=one, own=False)
    assert not by_place(r)[2, 0]["own"] and geom(by_place(r)[2, 0]) == (110, 340, 6, 4, 0, 0)
    # уменьшили число повторов, затем связь распущена
    r = act(r, "field_set", id=y[0, 0]["id"], count=2)
    assert len(r["field_items"]) == 4
    u = act(r, "field_unlink", id=y[0, 0]["id"])
    assert len(u["field_items"]) == 4 and not u["field_sets"] and all(v["set"] is None for v in u["field_items"])


def test_alternate_copies_are_mirrored_in_place():
    p = act(place(), "field_set", id="p1", count=3, dx=0, dy=100, alt=True)
    x = by_place(p)
    assert [x[k, 0]["flip"] for k in range(3)] == [0, 1, 0] and len({v["x"] for v in x.values()}) == 1


def test_palette_scope_one_and_set():
    p = act(place(), "field_set", id="p1", axis="v")
    a, b = p["field_items"]
    c1, c2 = ["#010101"] * 3, ["#020202"] * 3
    p = act(p, "field_update", id=a["id"], scope="set", palette=c1)
    p = act(p, "field_update", id=b["id"], palette=c2, ground="none")
    assert [(x["palette"], x["ground"], x["own"]) for x in p["field_items"]] == [(c1, "inside", False), (c2, "none", False)]


def test_only_central_field():
    p = act(None, "create")
    for x, y in ((0, 100), (345, 100), (100, 10), (100, 550)):
        fails(p, "outside_field", "field_place", scheme="a", items=[{"x": x, "y": y, "sx": 5, "sy": 4}])
    p = place(p)
    fails(p, "outside_field", "field_update", id="p1", x=0)
    fails(p, "outside_field", "field_set", id="p1", count=5, dy=120)


@pytest.mark.parametrize("kw", [{"x": "a"}, {"x": float("nan")}, {"x": True}, {"sx": 0}, {"sy": 1000}, {"angle": 45}, {"flip": 2}])
def test_bad_geometry(kw):
    fails(act(None, "create"), "bad_field", "field_place", scheme="a",
          items=[{"x": 100, "y": 100, "sx": 5, "sy": 4, **kw}])


def test_bad_requests():
    p = place()
    fails(p, "no_matrix", "field_place", scheme="нет", items=[{"x": 100, "y": 100, "sx": 5, "sy": 4}])
    fails(p, "bad_field", "field_place", scheme="a", items=[])
    fails(p, "no_item", "field_update", id="p99", x=1)
    for kw in ({"axis": "x"}, {"axis": ["v"]}, {"count": 0}, {"count": 2.5}, {"count": 3}, {"count": 999, "dy": 1}):
        fails(p, "bad_field", "field_set", id="p1", **kw)
    fails(p, "bad_field", "field_update", id="p1", ground="x")
    fails(p, "bad_field", "field_update", id="p1", scope="all", x=101)


def test_delete_one_of_set_restore_and_delete_all():
    p = act(place(), "field_set", id="p1", count=3, dy=100)
    p = act(p, "field_delete", id="p1")
    assert [x["off"] for x in p["field_items"]] == [True, False, False]
    q = act(p, "field_update", id="p1", off=False)
    assert not any(x["off"] for x in q["field_items"])
    q = act(p, "field_set", id="p3", count=1)                     # остался только скрытый исходный — он возвращается
    assert len(q["field_items"]) == 1 and not q["field_items"][0]["off"] and not q["field_sets"]
    q = act(p, "field_delete", id="p3", scope="set")
    assert not q["field_items"] and not q["field_sets"]


def test_undo_copy_and_opacity():
    p = place()
    q = act(p, "field_copy", id="p1", dx=30, dy=0)
    assert q["field_items"][1]["x"] == 130 and q["field_items"][1]["set"] is None
    n = len(q["history"])
    q = act(q, "field_view", ids=["p1"], opacity=0.4)
    assert q["view"] == {"p1": 0.4} and len(q["history"]) == n
    u = act(q, "undo")
    assert u["field_items"] == p["field_items"] and u["view"] == {"p1": 0.4}
    u = act(u, "undo")
    assert not u["field_items"]
    fails(p, "no_item", "field_view", ids=["p7"], opacity=1)


def test_sources_live_while_history_needs_them():
    p = act(place(), "field_delete", id="p1")
    assert not p["field_items"] and p["field_sources"]
    assert act(p, "undo")["field_items"][0]["source"] == p["field_sources"][0]["id"]
    for n in range(recon.HISTORY_MAX + 1):
        p = act(p, "scale", scale={"x": {"px_per_cell": n + 1}})
    assert not p["field_sources"]
    assert "field_sources" not in p["history"][0], "матрицы не копируются в каждую запись истории"


def test_new_rectification_never_moves_items():
    p = place()
    rect = recon.rect_info(dict(META, quad=[[0.1, 0], [1, 0], [1, 1], [0, 1]]))
    fails(p, "rect_changed", "field_update", rect=rect, id="p1", x=110)
    q = act(p, "refresh", rect=rect)
    assert q["field_items"] == p["field_items"]
    fails(q, "old_item", "field_update", rect=rect, id="p1", x=110)
    assert not act(q, "field_delete", rect=rect, id="p1")["field_items"]


def test_borders_are_untouched_and_undo_is_shared():
    p = act(None, "create")
    for pos in (10, 40):
        p = act(p, "guide_add", side="top", pos=pos)
    p = act(p, "link_apply", source={"kind": "scheme", "id": "a"}, sides=[{"a": "g0", "b": "g1"}])
    q = act(place(p), "field_set", id="p1", axis="v")
    assert all(q[k] == p[k] for k in ("guides", "repeats", "links", "frame", "scale"))
    q = act(act(q, "undo"), "undo")
    assert q["repeats"] == p["repeats"] and not q["field_items"]


def test_v4_project_opens_and_upgrades_only_on_action(tmp_path):
    p = act(act(None, "create"), "guide_add", side="top", pos=10)
    for s in (p, *p["history"]):
        s.pop("field_items"), s.pop("field_sets")
    p.pop("next_field"), p.pop("field_sources")
    p["v"] = 4
    before = json.dumps(p)
    app = FastAPI()
    recon.save_project(str(tmp_path), p)
    recon.install(app, str(tmp_path), lambda r: {"layout": LAYOUT}, lambda r: META, lambda q: "u",
                  schemes=recon_schemes.Catalog(str(tmp_path / "work"), str(CPS / "pixel_schemes_bundle_v2.json")))
    c = TestClient(app)
    d = c.get("/api/rugs/r/recon").json()
    assert d["project"]["v"] == 5 and d["project"]["field_items"] == [] and not d["readonly"]
    assert json.dumps(recon.load_project(str(tmp_path), "r")) == before
    d = c.post("/api/rugs/r/recon", json={"action": "field_place", "base_rev": p["rev"], "scheme": "t113_f01",
                                          "items": [{"x": 80, "y": 80, "sx": 1, "sy": 1}]}).json()
    assert d["ok"] and d["project"]["field_sources"][0]["w"] == 75
    path = Path(recon.path_for(str(tmp_path), "r"))
    RB.check_project(path)
    broken = json.loads(path.read_text())
    broken["field_sources"] = []
    path.write_text(json.dumps(broken))
    with pytest.raises(RuntimeError):
        RB.check_project(path)


def test_full_matrix_endpoint_does_not_replace_border_tiles(tmp_path):
    cat = recon_schemes.Catalog(str(tmp_path), str(CPS / "pixel_schemes_bundle_v2.json"))
    tile, full = cat.items(["t113_f01"])["items"][0], cat.items(["t113_f01"], True)["items"][0]
    assert "tile" in tile and "rows" not in tile
    assert "tile" not in full and len(full["rows"]) == full["h"] == 65
