"""T-159, этап 1: раппорт между двумя ручными линиями — проверки, шаг/фаза/зеркальность, отмена, переход v2 → v3."""
import json
import sys
from pathlib import Path

import pytest

CPS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CPS), str(CPS / "tools")]
import recon  # noqa: E402
import recon_backup as RB  # noqa: E402

META = {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "w": 400, "h": 600, "fix_t": 0}
RECT = recon.rect_info(META)
LAYOUT = {"field": {"curves": {"left": [50], "right": [50], "top": [60], "bot": [60]}, "w": 400, "h": 600},
          "bands": {"cuts": [0.5], "rings": ["minor", "main"]}}


def act(p, action, rect=RECT, **kw):
    return recon.apply_action(p, {"action": action, "base_rev": p["rev"] if p else 0, **kw},
                              rid="r", rect=rect, layout=LAYOUT, user="u")


def lines(side="top", at=(10, 40)):
    p = act(None, "create")
    for pos in at:
        p = act(p, "guide_add", side=side, pos=pos)
    return p


def made(side="top", at=(10, 40)):
    p = lines(side, at)
    return act(p, "repeat_create", a="g1", b="g0")           # порядок линий не важен


def fails(p, code, action, **kw):
    with pytest.raises(recon.ReconError) as e:
        act(p, action, **kw)
    assert e.value.code == code, e.value


@pytest.mark.parametrize("side,at,d,span", [("top", (10, 40), (11, 39), (50, 350)),
                                            ("bottom", (560, 590), (561, 589), (50, 350)),
                                            ("left", (10, 40), (11, 39), (60, 540)),
                                            ("right", (360, 390), (361, 389), (60, 540))])
def test_strip_is_the_space_between_lines_without_corners(side, at, d, span):
    r = made(side, at)["repeats"][0]
    assert (r["side"], r["d0"], r["d1"], r["a0"], r["a1"]) == (side, *d, *span)
    assert r["guides"] == ["g0", "g1"] and r["start"] is None


def test_strip_needs_two_manual_lines_of_one_side():
    p = act(lines(), "guide_add", side="left", pos=10)
    fails(p, "bad_strip", "repeat_create", a="g0", b="g2")
    fails(p, "bad_strip", "repeat_create", a="g0", b="g0")
    fails(p, "bad_strip", "repeat_create", a="g0", b="c1_0")          # кандидат не годится, пока не принят
    fails(lines(at=(10, 13)), "bad_strip", "repeat_create", a="g0", b="g1")


def test_unit_step_phase_mirror_and_undo():
    p = made()
    fails(p, "bad_repeat", "repeat_update", id="r0", step=30)
    p = act(p, "repeat_update", id="r0", start=20, end=65.5)
    assert p["repeats"][0]["step"] == 45.5
    p = act(p, "repeat_update", id="r0", end=70)
    assert p["repeats"][0]["step"] == 50                              # шаг следует за длиной, пока его не тронули
    p = act(p, "repeat_update", id="r0", step=48.3)
    p = act(p, "repeat_update", id="r0", start=22)
    assert p["repeats"][0]["step"] == 48.3
    p = act(p, "repeat_update", id="r0", phase=100, mirror="alternate")
    assert p["repeats"][0]["phase"] == round(100 - 2 * 48.3, 2) and p["repeats"][0]["mirror"] == "alternate"
    back = act(p, "undo")
    assert back["repeats"][0]["phase"] == 0 and back["repeats"][0]["mirror"] == "none"


@pytest.mark.parametrize("kw", [{"start": 0, "end": 2}, {"start": 0, "end": 301}, {"start": 90, "end": 20},
                                {"start": "x", "end": 20}, {"start": float("nan"), "end": 20}])
def test_bad_unit(kw):
    fails(made(), "bad_repeat", "repeat_update", id="r0", **kw)


def test_opacity_is_stored_outside_undo():
    p = act(made(), "repeat_update", id="r0", start=0, end=30)
    n = len(p["history"])
    q = act(p, "repeat_view", id="r0", opacity=0.25)
    assert q["view"] == {"r0": 0.25} and len(q["history"]) == n
    assert act(q, "undo")["view"] == {"r0": 0.25}


def test_lines_delete_and_ids_and_markup_untouched():
    layout = json.dumps(LAYOUT)
    p = act(made(), "repeat_update", id="r0", start=0, end=30)
    guides = p["guides"]
    moved = act(p, "guide_move", id="g1", pos=55)
    assert moved["repeats"] == p["repeats"]                           # сам не переезжает
    assert act(moved, "repeat_update", id="r0", rebuild=True)["repeats"][0]["d1"] == 54
    gone = act(p, "repeat_delete", id="r0")
    assert gone["repeats"] == [] and gone["guides"] == guides
    assert act(gone, "repeat_create", a="g0", b="g1")["repeats"][0]["id"] == "r1"
    assert act(gone, "undo")["repeats"] == p["repeats"] and json.dumps(LAYOUT) == layout


def test_rect_change_leaves_old_repeat_deletable_only():
    p = made()
    moved = recon.rect_info(dict(META, quad=[[0.1, 0], [1, 0], [1, 1], [0, 1]]))
    p = act(p, "refresh", rect=moved)
    assert len(p["repeats"]) == 1
    fails(p, "old_repeat", "repeat_update", rect=moved, id="r0", start=0, end=30)
    assert act(p, "repeat_delete", rect=moved, id="r0")["repeats"] == []


def test_v2_project_upgrades_in_memory_and_backs_up(tmp_path):
    p = lines()
    for state in [p, *p["history"]]:
        state.pop("repeats")
    p.pop("next_repeat")
    p["v"] = 2
    path = tmp_path / "r.json"
    path.write_text(json.dumps(p))
    RB.check_project(path)
    u = recon.upgrade(p)
    assert u["v"] == recon.VERSION and u["links"] == [] and u["repeats"] == [] and all(h["repeats"] == [] for h in u["history"])
    assert u["guides"] == p["guides"] and p["v"] == 2
    q = act(act(u, "repeat_create", a="g0", b="g1"), "undo")
    assert q["repeats"] == [] and q["guides"] == p["guides"]
    path.write_text(json.dumps(q))
    RB.check_project(path)
    path.write_text(json.dumps({k: v for k, v in q.items() if k != "repeats"}))
    with pytest.raises(RuntimeError):
        RB.check_project(path)


# ---------- один узор на несколько сторон ----------
def _around():
    """Проект с двумя линиями на каждой стороне; справа — лишняя полоса у поля, чтобы номера не совпадали."""
    rect = {"key": "k1", "w": 1000, "h": 1600}
    layout = {"field": {"curves": {"left": [200], "right": [200], "top": [200], "bot": [200]}, "w": 1000, "h": 1600}}
    p = recon.apply_action(None, {"action": "create", "base_rev": 0}, rid="x", rect=rect, layout=layout, user="u")
    def act(body, scheme=None):
        nonlocal p
        p = recon.apply_action(p, dict(body, base_rev=p["rev"]), rid="x", rect=rect, layout=layout, user="u",
                               scheme=scheme)
        return p
    ids = {}
    for side, size in (("top", 1600), ("right", 1000), ("bottom", 1600), ("left", 1000)):
        far = side in ("right", "bottom")
        for d in (30, 70) + ((120, 150) if side == "right" else ()):
            act({"action": "guide_add", "side": side, "pos": size - d if far else d})
            ids.setdefault((side, d), p["guides"][-1]["id"])
    return act, ids, lambda: p


def _scheme(fid):
    unit = ["1111", "1..1", "1..1", "1221", "1111", "...."]
    return {"id": fid, "rows": unit * 6, "w": 4, "h": 36, "local": False, "rapport": None,
            "palette": ["#ffffff", "#000000", "#ff0000"], "name": "t", "source": "s"} if fid == "s1" else None


def _pair(ids, side):
    a, b = ids[(side, 30)], ids[(side, 70)]
    return (b, a) if side in ("right", "bottom") else (a, b)


def test_strips_matched_by_depth_not_by_index():
    act, ids, get = _around()
    a, b = _pair(ids, "top")
    m = recon.match_strips(get(), a, b)
    assert len(m["sides"]["right"]["options"]) > len(m["sides"]["top"]["options"])
    for side in ("right", "bottom", "left"):
        assert m["sides"][side]["status"] == "matched" and set(m["sides"][side]["best"]) == set(_pair(ids, side))


def test_link_apply_edit_one_side_and_undo():
    act, ids, get = _around()
    sides = [dict(zip(("a", "b"), _pair(ids, s))) for s in ("top", "right", "bottom", "left")]
    body = {"action": "link_apply", "source": {"kind": "scheme", "id": "s1"}, "sides": sides}
    p = act(body, _scheme)
    assert len(p["links"]) == 1 and len(p["repeats"]) == 4 and p["links"][0]["source"]["period"] == 6
    before = {r["side"]: r for r in p["repeats"]}
    depth = before["top"]["d1"] - before["top"]["d0"]
    assert before["top"]["step"] == round(6 * depth / 4, 2) and before["top"]["a0"] == 200 and before["top"]["a1"] == 800
    assert before["right"]["a1"] == 1400                                   # свой span стороны, не верхний
    p = act({"action": "repeat_update", "id": before["right"]["id"], "phase": 5, "mirror": "alternate"})
    after = {r["side"]: r for r in p["repeats"]}
    assert after["right"]["phase"] == 5 and all(after[s] == before[s] for s in ("top", "bottom", "left"))
    lid = p["links"][0]["id"]
    p = act({"action": "link_update", "id": lid, "cycle": ["#00ff00", "#0000ff"]})
    assert p["links"][0]["cycle"] == ["#00ff00", "#0000ff"] and {r["side"]: r for r in p["repeats"]} == after
    p = act(dict(body, id=lid, sides=sides[:1], source=None), _scheme)     # одна сторона — остальные не сброшены
    assert {r["side"]: r for r in p["repeats"]} == after
    for _ in range(4):
        p = act({"action": "undo"})
    assert p["repeats"] == [] and p["links"] == [] and len(p["guides"]) == 10


def test_link_checks():
    act, ids, get = _around()
    one = [dict(zip(("a", "b"), _pair(ids, "top")))]
    with pytest.raises(recon.ReconError) as e:
        act({"action": "link_apply", "source": {"kind": "scheme", "id": "nope"}, "sides": one}, _scheme)
    assert e.value.code == "no_matrix"
    with pytest.raises(recon.ReconError):
        act({"action": "link_apply", "source": {"kind": "scheme", "id": "s1"}, "sides": one * 2}, _scheme)
    p = act({"action": "link_apply", "source": dict(one[0], kind="photo", s0=10, s1=58), "sides": one})
    assert p["repeats"][0]["step"] == 48
    p = act({"action": "repeat_delete", "id": p["repeats"][0]["id"]})
    assert p["links"] == []
