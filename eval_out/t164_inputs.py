"""PYTHONPATH=.:cps:cps/tests python -m pytest -q eval_out/t164_inputs.py"""
import json
import pytest
from PIL import Image
import test_t164_recolor_review as qa
from cps import latif_next_actions as lna


@pytest.mark.parametrize("case", ["unchanged", "changed_pixels", "library_raw"])
def test_photo_inputs(case):
    f = qa.ReviewFixture()
    f.setUp()
    try:
        library = case == "library_raw"
        entries = [dict(f.record, mark_id=f"m{i}", purpose="reference",
                        space="raw" if library else "rect", ts=1700000000)
                   for i in range(2)]
        f.rug["marks"] = [dict(f.rug["marks"][0], id=f"m{i}") for i in range(2)]
        f.card.write_text(json.dumps(f.rug))
        f.log.write_text("".join(json.dumps(e) + "\n" for e in entries))
        opts = {"raw_resolver": lambda _: f.root / "raw.png"} if library else {}
        result = f.run_fit(verified_only=True, **opts)
        assert result["n_etalons"] == 2
        (f.root / "model.json").rename(f.root / "schemefit_calib_v1.json")
        if case == "changed_pixels":
            path = f.rect / "r.png"
            with Image.open(path) as im:
                assert im.convert("RGB").getpixel((0, 0)) != (0, 128, 0)
                size = im.size
            Image.new("RGB", size, "green").save(path)
        state = lna._schemefit_freshness(f.root, f.root)
        print(case, result["n_etalons"], state["et_total"], state["calib_fresh"])
        assert state["calib_fresh"] == (case != "changed_pixels")
    finally:
        f.doCleanups()
