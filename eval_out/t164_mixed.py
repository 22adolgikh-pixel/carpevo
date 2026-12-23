"""PYTHONPATH=.:cps:cps/tests python -m pytest -q eval_out/t164_mixed.py"""
import json
import pytest
import test_t164_recolor_review as qa
from cps import latif_next_actions as lna


@pytest.mark.parametrize("case", ["control", "manual", "legacy", "missing_scheme"])
def test_after_calibration(case):
    f = qa.ReviewFixture()
    f.setUp()
    try:
        entries = [dict(f.record, mark_id=f"m{i}", purpose="reference", space="rect",
                        ts=1700000000) for i in range(15)]
        f.rug["marks"] = [dict(f.rug["marks"][0], id=f"m{i}") for i in range(16)]
        if case == "manual":
            f.rug["marks"][15]["recolor"] = f.paint
        if case == "legacy":
            entries.append(dict(f.record, mark_id="m15", ts=1700000000))
        if case == "missing_scheme":
            entries.append(dict(entries[0], mark_id="m15", scheme_id="absent"))
            f.rug["marks"][15]["scheme"] = "absent"
        f.card.write_text(json.dumps(f.rug))
        f.log.write_text("".join(json.dumps(e) + "\n" for e in entries))
        result = f.run_fit(verified_only=(case != "manual"))
        (f.root / "model.json").rename(f.root / "schemefit_calib_v1.json")
        state = lna._schemefit_freshness(f.root, f.root)
        print(case, result["n_etalons"], state["et_total"], state["calib_fresh"])
        assert state["calib_fresh"], "unchanged input immediately requests calibration again"
    finally:
        f.doCleanups()
