"""Run locally with python -m pytest -q eval_out/t164_safety.py on candidate copies."""
import json
from importlib import import_module
import pytest


def test_revoke_after_training(tmp_path):
    from cps import latif_next_actions as lna
    log = tmp_path / "recolor_etalons.jsonl"
    records = [dict(rid="r", mark_id=str(i), scheme_id="s", purpose="reference",
                    verified=True, ts=1700000000, rows=["01", "10"],
                    palette=["#ffffff", "#000000"]) for i in range(16)]
    log.write_text("".join(json.dumps(row) + "\n" for row in records))
    model = dict(n_etalons=16, trained_ts=1700000010, params={"merge_de": 18})
    (tmp_path / "schemefit_calib_v1.json").write_text(json.dumps(model))

    def state():
        return lna.build_next_actions(data_dir=tmp_path, models_dir=tmp_path,
                                      mc={}, left={})["schemefit_calibrated"]

    assert state()
    with log.open("a") as f:
        f.write(json.dumps(dict(records[0], purpose="revoked", ts=1700000030)) + "\n")
    assert not state(), "16 -> 15 after revoke must invalidate the old calibration"


@pytest.mark.parametrize("tool", ["recon_backup", "recolor_backup"])
@pytest.mark.parametrize("operation", ["snapshot", "restore"])
def test_preserve_unrelated_directory(tmp_path, tool, operation):
    backup = import_module("cps.tools." + tool)
    data = tmp_path / "data"
    (data / "recon").mkdir(parents=True)
    (data / "rugs").mkdir()
    (data / "rugs/r.json").write_text(json.dumps({"id": "r", "marks": []}))
    project = dict(rid="r", rev=1, history=[], scale={}, frame={}, rect={})
    (data / "recon/r.json").write_text(json.dumps(project))
    dest = tmp_path / "destination"
    other = tmp_path / "destination.part"
    other.mkdir()
    marker = other / "preserve.txt"
    marker.write_text("untouched")
    if operation == "restore":
        backup.snapshot(data, tmp_path / "copy")
    try:
        if operation == "snapshot":
            backup.snapshot(data, dest)
        else:
            backup.restore(tmp_path / "copy", dest)
    except (FileExistsError, ValueError, RuntimeError):
        assert not dest.exists()
    assert marker.is_file() and marker.read_text() == "untouched"
