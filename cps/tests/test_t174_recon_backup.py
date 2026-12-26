"""T-174: проекты реконструкции не уходят в публичный git; приватная копия восстанавливает их в пустую папку."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

CPS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CPS), str(CPS / "tools")]
import backup  # noqa: E402
import recon  # noqa: E402
import recon_backup as RB  # noqa: E402

META = {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "w": 100, "h": 160, "fix_t": 0}
LAYOUT = {"field": {"none": "no_border"}}


def client(data: Path) -> TestClient:
    app = FastAPI()
    card = lambda rid: json.loads((data / "rugs" / f"{rid}.json").read_text()) if (data / "rugs" / f"{rid}.json").is_file() else None
    meta = lambda rid: json.loads((data / "rug_rect" / f"{rid}.q.json").read_text())
    recon.install(app, str(data), card, meta, lambda req: "tester")
    return TestClient(app)


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "studio" / "cps" / "data"
    for sub in ("rugs", "rug_img", "rug_rect"):
        (d / sub).mkdir(parents=True)
    (d / "rugs" / "r.json").write_text(json.dumps({"id": "r", "layout": LAYOUT, "by": "tester"}))
    (d / "rug_img" / "r.jpg").write_bytes(b"photo")
    (d / "rug_rect" / "r.jpg").write_bytes(b"rect")
    (d / "rug_rect" / "r.q.json").write_text(json.dumps(META))
    c = client(d)
    for i, body in enumerate([{"action": "create"}, {"action": "scale", "scale": {"x": {"px_per_cell": 10}}},
                              {"action": "scale", "scale": {"x": {"px_per_cell": 12}}}]):
        assert c.post("/api/rugs/r/recon", json=dict(body, base_rev=i)).status_code == 200
    return d


def test_snapshot_restore_keeps_revision_history_and_undo(data, tmp_path):
    original = (data / "recon" / "r.json").read_bytes()
    assert RB.snapshot(data, tmp_path / "copy")["projects"] == 1
    target = Path(RB.restore(tmp_path / "copy", tmp_path / "new")["data"])
    assert (target / "recon" / "r.json").read_bytes() == original
    c = client(target)
    d = c.get("/api/rugs/r/recon").json()
    assert d["project"]["rev"] == 3 and d["can_undo"] and d["stale"] == {"rect": False, "layout": False}
    d = c.post("/api/rugs/r/recon", json={"action": "undo", "base_rev": 3}).json()
    assert d["project"]["rev"] == 4 and d["project"]["scale"]["x"]["px_per_cell"] == 10
    d = c.post("/api/rugs/r/recon", json={"action": "undo", "base_rev": 4}).json()
    assert d["project"]["scale"]["x"]["px_per_cell"] is None
    assert (data / "recon" / "r.json").read_bytes() == original      # оригинал не тронут


def test_refuses_damage_public_folder_and_non_empty_target(data, tmp_path):
    (tmp_path / "public" / ".git").mkdir(parents=True)
    with pytest.raises(ValueError):
        RB.snapshot(data, tmp_path / "public" / "copy")
    RB.snapshot(data, tmp_path / "copy")
    with pytest.raises(ValueError):
        RB.restore(tmp_path / "copy", data.parent)
    (tmp_path / "copy" / "recon" / "r.json").write_text("{}")
    with pytest.raises(RuntimeError):
        RB.restore(tmp_path / "copy", tmp_path / "new")
    assert not (tmp_path / "new").exists()
    (data / "recon" / "r.json").write_text("{")
    with pytest.raises(RuntimeError):
        RB.snapshot(data, tmp_path / "copy2")
    assert not (tmp_path / "copy2").exists()


def test_public_backup_does_not_send_projects(data, tmp_path, monkeypatch):
    """Настоящий backup_once в локальный пустой репозиторий вместо GitHub."""
    remote, seed = tmp_path / "remote.git", tmp_path / "seed"
    git = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout
    git("init", "-q", "--bare", str(remote))
    git("init", "-q", "-b", backup.BRANCH, str(seed))
    git("-C", str(seed), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "seed")
    git("-C", str(seed), "push", "-q", str(remote), backup.BRANCH)
    monkeypatch.setenv("CPS_GITHUB_TOKEN", "local-test")
    monkeypatch.setenv("CPS_BACKUP_URL", remote.as_uri())
    (tmp_path / "here").mkdir()
    assert backup.backup_once(str(tmp_path / "here"), str(data))["ok"]
    sent = git("-C", str(remote), "ls-tree", "-r", "--name-only", backup.BRANCH).split()
    assert "data/rugs/r.json" in sent and not [p for p in sent if "recon" in p]


# T-177: временные папки
@pytest.mark.parametrize("operation", ["snapshot", "restore"])
def test_t177_interrupt_repeat_and_unrelated_part(data, tmp_path, monkeypatch, operation):
    out = tmp_path / "out"
    dest = out / "destination"
    (out / "destination.part").mkdir(parents=True)
    (out / "destination.part" / "keep.txt").write_text("чужое")
    if operation == "restore":
        RB.snapshot(data, tmp_path / "copy")
    run = lambda: RB.snapshot(data, dest) if operation == "snapshot" else RB.restore(tmp_path / "copy", dest)
    real, calls = RB.shutil.copy2, []

    def dies_on_second(src, dst):
        calls.append(src)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(src, dst)

    monkeypatch.setattr(RB.shutil, "copy2", dies_on_second)
    with pytest.raises(KeyboardInterrupt):
        run()
    assert [p.name for p in out.iterdir()] == ["destination.part"]     # ни назначения, ни своего мусора
    monkeypatch.setattr(RB.shutil, "copy2", real)
    run()                                                            # повтор проходит
    assert (out / "destination.part" / "keep.txt").read_text() == "чужое"
    assert sorted(p.name for p in out.iterdir()) == ["destination", "destination.part"]
    before = sorted(str(p) for p in dest.rglob("*"))
    with pytest.raises(ValueError):
        run()                                                        # непустое назначение не трогаем
    assert sorted(str(p) for p in dest.rglob("*")) == before


def test_t177_file_as_destination_and_late_file(data, tmp_path, monkeypatch):
    (tmp_path / "f").write_text("x")
    with pytest.raises(ValueError):
        RB.snapshot(data, tmp_path / "f")
    assert (tmp_path / "f").read_text() == "x"
    dest = tmp_path / "late"
    dest.mkdir()
    real = RB.shutil.copy2

    def someone_writes(src, dst):                                    # файл появился в назначении во время копии
        (dest / "their.txt").write_text("чужое")
        return real(src, dst)

    monkeypatch.setattr(RB.shutil, "copy2", someone_writes)
    with pytest.raises(OSError):
        RB.snapshot(data, dest)
    assert [p.name for p in dest.iterdir()] == ["their.txt"]
    assert not list(tmp_path.glob(".late.part-*"))


def test_t177_bad_checksum_leaves_nothing(data, tmp_path):
    RB.snapshot(data, tmp_path / "copy")
    (tmp_path / "copy" / "rug_img" / "r.jpg").write_bytes(b"other")
    with pytest.raises(RuntimeError):
        RB.restore(tmp_path / "copy", tmp_path / "new")
    assert not (tmp_path / "new").exists() and not list(tmp_path.glob(".new.part-*"))


@pytest.mark.parametrize("name", ["", "img/nested/original.webp"])
def test_library_original_round_trip(data, tmp_path, name):
    (data / "rug_img/r.jpg").unlink()
    card = data / "rugs/r.json"
    card.write_text(json.dumps(dict(json.loads(card.read_text()), lib_img=name)))
    rel = Path("rug_lib") / (name or "img/r.jpg")
    (data / rel).parent.mkdir(parents=True)
    (data / rel).write_bytes(b"original")
    (data / rel.parent / "other.jpg").write_bytes(b"unrelated")
    RB.snapshot(data, tmp_path / "copy")
    target = Path(RB.restore(tmp_path / "copy", tmp_path / "new")["data"])
    assert (target / rel).read_bytes() == b"original"
    assert not (target / rel.parent / "other.jpg").exists()


@pytest.mark.parametrize("name", ["../other.jpg", "/other.jpg", "img/link.jpg"])
def test_library_original_stays_inside_library(data, tmp_path, name):
    (data / "rug_img/r.jpg").unlink()
    (data / "rugs/r.json").write_text(json.dumps({"lib_img": name}))
    (data / "rug_lib/img").mkdir(parents=True)
    (data / "rug_lib/img/link.jpg").symlink_to(tmp_path / "other.jpg")
    with pytest.raises(ValueError):
        RB.snapshot(data, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()
