"""Run any `cps/tools/colab/*.py` GPU script autonomously on Modal.com (no browser/Colab).

Usage:
    ./venv/bin/python3 -m modal run cps/tools/run_modal.py --script cps/tools/colab/t108_scheme_photo_bridge_colab.py
    ./venv/bin/python3 -m modal run cps/tools/run_modal.py --script cps/tools/colab/t109_metric_learning_colab.py --gpu A10G
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
import modal

_p = Path(__file__).resolve()
REPO_ROOT = _p.parents[2] if len(_p.parents) > 2 else Path("/app")
DATA_VOL = modal.Volume.from_name("cps-data-vol", create_if_missing=True)
OUT_VOL = modal.Volume.from_name("cps-out-vol", create_if_missing=True)

IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch",
        "torchvision",
        "timm>=1.0.20",
        "transformers>=4.57",
        "accelerate",
        "peft",
        "huggingface_hub",
        "opencv-python-headless",
        "numpy",
        "pillow",
        "scipy",
        "scikit-learn",
        "requests",
    )
)
if modal.is_local():
    IMAGE = IMAGE.add_local_dir(
        str(REPO_ROOT),
        remote_path="/app",
        ignore=[
            ".git",
            ".env",
            "venv",
            "__pycache__",
            "*.pyc",
            "eval_out",
            "staging",
            "data/rug_img",
            "data/rug_lib",
            "data/rugs",
            "data/rug_thumbs",
            "cps/data/rug_rect",
            "cps/data/out",
            "cps/data/work",
            "cps/data/crops",
            "cps/tests/out",
        ],
    )

app = modal.App("carpevo-gpu-runner")


def _read_env_var(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == name:
                v = v.strip().strip('"').strip("'")
                if v:
                    return v
    return ""


def _read_cps_key_local() -> str:
    return _read_env_var("CPS_KEY") or _read_env_var("CPS_UP_KEY")


def _ensure_cps_data(cd_dir: Path) -> None:
    """Clone or update sparse `cps-data` checkout inside persistent volume `/vol/cd`."""
    if not (cd_dir / ".git").exists():
        cd_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call([
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            "-b",
            "cps-data",
            "https://github.com/22adolgikh-pixel/carpevo.git",
            str(cd_dir),
        ])
    else:
        subprocess.check_call(["git", "-C", str(cd_dir), "pull", "--ff-only", "origin", "cps-data"])
    subprocess.check_call([
        "git",
        "-C",
        str(cd_dir),
        "sparse-checkout",
        "set",
        "--no-cone",
        "/data/rugs/*",
        "/data/work/*",
    ])
    DATA_VOL.commit()


@app.function(
    image=IMAGE,
    gpu="T4",
    timeout=3600,
    volumes={"/vol/cd_root": DATA_VOL, "/vol/out": OUT_VOL},
)
def run_colab_script(
    script_rel: str,
    cps_key: str,
    extra_args: List[str] | None = None,
    extra_env: Dict[str, str] | None = None,
) -> Dict[str, bytes]:
    """Execute `script_rel` inside `/app` on GPU and return text/json/md artifacts."""
    os.chdir("/app")
    cd_dir = Path("/vol/cd_root/cd")
    _ensure_cps_data(cd_dir)

    env = os.environ.copy()
    env["CPS_KEY"] = cps_key
    env["CPS_DATA"] = str(cd_dir / "data")
    env["CPS_OUT"] = "/vol/out"
    env["PYTHONPATH"] = "/app"
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})

    # Persist downloaded raw carpet images across runs in OUT_VOL
    vol_img_cache = Path("/vol/out/img_cache")
    vol_img_cache.mkdir(parents=True, exist_ok=True)
    eval_img_cache = Path("/app/eval_out/wave5_batch/img_cache")
    eval_img_cache.parent.mkdir(parents=True, exist_ok=True)
    if not eval_img_cache.exists():
        eval_img_cache.symlink_to(vol_img_cache)

    # Snapshot mtimes before run so we only return files touched/created by this run
    watch_dirs = [Path("/app/eval_out"), Path("/app/cps/tools/bench/preds"), Path("/app/cps/models")]
    before: Dict[Path, float] = {}
    for d in watch_dirs:
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and "img_cache" not in p.parts:
                    before[p] = p.stat().st_mtime

    cmd = ["python3", script_rel] + list(extra_args or [])
    print(f"[modal] running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, cwd="/app")
    OUT_VOL.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Script {script_rel} exited with code {proc.returncode}")

    artifacts: Dict[str, bytes] = {}
    for d in watch_dirs:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if not p.is_file() or "img_cache" in p.parts:
                continue
            mt = p.stat().st_mtime
            if p not in before or mt > before[p] or p.suffix in (".md", ".json", ".jsonl"):
                if p.stat().st_size <= 32 * 1024 * 1024:
                    rel = p.relative_to("/app").as_posix()
                    artifacts[rel] = p.read_bytes()
    return artifacts


@app.local_entrypoint()
def main(
    script: str = "cps/tools/colab/t108_scheme_photo_bridge_colab.py",
    args: str = "",
    cps_key: str = "",
):
    key = cps_key.strip() or _read_cps_key_local()
    if not key:
        raise SystemExit("CPS_KEY not found in env or .env; pass --cps-key ...")
    extra_args = args.split() if args.strip() else []
    extra_env = {}
    up_key = _read_env_var("CPS_UP_KEY")
    if up_key:
        extra_env["CPS_UP_KEY"] = up_key
    artifacts = run_colab_script.remote(script, key, extra_args=extra_args, extra_env=extra_env or None)
    for rel, data in sorted(artifacts.items()):
        dst = REPO_ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        print(f"[modal] synced {rel} ({len(data)} bytes)")
