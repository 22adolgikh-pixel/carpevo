#!/usr/bin/env python3
"""Fast local pre-deploy sanity check for CPS.

Runs in a few seconds before pushing to `origin/cps-v5` to catch syntax errors,
unguarded DOM bindings, and core unit-test regressions without waiting ~10 min
for GitHub Actions CI + VPS rebuild.
"""
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPS = ROOT / "cps"

CORE_PY = [
    "backend.py",
    "rugs.py",
    "studio_extensions.py",
    "rug_rect.py",
    "rug_mesh.py",
    "zone_search.py",
    "wool_scheme_search.py",
    "health.py",
    "repeat_rerank.py",
]

GUARDED_IDS = [
    ("rgQAuto", "onclick"),
    ("rgCert", "onchange"),
    ("rgNote", "oninput"),
    ("rgBandAdd", "onclick"),
]

FAST_TESTS = [
    "test_t147_rect_space",
    "test_perf_cache",
    "test_zone_search",
    "test_pbr_ui",
    "test_scheme_mutations",
    "test_micro_mission",
    "test_wave9_showcase_bridge",
]


def check_py_compile():
    print("[1/3] Checking Python syntax...")
    errors = []
    for rel in CORE_PY:
        path = CPS / rel
        if not path.exists():
            errors.append(f"Missing file: {path}")
            continue
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as e:
            errors.append(str(e))
    if errors:
        for err in errors:
            print(f"  FAIL: {err}")
        return False
    print(f"  OK ({len(CORE_PY)} modules)")
    return True


def check_js_and_guards():
    print("[2/3] Checking JS syntax & null-guards in cps/index.html...")
    html_path = CPS / "index.html"
    html = html_path.read_text(encoding="utf-8")
    errors = []

    # Static null-guard check for known dynamic DOM handlers
    for gid, prop in GUARDED_IDS:
        pat = re.compile(rf"(?<!&&\()(?<!if\()\$\(['\"]{re.escape(gid)}['\"]\)\.{prop}\s*=")
        for m in pat.finditer(html):
            line_start = html.rfind("\n", 0, m.start()) + 1
            prefix = html[line_start:m.start()]
            if f"$('{gid}')&&" in prefix or f'$("{gid}")&&' in prefix or f"if($('{gid}'))" in prefix:
                continue
            lineno = html.count("\n", 0, m.start()) + 1
            errors.append(f"Unguarded $('{gid}').{prop} at cps/index.html:{lineno}")

    node = shutil.which("node")
    if node:
        scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, re.S)
        # Filter out external/empty script tags
        inline_js = "\n;\n".join(s for s in scripts if s.strip())
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".js", mode="w", encoding="utf-8", delete=False) as tf:
                tf.write(inline_js)
                tmp = tf.name
            res = subprocess.run([node, "--check", tmp], capture_output=True, text=True)
            if res.returncode != 0:
                errors.append(f"node --check failed on cps/index.html:\n{res.stderr.strip()}")
        finally:
            if tmp and os.path.exists(tmp):
                os.unlink(tmp)

        for js_file in sorted((CPS / "static").glob("*.js")):
            res = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
            if res.returncode != 0:
                errors.append(f"node --check failed on {js_file.relative_to(ROOT)}:\n{res.stderr.strip()}")
    else:
        print("  SKIP: node not installed (skipping node --check)")

    if errors:
        for err in errors:
            print(f"  FAIL: {err}")
        return False
    print("  OK")
    return True


def check_dockerignore():
    print("[2.5/3] Checking .dockerignore vs Dockerfile.carpetpedia...")
    df_path = CPS / "deploy" / "Dockerfile.carpetpedia"
    di_path = ROOT / ".dockerignore"
    if not df_path.exists() or not di_path.exists():
        print("  SKIP: Dockerfile.carpetpedia or .dockerignore missing")
        return True
    df = df_path.read_text(encoding="utf-8")
    di = {ln.strip() for ln in di_path.read_text(encoding="utf-8").splitlines()}
    missing = []
    for m in re.finditer(r"data/([A-Za-z0-9_.\-]+\.json)", df):
        rel = f"data/{m.group(1)}"
        if f"!{rel}" not in di:
            missing.append(rel)
    if missing:
        for rel in missing:
            print(f"  FAIL: {rel} copied in Dockerfile.carpetpedia but missing '!{rel}' in .dockerignore")
        return False
    print("  OK")
    return True


def check_unit_tests():
    print("[3/3] Running fast unit tests...")
    for p in (str(ROOT), str(CPS), str(CPS / "tests")):
        if p not in sys.path:
            sys.path.insert(0, p)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for name in FAST_TESTS:
        suite.addTests(loader.loadTestsFromName(name))
    runner = unittest.TextTestRunner(verbosity=1)
    result = runner.run(suite)
    return result.wasSuccessful()


def main():
    ok = True
    ok = check_py_compile() and ok
    ok = check_js_and_guards() and ok
    ok = check_dockerignore() and ok
    ok = check_unit_tests() and ok
    if ok:
        print("PREDEPLOY CHECK PASSED")
        return 0
    print("PREDEPLOY CHECK FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
