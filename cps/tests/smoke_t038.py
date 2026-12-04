"""T-038: проверка API без браузера — поднимает студию на тестовых данных (как run_tests.py) и проходит новые запросы."""
import json, os, shutil, subprocess, sys, tempfile, time, urllib.request

sys.path.insert(0, os.path.join(os.getcwd(), "cps", "tests"))
sys.argv = [sys.argv[0]]
import run_tests as RT  # noqa: E402

tmp = tempfile.mkdtemp(prefix="cps_t038_"); app = os.path.join(tmp, "cps")
shutil.copytree(RT.CPS, app, ignore=shutil.ignore_patterns("tests", "__pycache__", "*.pyc", "rug_lib", "rug_img", "rugs", "rug_thumbs"))
D = os.path.join(app, "data"); RT.make_rugs(D); RT.make_crops(D)
port = RT.free_port(); url = f"http://127.0.0.1:{port}/"
env = {**os.environ, "CPS_RUGS_TEST": "1", "CPS_PASSWORD": "", "CPS_GITHUB_TOKEN": "", "CPS_NO_SCHED": "1", "CPS_MOTIF_FAKE": "1", "CPS_SAM": "0", "CPS_VLM_MOCK": "1", "CPS_GATE_MIN_AVAIL": "300"}
log = open(os.path.join(tmp, "server.log"), "w")
srv = subprocess.Popen([sys.executable, "-X", "faulthandler", "-m", "uvicorn", "backend:app", "--port", str(port)], cwd=app, env=env, stdout=log, stderr=subprocess.STDOUT)


def call(path, body=None):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=int(os.environ.get('T038_TO', '90'))) as r: return json.loads(r.read().decode())


ok = True
try:
    for _ in range(240):
        try: call("api/rugs"); break
        except Exception: time.sleep(1)
    L = call("api/rugs"); rows = L["rugs"] if isinstance(L, dict) else L
    print("ковров:", len(rows), "ks:", sorted({r.get("ks") for r in rows}, key=str))
    assert all("ks" in r for r in rows), "нет поля ks в списке"
    rid = rows[0]["id"]; r = call("api/rugs/" + rid); print("_ks:", r.get("_ks"))
    assert r.get("_ks") and "lvl" in r["_ks"]
    t0 = time.time()
    rep = call("api/knot_scale/report?pool=all&save=1"); print("отчёт all:", rep["counts"], "нужен элемент:", rep["need"][:5])
    g = call("api/knot_scale/report?pool=gold&save=0"); print("отчёт gold:", g["counts"])
    assert os.path.exists(os.path.join(D, "knot_scale_all.md"))
    print(open(os.path.join(D, "knot_scale_all.md"), encoding="utf-8").read()[:600])
    print("отчёт за %.1f c" % (time.time() - t0), flush=True)
    h = call(f"api/rugs/{rid}/shape_hint", {"box": [0.4, 0.4, 0.15, 0.12]})
    print("est:", h.get("est")); print("схем:", len(h.get("schemes") or []), [(c["id"], c.get("kw"), c.get("kh"), c.get("size_f")) for c in (h.get("schemes") or [])[:4]])
    assert h.get("est") and h["est"]["w"] > 0
    assert all("kw" in c and "size_f" in c for c in h.get("schemes") or [])
except Exception as e:
    ok = False; print("ПАДЕНИЕ:", repr(e))
    import signal; srv.send_signal(signal.SIGABRT); time.sleep(3); log.flush()
    lg = open(os.path.join(tmp, "server.log")).read()
    print("\n".join(l for l in lg.splitlines() if "Thread 0x" in l or ("File" in l and "site-packages" not in l and "/lib/python" not in l))[:6000])
finally:
    srv.terminate()
print("OK" if ok else "FAIL")
