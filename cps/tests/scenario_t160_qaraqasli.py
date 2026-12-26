#!/usr/bin/env python3
"""T-160, контрольный сценарий на настоящем ковре: три медальона Qaraqaşlı и парные элементы между ними — мышью в браузере.

    CPS_CHROME=/путь/к/chrome python3 cps/tests/scenario_t160_qaraqasli.py --data /приватная/копия/data --out /папка/снимков

В `data` нужны rugs/, rug_img/, rug_rect/, recon/ ковра cm_423a0b4434 и work/ со схемами (ветка cps-data). Сценарий копирует
данные во временную папку и работает только с копией. Не входит в run_tests.py: в публичном репозитории фото и проекта нет.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

CPS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RID = "cm_423a0b4434"
BORDER = ("guides", "repeats", "links", "frame", "scale", "candidates", "retired")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="cps_t160_")
    app = os.path.join(tmp, "cps")
    shutil.copytree(CPS, app, ignore=shutil.ignore_patterns("tests", "__pycache__", "data"))
    shutil.copytree(a.data, os.path.join(app, "data"))
    shutil.copytree(os.path.join(os.path.dirname(CPS), "i18n"), os.path.join(tmp, "i18n"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "CPS_RUGS_TEST": "1", "CPS_PASSWORD": "", "CPS_GITHUB_TOKEN": "", "CPS_NO_SCHED": "1",
           "CPS_MOTIF_FAKE": "1", "CPS_SAM": "0", "CPS_VLM_MOCK": "1"}
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend:app", "--port", str(port), "--log-level", "warning"], cwd=app, env=env)
    url = f"http://127.0.0.1:{port}/"
    try:
        local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(180):
            try:
                local.open(url + f"api/rugs/{RID}/recon", timeout=5).read()
                break
            except OSError:
                time.sleep(1)
        else:
            raise SystemExit("Studio не запустилась")
        scenario(url, a.out)
    finally:
        srv.terminate()
        srv.wait(10)
        shutil.rmtree(tmp, ignore_errors=True)


def scenario(url, out):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        chrome = os.environ.get("CPS_CHROME")
        br = p.chromium.launch(**({"executable_path": chrome, "args": ["--no-sandbox"]} if chrome else {}))
        pg = br.new_page(viewport={"width": 1600, "height": 950})
        pg.add_init_script("localStorage.setItem('cps_lang','ru')")
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("response", lambda r: r.status >= 400 and "/recon" in r.url and errors.append(f"{r.status} {r.url}"))

        def shot(name):
            pg.wait_for_timeout(300)
            pg.screenshot(path=os.path.join(out, name + ".jpg"), type="jpeg", quality=88)

        project = lambda: pg.evaluate(f"fetch('/api/rugs/{RID}/recon').then(r=>r.json())")["project"]
        card = lambda: pg.evaluate(f"fetch('/api/rugs/{RID}').then(r=>r.json()).then(r=>JSON.stringify([r.layout,r.marks]))")
        schemes = lambda: pg.evaluate("fetch('/api/recon/schemes?full=1&ids=t113_f01,t106_f01,t35_f05,t40_f03,t105_f01').then(r=>r.text())")
        at = lambda X, Y: pg.evaluate("([X,Y])=>{const p=R.recon.d.project,b=document.getElementById('rgView').getBoundingClientRect();return [b.left+R.ox+X/p.rect.w*R.iw*R.z,b.top+R.oy+Y/p.rect.h*R.ih*R.z];}", [X, Y])
        idle = lambda: (pg.evaluate("(async()=>{fdFlush();await R.fdChain;})()"), pg.wait_for_timeout(250))

        def place(query, fid, X, Y):
            """найти схему, кликнуть по ней и по точке поля"""
            pg.fill("#fdQ", query)
            pg.wait_for_selector(f'[data-fdc="{fid}"]')
            pg.wait_for_timeout(400)
            pg.click(f'[data-fdc="{fid}"] canvas')
            pg.wait_for_selector("#fdArm")
            pg.mouse.click(*at(X, Y))
            pg.wait_for_selector("#fdItem")
            idle()

        def fit(x0, y0, x1, y1):
            """подогнать рамку по фото: два угла мышью, Shift — оси раздельно"""
            pg.set_checked("#fdSnap", False)
            for handle, point in (("tl", (x0, y0)), ("br", (x1, y1))):
                q, t = pg.locator(f'[data-fdh="{handle}"]').bounding_box(), at(*point)
                pg.mouse.move(q["x"] + q["width"] / 2, q["y"] + q["height"] / 2)
                pg.keyboard.down("Shift")
                pg.mouse.down()
                pg.mouse.move(t[0] - 3, t[1] - 3, steps=4)
                pg.mouse.move(*t, steps=3)
                pg.mouse.up()
                pg.keyboard.up("Shift")
                idle()
            pg.set_checked("#fdSnap", True)

        def rule(axis="none", alt=False, **kw):
            pg.select_option("#fdAxis", axis)
            pg.set_checked("#fdAlt", alt)
            for k, v in kw.items():
                pg.fill(f'[data-fds="{k}"]', str(v))
            pg.click("#fdSetGo")
            idle()

        def paint(index, color):
            pg.evaluate("([i,c])=>{const e=document.querySelector(`[data-fdpal=\"${i}\"]`);e.value=c;e.dispatchEvent(new Event('change'));}", [index, color])
            idle()

        photo_colors = lambda: (pg.click("#fdPhotoPal"), idle())

        pg.goto(url + f"#rug/{RID}/patterns/field")
        pg.wait_for_selector("#fdCount", timeout=60000)
        pg.wait_for_timeout(1500)
        before, card0, schemes0 = project(), card(), schemes()
        assert not before.get("field_items"), "нужна копия без схем поля"
        shot("1_search")

        place("113.1", "t113_f01", 486, 395)
        fit(349, 281, 621, 511)
        photo_colors()
        paint(1, "#ecd2a0")
        rule(count=3, dx=0, dy=270)
        shot("2_three_medallions")
        place("106.1", "t106_f01", 281, 530)
        fit(220, 468, 342, 592)
        photo_colors()
        rule("v", ax=485.7, count=2, dx=0, dy=270)
        place("35.5", "t35_f05", 280, 667)
        fit(214, 597, 346, 735)
        photo_colors()
        paint(1, "#d9a62e")
        rule("v", ax=485, count=2, dx=0, dy=270)
        place("40.3", "t40_f03", 342, 721)
        fit(322, 701, 362, 741)
        photo_colors()
        rule("v", ax=486, count=2, dx=0, dy=270)
        place("105.1", "t105_f01", 486, 530)
        fit(380, 484, 590, 573)
        photo_colors()
        rule(alt=True, count=2, dx=0, dy=270)
        pg.mouse.click(*at(486, 800))                     # вторая птица другого цвета: правка только этого экземпляра
        idle()
        pg.click('[data-fdscope="one"]')
        photo_colors()
        shot("3_pairs_between")

        done = project()
        count = {s["scheme"]: sum(x["source"] == s["id"] for x in done["field_items"]) for s in done["field_sources"]}
        assert count == {"t113_f01": 3, "t106_f01": 4, "t35_f05": 4, "t40_f03": 4, "t105_f01": 2}, count
        assert len(done["field_sets"]) == 5
        pg.reload()
        pg.wait_for_selector("#fdTotal", timeout=60000)
        pg.wait_for_timeout(2000)
        assert project() == done, "после F5 проект другой"
        last = [x for x in done["field_items"] if x["source"] == done["field_items"][-1]["source"]][1]["id"]
        pg.click("#rcUndo")
        idle()
        assert [x["id"] for x, y in zip(done["field_items"], project()["field_items"]) if x != y] == [last], "отмена задела лишнее"
        pg.mouse.click(*at(486, 800))
        idle()
        pg.click('[data-fdscope="one"]')
        photo_colors()
        done = project()
        assert all(done[k] == before[k] for k in BORDER) and card() == card0 and schemes() == schemes0
        iou = pg.evaluate("""()=>{const p=rcProject(),out={};fdItems(p).forEach(x=>{const s=fdSrc(p,x),[w,h]=fdSize(x,s);let best=0;
          R.rug.marks.filter(m=>m.scheme===s.scheme&&m.status==='confirmed').forEach(m=>{const r=rugRectBox(m.box),c=[r[0]*p.rect.w,r[1]*p.rect.h,r[2]*p.rect.w,r[3]*p.rect.h];
            const ix=Math.max(0,Math.min(x.x+w,c[0]+c[2])-Math.max(x.x,c[0])),iy=Math.max(0,Math.min(x.y+h,c[1]+c[3])-Math.max(x.y,c[1]));best=Math.max(best,ix*iy/(w*h+c[2]*c[3]-ix*iy));});
          (out[s.scheme]=out[s.scheme]||[]).push(+best.toFixed(2));});return out;}""")

        # ② прежний редактор кайм, затем ④: поле и кайма вместе
        pg.goto(url + f"#rug/{RID}/structure/strips")
        pg.wait_for_selector("#s2Lines", timeout=60000)
        pg.wait_for_timeout(1500)
        pg.mouse.click(*at(489, 125))
        pg.wait_for_selector("#s2Q")
        pg.fill("#s2Q", "t148_f02")
        pg.click('#s2List [data-scheme="t148_f02"]')
        pg.wait_for_selector("#s2All")
        pg.click("#s2Cut")
        pg.click("#s2All")
        pg.click("#s2Apply")
        pg.wait_for_selector("#rp_phase")
        pg.wait_for_timeout(800)
        both = project()
        assert both["field_items"] == done["field_items"] and len(both["repeats"]) == len(done["repeats"]) + 4
        pg.click('[data-step="recon"]')
        pg.wait_for_selector("#fdRecon")
        pg.wait_for_timeout(2000)
        drawn = pg.evaluate("[document.querySelectorAll('#fdLayer [data-fdimg]').length,document.querySelectorAll('#rcRepeat image').length]")
        assert drawn == [17, len(both["repeats"])], drawn
        shot("4_reconstruction")
        pg.evaluate("(()=>{const V=document.getElementById('rgView');R.z=V.clientWidth/900;R.ox=0;R.oy=-230*R.z;rugApply();})()")
        shot("5_reconstruction_zoom")
        assert not errors, errors
        print(json.dumps({"rev": [before["rev"], both["rev"]], "items": count, "iou_with_confirmed_marks": iou}, ensure_ascii=False, indent=1))
        br.close()


if __name__ == "__main__":
    main()
