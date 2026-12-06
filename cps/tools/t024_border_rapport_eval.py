"""T-024: Прогон border_rapport на 30 выпрямленных коврах с layout.field и генерация 4-стороннего SVG-прототипа."""
import json
import os
import sys
import urllib.request
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CPS_DIR = os.path.abspath(os.path.join(HERE, ".."))
ROOT_DIR = os.path.abspath(os.path.join(CPS_DIR, ".."))
sys.path.insert(0, CPS_DIR)

import border_rapport as BR
import shape_hint as SH


def load_key():
    env_p = os.path.join(ROOT_DIR, ".env")
    if not os.path.exists(env_p):
        return ""
    for l in open(env_p, encoding="utf-8"):
        l = l.strip()
        if l.startswith("CPS_UP_KEY="):
            return l.split("=", 1)[1].strip().strip("\"'")
    return ""


def rectify_rug(img, quad, fw, fh):
    H, W = img.shape[:2]
    src = np.float32([[x * W, y * H] for x, y in quad])
    dst = np.float32([[0, 0], [fw, 0], [fw, fh], [0, fh]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (int(fw), int(fh)), flags=cv2.INTER_LINEAR)


def main():
    cards_dir = os.path.join(ROOT_DIR, "eval_out/_frame_retrain/cards/rugs")
    img_dir = os.path.join(ROOT_DIR, "eval_out/_t038_ab/rugs")
    sch_dir = os.path.join(ROOT_DIR, "eval_out/_t038_ab/schemes")
    os.makedirs(img_dir, exist_ok=True)
    key = load_key()

    bundle = json.load(open(os.path.join(CPS_DIR, "pixel_schemes_bundle_v2.json"), encoding="utf-8"))
    schemes = {it["id"]: {"name": it.get("az_name") or it.get("name") or it["id"], "motif": it.get("motif") or "", "done": True} for it in bundle["items"]}
    SH.build_index(sch_dir, schemes, cache_path=os.path.join(ROOT_DIR, "eval_out/_t038_ab/shape_idx.npz"))

    # Берём 30 ковров с подтверждёнными quad и field.curves
    selected = []
    for f in sorted(os.listdir(cards_dir)):
        if not f.endswith(".json"):
            continue
        r = json.load(open(os.path.join(cards_dir, f), encoding="utf-8"))
        lay = r.get("layout") or {}
        q = lay.get("quad")
        fld = lay.get("field") or {}
        if q and len(q) == 4 and fld.get("curves") and fld.get("w") and fld.get("h"):
            selected.append(r)
        if len(selected) >= 30:
            break

    rows_md = []
    found_cnt = 0
    matched_cnt = 0
    for r in selected:
        rid = r["id"]
        ip = os.path.join(img_dir, rid + ".jpg")
        if not os.path.exists(ip) and key:
            try:
                urllib.request.urlretrieve(f"https://studio.carpets.wiki/api/open/rug/{rid}.jpg?key={key}", ip)
            except Exception:
                continue
        img = cv2.imread(ip)
        if img is None:
            continue
        lay = r["layout"]
        fld = lay["field"]
        rect = rectify_rug(img, lay["quad"], fld["w"], fld["h"])
        res = BR.analyze_rug_borders(rect, fld["curves"], rug_id=rid, scheme_matcher=SH.match_schemes)
        best_s = res.get("best_side")
        if best_s:
            found_cnt += 1
            rap = res["sides"][best_s]["rapport"]
            per_str = f"{rap['period_px']}px ({rap['repeats']}×, conf={rap['confidence']})"
            stripes_n = len(res["sides"][best_s]["stripes"])
        else:
            per_str = "не найден"
            stripes_n = 0
        sch = res.get("scheme")
        if sch:
            matched_cnt += 1
            sch_str = f"{sch['id']} ({sch.get('name') or ''}, {sch['score']})"
        else:
            sch_str = "—"
        rows_md.append(f"| `{rid}` | {best_s or '—'} | {stripes_n} | {per_str} | {sch_str} |")

    # Прототип 4-сторонней сборки на базе реальной схемы каймы из bundle
    border_item = next(
        (it for it in bundle["items"] if "haşiyə" in (it.get("az_name") or "").lower() or "кайм" in (it.get("name") or "").lower() or it["w"] >= 2 * it["h"]),
        bundle["items"][0],
    )
    svg = BR.assemble_4sided_svg(border_item, rug_w=800, rug_h=1200, border_depth=110)
    svg_path = os.path.join(ROOT_DIR, "eval_out/t024_sample_4sided.svg")
    open(svg_path, "w", encoding="utf-8").write(svg)

    n = len(rows_md) or 1
    md = [
        "# Отчёт `T-024`: пайплайн кайм (`border_rapport.py`) на 30 выпрямленных коврах",
        "",
        f"- **Выборка:** {len(rows_md)} ковров с `layout.quad` и `layout.field.curves`.",
        f"- **1D-раппорт главной каймы найден:** {found_cnt}/{len(rows_md)} ({found_cnt/n*100:.1f}%).",
        f"- **Сматчено со схемой `zone=border`:** {matched_cnt}/{len(rows_md)}.",
        f"- **4-сторонний векторный прототип:** `eval_out/t024_sample_4sided.svg` (из схемы `{border_item['id']}`).",
        "",
        "| Ковёр | Лучшая сторона | Полос | 1D-раппорт (шаг, повторы, conf) | Сматченная схема |",
        "|---|---|---:|---|---|",
        *rows_md,
        "",
    ]
    out_md = os.path.join(ROOT_DIR, "eval_out/border_rapport_report.md")
    open(out_md, "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
