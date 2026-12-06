"""A/B оценка T-045 (cps/scheme_fit.py) и прототипная сборка T-046 (cps/rug_assembler.py) на реальных коврах."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cps.rug_assembler import assemble_rug
from cps.scheme_fit import fit_scheme_to_crop
from cps.vector_export import export_pattern_vector


def main() -> None:
    cards_dir = Path("eval_out/_frame_retrain/cards/rugs")
    rugs_img_dir = Path("eval_out/_t038_ab/rugs")
    bundle = json.loads(Path("cps/pixel_schemes_bundle_v2.json").read_text(encoding="utf-8"))
    schemes = {it["id"]: it for it in bundle["items"]}
    border_schemes = [
        it for it in bundle["items"]
        if it.get("type") == "border" or "haşiyə" in str(it.get("section", "")).lower()
    ]
    default_border = border_schemes[0] if border_schemes else bundle["items"][0]

    avail_imgs = {p.stem.replace("_rect", ""): p for p in rugs_img_dir.glob("*.jpg")}
    fit_rows = []
    asm_rows = []
    out_svg_dir = Path("eval_out/t046_samples")
    out_svg_dir.mkdir(exist_ok=True)

    for rid, img_p in sorted(avail_imgs.items()):
        cf = cards_dir / f"{rid}.json"
        if not cf.exists():
            continue
        r = json.loads(cf.read_text(encoding="utf-8"))
        lay = r.get("layout") or {}
        marks = [
            m for m in (r.get("marks") or [])
            if m.get("scheme") in schemes and m.get("box") and len(m["box"]) == 4
        ]
        if marks and len(fit_rows) < 20:
            rgb = np.asarray(Image.open(img_p).convert("RGB"))
            H, W = rgb.shape[:2]
            for m in marks[:3]:
                bx, by, bw, bh = m["box"]
                x0, y0 = max(0, int(bx * W)), max(0, int(by * H))
                x1, y1 = min(W, int((bx + bw) * W)), min(H, int((by + bh) * H))
                if x1 - x0 < 8 or y1 - y0 < 8:
                    continue
                crop = rgb[y0:y1, x0:x1]
                sch = schemes[m["scheme"]]
                res_fit = fit_scheme_to_crop(crop, sch, allow_mirror=True)
                res_naive = fit_scheme_to_crop(crop, sch, allow_mirror=False, max_shift=0)
                fit_rows.append((
                    rid, m["scheme"], res_naive["fit_score"], res_fit["fit_score"],
                    res_fit["orientation"], res_fit["shift"],
                ))
                if len(fit_rows) >= 20:
                    break

        fld = lay.get("field") or {}
        if fld.get("curves") and fld.get("w") and fld.get("h") and len(asm_rows) < 5:
            rgb = np.asarray(Image.open(img_p).convert("RGB"))
            cv = fld["curves"]
            fw, fh = float(fld["w"]), float(fld["h"])
            fbox = [
                float(np.median(cv["left"])) / fw,
                float(np.median(cv["top"])) / fh,
                1.0 - float(np.median(cv["right"])) / fw,
                1.0 - float(np.median(cv["bot"])) / fh,
            ]
            els = [{"box": m["box"], "scheme": schemes[m["scheme"]]} for m in marks[:12]]
            wk = 120
            hk = max(60, int(round(wk * (rgb.shape[0] / max(1, rgb.shape[1])))))
            asm = assemble_rug(
                wk, hk,
                field_box=fbox,
                field_elements=els,
                border_scheme=default_border,
                rect_rgb=rgb,
                rug_id=rid,
            )
            svg, _pat = export_pattern_vector(asm)
            (out_svg_dir / f"{rid}.svg").write_text(svg, encoding="utf-8")
            asm_rows.append((rid, wk, hk, asm["placed_elements"], len(asm["palette"]), len(svg)))

    lines_45 = [
        "# Отчёт о посадке и перекраске схем (`T-045`, `cps/scheme_fit.py`)",
        "",
        f"- **Проверено реальных пар (кроп ковра ↔ схема):** {len(fit_rows)}",
    ]
    if fit_rows:
        n_sc = [x[2] for x in fit_rows]
        f_sc = [x[3] for x in fit_rows]
        lines_45 += [
            f"- **Средний NCC (базовый без зеркала/сдвига):** {np.mean(n_sc):.4f}",
            f"- **Средний NCC (D4 + сдвиг в узлах `scheme_fit`):** **{np.mean(f_sc):.4f}** (+{np.mean(f_sc) - np.mean(n_sc):.4f})",
            "",
            "| Ковёр | Схема | Базовый NCC | Fitted NCC | Ориентация | Сдвиг |",
            "|---|---|---|---|---|---|",
        ]
        for rid, sid, ns, fs, ori, sh in fit_rows:
            lines_45.append(
                f"| `{rid}` | `{sid}` | {ns:.4f} | {fs:.4f} | {ori['rot_deg']}° flip={ori['flip_h']} | ({sh['dx']},{sh['dy']}) |"
            )
    Path("eval_out/t045_scheme_fit_report.md").write_text("\n".join(lines_45) + "\n", encoding="utf-8")

    lines_46 = [
        "# Отчёт о сквозной поузловой сборке ковров (`T-046`, `cps/rug_assembler.py`)",
        "",
        f"- **Собрано полных ковров Золотого пула:** {len(asm_rows)}",
        "",
        "| Ковёр | Сетка (узлов) | Посажено элементов | Цветов в палитре | Размер `<path>` SVG |",
        "|---|---|---|---|---|",
    ]
    for rid, wk, hk, pe, nc, ssz in asm_rows:
        lines_46.append(f"| `{rid}` | {wk}×{hk} | {pe} | {nc} | {ssz / 1024:.1f} КБ |")
    Path("eval_out/t046_rug_assembler_report.md").write_text("\n".join(lines_46) + "\n", encoding="utf-8")
    print(f"T-045 rows: {len(fit_rows)}, T-046 rows: {len(asm_rows)}")


if __name__ == "__main__":
    main()
