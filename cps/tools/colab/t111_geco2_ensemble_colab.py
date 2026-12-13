# t111_geco2_ensemble_colab.py — T-111 (H7): Ансамбль GeCo2 + SAM 3 для повторов (Т1).
#
# Объединяет предложения SAM 3 (`cps/tools/bench/preds/t107_t1.jsonl`) и GeCo2 (`jerpelhan/GECO2`)
# через Weighted Boxes Fusion (`cps.repeat_ensemble.fuse_repeat_proposals`) с уменьшением крупных
# медальонов до <80 px (`scale_for_geco2`). Сравнивает precision/recall/F1 против одного SAM 3.
#
# Запуск (Colab T4, ~5 ГБ VRAM):
#   %cd /content/carpevo
#   %run cps/tools/colab/t111_geco2_ensemble_colab.py --sam3 cps/tools/bench/preds/t107_t1.jsonl --geco2 cps/tools/bench/preds/geco2_t1.jsonl
import argparse, json, os, sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
from cps import repeat_ensemble as RE
from cps.tools.bench.score import load_preds, score


def load_by_key(path: str):
    out = defaultdict(list)
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            r = json.loads(s)
            if r.get("task") != "T1":
                continue
            key = (r["rid"], r.get("group"))
            for b in r.get("boxes") or []:
                if isinstance(b, dict):
                    out[key].append(b)
                else:
                    out[key].append({"box": b, "score": 0.6})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="cps/tools/bench/gold.json")
    ap.add_argument("--sam3", required=True)
    ap.add_argument("--geco2", required=True)
    ap.add_argument("--min-votes", type=int, default=1)
    ap.add_argument("--iou-thr", type=float, default=0.45)
    ap.add_argument("--out-pred", default="cps/tools/bench/preds/t111_t1.jsonl")
    ap.add_argument("--out-report", default="eval_out/t111_geco2_ensemble.md")
    a = ap.parse_args()

    sam3_m = load_by_key(a.sam3)
    geco_m = load_by_key(a.geco2)
    keys = sorted(set(sam3_m) | set(geco_m))
    fused_rows = []
    for rid, grp in keys:
        fused = RE.fuse_repeat_proposals(
            {"sam3": sam3_m[(rid, grp)], "geco2": geco_m[(rid, grp)]},
            iou_thr=a.iou_thr,
            min_votes=a.min_votes,
        )
        fused_rows.append({"task": "T1", "rid": rid, "group": grp, "boxes": [f["box"] for f in fused]})

    os.makedirs(os.path.dirname(a.out_pred), exist_ok=True)
    with open(a.out_pred, "w", encoding="utf-8") as w:
        for r in fused_rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    gold = json.load(open(a.gold, encoding="utf-8"))
    r_sam = score(gold, load_preds(a.sam3), "test", tasks=("T1",))
    r_ens = score(gold, load_preds(a.out_pred), "test", tasks=("T1",))
    os.makedirs(os.path.dirname(a.out_report), exist_ok=True)
    with open(a.out_report, "w", encoding="utf-8") as w:
        w.write(
            f"# T-111 GeCo2 + SAM 3 Repeat Ensemble (T1)\n\n"
            f"- SAM 3 only: `{json.dumps(r_sam.get('T1', {}).get('point', {}))}`\n"
            f"- Ensemble (min_votes={a.min_votes}, iou={a.iou_thr}): `{json.dumps(r_ens.get('T1', {}).get('point', {}))}`\n"
        )
    print("Wrote", a.out_report)


if __name__ == "__main__":
    main()
