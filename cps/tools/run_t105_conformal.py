"""T-105: калибровка конформного автоприёма по решениям эксперта и отчёт.

    python3 -m cps.tools.run_t105_conformal --data /path/to/cps-data/data

Ковры тестового бенчмарка (и их двойники) из калибровки исключены.
Выход: cps/models/conformal_accept_v1.json (пороги по всем данным вне бенчмарка, для
«теневого» режима) и eval_out/t105_conformal_accept.md (проверка «раньше → позже»).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

from cps import conformal_accept as ca
from cps import mark_calib as mc

QUEUE_RU = {
    "repeats": "поиск повторов по образцу (v2, OpenCV)",
    "elem_net": "поиск по образцу, сеть элементов",
    "symmetry": "симметрия ковра",
    "xfind_night": "ночной поиск на других коврах",
    "twin_transfer": "перенос с двойника",
    "xsame": "«тот же элемент на другом ковре» (xsame)",
}


def calib_section(cards, alpha):
    """Обучаемая калибровка балла (sklearn, офлайн): ранние 40 % → обучение, 30 % → порог, 30 % → проверка."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    X, y, T, M = [], [], [], []
    for c in cards:
        feats = mc.card_features(c)
        for m in c.get("marks") or []:
            if m["id"] in feats and m.get("status") in ("confirmed", "rejected") and not m.get("xfer"):
                X.append(feats[m["id"]]); y.append(int(m["status"] == "confirmed"))
                T.append(m.get("confirmed_at") or m.get("fixed_at") or m.get("at") or 0); M.append(str(m.get("machine")))
    X, y, T, M = map(np.array, (X, y, T, M))
    o = np.argsort(T, kind="stable")
    X, y, T, M = X[o], y[o], T[o], M[o]
    n = len(y); a, b = int(.4 * n), int(.7 * n)
    mu, sd = X[:a].mean(0), X[:a].std(0) + 1e-9
    lr = LogisticRegression(C=1.0, max_iter=5000).fit((X[:a] - mu) / sd, y[:a])
    p = lr.predict_proba((X - mu) / sd)[:, 1]
    lines = ["", "## Калиброванная вероятность подтверждения (`cps/mark_calib.py`)", "",
             "Логистическая модель по признакам группы. Обучение — ранние 40 % решений, порог — следующие 30 %, "
             "проверка — последние 30 %.", "",
             "| очередь | решений (проверка) | AUC сырого балла | AUC модели | порог LTT (α) | доля автоприёма | ошибок / принято | верхняя граница 95 % |",
             "|---|---|---|---|---|---|---|---|"]
    names = {"1": "repeats", "embed": "elem_net", "sym": "symmetry"}
    for mach in mc.MACHINES:
        sel = M == mach
        te = sel.copy(); te[:b] = False
        ca_ = sel.copy(); ca_[:a] = False; ca_[b:] = False
        if te.sum() < 30 or len(set(y[te])) < 2:
            continue
        auc_raw = roc_auc_score(y[te], X[te, 0]); auc_m = roc_auc_score(y[te], p[te])
        for al in (alpha, 0.03, 0.05):
            thr = ca.ltt_threshold(list(p[ca_]), list(y[ca_]), alpha=al)
            if thr:
                acc = te & (p >= thr["threshold"])
                e = int((1 - y[acc]).sum()); k = int(acc.sum())
                lines.append(f"| {QUEUE_RU.get(names[mach])} | {int(te.sum())} | {auc_raw:.2f} | {auc_m:.2f} | {thr['threshold']:.3f} ({al:.0%}) | "
                             f"{k / te.sum():.0%} | {e} / {k} | {ca.cp_upper(e, k):.1%} |")
                break
        else:
            lines.append(f"| {QUEUE_RU.get(names[mach])} | {int(te.sum())} | {auc_raw:.2f} | {auc_m:.2f} | не проходит даже при 5 % | 0 % | — | — |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--leak", default="cps/tools/bench/leak_exclude.json")
    ap.add_argument("--alpha", type=float, default=ca.ALPHA)
    ap.add_argument("--delta", type=float, default=ca.DELTA)
    a = ap.parse_args()
    excl = set(json.load(open(a.leak, encoding="utf-8"))["test_clusters"]) if os.path.exists(a.leak) else set()
    cards = []
    for f in glob.glob(os.path.join(a.data, "rugs", "*.json")):
        d = json.load(open(f, encoding="utf-8"))
        if d["id"] not in excl:
            cards.append(d)
    micro = [json.loads(l) for l in open(os.path.join(a.data, "micro.jsonl"), encoding="utf-8") if l.strip()]
    queues = ca.mark_examples(cards)
    xs = [r for r in ca.xsame_examples(micro) if r[3] not in excl]
    if xs:
        queues["xsame"] = xs

    model = {"v": 1, "t": int(time.time()), "alpha": a.alpha, "delta": a.delta,
             "note": "LTT, сетка порогов с поправкой Бонферрони; бенчмарк T-104 исключён", "queues": {}}
    lines = [
        "# T-105 — конформный автоприём (Learn-Then-Test)", "",
        f"Цель: ошибка среди автопринятого ≤ {a.alpha:.0%} с уверенностью {1 - a.delta:.0%}. "
        f"Проверка честная по времени: порог подбирается на ранних 60 % решений, проверяется на поздних 40 %. "
        f"Ковры бенчмарка T-104 и их двойники ({len(excl)}) исключены.", "",
        "| очередь | решений | точность сейчас (поздние) | порог | доля автоприёма (поздние) | ошибок / принято | верхняя граница ошибки 95 % |",
        "|---|---|---|---|---|---|---|",
    ]
    for q in sorted(queues, key=lambda k: -len(queues[k])):
        rows = queues[q]
        ev = ca.temporal_eval(rows, 0.6, a.alpha, a.delta)
        full = ca.ltt_threshold([r[0] for r in rows], [r[1] for r in rows], a.alpha, a.delta)
        model["queues"][q] = {"threshold": full["threshold"] if full else None, "n": len(rows),
                              "coverage": (full["n_accept"] / len(rows)) if full else 0.0,
                              "errors": full["errors"] if full else None, "n_accept": full["n_accept"] if full else 0}
        if ev["threshold"] is None:
            cells = ["—", "0 %", "—", "—"]
        else:
            cells = [f"{ev['threshold']:.3f}", f"{ev['coverage_test']:.0%}",
                     f"{ev['errors_test']} / {ev['n_accept_test']}",
                     f"{ev['error_upper95_test']:.1%}" if ev["error_upper95_test"] is not None else "—"]
        bp = ev["base_precision_test"]
        lines.append(f"| {QUEUE_RU.get(q, q)} | {len(rows)} | {bp:.0%} | " + " | ".join(cells) + " |")
    xf = [r for r in micro if r.get("type") == "xfind" and r.get("a") == "done" and r.get("n")]
    if xf:
        yes = sum(len(r.get("yes") or []) for r in xf)
        tot = sum(r["n"] for r in xf)
        lines += ["", f"Ночной поиск (xfind): по карточкам /m принято {yes} из {tot} показанных находок ({yes / tot:.0%}). "
                  "Баллов в журнале нет, поэтому порог для него считается только из очереди сервера — "
                  "нужна выгрузка `/api/open/xfind` с баллами (ключ-наблюдатель)."]
    lines += calib_section(cards, a.alpha)
    lines += [
        "", "## Пороги для «теневого» режима (по всем решениям вне бенчмарка)", "",
        "| очередь | порог | доля автоприёма | ошибок / принято |", "|---|---|---|---|",
    ]
    for q, v in model["queues"].items():
        thr = "выключен" if v["threshold"] is None else f"{v['threshold']:.3f}"
        lines.append(f"| {QUEUE_RU.get(q, q)} | {thr} | {v['coverage']:.0%} | "
                     f"{v['errors'] if v['errors'] is not None else '—'} / {v['n_accept']} |")
    lines += [
        "", "## Вывод (09.12.2026)", "",
        "- **Гипотеза H1 в исходной форме отвергнута на текущих данных:** ни одна очередь не даёт автоприём с ошибкой ≤ 2 % "
        "(и даже ≤ 5 %) с заметным покрытием. Причина — баллы машины слабо разделяют верные и неверные предложения: "
        "у сети элементов высокий балл даже чаще означает отказ (AUC < 0,5), у симметрии ошибок около половины при любом балле.",
        "- Ближе всех — поиск повторов: у 100 лучших по баллу предложений ошибок около 2 %, но по времени качество плывёт, "
        "и честная проверка «раньше → позже» гарантию не подтверждает.",
        "- Перенос с двойника точен (3 отказа из 206 за всё время), но решений вне бенчмарка мало: для гарантии 2 % нужно "
        "≥ 149 подряд без ошибок выше порога. Включить, когда наберётся ~300 решений с ≤ 1 ошибкой.",
        "- Обучаемая калибровка по признакам группы (`cps/mark_calib.py`) сырой балл поиска повторов не улучшила.",
        "- Значит, автоприём упирается в качество предложений, а не в выбор порога: сначала T-107 (SAM 3 по образцу) "
        "и T-109 (metric learning), затем повторить этот замер тем же скриптом.",
        "", "## Как читать", "",
        "- «Порог выключен» — данных мало или точность слишком низкая, чтобы гарантировать ≤ 2 %; очередь остаётся у эксперта.",
        "- Гарантия — относительно ответов одного эксперта и при тех же источниках и версиях моделей. "
        "При смене модели поиска или нового источника фото — перекалибровать.",
        "- Включать только после 2 недель теневого режима: автоприём считается, но эксперт видит всё; затем аудит 5 % автопринятого.",
    ]
    os.makedirs("eval_out", exist_ok=True)
    open("eval_out/t105_conformal_accept.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump(model, open("cps/models/conformal_accept_v1.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
