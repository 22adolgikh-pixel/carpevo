"""T-104: сборка замороженного бенчмарка Latif (наборы dev/test и эталон).

Читает только данные ветки cps-data (карточки ковров + журнал ответов /m),
ничего не пишет в прод. Детерминирован: тот же seed и та же дата отсечки
дают тот же результат.

    python3 -m cps.tools.bench.build_bench --data /path/to/cps-data/data \
        --cutoff 2026-12-09 --seed 20261209 --out cps/tools/bench

Выход: test_set.json, dev_set.json, gold.json, leak_exclude.json, summary.md.
Эталон — только решения человека, принятые до даты отсечки (п. 1.3 протокола).
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import random
from collections import Counter, defaultdict

QUAD_OK = ("confirmed", "accepted", "edited")  # углы, принятые человеком в студии или /m


def load_cards(data_dir):
    cards = {}
    for f in sorted(glob.glob(os.path.join(data_dir, "rugs", "*.json"))):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        cards[d["id"]] = d
    return cards


def load_micro(data_dir, cutoff_ts):
    out = []
    p = os.path.join(data_dir, "micro.jsonl")
    for line in open(p, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("t", 0) < cutoff_ts:
            out.append(r)
    return out


def stratum(card):
    s = str(card.get("source", ""))
    if "kerimov" in s:
        return "kerimov"
    if "book:" in s or s.startswith("фото из книги"):
        return "book"
    return "photo"


def publishable(card):
    lic = str(card.get("license", "")).lower()
    if not lic or "только" in lic or "не публ" in lic or "non-commercial" in lic:
        return False
    return any(k in lic for k in ("cc", "public domain"))


class UF:
    def __init__(self):
        self.p = {}

    def f(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def u(self, a, b):
        ra, rb = self.f(a), self.f(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def twin_clusters(cards, micro, canon_path=None):
    """Кластеры «один физический ковёр»: same_group, подтверждённые same, ответы /m, карта T-047."""
    uf = UF()
    for rid, c in cards.items():
        uf.f(rid)
        if c.get("same_group"):
            uf.u(rid, "grp:" + str(c["same_group"]))
        for s in c.get("same_ok") or []:
            oid = s.get("id") if isinstance(s, dict) else s
            if oid:
                uf.u(rid, oid)
        if c.get("dup_of"):
            uf.u(rid, c["dup_of"])
    for r in micro:
        if r.get("type") == "same" and r.get("a") == "same" and r.get("other"):
            uf.u(r["rid"], r["other"])
        if r.get("type") == "tw" and r.get("same"):
            for o in r["same"]:
                uf.u(r["rid"], o)
    if canon_path and os.path.exists(canon_path):
        cm = json.load(open(canon_path, encoding="utf-8")).get("canonical_map", {})
        for rid, can in cm.items():
            if isinstance(can, str):
                uf.u(rid, can)
    return uf


def human_marks(card, cutoff_ts):
    """Подтверждённые человеком рамки до отсечки."""
    out = []
    for m in card.get("marks") or []:
        if m.get("status") != "confirmed":
            continue
        t = m.get("confirmed_at") or m.get("at") or 0
        if t and t >= cutoff_ts:
            continue
        out.append(m)
    return out


def groups_of(marks):
    g = defaultdict(list)
    for m in marks:
        g[m.get("group") or m["id"]].append(m)
    return g


def eligible(card, cutoff_ts):
    """Ковёр годится в бенчмарк элементов, если у него есть хотя бы одна пригодная группа:
    ≥ 2 подтверждённые рамки (Т1) или подтверждённое название (Т2).

    Отклонение от черновика протокола (≥ 3 групп и подтверждённые углы): при таком фильтре
    независимых ковров всего 31, и тест в 50 ковров собрать нельзя. Углы требуются только в Т5.
    """
    if card.get("frame") not in (None, "whole") or card.get("fragment"):
        return None
    g = groups_of(human_marks(card, cutoff_ts))
    good = {k: ms for k, ms in g.items() if len(ms) >= 2 or any(m.get("motif") for m in ms)}
    return good or None


def corner_gold(card, micro_by_rid):
    """Углы, поставленные или подтверждённые человеком в /m (не автоприём)."""
    lay = card.get("layout") or {}
    q = lay.get("quad")
    if not q:
        return None
    ans = [r for r in micro_by_rid.get(card["id"], []) if r.get("type") == "quad" and r.get("a") in ("ok", "fix")]
    if not ans:
        return None
    first_t = ans[0].get("t", 0)
    auto = card.get("auto") or {}
    ref = auto.get("ref_quad") or {}
    # машинные углы, существовавшие до первого ответа человека: сеть (ref_quad) или эвристика find_quad
    if ref.get("quad") and ref.get("t", 0) <= first_t:
        mq, src = ref["quad"], "corner_net_v%s" % ref.get("v", "?")
    elif auto.get("quad") and auto.get("t", 0) <= first_t:
        mq, src = auto["quad"], "find_quad"
    else:
        mq, src = None, None
    return {"quad": q, "human": ans[-1].get("a"), "machine_ref_quad": mq, "machine_src": src}


def build(data_dir, cutoff, seed, n_test, n_dev, canon_path=None):
    cutoff_ts = int(dt.datetime.fromisoformat(cutoff).replace(tzinfo=dt.timezone.utc).timestamp())
    cards = load_cards(data_dir)
    micro = load_micro(data_dir, cutoff_ts)
    micro_by_rid = defaultdict(list)
    for r in micro:
        micro_by_rid[r.get("rid", "")].append(r)
    uf = twin_clusters(cards, micro, canon_path)

    elig = {}
    for rid, c in cards.items():
        g = eligible(c, cutoff_ts)
        if g:
            elig[rid] = g

    # один кластер двойников — один кандидат (иначе тест и обучение делят один ковёр)
    by_cluster = {}
    for rid in sorted(elig):
        cl = uf.f(rid)
        cur = by_cluster.get(cl)
        if cur is None or len(elig[rid]) > len(elig[cur]):
            by_cluster[cl] = rid
    pool = sorted(by_cluster.values())
    rng = random.Random(seed)
    strata = defaultdict(list)
    for rid in pool:
        strata[stratum(cards[rid])].append(rid)
    for k in strata:
        rng.shuffle(strata[k])

    # пропорциональное расслоение: сначала dev, потом test
    total = len(pool)
    want = n_test + n_dev
    picks = []
    order = sorted(strata, key=lambda k: -len(strata[k]))
    quota = {k: max(1, round(want * len(strata[k]) / total)) for k in order}
    while sum(quota.values()) > want:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < want:
        quota[max(order, key=lambda k: len(strata[k]) - quota[k])] += 1
    dev, test = [], []
    for k in order:
        lst = strata[k][: quota[k]]
        nd = round(n_dev * quota[k] / want)
        dev += lst[:nd]
        test += lst[nd:]
    while len(dev) < n_dev and test:
        dev.append(test.pop())
    while len(dev) > n_dev:
        test.append(dev.pop())

    test_clusters = {uf.f(r) for r in test}
    dev_clusters = {uf.f(r) for r in dev}
    leak = sorted(r for r in cards if uf.f(r) in test_clusters)
    leak_dev = sorted(r for r in cards if uf.f(r) in dev_clusters)

    gold = {"cutoff": cutoff, "seed": seed, "T1": [], "T2": [], "T3": [], "T4": [], "T5": [], "T6": []}
    names = Counter()
    for split, ids in (("test", test), ("dev", dev)):
        for rid in sorted(ids):
            c = cards[rid]
            for gid, ms in sorted(elig[rid].items()):
                ms = sorted(ms, key=lambda m: (m.get("confirmed_at") or m.get("at") or 0, m["id"]))
                motif = next((m.get("motif") for m in ms if m.get("motif")), "")
                if len(ms) >= 2:
                    gold["T1"].append({"split": split, "rid": rid, "group": gid, "exemplar": ms[0]["box"],
                                       "targets": [m["box"] for m in ms], "zones": [m.get("zone") for m in ms]})
                if motif:
                    names[motif] += split == "test"
                    gold["T2"].append({"split": split, "rid": rid, "group": gid, "box": ms[0]["box"], "name": motif,
                                       "scheme": ms[0].get("scheme") or ""})
            cg = corner_gold(c, micro_by_rid)
            if cg:
                gold["T5"].append({"split": split, "rid": rid, **cg})
            if c.get("school") and c.get("school_by") and "подпис" in str(c.get("school_by")):
                gold["T6"].append({"split": split, "rid": rid, "school": c["school"], "why": c["school_by"]})

    # T3: группа тестового ковра, найденная человеком на других коврах (xfind / xsame «тот же»)
    found = defaultdict(set)  # (rid, motif) -> other rids
    for rid, c in cards.items():
        for m in human_marks(c, cutoff_ts):
            src = m.get("found_from")
            if src and src in cards:
                found[src].add((rid, m.get("motif") or ""))
    for r in micro:
        if r.get("type") == "xsame" and r.get("a") == "same" and r.get("key"):
            try:
                left, right = r["key"].split("~", 1)
                a_rid, a_g = left.split("|")[:2]
                b_rid = right.split("|")[0]
                found[a_rid].add((b_rid, "g:" + a_g))
            except ValueError:
                pass
    by_src = defaultdict(list)
    for rid in pool:
        by_src[stratum(cards[rid])].append(rid)
    all_by_src = defaultdict(list)
    for rid, c in cards.items():
        if (c.get("layout") or {}).get("quad_status") in QUAD_OK:
            all_by_src[stratum(c)].append(rid)
    for split, ids in (("test", test), ("dev", dev)):
        for rid in sorted(ids):
            pos = sorted({o for o, _ in found.get(rid, set()) if uf.f(o) != uf.f(rid)})
            if not pos:
                continue
            pos = pos[:5]
            st = stratum(cards[rid])
            negs = [x for x in sorted(all_by_src[st]) if x not in pos and uf.f(x) != uf.f(rid)
                    and not any(uf.f(x) == uf.f(p) for p in pos)]
            rng2 = random.Random(f"{seed}:{rid}")
            rng2.shuffle(negs)
            cand = pos + negs[: 20 - len(pos)]
            rng2.shuffle(cand)
            ex = next((g for g in gold["T1"] + gold["T2"] if g["rid"] == rid), None)
            gold["T3"].append({"split": split, "rid": rid, "exemplar_box": (ex or {}).get("exemplar") or (ex or {}).get("box"),
                               "candidates": cand, "positives": pos})

    # T4: пары из карточек «двойники» /m: 50 «тот же» + 50 «похож, но другой» (сначала «похож»)
    pos, sim, neg = [], [], []
    for r in micro:
        if r.get("type") == "tw" and r.get("a") == "done":
            same = set(r.get("same") or [])
            similar = set(r.get("similar") or [])
            for o in r.get("ids") or []:
                pair = tuple(sorted((r["rid"], o)))
                (pos if o in same else sim if o in similar else neg).append(pair)
        elif r.get("type") == "same" and r.get("other"):
            pair = tuple(sorted((r["rid"], r["other"])))
            {"same": pos, "similar": sim}.get(r.get("a"), neg).append(pair)
    rng4 = random.Random(f"{seed}:T4")
    pos, sim, neg = (sorted(set(x)) for x in (pos, sim, neg))
    pos_set = set(pos)
    sim = [p for p in sim if p not in pos_set]
    neg = [p for p in neg if p not in pos_set and p not in set(sim)]
    for lst in (pos, sim, neg):
        rng4.shuffle(lst)
    hard = (sim + neg)[:60]
    t4 = [(p, 1) for p in pos[:60]] + [(p, 0) for p in hard]
    for i, ((a, b), lab) in enumerate(t4):
        split = "dev" if (i % 6 == 5) else "test"
        gold["T4"].append({"split": split, "a": a, "b": b, "same": lab,
                           "hard": lab == 0 and (a, b) in set(sim)})

    meta = {"cutoff": cutoff, "seed": seed, "eligible": len(elig), "clusters": len(pool),
            "strata_pool": {k: len(v) for k, v in strata.items()}}
    test_set = [{"rid": r, "stratum": stratum(cards[r]), "publishable": publishable(cards[r])} for r in sorted(test)]
    dev_set = [{"rid": r, "stratum": stratum(cards[r]), "publishable": publishable(cards[r])} for r in sorted(dev)]
    leak_ex = {"test_clusters": leak, "dev_clusters": leak_dev,
               "note": "Ковры этих кластеров двойников не должны попадать в обучение и в индекс названных вырезок."}
    return meta, test_set, dev_set, gold, leak_ex, dict(names)


def summary_md(meta, test_set, dev_set, gold):
    def cnt(task, split):
        return sum(1 for g in gold[task] if g["split"] == split)

    lines = [
        "# Бенчмарк Latif — состав (T-104)", "",
        f"Отсечка эталона: {meta['cutoff']} · seed {meta['seed']} · подходящих ковров {meta['eligible']} "
        f"(кластеров двойников {meta['clusters']}).", "",
        f"Тест: {len(test_set)} ковров ({dict(Counter(r['stratum'] for r in test_set))}), "
        f"с открытой лицензией {sum(r['publishable'] for r in test_set)}.",
        f"Dev: {len(dev_set)} ковров ({dict(Counter(r['stratum'] for r in dev_set))}).", "",
        "| задача | test | dev |", "|---|---|---|",
    ]
    for t in ("T1", "T2", "T3", "T4", "T5", "T6"):
        lines.append(f"| {t} | {cnt(t, 'test')} | {cnt(t, 'dev')} |")
    lines += ["", f"Названий в эталоне Т2 (test): {len({g['name'] for g in gold['T2'] if g['split']=='test'})}."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cutoff", default="2026-12-09")
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--n-dev", type=int, default=10)
    ap.add_argument("--canon", default="data/twins_canonical_map.json")
    ap.add_argument("--out", default="cps/tools/bench")
    a = ap.parse_args()
    meta, test_set, dev_set, gold, leak, names = build(a.data, a.cutoff, a.seed, a.n_test, a.n_dev, a.canon)
    os.makedirs(a.out, exist_ok=True)
    w = lambda n, o: json.dump(o, open(os.path.join(a.out, n), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    w("test_set.json", {"meta": meta, "rugs": test_set})
    w("dev_set.json", {"meta": meta, "rugs": dev_set})
    w("gold.json", gold)
    w("leak_exclude.json", leak)
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write(summary_md(meta, test_set, dev_set, gold))
    print(summary_md(meta, test_set, dev_set, gold))


if __name__ == "__main__":
    main()
