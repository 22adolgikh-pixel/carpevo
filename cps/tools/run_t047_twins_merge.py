"""Генерация отчёта T-047 по склейке двойников и выбору мастер-ковров."""
import json
from pathlib import Path

from cps.twins_merge import merge_twin_clusters


def main() -> None:
    cards_dir = Path("eval_out/_frame_retrain/cards/rugs")
    cards = {}
    pairs = []
    same_groups: dict[str, list[str]] = {}
    for cf in cards_dir.glob("*.json"):
        r = json.loads(cf.read_text(encoding="utf-8"))
        rid = str(r.get("id") or cf.stem)
        cards[rid] = r
        if r.get("dup_of"):
            pairs.append((rid, str(r["dup_of"])))
        if r.get("same_group"):
            same_groups.setdefault(str(r["same_group"]), []).append(rid)
        for s in (r.get("same") or []):
            if isinstance(s, str):
                pairs.append((rid, s))
            elif isinstance(s, dict) and s.get("id"):
                pairs.append((rid, str(s["id"])))
        for tw in (r.get("twins") or []):
            if isinstance(tw, str):
                pairs.append((rid, tw))
            elif isinstance(tw, dict) and tw.get("id"):
                pairs.append((rid, tw["id"]))
    for mems in same_groups.values():
        for i in range(1, len(mems)):
            pairs.append((mems[0], mems[i]))

    t014_p = Path("eval_out/t014_duplicates_report.json")
    if t014_p.exists():
        d14 = json.loads(t014_p.read_text(encoding="utf-8"))
        for cl in d14.get("clusters") or []:
            mems = [m.get("id") or m for m in (cl.get("items") or cl.get("members") or []) if m]
            for i in range(1, len(mems)):
                pairs.append((mems[0], mems[i]))

    tiers = {}
    gp_p = Path("data/gold_pool.json")
    if gp_p.exists():
        gp = json.loads(gp_p.read_text(encoding="utf-8"))
        for it in gp.get("items") or []:
            if it.get("id") and it.get("tier"):
                tiers[str(it["id"])] = str(it["tier"])

    res = merge_twin_clusters(cards, pairs, tier_by_id=tiers)
    lines = [
        "# Отчёт по склейке двойников и выбору мастер-ковров (`T-047` / `T-014`)",
        "",
        f"- **Всего карточек в анализе:** {len(cards)}",
        f"- **Канонических кластеров двойников:** **{res['cluster_count']}**",
        f"- **Объединено записей:** {res['merged_rugs']}",
        f"- **Скрыто дублей (оставлены как `same_as`):** **{res['hidden_count']}**",
        "",
    ]
    if res["clusters"]:
        lines += [
            "## Примеры склеенных кластеров (топ-15)",
            "",
            "| Мастер-ковёр (`canonical_id`) | Скор мастера | Дубли (`same_as`) |",
            "|---|---|---|",
        ]
        for cl in res["clusters"][:15]:
            lines.append(f"| `{cl['master_id']}` | {cl['master_score']:.1f} | {', '.join('`' + x + '`' for x in cl['same_as'])} |")

    Path("eval_out/t047_twins_merge_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path("data/twins_canonical_map.json").write_text(
        json.dumps(
            {
                "cluster_count": res["cluster_count"],
                "hidden_count": res["hidden_count"],
                "canonical_map": res["canonical_map"],
                "hidden_duplicates": res["hidden_duplicates"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"T-047 clusters: {res['cluster_count']}, merged: {res['merged_rugs']}, hidden: {res['hidden_count']}")


if __name__ == "__main__":
    main()
