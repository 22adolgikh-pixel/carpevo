"""T-048: Аудит покрытия Золотого пула по ковровым школам и сюжетам (композициям)."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from cps.gold_pool import is_gold_row


def main() -> None:
    cards_dir = Path("eval_out/_frame_retrain/cards/rugs")
    dict_data = json.loads(Path("cps/models/dictionary.json").read_text(encoding="utf-8"))
    dict_items = dict_data.get("items") or []
    comp_items = [it for it in dict_items if it.get("type") == "composition" or it.get("kind") == "composition"]

    schools_gold = Counter()
    schools_all = Counter()
    comps_gold = Counter()
    comps_all = Counter()
    missing_gold_candidates = defaultdict(list)

    total_live = 0
    total_gold = 0

    for cf in sorted(cards_dir.glob("*.json")):
        r = json.loads(cf.read_text(encoding="utf-8"))
        if r.get("dead") or r.get("use") == "skip":
            continue
        total_live += 1
        row = {
            "id": r.get("id"),
            "dead": r.get("dead"),
            "use": r.get("use"),
            "title": r.get("title") or r.get("name") or "",
            "frame": r.get("frame") or (r.get("auto") or {}).get("frame") or "",
            "w": r.get("w") or 0,
            "h": r.get("h") or 0,
        }
        school = str(r.get("school") or r.get("group") or "unknown").strip().lower()
        comp = str(r.get("composition") or r.get("comp") or "").strip()

        schools_all[school] += 1
        if comp:
            comps_all[comp] += 1

        if is_gold_row(row):
            total_gold += 1
            schools_gold[school] += 1
            if comp:
                comps_gold[comp] += 1
        else:
            if school != "unknown":
                missing_gold_candidates[school].append((r.get("id"), row["frame"], row["w"], row["h"]))

    # Find compositions mentioned in dictionary but missing in Gold Pool
    zero_comps = []
    for it in comp_items:
        cid = str(it.get("id") or "")
        names = [cid] + [str(n) for n in (it.get("names") or [])]
        if not any(comps_gold.get(nm, 0) > 0 for nm in names):
            zero_comps.append((cid, (it.get("names_i18n") or {}).get("az") or cid, sum(comps_all.get(nm, 0) for nm in names)))

    lines = [
        "# Аудит покрытия Золотого пула по школам и сюжетам (`T-048`)",
        "",
        f"- **Всего живых карточек в каталоге:** {total_live}",
        f"- **В Золотом пуле (`is_gold_row`):** **{total_gold}** ({total_gold / max(1, total_live) * 100:.1f}%)",
        "",
        "## 1. Покрытие по ковровым школам",
        "",
        "| Школа / группа | В Золотом пуле | Всего в каталоге | Доля в пуле |",
        "|---|---|---|---|",
    ]
    for sch, cnt_all in schools_all.most_common(25):
        cnt_g = schools_gold.get(sch, 0)
        lines.append(f"| `{sch}` | {cnt_g} | {cnt_all} | {cnt_g / max(1, cnt_all) * 100:.1f}% |")

    lines += [
        "",
        "## 2. Топ-20 сюжетов (композиций) в Золотом пуле",
        "",
        "| Сюжет / композиция | В Золотом пуле | Всего в каталоге |",
        "|---|---|---|",
    ]
    for comp, cnt_g in comps_gold.most_common(20):
        lines.append(f"| `{comp}` | {cnt_g} | {comps_all.get(comp, 0)} |")

    lines += [
        "",
        f"## 3. Упомянутые в словаре сюжеты с 0 примеров в Золотом пуле ({len(zero_comps)} из {len(comp_items)})",
        "",
        "| ID сюжета | Название (az) | Есть в общем каталоге |",
        "|---|---|---|",
    ]
    for cid, az_nm, cnt_all in sorted(zero_comps, key=lambda x: (-x[2], x[0]))[:30]:
        lines.append(f"| `{cid}` | {az_nm} | {cnt_all} |")

    Path("eval_out/t048_gold_coverage_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Live: {total_live}, Gold: {total_gold}, Schools: {len(schools_all)}, Comps in gold: {len(comps_gold)}, Zero comps: {len(zero_comps)}/{len(comp_items)}")


if __name__ == "__main__":
    main()
