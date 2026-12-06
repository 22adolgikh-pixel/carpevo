"""Сборка индекса родства 1 183 схем и структурных тегов (`T-049`)."""
import json
from pathlib import Path

from cps.scheme_kinship import build_kinship_index


def main() -> None:
    bundle = json.loads(Path("cps/pixel_schemes_bundle_v2.json").read_text(encoding="utf-8"))
    schemes = bundle["items"]
    idx = build_kinship_index(schemes, sim_threshold=0.88, top_k=10)

    Path("cps/models/scheme_kinship.json").write_text(
        json.dumps(idx, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Отчёт по родству схем и структурным тегам (`T-049`, `cps/scheme_kinship.py`)",
        "",
        f"- **Всего схем в индексе:** {idx['scheme_count']}",
        f"- **Найдено ч/б ↔ цветных пар с высоким сходством (`sim ≥ 0.88`):** **{idx['bw_color_pair_count']}**",
        "",
        "## Распределение структурных тегов (`az/en/ru`)",
        "",
        "| Тег | az | ru | Схем |",
        "|---|---|---|---|",
    ]
    cat = idx["tag_catalog"]
    for t, cnt in idx["tag_counts"].items():
        info = cat.get(t, {})
        lines.append(f"| `{t}` | {info.get('az', t)} | {info.get('ru', t)} | {cnt} |")

    if idx["bw_color_pairs"]:
        lines += [
            "",
            "## Топ-15 ч/б ↔ цветных пар-близнецов",
            "",
            "| Схема A | Схема B | Сходство силуэта |",
            "|---|---|---|",
        ]
        for p in idx["bw_color_pairs"][:15]:
            lines.append(f"| `{p['a']}` | `{p['b']}` | {p['sim']:.4f} |")

    Path("eval_out/t049_scheme_kinship_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"T-049 schemes: {idx['scheme_count']}, bw<->color pairs: {idx['bw_color_pair_count']}")


if __name__ == "__main__":
    main()
