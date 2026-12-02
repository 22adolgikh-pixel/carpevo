# Арбитраж 20 подозрительных двойников (`suspects` из `/api/open/twin_data`) через `gemini-3.7-flash`

- **Дата:** 2026-12-02
- **Ветка:** `exp/google-stack`
- **Скрипт:** [gemini_twin_arbitrate.py](file:///Users/dolgikh/carpevo/cps/tools/gemini_twin_arbitrate.py)

---

## 1. Итоги (`20 / 20`, 49.1 с, **\$0.097** Std)
- **`same_physical_rug`:** **8 пар** (реально один и тот же физический ковёр: совпадают потёртости, сдвиги каймы и точное число повторов, в т.ч. между цветным музейным фото и ч/б сканом из книги).
- **`different_rugs`:** **12 пар** (два разных ковра одной композиции — при `n_sift` до нескольких сотен это были ложные склейки из-за одинакового узора).
- Визуальный лист: [twin_arbitrate_sheet.jpg](file:///Users/dolgikh/carpevo/eval_out/twin_arbitrate_sheet.jpg)
- Полный JSON с объяснением по каждой паре: `eval_out/twin_arbitrate_results.json`
