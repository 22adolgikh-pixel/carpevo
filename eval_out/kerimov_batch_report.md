# Масштабный поиск орнаментов Л. Керимова на реальных коврах (`gemini-3.7-flash` Batch API)

- **Дата:** 2026-12-02
- **Ветка:** `exp/google-stack`
- **Скрипт:** [gemini_kerimov_batch.py](file:///Users/dolgikh/carpevo/cps/tools/gemini_kerimov_batch.py)
- **Охват:** **265 названных схем Л. Керимова** с привязкой к конкретным композициям базы (3..5 `rect`-ковров на схему = **1 278 пар**, 73 уникальных ковра).

---

## 1. Итоги прогона (`1 278 / 1 278`, 0 ошибок, **\$5.02**)

| Метрика | Значение |
|---|---|
| Схем Керимова / пар проверено | **265** схем · **1 278** пар |
| **Найдено схем (`confidence ≥ 0.85`)** | **134 схемы (50.6%)** |
| **Найдено пар / рамок `box_2d`** | **283 пары** · **1 258** центрированных рамок |
| Стоимость Batch API (−50%) | **\$5.02** (~0.40 цента за готовую рамку) |

## 2. Визуальный контроль
- Сводный лист топ-20 найденных орнаментов: [kerimov_batch_sheet.jpg](file:///Users/dolgikh/carpevo/eval_out/kerimov_batch_sheet.jpg)
- Интерактивный HTML-ревьюер (топ-150, клавиши `1/2/3`): [kerimov_batch_review.html](file:///Users/dolgikh/carpevo/eval_out/kerimov_batch_review.html)
- Полный JSON: `eval_out/kerimov_batch_results.json`
