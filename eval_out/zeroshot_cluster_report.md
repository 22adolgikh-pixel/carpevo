# Бесплатная кластеризация zero-shot элементов Волны 1 (`DINOv3-S + овал 112×112`, v1 → v2) + пакет `xfind` (525 рамок)

- **Дата:** 2026-12-01
- **Ветка:** `exp/google-stack`
- **Пакет `xfind` для студии:** `eval_out/xfind_full_upload_pack.json` (**25 групп эталонов, 525 готовых центрированных рамок** в формате `/api/open/xfind_upload`).
- **Скрипт кластеризации (Colab T4, 0 API):** [zeroshot_cluster_colab.py](file:///Users/dolgikh/carpevo/cps/tools/colab/zeroshot_cluster_colab.py) (время `v2`: **64.6 с**, 497 ковров).

---

## 1. Сравнение `v1` (sym4-mean, `thr=0.80`) vs `v2` (без размытия, `max sym4`, `thr=0.86 → 0.80`)

| Версия | Валидных кропов | Кластеров (`≥ 3` ковров) | Элементов в кластерах | Результат |
|---|---|---|---|---|
| `v1` (`sym4` mean, `0.80`) | 2 145 | 19 | 1 460 | Первые 5 кластеров слиплись в гигантские (82–440 шт) |
| **`v2` (`max sym4`, `0.86→0.80`)** | **2 145** | **137** | **1 623 (75.7%)** | **Компактные однородные кучи до 32 ковров!** |

### Визуальная проверка `v2` ([zeroshot_clusters_v2_sheet.jpg](file:///Users/dolgikh/carpevo/eval_out/zeroshot_clusters_v2_sheet.jpg))
- Отказ от усреднения `sym4` и переход на `max` по 4 чётким ориентациям полностью убрали слипание.
- Чётко выделились конкретные типы медальонов (`zs2_004` ступенчатые, `zs2_005` крестовые, `zs2_007` ромбические с крючками, `zs2_014` кружевные тебризские), розетки поля (`zs2_012`), бута/листья (`zs2_017`) и мотивы каймы (`zs2_018`).
- Все 137 кластеров сохранены в [zeroshot_clusters_v2.json](file:///Users/dolgikh/carpevo/eval_out/zeroshot_clusters_v2.json) (формат `/api/open/cluster_upload`) и в HTML-ревьюере [zeroshot_clusters_v2_review.html](file:///Users/dolgikh/carpevo/eval_out/zeroshot_clusters_v2_review.html).
