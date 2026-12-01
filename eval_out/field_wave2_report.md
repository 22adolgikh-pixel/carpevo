# Волна 2 «Единого паспорта ковра» (все оставшиеся 1 260 выпрямленных ковров без поля)

- **Дата:** 2026-12-01
- **Ветка:** `exp/google-stack`
- **Модель:** `gemini-3.7-flash` Batch API (−50%)
- **Скрипт:** [gemini_field_wave1_batch.py](file:///Users/dolgikh/carpevo/cps/tools/gemini_field_wave1_batch.py) (`WAVE_TAG=wave2 WAVE1_N=2000 EXCLUDE_JSON=eval_out/field_wave1_results.json`)

---

## 1. Итоги Волны 2 и суммарное покрытие каталога (Волна 1 + Волна 2)

| Показатель | Волна 1 | Волна 2 | **Итого (100% без поля с `rect`)** |
|---|---|---|---|
| Запрошено / успешно | 500 / 500 (0 ош.) | **1 260 / 1 260 (0 ош.)** | **1 760 / 1 760 (0 ош.)** |
| С полем (`field_box`) и каймой | 485 | **1 225** | **1 710** |
| Без каймы (`NO_BORDER`) | 15 | **35** | **50** |
| Zero-shot элементов (`box_2d`) | 2 249 | **5 648** | **7 897** |
| **Стоимость Batch API (−50%)** | \$1.84 | **\$4.47** | **\$6.31** |

### Распределение Волны 2 (`1 260` ковров)
- **Техники:** `pile` (1 199), `kilim` (30), `other` (19), `shadda` (5), `sumakh` (4), `verni` (3).
- **Композиции:** `medallion` (686), `allover` (430), `prayer_mihrab` (91), `striped` (25), `pictorial` (21), `other` (5), `niche` (2).
- **Визуальный контроль:** [field_wave2_sample_sheet.jpg](file:///Users/dolgikh/carpevo/eval_out/field_wave2_sample_sheet.jpg) и HTML-ревьюер [field_wave2_review.html](file:///Users/dolgikh/carpevo/eval_out/field_wave2_review.html).

---

## 2. Что открывается дальше
1. **Дообучить локальную `field_net_v2`** на всех `329` ручных + `1 760` паспортах Волны 1+2 (`field_net_train_colab.py`, \$0 API).
2. **Кластеризовать все `7 897` zero-shot элементов** (`zeroshot_cluster_colab.py v2`, \$0 API) и дозалить новые кучи в студию через `/api/open/cluster_upload`.
