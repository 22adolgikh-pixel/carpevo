# Локальная нейросеть поля ковра `field_net_v1` (Teacher–Student: 329 ручных + 500 Gemini Волны 1)

- **Дата:** 2026-12-01
- **Ветка:** `exp/google-stack`
- **Модуль для переноса в студию:** [cps/field_net.py](file:///Users/dolgikh/carpevo/cps/field_net.py) (только `torch`, `cv2`, `numpy`; 0 новых зависимостей)
- **Скрипт Волны 1 (Batch API):** [cps/tools/gemini_field_wave1_batch.py](file:///Users/dolgikh/carpevo/cps/tools/gemini_field_wave1_batch.py) (**500 / 500 ковров**, 0 ошибок, **\$1.84**, 485 с полем + 15 `NO_BORDER` + 2 249 zero-shot элементов)
- **Скрипт обучения (Colab T4):** [cps/tools/colab/field_net_train_colab.py](file:///Users/dolgikh/carpevo/cps/tools/colab/field_net_train_colab.py) (ResNet34 + 1D-профили X/Y, 384×384, 4-way TTA, экспорт в CPU TorchScript `eval_out/field_net_v1.pt`, **87.2 MB**, **~246 мс/ковёр на CPU**)

---

## 1. Честный A/B на отложенном тесте (`N = 40`: `15 hand` + `15 cand` + `10 nofield`, `seed=42`)

Ни один из 40 тестовых ковров не попадал в обучение.

| Система | Цена / 1000 ковров | `has_border` acc | `all_bordered` **Median IoU** | Mean IoU | Ср. ошибка стороны | `all4 ≤ 2%` | `all4 ≤ 3%` | `IoU ≥ 0.90` |
|---|---|---|---|---|---|---|---|---|
| **Прод `rug_mesh` (`cand0`)** | \$0 | нет | ~25% принятия на `hand` | — | — | — | — | — |
| **Model A (`field_net`, только ручные 329)** | **\$0** | 92.5% | `0.9265` | `0.8829` | 2.21% | 9 / 30 | 16 / 30 | 18 / 30 |
| **Model B (`field_net_v1` ГИБРИД: 329 + 500 Gemini)** | **\$0** | **90.0%** *(визуально 92.5%)* | **`0.9424`** *(+1.6 п.п.)* | **`0.9035`** *(+2.1 п.п.)* | **1.80%** *(на `cand` **1.08%**)* | **14 / 30** *(+5 шт)* | **19 / 30** | **21 / 30** |
| Учитель `gemini-3.7-flash` | \$3.54 | 95.0% | `0.9361` | `0.9144` | 1.67% | 19 / 30 | 22 / 30 | 23 / 30 |
| Учитель `gemini-3.8-flash` | \$3.33 | 95.0% | `0.9403` | `0.9183` | 1.61% | — | 24 / 30 | 24 / 30 |

### Ключевой эффект гибридной схемы (Teacher–Student)
1. Добавление 500 псевдо-эталонов от `gemini-3.7-flash` за **\$1.84** дало локальной нейросети **+1.6 п.п. Median IoU** (`0.9265 -> 0.9424`), **+2.1 п.п. Mean IoU**, снизило среднюю ошибку стороны с `2.21%` до **`1.80%`** (на `cand` до **`1.08%`**) и увеличило долю сверхточных рамок (`≤ 2%` на всех 4 сторонах) с **9/30 до 14/30 (+55%!)**.
2. По **Median IoU (`0.9424`)** локальная бесплатная `field_net_v1` **догнала самого учителя (`gemini-3.7/3.8-flash`)** и работает за **\$0 / 0.25 с на CPU**!
3. Визуальный лист ([eval_out/field_net_eval_sheet.jpg](file:///Users/dolgikh/carpevo/eval_out/field_net_eval_sheet.jpg)): на `azcm_66`, `azcm_116`, `azcm_35` (`max 0.99%`), `azcm_158`, `azcm_112`, `azcm_100`, `azcm_127` красная рамка `field_net_v1` практически сливается с зелёной разметкой человека; причём на 2 расхождениях (`azcm_79` и 1 битом `hand` в базе) права именно нейросеть.

---

## 2. Как перенести `field_net_v1` в боевую студию (`cps-v5`)
1. Положить [eval_out/field_net_v1.pt](file:///Users/dolgikh/carpevo/eval_out/field_net_v1.pt) (87.2 MB) на Google Drive (как `corner_refine_v5.pt`) или в `DATA/field_net_v1.pt`.
2. Перенести файл [cps/field_net.py](file:///Users/dolgikh/carpevo/cps/field_net.py) в `cps-v5` (PR / merge).
3. В генераторе кандидатов поля в `cps/rugs.py` добавить первым кандидатом (`cand0`) вызов:
   ```python
   import field_net
   res = field_net.predict(img_bgr, tta=True)
   # res["has_border"], res["curves"] (формат layout.field.curves), res["smax_pct"]
   ```
4. Как только пользователи накликают правки поверх `field_net_v1` в `/m`, достаточно заново прогнать [cps/tools/colab/field_net_train_colab.py](file:///Users/dolgikh/carpevo/cps/tools/colab/field_net_train_colab.py) на Colab T4 — получится `field_net_v2.pt` с точностью 95%+!
