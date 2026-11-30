# Пилот №3: Классификация кадров (`whole` / `cropped` / `detail` / `multi` / `not_rug`) — A/B `gemini-3.5-flash-lite` vs `gemini-3.7-flash`

- **Дата прогона:** 2026-11-30
- **Ветка:** `exp/google-stack` (read-only API `https://studio.carpets.wiki/api/open/...`, локально на Mac, **0 GPU Colab**)
- **Скрипт:** [gemini_frame_bench.py](file:///Users/dolgikh/carpevo/cps/tools/gemini_frame_bench.py)
- **Выборка (`N = 50` с эталоном человека `frame_by == "micro"`):** `whole=15`, `cropped=12`, `detail=10`, `not_rug=10`, `multi=3`.
- **Важно про биллинг:** при обращении к `gemini-3.8-flash` API вернул `HTTP 402 Payment Required`, однако `gemini-3.7-flash`, `gemini-3.6-flash`, `gemini-3.5-flash`, `gemini-3.5-flash-lite` и `gemma-4-31b-it` работают штатно.

---

## 1. Сравнение моделей (`N = 50`)

| Модель | Время | `5-class acc` | Binary `whole` vs `not_whole` | `whole` Prec / Rec | Ложные `whole` на `detail` | `multi` (3 шт) | Стоимость (50 фото) |
|---|---|---|---|---|---|---|---|
| **`gemini-3.5-flash-lite`** | 13.6 с | 54.0% | 68.0% | 48.4% / 100.0% | 3 / 10 (брак!) | 3 / 3 | \$0.062 Std / \$0.031 Batch |
| **`gemini-3.7-flash`** | 43.1 с | **58.0%** | **82.0%** | **63.6% / 93.3%** | **0 / 10 (идеал)** | **3 / 3** | **\$0.126 Std / \$0.063 Batch** |

---

## 2. Визуальный разбор расхождений `gemini-3.7-flash` ([gemini_frame_sheet.jpg](file:///Users/dolgikh/carpevo/eval_out/gemini_frame_sheet.jpg))

- **Почему `whole precision = 63.6%` на строгой матрице:** из 8 «лишних» `whole` **7 штук — это ковры с `GT: cropped`, у которых визуально видны все 4 стороны и 4 угла** (просто край фото близко к кромке/бахроме: `azr_antique_baku_khila_buta_`, `cm_08cb8ca7c9`, `azr_antique_kazak_rams_horn_`, `azr_kuba_chichi30`, `azr_kuba_shirvan_medallion11` и др.). Для выпрямления по 4 углам они пригодны.
- **Отсечение брака (`detail` + `not_rug` + `multi`):**
  - На `10 detail` — **0 ложных `whole`**.
  - На `3 multi` — **3/3 (100%)** поймано.
  - На `10 not_rug` — лишь 1 `whole` (`azerbaycan_xalchasi_ensiklop...` — длинный тканый предмет на белом фоне); при этом Gemini поймал 2 ошибки в самой базе (`k_t176_f01` — книжная таблица Керимова, отмеченная в базе как `whole`; `cm_7f78ac08fb` — несколько ковров на полу, отмеченные `not_rug`).

---

## 3. Инженерный вывод
1. Более дешёвая **`gemini-3.5-flash-lite` не подходит** для отбора кадров (слишком часто ставит `whole` фрагментам и не-коврам: 3/10 на `detail` и 3/10 на `not_rug`).
2. **`gemini-3.7-flash`** за **~\$3.00 в Batch API на весь неразмеченный хвост (2 437 фото)** чисто отделяет пригодные ковры от `detail`, `multi` и `not_rug` (**0/10** ошибок на `detail`, **3/3** на `multi`), и может использоваться как **pre-filter / triage** перед очередью ручной разметки.
