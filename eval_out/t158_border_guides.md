# T-158 · Автоматическое определение разделительных полос каймы

Дата: 2026-12-23 · Ветка: `feature/t158-border-guides` · База: `origin/research/t165-border-scale` (`2496136`, PR #61)  
Режим: только локальные расчёты, без изменения UI/хранилища `#66`, слияний, деплоя и платных API.

## 1. Реализация

- [cps/border_guides.py](../cps/border_guides.py):
  - `extract_side_strips_rect()` — 4 чистые горизонтальные полосы каймы в пространстве `rect` с исключением углов (`corner_margin=1.15`).
  - `detect_side_guides()` — расчёт профиля LAB (`vgrad`, `row_l_std`, `hdiff`), NMS, группировка парных градиентов в `thin_line` / `dashed_line` / `band_boundary`, оценка непрерывности и разрывов по 8 сегментам (`continuity`, `has_gap`, `gap_segments`), оценка шага пунктира через `border_scale.estimate_band_period`.
  - `detect_rug_guides()` — версионированный JSON-контракт `t158_guides_v1` (пример: [t158_guides_example.json](t158_guides_example.json)).
  - `render_guides_overlay()` — визуальное наложение на копию `rect`-фото (`thin_line` — бирюзовый, `dashed_line` — жёлтый, `band_boundary` — пурпурный; пунктир при `has_gap=True`; углы затемнены).
- [cps/tests/test_border_guides.py](../cps/tests/test_border_guides.py): **4/4 OK**.

## 2. Qaraqaşlı (`cm_423a0b4434`, rect 978×1600 px)

- Визуальное наложение: [t158_qaraqasli_guides.jpg](t158_qaraqasli_guides.jpg).
- Найдено: **`thin_line`: 4, `dashed_line`: 18, `band_boundary`: 12, `with_gap`: 0** (`top`: 7, `bot`: 9, `left`: 8, `right`: 10).
- Все ключевые разделители стабильно локализованы на 4 сторонах:
  - внешний пунктир/линия: `y ≈ 2..15` (`conf 0.68–1.00`),
  - разделитель внешней малой каймы и S-полосы: `y ≈ 27..39` (`conf 0.73–1.00`),
  - разделитель S-полосы и главной каймы: `y ≈ 70..86` (`conf 0.60–1.00`, включая `P ≈ 48 px` на `top`/`right`),
  - разделитель главной каймы и внутренней каймы: `y ≈ 168..186` (`conf 0.80–1.00`),
  - внутренняя граница к полю: `y ≈ 195..206` (`conf 0.91–1.00`).

## 3. Перенос на Hacıqayıb (`cm_25129c6ea0`, 604×896 px, без подстройки)

- Визуальное наложение: [t158_haciqayib_guides.jpg](t158_haciqayib_guides.jpg) (из `eval_out/wave1_rect_cache/`, `layout.bounds=[]`).
- Найдено: **`thin_line`: 1, `dashed_line`: 30, `band_boundary`: 8, `with_gap`: 0** (`top`: 10, `bot`: 11, `left`: 11, `right`: 7).
- Устойчиво выделена узкая полоса/пунктир с шагом `~10 px` на всех 4 сторонах (`P=9.94–10.31 px`, `conf 0.60–1.00`).
- **Ограничения для проверки владельцем:** при низком разрешении и отсутствии `layout.bounds` внутри главной каймы появляются слабые ложные срабатывания (`y≈55..70`, `conf 0.54–0.61`), а на `right` из-за более низкого контраста часть внутренних разделителей объединяется или пропускается.

## 4. Команды и тесты

```bash
venv/bin/python3 .worktrees/feat-t158/cps/tests/test_border_guides.py -v
venv/bin/python3 .worktrees/feat-t158/cps/tests/test_border_scale.py -v
```

- `test_border_guides.py`: **4/4 OK** (`0.089s`)
- `test_border_scale.py`: **11/11 OK** (`0.302s`)
