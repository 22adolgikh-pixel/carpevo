# STATE — Carpevo (Карпетпедия + Carpet Studio)

- **Дата обновления:** 2026-12-02
- **Прод (`cps-v5`):** `v12.71+` (`studio.carpets.wiki`; сверить с `v12.72` после `git fetch origin cps-v5`)
- **Рабочая ветка:** `exp/google-stack` (все артефакты `VISION`, `T-001`..`T-003` и скиллы закоммичены)
- **Текущая фаза:** **Фаза 1** (Блок A закрыт: `T-001`, `T-002`, `T-003` `done`; далее Блок B: `T-004`)

## Активные задачи (`ops/ROADMAP.md`)
- `T-001` [Carbon-Neon] — Схема данных v2 (`{az,en,ru}` + `attributions[]` + `sources`) — `done`
- `T-002` [Hydrogen] — Наполнение `ops/GLOSSARY.md` + `en`-слой в `dictionary.json` — `done`
- `T-003` [Hydrogen] — Нормализация реестра источников `sources.json` — `done`
- `T-004` [Hydrogen] — Шрифты с полной `az`-латиницей (`Əə/İı`) — `done`
- `T-005` [Hydrogen] — Кросс-язычный поиск с нормализацией диакритики — `done`
- `T-006` [Hydrogen] — i18n-каркас публичного фронтенда и Studio — `done`
- `T-007` [Carbon-Neon] — Векторный `<path>` SVG + JSON экспорт — `done`
- `T-011` [Hydrogen] — 30 эталонных карточек (15 ковров + 15 узоров) — `done`
- `T-012` [Hydrogen] — CI-проверки публичной Карпетпедии и деплой — `done`

## Метрики базы
- Карточки ковров: ~4 916 (живых ~4 340); авто-полей `field_net_v2`: 1 581; авто-углов Tier A: 384.
- Словарь (`dictionary.json`): 1 060 записей (779 орнаментов, 228 композиций, 53 предмета); `az/en/ru` 100%, честные статусы: `verified`: **45** (из `GLOSSARY.md`), `auto`: **654**, `draft`: **361**, кириллицы в `en`: **0**.
- Источники (`data/sources.json`): 56 записей; витрина: 735 объектов (51 `ready_cards` + 684 `museum_photos`), 160 `gans_ruedin_1986` исключены (`publishable: false`).
- Хранилище: плоские JSON-файлы в `cps/` (`rugs.py` ~7 000 строк, 0 SQL); v2-слой готов в `cps/schema_v2.py`.

## Главные блокеры Фазы 1
1. Переводы `dictionary.json` (`auto`: 654, `draft`: 361) требуют редакционной выверки; `motifs/elements` ещё не мигрированы в v2; перед PR в `cps-v5` обязателен полный прогон `cps/tests/run_tests.py` (т. к. менялся `dictionary.json`).
2. Весь UI (`cps/index.html`, `cps/m.html`, `site/template.html`) захардкожен на русском (~13 400 кириллических слов), нет `i18n` и `/az/`, `/en/`, `/ru/`.
3. Экспорт SVG сейчас — растровые `<rect>` из пиксельной сетки; нет чистого векторного `<path>` SVG.
4. Публичный сайт (`site/`) — статический 11.8 МБ прототип без SSR/SSG, `hreflang`, `sitemap.xml` и БД.

## Последнее решение
- 2026-12-02: Удалены конфликтующие `ops/roles/` и `ops/inbox/`, исправлены статусы `auto`/`verified` и кириллица в `en`, все файлы `VISION`, `T-001`..`T-003` и `.agents/skills/` закоммичены в `exp/google-stack`.
