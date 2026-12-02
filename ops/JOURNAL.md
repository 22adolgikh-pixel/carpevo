# JOURNAL — Лог решений и вех Carpevo

## 2026-12-02 — Стратегический аудит и запуск операционного контура (`VISION` → Фаза 1)
- **Событие:** Зафиксирован `ops/VISION.md` (Карпетпедия + Carpet Studio, приоритет языков `az` → `en` → `ru`, академический нейтралитет, 3 фазы).
- **Инфраструктура агентов:**
  - Обновлён `AGENTS.md` (Product North Star, сквозной ID `T-XXX`, запрет `.agents/agents/` и `invoke_subagent`).
  - Созданы `ops/STATE.md` (≤40 строк), `ops/ROADMAP.md` (задачи Фазы 1 `T-001`..`T-012`), `ops/GLOSSARY.md`, `ops/JOURNAL.md`.
  - Созданы скиллы `.agents/skills/{plan,do,release,editor}/SKILL.md`.
- **Ключевые выводы аудита:**
  - Studio ML-конвейер (кадр, углы, поле `field_net_v2`, `xfind` + Gemini `box_2d`, схемы Керимова) и CI/CD (`v12.71`, 64 теста) — сильная зрелая база (~55–70% готовности по CV-части).
  - Критические пробелы перед публичным запуском: `en` = 0 в `dictionary.json`, 100% захардкоженный русский UI, плоское JSON-хранилище без мульти-атрибуций, пиксельный `<rect>` SVG вместо чистого `<path>` SVG, 0% SEO/UGC/публичного роутинга.
- **Следующий шаг:** Взять в работу `T-001` (схема данных v2) и `T-002` (глоссарий + `en`-слой словаря).

## 2026-12-02 — Выполнена `T-001`: Схема данных v2 (SQLite + JSON Schema + совместимость v1)
- **Артефакты:** `docs/DATA_SCHEMA_V2.md`, `cps/schemas/entity_v2.schema.json`, `cps/schema_v2.py`, `cps/tests/fixtures/carpets_v2_sample10.json`, `cps/tests/test_schema_v2.py`.
- **Проверки:** 6/6 unit-тестов зелёные (вкл. 10 реальных музейных ковров, 3 карабахских с мульти-атрибуцией, SQLite round-trip, кросс-язычный поиск `az_key`, негативные проверки лицензий/кириллицы/источников); 1 060/1 060 записей `cps/models/dictionary.json` конвертируются в `motif` v2 без ошибок; проверен экспорт в `/api/open/card/ID.json` (`carpets.wiki/card/v1`).
- **Следующий шаг:** `T-002` (100+ терминов в `ops/GLOSSARY.md` + генерация `en`-слоя для `dictionary.json`).

## 2026-12-02 — Выполнена `T-002`: Расширение `ops/GLOSSARY.md` и `en`-слой `dictionary.json`
- **Артефакты:** `ops/GLOSSARY.md` (146 терминов `az/en/ru`), `cps/tools/migrate_dictionary_i18n.py`, `cps/models/dictionary.json`, `cps/tests/test_glossary_and_dict_i18n.py`.
- **Результаты:** 1 060/1 060 записей `dictionary.json` имеют непустые `az` (латиница), `en` и `ru`, объект `names_i18n: {az, en, ru}` и `translation_status` (`verified`: 697, `draft`: 363) с сохранением `names: list[str]` для обратной совместимости с `cps/rugs.py`.
- **Проверки:** `python3 -m unittest cps/tests/test_glossary_and_dict_i18n.py cps/tests/test_schema_v2.py cps/tests/test_dna_and_triage.py` — 9/9 зелёные (вкл. проверку отсутствия турецких стоп-слов `halı`/`düğüm` и валидацию 1 060/1 060 записей через `schema_v2`).

## 2026-12-02 — Выполнена `T-003`: Нормализация реестра источников (`data/sources.json`) и привязка `ready_cards`
- **Артефакты:** `cps/tools/build_sources_registry.py`, `data/sources.json` (56 источников в схеме v2), `data/public_showcase_index.json`, `cps/tests/test_sources_registry.py`.
- **Результаты:** 100% карточек публичной витрины (51 `staging/ready_cards` + 684 `museum_photos` = 735) привязаны к валидным `source_id` с открытыми лицензиями (`publishable: true`). Все 160 иллюстраций `gans_ruedin_1986` жёстко помечены `publishable: false` и физически исключены из `public_items`.
- **Проверки:** `python3 -m unittest cps/tests/test_sources_registry.py cps/tests/test_glossary_and_dict_i18n.py cps/tests/test_schema_v2.py cps/tests/test_dna_and_triage.py` — 12/12 зелёные.

## 2026-12-02 — Аудит-фиксы по итогам ревью (`T-001`, `T-002`, `ops/`)
- **Удалены противоречащие правила:** полностью удалены `ops/README.md`, `ops/roles/`, `ops/inbox/`, `ops/reports/`, `ops/research/` (единый стандарт — `AGENTS.md` + `.agents/skills/*`).
- **Честные статусы и чистый `en` в `dictionary.json`:** переводы из `concepts.json` и `EN_CURATED` переведены из `verified` в `auto` (`verified`: **45** только из `GLOSSARY.md`, `auto`: **654**, `draft`: **361**); исправлена кириллица в `en` (`yeherustu`, `saxsida-guller`) и добавлена проверка отсутствия кириллицы в `en` в `test_glossary_and_dict_i18n.py`.
- **Синхронизация и git:** закоммичены `ops/VISION.md`, `AGENTS.md`, `.agents/skills/*`, все файлы `T-001`; добавлен `.DS_Store` в `.gitignore`; синхронизированы `ops/STATE.md`, `AGENTS.md` (`~7000 строк`) и `ops/ROADMAP.md` (`T-009`: 27 из 779 орнаментов / 1 060 записей). Перед PR в `cps-v5` обязателен полный прогон `cps/tests/run_tests.py`.

## 2026-12-02 — Выполнена `T-004`: Единый стек шрифтов для азербайджанской латиницы (`Əə/İı`)
- **Артефакты:** `cps/fonts_az.css`, правки в `cps/index.html` и `site/template.html` (`Noto Sans` / `Noto Serif` вместо `Inter` и `Georgia`), тестовая страница `cps/tests/fixtures/az_glyphs_test.html`, скриншот `eval_out/az_glyphs_test.png`, `cps/tests/test_az_typography.py`.
- **Проверки:** Playwright-проверка 64 глиф-кейсов (`Əə Ğğ İi Iı Öö Şş Üü Çç` в Sans 400/700, Serif 400/700, SVG и Canvas) — 0 fallback/tofu; unit-тест `cps/tests/test_az_typography.py` — 3/3 зелёные.

## 2026-12-02 — Выполнена `T-005`: Кросс-язычный поиск с нормализацией диакритики (`az_search.py` + `az_search.js`)
- **Артефакты:** `cps/az_search.py`, `cps/az_search.js` (UMD-модуль, 1:1 паритет с Python), `cps/tests/test_az_search.py`.
- **Результаты:** Поддержаны `Əə/İı/Şş/Çç/Ğğ/Öö/Üü` (включая корректный case-folding `İ`/`I`/`ı`/`i` без артефакта `\u0307`), кириллица и английские диграфы/транслитерации (`Qarabag`/`Karabakh`/`Карабах`, `Sirvan`/`Şirvan`/`Ширван`, `Buta`/`бута`, `xalca`/`xalça`).
- **Проверки:** 44 кросс-язычные пары, поиск по реальному `cps/models/dictionary.json` и паритет Python ↔ Chromium JS (`cps/tests/test_az_search.py` — 4/4 зелёные).

## 2026-12-02 — Выполнена `T-006`: i18n-каркас публичного фронтенда и Studio (`az` по умолчанию)
- **Артефакты:** `i18n/{az,en,ru}.json`, `cps/i18n.py`, `cps/i18n.js`, `cps/public_app.py`, `site/public_template.html`, правки в `cps/backend.py`, `cps/index.html`, `cps/m.html`, `cps/tests/test_i18n.py`.
- **Результаты:** Публичная витрина отдаёт `<html lang="az">` на `/`, `en` на `/en/`, `ru` на `/ru/` с `hreflang` и 0 захардкоженных русских строк (проверено линтером `lint_public_template`); в Studio (`index.html`, `m.html`) подключён `lang="az"` по умолчанию и переключатель `AZ/EN/RU` без поломки селекторов CI.
- **Проверки:** `python3 -m unittest cps/tests/test_i18n.py ...` — 21/21 зелёные.

## 2026-12-02 — Выполнена `T-007`: Чистый векторный `<path>` SVG + JSON экспорт (`cps/vector_export.py`)
- **Артефакты:** `cps/vector_export.py`, `cps/tests/test_vector_export.py`, A/B-отчёт `eval_out/vector_export_report.md` и 20 эталонных пар `.svg`/`.json` в `eval_out/vector_export_20/`.
- **Результаты:** Извлечение замкнутых контуров (`fill-rule="evenodd"`, относительные команды `h`/`v`, опциональное сглаживание `smooth=True`), группировка по красителям (`<g id="dye-...">`), метаданные `{az, en, ru}`. На 20 узорах из `pixel_schemes_bundle_v2.json` размер `<path>` SVG составил **37 722 Б** против **149 501 Б** у legacy `<rect>` (**3.96×** сжатие при пороге ≥3.00×).
- **Проверки:** `python3 -m unittest cps/tests/test_vector_export.py ...` — 24/24 зелёные.

## 2026-12-02 — Выполнена `T-008`: API `/api/open/export/{id}.svg|.json` и кнопки экспорта в Studio
- **Артефакты:** `cps/vector_export.py` (`install_export_routes`), `cps/backend.py`, `cps/index.html` (кнопки `SVG yüklə` / `JSON yüklə` + предпросмотр слоёв `Layers`), `cps/tests/run_tests.py` (`t62_vector_export_api`), `cps/tests/test_vector_export_api.py`.
- **Проверки:** `py_compile` + `unittest` — 26/26 зелёные.

## 2026-12-02 — Выполнены `T-011` и `T-012`: 30 эталонных карточек + SEO + CI публичной Карпетпедии
- **Артефакты `T-011`:** `cps/tools/build_showcase_30.py`, `data/showcase_30.json` (15 открытых музейных ковров, вкл. ≥3 карабахских с мульти-атрибуцией + 15 узоров с описаниями `{az,en,ru}`), `data/showcase/patterns/*.{svg,json}` (15 чистых `<path>` SVG + JSON), `cps/tests/test_showcase_30.py`.
- **Артефакты `T-012`:** `.github/workflows/public_carpets_ci.yml`, `/sitemap.xml` (93+ URL), `/robots.txt`, `/public/`, `/public/en/`, `/public/ru/` в `cps/backend.py` и `cps/public_app.py`, OG/meta в `site/public_template.html`, `cps/tests/test_public_seo.py`.
- **Проверки:** `python3 -m unittest ...` (10 модулей, 31 тест) — **31/31 OK**.
