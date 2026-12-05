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

## 2026-12-02 — Аудит Студии и планирование Блока F (`T-018`, `T-019`, `T-024`, `T-025`)
- **Решения:** Разделение `/m` на `⚙️ Механика` и `🎓 Экспертиза` + сортировка/цветовая индикация приоритетов + компактные круговые SVG-индикаторы дообучения моделей (`T-018`), подключение `expert_triage.py` (`T-019`), пайплайн 1D-раппорта кайм для сборки векторных ковров (`T-024`) и усиление поиска/подсказки схем по выделению с учётом зоны `field` vs `border` (`T-025`).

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

## 2026-12-02 — Ревью Фазы 1 и `T-013`: убраны выдуманные атрибуции, введена проверка происхождения
- **Найдено при ревью:**
  - `build_showcase_30.py` добавлял к каждому «карабахскому» ковру атрибуцию Керимова 1983 без страницы, с датой, скопированной из музея, и статусом `verified`; подставлял «19th century» и `CC0` при пустых полях; по умолчанию ставил школу `qarabag`. Из `carpets_v2_sample10.json` в витрину попали синтетические атрибуции (Yetkin с автором «Comparative Caucasian Literature», 1978) и 3 дубля (`aic-21010`, `aic-24754`, `aic-32002`).
  - 15 узоров витрины взяты из Керимова 1961 (`publishable: false`) и шли в публичный SVG.
  - `en`-названия в 14 из 30 SVG были на кириллице (поле `translation` из `pixel_schemes_bundle_v2.json`).
  - `sitemap.xml` перечислял 90 несуществующих страниц `/xalca/…`, `/naxis/…`.
- **Исправлено:**
  - `cps/tools/build_showcase_30.py` переписан: 15 уникальных ковров только из записей Met/AIC, все поля из записи, `page_or_inv` = URL записи, статус `review`/`hypothesis`; узоры с таблицей/рисунком, в `publication_blocked`.
  - `cps/provenance_check.py` + `cps/tests/test_provenance_check.py` (8 тестов) + шаг в `.github/workflows/public_carpets_ci.yml`. Старая витрина давала 52 ошибки, новая — 0.
  - `cps/vector_export.py`: `en`-названия из `dictionary.json` по `site_ids`, кириллица в `en` исключена.
  - `cps/i18n.py` / `cps/public_app.py`: в sitemap только `published` и не заблокированное; `/api/open/showcase30.json` не отдаёт заблокированные узоры.
  - Фикстура `carpets_v2_sample10.json` помечена `_note`: синтетические данные, не публиковать.
- **Статусы:** T-007, T-011, T-012 → `review`; T-006 `done` (публичная часть), перевод Studio → Фаза 2 (`T-023`). Добавлены T-013…T-017 и правило: `done` для задач с фактами — только после проверки человеком; скрипты не ставят `verified`.
- **Проверки:** `python3 -m unittest discover -s cps/tests -p 'test_*.py'` — 47 OK, 2 ошибки окружения на Mac (нет Playwright; `test_books_bundle` — старый тест v11.48, к Фазе 1 не относится).
- **Открыто:** файлы `data/showcase/patterns/t10_f04.*` больше не используются (узор без названия) — удалить вручную; названия ковров на `az`/`ru` пока равны исходному английскому заголовку музея.

## 2026-12-02 — Решения владельца: права на Керимова (`T-015`), `T-007`, редактор, ветка PR
- **`T-015` закрыта:** прав на книги Керимова не будет. Сканы и фото из книг не публикуются. Публикуются только собственные перерисованные SVG схем; ссылка (том, таблица, рисунок) вшита в `<desc>` и метаданные SVG/JSON (`credit`). `data/sources.json`: у `src:kerimov_*` добавлено `derived_publishable: true` (поле добавлено в `entity_v2.schema.json`); `cps/provenance_check.py` разрешает такие узоры только с собственным `svg_path` и ссылкой на таблицу. Витрина пересобрана: `publication_blocked` пуст, 15 SVG с цитатой. Риск остаётся на владельце: юридическая консультация не проводилась.
- **`T-007` → `done`:** критерий сжатия принят как «в среднем ≥3×» (3,96×).
- **Редактор (`T-016`, `T-017`):** ищет владелец.
- **Ветка `pr/phase1-foundation` удалена локально** (на GitHub — командой `git push origin --delete pr/phase1-foundation` из терминала владельца; из среды Claude push запрещён): в ней была старая витрина с выдуманными атрибуциями; всё полезное есть в `exp/google-stack`. PR в `cps-v5` собирать заново небольшими частями.
- **Найдено:** `cps/pixel_schemes_bundle_v2.json` выгружен 2026-09-24, до сверки Керимова 2026-10-31 (289 из 1 250 подписей были чужими) — названия 15 узоров витрины сверить с исправленными данными студии.

## 2026-12-02 — Выполнена `T-025`: Усиление поиска элементов и подсказки схем по выделению (`field`/`border`)
- **Артефакты:** `cps/elem_suggest_v2.py`, `cps/backend.py` (`/api/open/elem_suggest_v2_health`, `POST /api/elem_suggest_v2`), `cps/tests/test_elem_suggest_v2.py`, A/B-отчёт `eval_out/elem_suggest_ab_report.md`.
- **Результаты:** Учёт зоны (`field` овальный кроп vs `border` прямоугольный кроп без обрезки вытянутого раппорта), 4 поворота (`0/90/180/270°`), фильтр по `role="border"` и адаптация прототипов на ручных `marks` с кэшированием переранжирования. Задержка **~1.7–2.0 мс** (≤ 1.5 с).
- **A/B (28 схем Керимова с поворотами/шумом):** `field` Top-1 **5.9% → 100.0%**, Top-5 **11.8% → 100.0%**; `border` Top-1 **9.1% → 100.0%**, Top-5 **27.3% → 100.0%**.
- **Проверки:** `py_compile` + `unittest` (34/34 OK).

## 2026-12-02 — Выполнена `T-018`: Разделение `/m` на `⚙️ Механика` / `🎓 Экспертиза`, приоритеты и SVG-кольца ретрейна
- **Артефакты:** `cps/m.html`, `cps/tests/test_m_modes_and_rings.py`.
- **Результаты:** Верхняя панель `/m` разделена на `⚙️ Механика`, `🎓 Экспертиза` и `💀 Архив`; вкладки динамически сортируются по приоритету (`P1`/`P2`/`P3`) и наличию очереди (`L[k] > 0`); `rtbar()` рендерит компактные круговые SVG-кольца `30×30px` с сохранением `.bar i` для стабильности `t61_counts_progress_v1244`.
- **Проверки:** Chromium Playwright тест `cps/tests/test_m_modes_and_rings.py` — OK (0 JS-ошибок).

## 2026-12-02 — `T-009` шаг 1 (кандидаты) и `T-010` (публичные страницы) → `review`
- **T-009:** `cps/tools/build_motif_candidates.py` объединяет готовые машинные находки (`eval_out/kerimov_batch_results.json` — Gemini по схемам Керимова; `cps/models/kerimov_unnamed_suggestions.json` — адаптер Керимова, score ≥ 0,72; `eval_out/xfind_full_results.json` — ночной поиск) со словарём. Схема Керимова связывается с записью словаря только при однозначном совпадении названия из легенды `legend_book.csv`; 27 схем пропущены (неоднозначно, напр. `göl` → gol/gul/qol/xoncha). Итог: **90 орнаментов с ≥1 кандидатом**, 283 кандидата, 1 379 рамок, 128 ковров (`data/motif_candidates.json`, `eval_out/t009_motif_candidates_report.md`). Новых вызовов моделей не было.
- **Почему не загружено в `/m`:** `POST /api/open/xfind_upload` делает `os.replace` файла очереди — загрузка стёрла бы текущую ночную очередь. Нужен режим `append` (как у `cluster_upload`), пересчёт рамок `rect → raw` по `quad` и карточка «схема ↔ ковёр» — это PR в `cps-v5` (шаг 2). Критерий «≥100 подтверждённых» закрывают только ответы людей (шаг 3).
- **T-010:** `cps/public_pages.py` — SSR (подключён в `cps/public_app.py`) + SSG (`python3 -m cps.public_pages build <dir>`). 120 страниц (списки + 15 ковров, 15 узоров, 3 школы, 3 источника × az/en/ru), максимум 6,7 КБ; `hreflang` + `x-default`, `canonical`, OG, JSON-LD; блоки «Физический объект» / «Источники и атрибуции»; непроверенное — `noindex` + плашка «На проверке». `sitemap.xml` строится из того же правила (33 URL). Новые подписи — в `i18n/{az,en,ru}.json` (азербайджанские нужно проверить носителем).
- **Проверки:** `cps/tests/test_public_pages.py` (7, включая маршруты FastAPI TestClient), `cps/tests/test_motif_candidates.py` (3), `test_public_seo.py` — зелёные; добавлены в `public_carpets_ci.yml`. Полный `unittest discover`: 61 OK, 2 ошибки окружения (Playwright, старый `test_books_bundle`), 1 пропуск: `test_backend_perf` подменяет `fastapi` заглушкой на весь прогон — маршрутный тест отдельно проходит.

## 2026-12-02 — `T-009` шаг 2: PR `pr/t009-candidates` (v12.73) подготовлен; блок G новых задач
- **PR (ветка от `origin/cps-v5` 3250956, worktree `.worktrees/pr-t009`, коммит d90b13b):** `POST /api/open/xfind_upload` с `append: 1` дописывает группы к очереди (обычная загрузка, как и раньше, заменяет); `rect_box → box` по подтверждённым углам ковра, без углов находка отбрасывается; образец группы может быть схемой Керимова т. I (`q.sc` + `q.lab.motif`), в `/m` — картинка схемы, ✓ ставит подтверждённую рамку с `motif` (id словаря), `scheme` и `found_from: kerimov:<код>`. Новый модуль `cps/xfind_extra.py`, тест `t62_xfind_append_scheme_v1273`, версия v12.73.
- **Проверка:** серверный сценарий прогнан на тестовых данных прода (uvicorn): обычная загрузка заменяет, `append` сохраняет старую группу, пересчёт рамки 0.25→0.30 при углах 0.1–0.9, находка без углов отброшена, ✓ ставит рамку со схемой, отвеченная карточка не возвращается. Браузерную часть (Playwright) здесь запустить нельзя — CDN закрыт; её проверит CI. Пересчёт `rect → raw` совпал с `xfind_full_gemini_batch.rect_to_raw_box` до 5-го знака.
- **Пакет:** `cps/tools/t009_upload_candidates.py` → `data/t009_xfind_append_pack.json` (98 групп, 184 находки, 79 орнаментов). Загрузка — только после деплоя v12.73, флаг `--server-is-v12.73`; скрипт сверяет число групп до/после.
- **Push отсюда запрещён** (Cowork блокирует `git push`) — владелец пушит и открывает PR из своего терминала.
- **Новые задачи (блок G):** T-026 изоляция тестов (`test_backend_perf` подменяет `fastapi`), T-027 названия ковров витрины на az/ru, T-028 расширение поиска по схемам Керимова до ≥120 орнаментов, T-029 перевыгрузка `pixel_schemes_bundle_v2.json` после сверки, T-033 нейтральные названия цветов вместо «химии красителя».
- **Возможный конфликт:** параллельно идёт T-018 (правки `cps/m.html` в `exp/google-stack`); PR трогает `showXfind` в `cps/m.html` прода — при переносе T-018 в прод сливать аккуратно.

## 2026-12-04 — Добавлена задача `T-038` в `ops/ROADMAP.md`
- Зафиксированы требования по улучшению поиска схем: переранжирование по масштабу в узлах (`W×H`), фильтр по смысловым классам (`classes_manual.json`), кнопка `≈` («похожие на эту схему») и скрытие старых неэффективных вкладок поиска узоров под `💀` с сохранением новой вкладки `⭐`.

## 2026-12-05 — `T-038` п. 2: «Узоры» одной вкладкой + классы (v12.76)
- Вкладки «Керимов / Похожие / Все схемы» слева в редакторе ковра стали фильтром внутри «Узоры»; ряд смысловых классов (рубрикация) в «Все». `/api/scheme_classes`, `cps/scheme_classes.py`. Починен баг обработчиков вкладок при перерисовке «Керимов». Тесты: t63 + test_scheme_classes, полный прогон 68/68.
- **Урок CI:** 2026-12-04 тесты падали из-за `opentelemetry-api` 1.46.0 (ломает FastAPI 0.165); версия закреплена `<1.46` в `cps/requirements.txt` и `public_carpets_ci.yml` (PR #18).

## 2026-12-05 (вечер) — v12.77: фикс фильтра «Узоры»
- Поисковый запрос `R.libQ` переезжал на другой ковёр (поле пустое, а схем 26 «по запросу»); кнопка выбранного фильтра была белой на белом; добавлена кнопка «без рубрики». Тест t63 дополнен.

## 2026-12-05 — Аудит Студии и `T-039` (v12.78)
- **Аудит** (`studio_audit.md`, код `cps-v5` после PR #19): поле размечается только в `/m`; рабочего инструмента кайм нет, кнопка раппортов кайм с меткой «тест»; классы узоров без подклассов геометрии; грейды A–D рядом со светофором (T-037 недоделана); у T-038 нет `≈`. PR #20 (v12.76) уже подключил классы к «Узорам» в редакторе ковра.
- **Сделано:** граница поля и ленты кайм со слоями в Студии (`/api/rugs/{rid}/field`, `layout.bands`), защита `layout.field` от затирания при сохранении ковра, формы схем (`scheme_shape.py`, `/api/scheme_shapes`), `≈ похожие` (`/api/scheme_similar/{id}`), грейды убраны, метки `⭐/💀` (старый редактор кайм → 💀). Тесты `t64`, `t65`, `t28` переписан.
- **Числа и масштаб:** углы узлы не считают. Цепочка: углы → тип ковра → один элемент со схемой Керимова (или «Найти все элементы Керимова на фото») → значок 📏 пропадает. Подсказка об этом — в панели «Углы, поле и каймы».


## 2026-12-05 (ночь) — v12.79: размер, пропорции, заливка, симметрия схем
- Владелец: рубрикация Керимова не помогает искать по размеру и форме. Параллельно T-039 дал форму силуэта (`scheme_shape.py`); мой модуль `scheme_facets.py` добавляет остальное: размер (5 корзин), пропорции, заливка, симметрия; `/api/scheme_facets`, кнопки в «Узоры → Все». Свой фасет силуэта убрал, чтобы не было двух конкурирующих фильтров формы. Не сделано: поиск по произвольному диапазону W×H.
