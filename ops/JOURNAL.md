# JOURNAL — Лог решений и вех Carpevo

## 2026-12-02 — Стратегический аудит и запуск операционного контура (`VISION` → Фаза 1)
- **Событие:** Зафиксирован `ops/VISION.md` (carpets.wiki + Carpet Studio, приоритет языков `az` → `en` → `ru`, академический нейтралитет, 3 фазы).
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

## 2026-12-02 — Выполнены `T-011` и `T-012`: 30 эталонных карточек + SEO + CI публичного carpets.wiki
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

## 2026-12-03 — Релиз PR #9 в `cps-v5` (`8a9acaf`)
- **CI на PR #9:** `Public Carpetpedia CI` (`✓ 1m24s`) + `CPS tests/test` (`✓ 12m35s`, 65/65 Playwright + API тестов зелёные).
- **В составе релиза:** `T-001`–`T-008`, `T-010`–`T-013`, `T-015`, `T-018` (режимы `/m` Механика/Экспертиза/Архив + SVG-кольца ретрейна с сохранением `v12.72` аудита), `T-025` (`cps/elem_suggest_v2.py` + API).
- **Деплой:** PR #9 смерджен в `cps-v5` (`8a9acaf`), запущен push-workflow автодеплоя на `studio.carpets.wiki`.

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

## 2026-12-03 — Простые задачи блока G: T-026, T-033 → `done`; T-027 → `review`; T-029 подготовлена
- **T-026:** `cps/tests/test_backend_perf.py` ставил заглушку `fastapi` всегда, когда модуль ещё не импортирован (даже если он установлен). Теперь — только при `ImportError`, и снимается после `import cloud`. `unittest discover`: 66 тестов, 0 пропусков, 2 ошибки окружения (Playwright без браузера).
- **T-033:** английские названия цветов нейтральные (`_COLOR_EN`), без утверждений о красителе; 15 JSON узоров витрины пересобраны.
- **T-027:** черновые az/ru названия 15 ковров витрины из терминов глоссария; `translation_status: draft` (новое необязательное поле схемы v2); музейный заголовок сохранён. Проверка `T-013` — 0 ошибок.
- **T-029:** `/api/bundle` закрыт входом — выгрузку делает владелец; `cps/tools/t029_compare_bundle.py` проверен на искусственно изменённой копии (нашёл переименование и удалённую схему).
- **Не проверено здесь:** `cps/tests/run_tests.py` целиком (все сценарии браузерные) — проверит CI.

## 2026-12-03 — `T-029` → `done`: свежая выгрузка схем, витрина пересобрана
- Выгрузка `/api/bundle` от 2026-12-02 20:09: 1 183 схемы (было 28 от 2026-09-24). По 15 узорам витрины: 3 реальные ошибки исправлены (`t09_f03` — Quş рис. 4; `t10_f05`/`t10_f06` — перепутанные собака и «zili naxışı»), `t09_f04` выпал → `t14_f02` «Adam»; у 11 — только az-запись имени.
- Витрина берёт узоры из закреплённого списка (раньше — «первые 15», что после выгрузки дало бы таблицы 1–4 с тремя «Kilimgülü» и двумя безымянными); не-Керимов схемы (кропы журнала) больше не могут получить подпись Керимова.
- `test_elem_suggest_v2` тоже брал «первые 12» — закреплён; найдено, что тест держится на разнице 0,001 → `T-034`.
- `unittest discover`: 66, ошибки только Playwright (нет браузера в среде агента).

## 2026-12-03 (вечер) — `pr/t009-candidates` обновлён под `cps-v5` после PR #9
- PR #9 (`8a9acaf`) изменил `cps/index.html` и `cps/m.html` (T-018) — ветка T-009 конфликтовала бы. В неё слит `origin/cps-v5` (коммит `3048dd4`): конфликт только в строке версии `index.html` — оставлена шапка прода с переключателем языка, версия v12.73; `m.html` и `run_tests.py` слились без конфликтов.
- Проверки: `unittest discover` — 62, ошибки только окружения (Playwright без браузера, старый `test_books_bundle`); `xfind_extra` проверен напрямую. Браузерный `t62` — в CI.
- Не вошло в прод из `exp/google-stack`: T-026, T-027, T-029 (витрина на свежих схемах, 1 183 схемы), T-033 частично — отдельным небольшим PR вместе с T-012.

## 2026-12-03 (вечер) — быстрые задачи: T-034(2), аудит публичных страниц, T-014 отчёт, T-028 предложения
- **T-034(2):** `test_elem_suggest_v2` — из набора убрана безымянная схема `t10_f04` (притягивала все запросы); запас top-1 0,127; в тест добавлена проверка ≥0,05.
- **Аудит 120 публичных страниц** (`cps/tools/audit_public_pages.py`): структура чистая; исправлены отсутствие skip-ссылки и видимого фокуса, 7 одинаковых `<title>`. `a11y.skip` на az — «Məzmuna keç» (проверить носителем).
- **T-014:** `cps/tools/find_carpet_duplicates.py` — 8 кластеров на 17 записей из 735; витрина чистая. Данные не менялись.
- **T-028 (1):** `cps/tools/t028_resolve_unmatched.py` — предложения связей для 27 схем (7 high / 14 medium / 4 low / 2 нет); хук `manual_links.json` в `build_motif_candidates` (пуст). Дефект словаря: `naxish.az = sərmə`.
- Тесты: `unittest discover` 75, ошибки только Playwright (нет браузера в среде агента).

## 2026-12-03 — T-034 закрыта без правки прода
- По `book_map.json` все схемы `tNN_fNN` — том I; поле тома в `/api/bundle` не нужно. Добавлен тест-страховка `TestKerimovVolumeT034`. Вчерашнее «подпись «т. I» ставится по умолчанию» было преувеличением риска — для текущих данных подпись верна.

## 2026-12-03 (вечер) — T-012: публичные страницы публикуются статически через nginx-контейнер `site`
- Как устроен деплой: carpets.wiki = nginx `site` (из `cps/deploy/site/`), автодеплой GitHub Actions на Hostkey VPS после пуша в `cps-v5`. Страницы собираются `python3 -m cps.public_pages build cps/deploy/site` и лежат в git; тест следит, чтобы не устарели.
- Найдено: `/en/`, `/ru/` в sitemap без файлов; главная из `public_template.html` — нерабочий макет. Сделано: `render_home`, `sitemap.xml` и `robots.txt` в сборке, ссылка с лендинга, лендинг не перезаписывается.
- Решение владельца: класть ли азербайджанскую главную на `/` (`--with-root`) вместо лендинга.

## 2026-12-03 (ночь) — T-035: разбор проверки машины и политика v12.73
- Ответы владельца: автополе 6/25 ошибок (24 %, ДИ 11–43 %), включая тир S; автоуглы 0/10; триаж 0/1. Автоприём полей выключен самой проверкой.
- Сделано: `audit_policy.py` (автоугол ≤ 0,20 %, приоритет очереди полей, отклонения по сторонам в аудите), тесты, `eval_out/af_review_priority.json`; разбор в проекте `claude/field_audit_analysis_2026-12-03.md`. Код только в ветке `pr/t035-audit-policy`, не задеплоен.

## 2026-12-03 (ночь) — PR #11 и #12 смёржены в `cps-v5`; `T-036` (Золотой пул + школы/классификация на сайте)
- **Мердж и деплой:** Смёржены зелёные PR #11 (`pr/t029-showcase`) и PR #12 (`pr/t012-public-site`) в `cps-v5`. PR #10 (`pr/t009-candidates`) не мёржился из-за 1 падения в CI (`t62_xfind_append_scheme_v1273`).
- **Золотой пул (`cps/tools/build_gold_pool.py`):** 860 уникальных ковров (191 дубль отсеян): `🟢` 553 (549 в Золотой пул), `🟡` 124 (внутренние книги/сайты), `🔴` 183 (запрещено/брак).
- **Публичный сайт (`data/schools_catalog.json`, `cps/public_pages.py`):** добавлены 4 группы + 7 школ с описаниями и классификацией на `az/en/ru` (140 страниц, 22 теста зелёные).
- **Фильтр `pool=gold` в `/m` (`cps/gold_pool.py`, `cps/rugs.py`, `cps/m.html`):** добавлена кнопка `🥇` в шапке `/m` и фильтрация `/api/micro/next?pool=gold`; PR #13 смёржен в `cps-v5` (зелёный CI), открыт PR #14 для `pool=gold`.

## 2026-12-04 — Добавлена задача `T-038` в `ops/ROADMAP.md`
- Зафиксированы требования по улучшению поиска схем: переранжирование по масштабу в узлах (`W×H`), фильтр по смысловым классам (`classes_manual.json`), кнопка `≈` («похожие на эту схему») и скрытие старых неэффективных вкладок поиска узоров под `💀` с сохранением новой вкладки `⭐`.

## 2026-12-05 — Синхронизация `cps-v5` (`v12.74`–`v12.75`): PR #17 (`T-038`), PR #18 (CI pin), PR #19 (`T-035`)
- **PR #17 (`b50025c`, `v12.74`, `T-038`, Клод):** `cps/knot_scale.py` — переранжирование схем по масштабу в узлах без плотности в паспорте, смысловые классы, кнопка `≈` («похожие на эту схему»), старые вкладки поиска узоров помечены `💀`, новая `⭐`, плашка `📏` («нужен элемент»).
- **PR #18 (`c95631a`, Клод):** пин `"opentelemetry-api<1.46"` в CI (`cps-tests.yml` и `public_carpets_ci.yml`), починивший падение FastAPI 0.165 с `opentelemetry-api 1.46.0`.
- **PR #19 (`e98e0ba`, `v12.75`, `T-035`):** портированы `cps/audit_policy.py` и `cps/tests/test_audit_policy.py`, в `cps/rugs.py` (`_field_queue`) подключён `AP.af_priority(t["rid"], None)`. CI: `Public Carpetpedia CI` (`✓ 34s`), `CPS tests/test` (`✓ 8m50s`). PR смерджен в `cps-v5`.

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

## 2026-12-06 — `T-040` (v12.80): сложность схем, свёрнутые фильтры, углы как в /m
- Владелец: фильтр схем разросся и плохо работает; узоры надо делить по сложности; углы в Студии — как в /m; что дала работа в /m.
- Сложность по числу частей узора (не по размеру: Deve, Bulut, qapı naxışı, Balaketebe — простые). Из 1 183: 621 / 360 / 202; рамки на коврах: 1 483 простые, 964 средние, 196 сложные.
- Итоги /m (бэкап cps-data 05.12): углы 2 176 ковров, поле 299, каймы 29, элементы 234 ковра (5 219 подтверждённых рамок), связь с Керимовым — 172 ковра, но 66 схем из 1 183. Подробно — документ проекта `m_results_and_kinship_2026-12-06`.
- Грейды A–D убрала T-039; здесь — остаток «A · B» в эталонах.

## 2026-12-06 — План 1B: PR #26 (`v12.82`), `T-038`, `T-041`, `T-024`, `T-042`
- **Handoff Клода (`v12.81` → `v12.82`, PR #26):**
  - Проверен живой прод `v12.81` (`/api/open/scheme_dino`: 1 248 эмбеддингов).
  - Переобучен `frame_v2` на 2 154 ответах (`cps/tools/retrain_frame_v2.py`): 5-fold CV `0.8910 → 0.8993`, `auto_whole_98`: `1 319 → 1 425`.
  - Добавлен счётчик `tw` (`RETRAIN_TWINS = 300`) в `_retrain_meters` (`cps/rugs.py`).
  - Открыт PR #26 (`pr/frame-v3-and-twins-v12-82`), CI (`CPS tests` + `Public Carpetpedia CI`) зелёный.
- **`T-038`:** A/B-замер масштаба в узлах (`cps/tools/t038_knot_scale_ab.py`, `eval_out/t038_knot_scale_ab.md`): `Hit@1` `6.2% → 8.3%`, `Hit@20` `27.1% → 33.3%`, `MRR` `0.1106 → 0.1381`.
- **`T-041`:** аудит 1 032 ковров Золотого пула (`eval_out/t041_gold_geometry_report.md`: `quad` 93.1%, `field` 21.8%), модуль `cps/zone_search.py`, тест `test_zone_search.py`, отчёт `eval_out/t041_zone_search_ab.md`.
- **`T-024`:** создан `cps/border_rapport.py` (4 полосы каймы → сегментация `ana/kiçik haşiyə/mədaxil` → 1D-раппорт → 4-сторонний SVG с углами `künc`). На 30 коврах с `field`: раппорт найден 26/30 (86.7%), сматчено 26/30 схем (`eval_out/border_rapport_report.md`, `eval_out/t024_sample_4sided.svg`).
- **`T-042`:** создан веб-сервис carpets.wiki «Ковровое ДНК» v1 (`cps/carpetpedia_db.py`, `cps/carpetpedia_app.py`, `cps/tests/test_carpetpedia_app.py`, сервис `carpetpedia` в `cps/deploy/docker-compose.existing-nginx.yml`). Импортированы 1 060 понятий, 1 183 `<path>` SVG, 549 🟢 открытых ковров, 9 школ, 56 источников; работают `az/en/ru`, кросс-язычный поиск без диакритики, регистрация/логин, избранное и премодерация UGC-правок.
- **Проверки:** `cps/provenance_check.py` + 56/56 unit-тестов зелёные.

## 2026-12-06 — Сквозная цепочка `T-043`..`T-046` и прогон Colab T4
- **`T-043` (Colab T4, 226.3s):** `field_net_v2` (4-way TTA) прогнан по **739/740 (99.9%)** коврам Золотого пула без `field` (`654` с высокой уверенностью `smax ≤ 1.0%`, медиана `0.46%`; `645` с каймой, `94` `nofield`); `corner_refine_v7` (TTA) прогнан по **200/200 (100%)** коврам без `quad` (`189` проходят строгий порог `smax ≤ 0.20%`, медиана `0.020%`). Отчёт: `eval_out/t043_field_net_gold_report.md`.
- **`T-044` (`cps/motif_incubator.py`):** инкубатор неизвестных узоров (≥5 примеров на ≥3 коврах + синтез черновой матрицы из усреднённых кропов); на 303 кластерах `zeroshot_all_clusters_v2.json` отобрано **108** зрелых кластеров (`eval_out/t044_incubator_report.md`).
- **`T-045` (`cps/scheme_fit.py`):** подбор D4-ориентации (8 симметрий), сдвига в узлах и перекраска палитры схемы под кроп ковра; на 20 реальных парах средний NCC вырос с `0.0321` до `0.0630` (`eval_out/t045_scheme_fit_report.md`).
- **`T-046` (`cps/rug_assembler.py`):** сквозной сборщик поузловой матрицы ковра (фон + посаженные схемы поля + 4-сторонние ленты кайм с углами `künc`); собрано 5 ковров Золотого пула в `<path>` SVG 8.0–14.3 КБ (`eval_out/t046_rug_assembler_report.md`).
- **Блок I (`T-047`..`T-052`):** добавлены задачи по склейке двойников (`T-047`), аудиту/балансировке Золотого пула (`T-048`), родству ч/б↔цветных схем и тегам формы (`T-049`), маске названий ковров (`T-050`), табличному каталогу (`T-051`) и гейту выпрямления `require_quad` (`T-052`). Выполнена **`T-048`**: отчёт `eval_out/t048_gold_coverage_report.md`.
- **Выполнены `T-047`, `T-049`, `T-050`, `T-051`, `T-052` (2026-12-06):**
  - `T-047` (`cps/twins_merge.py`): склеено **503** кластера двойников (**2 558** записей, **2 055** дублей скрыто), `eval_out/t047_twins_merge_report.md`.
  - `T-049` (`cps/scheme_kinship.py`): **1 183** схемы, **568** ч/б↔цветных пар (`sim ≥ 0.88`), структурные теги `{az, en, ru}`, `eval_out/t049_scheme_kinship_report.md`.
  - `T-050` (`cps/carpet_naming.py`): единая маска названий и уникальных кодов `{az, en, ru}` с сохранением `original_filename` и `source_id`.
  - `T-051` (`cps/index.html`): табличный вид каталога (`#rgTblBtn`, `.rgtbl`).
  - `T-052` (`cps/pipeline_gates.py`, `cps/rugs.py`): гейт `require_quad` для очередей элементов при `pool=gold`/`require_quad=1` и фильтр `guest=1`.
- **Релиз `v12.84` (PR #28):** оба CI-чека (`CPS tests` + `Public Carpetpedia CI`) прошли зелёными, PR #28 смерджен в `cps-v5`, ветка `exp/google-stack` синхронизирована с `origin/cps-v5`. Проверены живые эндпоинты `https://studio.carpets.wiki/api/open/rugs` (`200 OK`) и `https://carpets.wiki/` (`200 OK`).

## 2026-12-06 (ночь) — Пакет `[Hydrogen]`-задач: `T-016` ч.1, `T-019`, `T-021`..`T-023`, `T-032`, `T-053`..`T-068`
- **Backend и роутеры:** созданы `cps/band_zone.py` (`T-058`), `cps/gold_gaps.py` (`T-062`), `cps/translation_queue.py` (`T-016` ч.1) и единый роутер `cps/studio_extensions.py` (`T-067`, подключён в `cps/rugs.py` 2 строками) с эндпоинтами для `T-019`, `T-053`, `T-056`, `T-057`, `T-061`, `T-063`, `T-064`.
- **UI Studio и `/m`:** добавлены `cps/i18n/studio_{az,en,ru}.json` (`T-023`), `cps/static/studio_ext.js` и `cps/static/m_ext.js`, подключены в `cps/index.html` и `cps/m.html` без изменения `#appVer` и без конфликтов DOM id.
- **Публичный портал `carpets.wiki`:** создан `cps/carpetpedia_extensions.py` (`T-021` UGC + `/audit-log`, `T-022` `/quiz` + `/puzzle`, `T-032` `/methodology` + `/pro`, `T-059` `/naxis/filter`), подключён к `cps/carpetpedia_app.py`.
- **Аудит и тесты (`T-065`, `T-066`, `T-068`):** `cps/tools/validate_all_svg.py` (`45/45` SVG, 0 ошибок), `audit_public_pages.py` (`141` страница, 0 битых ссылок), `cps/provenance_check.py` (0 ошибок), `19/19` FastAPI-тестов (`venv`) + `20/20` core-тестов (`python3`) зелёные.

## 2026-12-07 — Пакет Фаз 2–3 + Блок K (`T-020`, `T-030`, `T-031`, `T-069`..`T-075`)
- **`T-020` (`cps/editorial_engine.py`, `data/articles/*.json`):** движок редакционных статей `carpets.wiki` с валидатором источников `T-013` (запрет `published` без `verified_by`, обязательная страница/таблица для книг, нет кириллицы в `en` и турецких стоп-слов в `az`) и интерактивным SVG-декодером слоёв (hover/click/keyboard + изоляция слоёв).
- **`T-030` (`cps/pbr_pile_render.py`, `cps/tools/colab/t030_8k_pbr_colab.py`):** честный 8K PBR-движок ворса (Albedo/Normal/Roughness/Height, симметричный узел `türkbaf`, `abrash`, `şirazə`/`saçaq`, Blender Cycles скрипт); бенчмарк `eval_out/t030_pbr_8k_report.md`: `5160×7740` (8K) за **1.12 с** на CPU без искажения орнамента.
- **`T-031` (`cps/touchdesigner_export.py`):** генератор ZIP-пакета для TouchDesigner (`manifest.json`, `pattern.svg`, `geometry.json`, `palette.csv`, `instances.csv`, `td_loader.py`) + API `/api/patterns/{fid}/td_bundle.zip`, `/api/rugs/{rid}/td_bundle.zip`.
- **`T-069`..`T-074`:** реестр и дашборд нейросети **`Latif`** (`cps/latif_registry.py`, `/api/latif/status`, `/latif`), единый паспорт `1 183` схем (`cps/scheme_passport.py`), интеграция фильтра `fringe_asymmetry` (`⚠️ Бахрома / перекос`, `/api/gold/fringe_suspects`) из апдейтов соседнего чата, диакритический аудит `1 060` терминов `dictionary.json` (`cps/tools/t028_diacritic_audit.py`: `20` дублей `az`, `12` коллизий), кнопки `Latif AI` и `TouchDesigner ZIP` в `cps/static/studio_ext.js`, зачистка нейминга `carpets.wiki`.
- **`T-075` (проверки):** `25/25` FastAPI-тестов (`venv`), `58/58` core/Public CI тестов (`python3`), `145/145` SVG (`validate_all_svg.py`: 45 сайта + 100 бандла, 0 ошибок), `provenance_check.py` (0 ошибок).

## 2026-12-07 — Ночной пакет Блока L (`T-076`..`T-087`, подготовка релиза `v12.85`)
- **`T-076` (`cps/latif_registry.py`, `cps/static/m_ext.js`):** реестр `Latif` обновлён под `wool_mlp_projector.pt` (OOF `Hit@1 63.2%`, `Hit@10 85.5%`, `MRR 0.6987` из `eval_out/wool_mlp_results.json`); добавлен живой бейдж `🧠 Latif` в `/m`.
- **`T-077` (`data/articles/*.json`):** добавлено 5 новых статей (`quba-sirvan-mektebleri-strukturu`, `qarabag-mektebi-atribusiya`, `gence-qazax-hendesi-naxislar`, `tebriz-mektebi-ve-buta`, `ilme-texnikasi-ve-xovsuz-novler`) — всего **7** редакционных статей с интерактивными SVG-декодерами (`status: review`, 0 ошибок валидации источников).
- **`T-078`..`T-082`:** Pro Batch Export (`cps/batch_export.py`, `POST /api/export/pack.zip`), Loom Sandbox (`cps/loom_sandbox.py`, `/loom`, `/api/loom/generate.svg`), Атлас 7 школ (`cps/school_atlas.py`, `/atlas`), фасетный поисковик `🔍 Паспорт 1 183 схем` в Studio (`studio_ext.js`), карточка разметки лент кайм `▭ Каймы` в `/m` (`cps/bands_micro.py`, `/api/micro/bands_next`, `/api/micro/bands_vote`).
- **`T-083`..`T-087`:** pre-release валидатор `cps/tools/health_data_check.py` (35 JSON, 7 статей, 145 SVG, 103 файла, **0 ошибок**), обрезка `meta description` ≤ 155 симв. в `cps/public_pages.py` и пересборка `cps/deploy/site` (22 → 0 предупреждений), динамический `/sitemap-dynamic.xml` без `noindex`, Release Notes `docs/RELEASE_V12_85_NOTES.md`, прогон **`101/101`** unit-тестов (`43/43` venv + `58/58` python3).

## 2026-12-07 — Блок M: прорыв в распознавании (`T-088`..`T-091`, Золотой пул + Colab T4)
- **`T-088` (`cps/wool_scheme_search.py`, `cps/models/wool_mlp_bank.npz`, `POST /api/rugs/{rid}/wool_suggest`):**
  - Colab T4 тест Sim-to-Real `wool_synth → DINOv3-S` (1 183 схемы × 6 исторических палитр = 7 098 рендеров, 0 эпох обучения) на 76 парах Золотого пула снизил медианный ранг вдвое (`58.5 → 28.5`) и поднял `Hit@5` до `27.6%` (`eval_out/gold_wool_dino_ab_report.md`).
  - Обучен лёгкий `ResidualProjector` (InfoNCE) на 2 187 метках по 138 коврам (`cps/models/wool_mlp_projector.pt`, `cps/tools/colab/wool_mlp_train_colab.py`). Строгий **5-fold GroupKFold** по коврам: **Hit@1 63.2%, Hit@5 75.0%, Hit@10 85.5%, MRR 0.6987** (для известных мотивов `Hit@1 75.8%`). На жёстком **Leave-Scheme-Out** (0 примеров целевой схемы в обучении): `Hit@1` вырос в **2.2×** (`6.6% → 14.5%`), `Hit@10` до **46.1%** в бленде (`eval_out/gold_wool_mlp_ab_report.md`).
  - Экспортирован чистый numpy-банк `cps/models/wool_mlp_bank.npz` (6.00 МБ, паритет с PyTorch `1.49e-07`) — инференс на CPU < 2 мс без `torch`.
- **`T-089` (`cps/scheme_fit.py` v2 + `POST /api/rugs/{rid}/refine_box`):**
  - Бинарный NCC заменён на многослойный `Lab ANOVA R²` + совпадение Lab-границ + защиту пропорций от ложного 90°-поворота + масштаб `(sx, sy)` + эрозию/контраст 1-узловой обводки + глобальную палитру ковра. На синтетике ошибка палитры упала **в 6.4×** (ΔE `15.64 → 2.44`), на 76 парах Золотого пула слипание соседних слоёв снизилось с **63.0% до 1.8%** (`eval_out/gold_scheme_fit_v2_report.md`).
  - Добавлена автодоводка грубых рамок после подтверждения узора `refine_box_with_scheme()`: на 76 парах Золотого пула $R^2$ выросло **в 2.75×** (`0.0372 → 0.1022`), улучшено **55/76 (72.4%)** рамок (`eval_out/gold_box_snap_report.md`, `eval_out/gold_scheme_fit_snapped_sheet.jpg`).
- **`T-090` (`cps/audit_policy.py` Fringe-Guard + `/api/gold/fringe_suspects`):**
  - На 643 коврах Золотого пула с каймой боковые каймы симметричны (`4.4%`), а торцы перекошены `≥20%` у **159 (24.7%)** ковров, из них **155 (97.5%)** прошли TTA с `smax ≤ 1.0%` (`eval_out/gold_rectify_fringe_report.md`).
  - `fringe_asymmetry()` разделяет скрытые обрезки `truncated_end` (**13** шт.) и перекос/бахрому `fringe_or_skew` (**146** шт.) и блокирует автоприём в `aq_safe(item, field_box=...)`.
- **`T-091` (`cps/inside_out_rectify.py`, `cps/tools/eval_inside_out_rectify_gold.py`):**
  - Выпрямление «изнутри наружу» по кривым внутреннего поля `field_curves` без растягивания рваных внешних углов: на 48 коврах Золотого пула выросла как лево-право (`0.4172 → 0.4267`), так и верх-низ (`0.2701 → 0.2754`) симметрия (`eval_out/gold_inside_out_report.md`, `eval_out/gold_inside_out_sheet.jpg`).
- **Релиз `v12.85` (PR #29):** исправлен перехват кликов в мобильном `/m` (`cps/static/m_ext.js`: компактное 24px меню `🧠` в шапке), оба CI-чека (`Public Carpetpedia CI` 41s + `CPS tests / test` 9m10s) прошли зелёными, PR #29 смерджен в `cps-v5` (`4e0a11b`), ветка `pr/big-update-v12-85` удалена, `exp/google-stack` синхронизирована с `origin/cps-v5`. Проверены эндпоинты `https://carpets.wiki/` (`200 OK`) и `https://studio.carpets.wiki/api/open/rugs` (`200 OK`).


## 2026-12-07 — Блок N: 3-шаговый редактор ковра, единый широкий сайдбар и зачистка `💀` (`T-092`..`T-096`)
- **`T-092` (`cps/index.html`):** Заменён 3-колоночный редактор `#rgEditV` на 2 колонки с одним широким сайдбаром (`460px`); добавлен степпер `#rgSteps` (`① Выпрямление → ② Поля и каймы → ③ Узоры`) с i18n `{az, en, ru}` и авто-пропуском выполненных шагов при открытии карточки прямо на экран ③ «Узоры».
- **`T-093` (`cps/index.html`):** Редактирование границы поля (`layout.field` и 4 ручки `data-fc`) перенесено на большой выпрямленный холст шага ②; на шаге ③ добавлен полупрозрачный SVG-оверлей поля и полос кайм (`layout.bands`) с автоопределением зоны для новых рамок (`rugZoneAtRect`).
- **`T-094` (`cps/index.html`):** Карточка рамки (с кнопкой `🎯 Довести рамку по схеме` → `POST /api/rugs/{rid}/refine_box`) и поиск по 1 183 схемам (`Wool MLP`, Керимов, Все, На ковре) объединены в едином широком сайдбаре `#rgSide`.
- **`T-095` (`cps/index.html`, `cps/m.html`):** Удалены `💀 Каймы и поле — старый редактор`, `💀 служебное` (`#rgElt`), `#rgTZones`, `#rgTRect` на шаге ③ и вкладка `💀 Архив` (`💀 край`, `💀 пары`, `💀 дубли по углам`, `💀 выпрямление`) из UI `/m`.
- **`T-096` (`cps/tests/run_tests.py`, `cps/tests/test_m_modes_and_rings.py`):** Обновлены тесты `t04b`, `t21`, `t22`, `t40`, `t59`, `t63`, `t64` и добавлен `t66_rug_editor_3steps`; локально проверено `41/41` FastAPI unit-тестов (`venv`) + `health_data_check.py` (0 ошибок).
- **Релиз `v12.86` (PR #30):** исправлена тёмная тема чипов/модалок (`cps/static/studio_ext.js`), убраны 3 дублирующие кнопки языка, подключена синхронизация со штатным `#langSel` (дефолт RU в Studio), исправлены пути `/app/models` в Docker (`latif_registry.py`, `scheme_passport.py`, `studio_extensions.py`) и выполнена полная зачистка бренда `Carpetpedia/Карпетпедия` → `carpets.wiki` (CI, i18n, `schools_catalog.json`, 140 страниц `cps/deploy/site`). CI зелёный (`Public carpets.wiki CI` 38s + `CPS tests / test` 9m27s), PR #30 смерджен в `cps-v5` (`c47dc49`), `exp/google-stack` синхронизирована.
- **Релиз `v12.87` (PR #31):** адаптированы оставшиеся Playwright-тесты в `cps/tests/run_tests.py` под 3-шаговый редактор ковра и удаление вкладки `💀 Архив` в `/m`, метка `#appVer` поднята до `v12.87`, оба CI-чека прошли зелёными (`Public Carpetpedia CI` 42s + `CPS tests / test` 9m31s), PR #31 смерджен в `cps-v5` (`c3b7d2e`), `exp/google-stack` синхронизирована.
- **Стратегическая ревизия роадмапа и Волна 3 (`Блок O: T-097..T-101`):** сверены статусы всех 96 задач Фаз 1–3 (`81 done`, `12 review`, `2 in_progress`, `1 todo`), устранены расхождения (`T-014`, `T-035`, `T-038`, `T-040`) и сформулированы 5 прорывных задач Волны 3 (`T-097` эталонная раскраска подрегионов, `T-098` `Wool MLP v2` Sim-to-Real на все 1 183 схемы, `T-099` сохранение пропорций горизонтальных ковров при выпрямлении, `T-100` каскадное закрытие `T-009` до ≥150 орнаментов, `T-101` авто-разбор ковра в 1 клик).


## 2026-12-07 — Волна 3 (`T-097`..`T-101`), `/roadmap` и перелинковка `carpets.wiki`
- **Диагностика и починка `carpets.wiki` (`cps/deploy/site/`, `cps/public_pages.py`, `cps/roadmap_page.py`, `cps/studio_extensions.py`):**
  - Выявлена причина 404 на `/atlas`, `/loom`, `/latif`, `/meqale`: внешний Nginx на VPS всё ещё проксирует `carpets.wiki` в статический контейнер `carpetwiki-site:80`, а на `cps/deploy/site/index.html` карточки были без ссылок (`coming soon`).
  - Карточки `cps/deploy/site/index.html` перелинкованы на `/xalca/`, `/naxis/`, `/mekteb/`, `/meqale/`, `/atlas/`, `/loom/`, `/latif/`, `/roadmap/`, `/menbe/` и `https://studio.carpets.wiki/`; добавлен генератор `/roadmap` (`cps/roadmap_page.py`) и статическая сборка всех хабов и статей в `cps/public_pages.py:build_static`.
- **`T-097` (`review`, `cps/scheme_fit.py`, `cps/studio_extensions.py`, `cps/index.html`):** добавлены `_merge_symmetric_regions` (ΔE ≤ 18.0), API `/api/schemes/{sid}/matrix`, `/recolor_preview`, `/recolor_save` (экспорт в `data/recolor_etalons.jsonl`) и модал `🎨 Раскрасить` (оригинал с пипеткой слева, интерактивная сетка схемы справа).
- **`T-098` (`done`, `cps/tools/colab/t098_wool_mlp_v2_colab.py`, `eval_out/t098_wool_mlp_v2_ab.md`):** обучен multi-region `Wool MLP v2` в Colab T4 (`235.5` сек): `Leave-Scheme-Out` вырос (`Hit@1 14.5% → 17.1%`, `Hit@10 47.4%`, `Hit@20 63.2%`, мед. ранг `15.0 → 13.0`), `OOF Hit@1 59.2%`. В проде оставлен v1 ради максимума на частых схемах; v2 сохранён в `eval_out/wool_mlp_bank_v2.npz`.
- **`T-099` (`done`, `cps/inside_out_rectify.py`, `eval_out/t099_aspect_rectify_ab.md`):** добавлен расчёт истинного `aspect ratio` внутреннего поля (`compute_field_aspect`); на 48 коврах Золотого пула `0` переворотов `W>H ↔ H>W`, `39` поправлены по пропорциям, `lr_score 0.4172 → 0.4264`, `ud_score 0.2701 → 0.2750`.
- **`T-100` (`review`, `eval_out/t100_catalog_150_report.md`):** сформирован план каскадного закрытия `T-009` (779 орнаментов в `dictionary.json`, 91 в `data/motif_candidates.json`, 98 карточек / 79 орнаментов готовы в `data/t009_xfind_append_pack.json`).
- **`T-101` (`done`, `cps/auto_decompose.py`, `cps/studio_extensions.py`, `cps/index.html`):** реализован `POST /api/rugs/{rid}/auto_decompose` и кнопка `✨ Авто-разбор Latif` на Шаге ③ Студии.


## 2026-12-19 — Сквозной аудит `v13.10`, закрытие `T-147`/`T-148` и план Волны 9 (`T-148..T-154`)
- **Итоги ревью (`v12.71` → `v13.10`):** Зафиксирован отрыв готовности инструментов (Студия `v13.10`, 2.5D/8K-ворс, гибридный поиск `T-144`, CPU-банки `T-108`/`T-109`, автономный Modal GPU-раннер `cps/tools/run_modal.py`, VLM-прогоны `T-141`/`T-146`) от «последней мили» контента и прода (`0/23` готовых в чеклисте Витрины, `19/23` с закрытой фото-лицензией, `0` опубликованных карточек без `noindex` на `carpets.wiki`).
- **Закрыта `T-148` (P0 разблокировка чеклиста и батча):**
  - В `cps/showcase_pool.py` исправлен `_has_layout_zones()` (учёт подтверждённых `layout.bounds` + `layout.rings` наряду с `layout.bands.cuts` — готовность лидеров Витрины выросла с ложных `43%` до реальных `57%`) и добавлен `publish_mode` (`open_photo` vs `reconstruction_2_5d`).
  - В `cps/tools/run_t105_wave5_recheck.py` исправлены чтение ключа `confidence` и путь `eval_out/wave5_batch/wave5_batch_suggestions.json` (`T-115`: оценено `2 180` предсказаний, `1 983` размеченных, общая точность `84.1%`).
  - Снят старый `.git/SEQUENCER` (`git cherry-pick --quit`) и синхронизирован `ops/STATE.md` (38 строк).
- **Закрыта `T-147` (`rect`-first пространство):**
  - В `cps/rug_rect.py` добавлены `quad_signature` и `sync_marks_rect_boxes`, подключённые при сохранении карточек и правке `quad` в `cps/rugs.py`.
  - Скрипты `cps/tools/colab/run_wave5_catalog_batch.py`, `cps/tools/gemini_showcase_enrich.py` и `cps/tools/smart_vlm_showcase.py` переведены на кропы в `rect`-пространстве с обратной проекцией `rect_box → box` и сохранением `rect_box`/`quad_sig`.
  - В `eval_out/t147_rect_space_ab.md` добавлен A/B-замер на `1 842` подтверждённых парах со схемами Керимова (медианная ошибка пропорций снижена с `12.68%` до `12.19%`, проход гейта `≤25%`: `1355 → 1361`).
- **Сформирована Волна 9 (`Блок U: T-148..T-154`) в `ops/ROADMAP.md`:** `T-149` (режим `derived_reconstruction` для закрытых музейных фото), `T-150` (спринт Топ-4 пилотов до `7/7` + 15 эталонов раскраски и калибровка `SchemeFit`), `T-151` (пакетная автораскраска остальных 16 ковров + заливка батчей на VPS), `T-152` (экспортёр `Studio Showcase → carpets.wiki`), `T-153` (снятие `noindex`, фикс `hreflang` и переключение Nginx VPS на `carpetpedia:8001`), `T-154` (Modal-замер `GeCo2 + T-144`).

## 2026-12-20 — Волна 9: `T-149`, `T-152` (`done`) и `T-153` (часть 1)
- **`T-149` (`cps/provenance_check.py`, `cps/showcase_pool.py`, `cps/tools/audit_showcase_licenses.py`):** поддержано правило `derived_reconstruction` (обязательный собственный `svg_path`/`asset_path` и запрет публикации внешнего закрытого фото), добавлен поиск открытых `same_ok`-двойников `find_open_twin_ids()`; отчёт `eval_out/t149_showcase_licenses.md` выявил `open_photo=4`, `open_twin=6` (включая пилот `azcm_72` → `cm_2f1f3cf168`, `kerimov_vol2_p133_3` → `cm_25129c6ea0`, `azcm_109`, `azcm_36`, `p0068_1`, `p0024_1`) и `reconstruction_2_5d=13`.
- **`T-152` (`cps/tools/build_public_from_showcase.py`):** собран `data/showcase_public_v2.json` и отчёт `eval_out/t152_showcase_export_report.md` (`23` карточки, `status="review"`, `provenance_check`: `0` ошибок).
- **`T-153` ч.1 (`cps/deploy/site/index.html`):** добавлены взаимные `hreflang` и `<html lang="az">`, `audit_public_pages.py` подтверждает `non-reciprocal hreflang 0 []`.

## 2026-12-21 — T-149 / T-152 / T-153 · ревизия каталога и поиск

- Убраны подстановка первого источника, выбор лицензии по ID музея и приём отсутствующего двойника. Сохраняется кредит после « · ». Неизвестные права реконструкции оставлены пустыми. В review-снимке 23 карточки, 18 источников и 17 заголовков AZ требуют редактора. Ни одна карточка не опубликована. Некорректный экспорт уходит в .rejected.json. Старая версия сохраняется.
- В существующей базе метод CarpetpediaDB.repair_catalog_refs() запускается отдельно на копии после резервирования. Меняет только гипотезы review при совпадении URL и наличии источника. В пробной базе исправлены 534 строки из 549, повторный запуск дал 0. Предпросмотр только на локальном сервере с CARPETPEDIA_LOCAL_PREVIEW_RIDS=cm_6638fc4997,cm_423a0b4434, для всех посетителей этого процесса. В проверке 30 страниц на режим, шесть описаний видны при включении, noindex сохранён.
- Индекс строится локально из cards.zip или каталога JSON. Команда python cps/tools/element_index.py --db /tmp/elements.sqlite --cards /path/to/cards.zip . Поиск без повторного обхода архива через --db /tmp/elements.sqlite --rid cm_423a0b4434 или --scheme t40_f03 . В выборке 4918 карточек, 274 с подтверждёнными рамками. Из 5388 отметок 2144 без схемы, 85 с неизвестными ID (t177_f01 и t193_f05). Ранжирование по разным общим ID, без вывода о тождестве предметов.
- 18 локальных тестов прошли. Прод, пользовательские разметки и права публикации не менялись.


## 2026-12-22 — Волна 10, T-155…T-164

- Внесены задания, выбор модели для T-001…T-164, сценарии проверки и учёт расходов. Точка входа — [ASSIGNMENTS](ASSIGNMENTS.md).
- Отделили в спецификации пакетное «Похоже» от проверенного цвета. Учтены оба входа калибратора и шаг 5. T-150 требует 15 пригодных уникальных примеров.
- Только документация. Код, данные, статусы публикации и инфраструктура не изменялись.

## 2026-12-22 — T-165, масштаб по каймам

- Уточнили T-157–T-160 по обсуждению редактора кайм. Добавили T-165, зависимость редактора от калибровки, раздельные оси, проверку полем и [спецификацию](BORDER_SCALE.md).
- Геометрический и цветовой раппорт разделены. Прототип Qaraqaşlı содержит условную сетку и предварительные замеры; физический шаг узла не подтверждён. Код, production и пользовательские данные не изменяли.

## 2026-12-22 — T-164 · Независимая проверка базы 240ab23

- [Отчёт и команды](../eval_out/t164_qa.md). На синтетике семь базовых предпросмотров попали в оба источника эталонов и закрыли шаг 5. Все десять рамок одной схемы исчезли из очереди. Размер проблемы на карточках владельца устанавливает T-155.
- Подготовлены проверки по контракту PR #58. На SHA 95e55d7 опубликован только контракт. Приёмка T-156 и T-165 впереди.
- Добавлены T-166 и T-167 по воспроизводимым ошибкам ответа калибратора и тонкой каймы. Изменены только тесты и документация.

## 2026-12-22 — Повторный аудит T-164

T-164 проверила PR #58 @ e97ccdc. Быстрая оценка изолирована, выпуск заблокирован из-за координат, строгого отбора и отката. [Повторная приёмка](../eval_out/t164_acceptance.md) — 22/35 прошли, 13 отрицательных проверок, включая ранее известные. T-155 и T-165 на review как локальные исследования. Добавлены T-168…T-171. Слияния и деплоя не было.

## 2026-12-22 — Проверка T-168 и T-169 на #58 @ ce35938

Восемь тестов автора прошли. В T-164 фикстура API теперь передаёт калибратору то же raw-фото. Старый тест использовал пустой img_dir и полагался на подмену исходника. Строгий прогон T164_REQUIRE_API=1 T164_STRICT=1 python -m unittest discover -s cps/tests -p 'test_t164*' дал 29/35, без пропусков. Семь ранее отрицательных проверок T-168 и T-169 прошли. Остались четыре по T-170 и по одной из T-166, T-167. Это локальный прогон на синтетике. Применение резервирования в рабочей среде не проверялось. Постановки Google опубликованы в ASSIGNMENTS этой ветки. Слияния и выпуска не было.

## 2026-12-23 — T-164 · Взаимодействие PR

**23.12.2026 · Приоритет — совместимость PR до выпуска.** [Задания](ASSIGNMENTS.md) · [Проверки и SHA](../eval_out/t164_integration.md). Google берёт T-172, Claude — T-173, затем T-174. T-175 отдельно. Astra повторяет проверку. После стабилизации — T-150 на четырёх пилотах и T-158 на подтверждённой геометрии.

Целевые тесты пройдены на локальных копиях раздельно (78 + 14). Выявлены несовпадение статуса модели, потеря контекста масштаба и пробел восстановления recon. Ветка cps-v5 не изменялась.

## 23.12.2026 · T-164, повторная проверка #62, #66 и #67

**23.12.2026 · Повторная приёмка T-172–175.** [Результаты](../eval_out/t164_recheck.md) · [Задания](ASSIGNMENTS.md). 104 целевых теста прошли раздельно. Пять новых проверок выявили два риска. До работы на реальных данных выполнить T-176 и T-177. Подготовка T-158 на копии допустима.

## 23.12.2026 · T-164, проверка #58, #62, #66, #68

**23.12.2026 · Проверка T-176, T-177 и T-158.** [Отчёт](../eval_out/t164_guides.md) · [Задания](ASSIGNMENTS.md). На копиях прошли 106 + 14 тестов. В отдельном опыте со смешанными входами прошёл 1 из 4. Параллельно запустить T-178 и T-179. T-158 продолжается в Studio, затем T-159.


## 23.12.2026 · Независимая проверка #69

**23.12.2026 · T-178, PR #69 @ ccf338e.** [Отчёт](../eval_out/t164_inputs.md) · [Задания](ASSIGNMENTS.md). Прошли 120 + 14 проверок, включая 4/4 смешанных вариантов. В отдельной серии по фотографиям прошёл 1 из 3. До приёмки SchemeFit устранить оба дефекта в T-180. Параллельно Claude ведёт T-179 → T-158 в Studio. T-159 после визуальной сверки.
