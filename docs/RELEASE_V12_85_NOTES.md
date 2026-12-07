# Release Notes — `v12.85` (Big Morning Update)

> **Статус:** Готово к сборке релизной PR-ветки `pr/big-update-v12-85` от `origin/cps-v5` по команде пользователя.

## 1. Carpet Studio & `/m` (Инструменты разметки и экспорта)
- **Единый роутер расширений (`T-067`):** `cps/studio_extensions.py` подключён в `cps/rugs.py` 2 строками (без раздувания монолита).
- **Интернационализация `AZ / EN / RU` (`T-023`):** словари `cps/i18n/studio_{az,en,ru}.json` и переключатель языка в `cps/static/studio_ext.js`.
- **Гостевой режим экспертов (`T-019`) и очередь переводов (`T-016`):** токены `/api/expert/invites`, `/api/expert/verify`, режим `?guest=<token>` в `/m` + очередь проверки переводов `dictionary.json` с обязательным человеком-редактором.
- **Карточки `/m` (`T-057`, `T-082`):** «🧬 Семьи схем» (ч/б ↔ цвет) и «▭ Ленты кайм» (`cps/bands_micro.py`).
- **Паспорт 1 183 схем (`T-070`, `T-081`):** единый быстрый индекс (`cps/scheme_passport.py`, `/api/schemes/passport`) + фасетный поисковик прямо в Studio.
- **Фильтры каталога (`T-053`..`T-064`, `T-071`):** внятные названия `{az, en, ru}`, фильтры неполноты таблицы, UI-гейт `require_quad`, скрытие дублей `twins`, фильтр дефицитных школ `gold_gaps`, фильтр `⚠️ Бахрома / перекос` (`fringe_asymmetry ≥ 20%`), инкубатор неизвестных узоров и кнопка сборки ковра в `<path>` SVG.
- **8K PBR-движок ворса (`T-030`):** `cps/pbr_pile_render.py` (`5160×7740` за 1.12 с на CPU, Albedo/Normal/Roughness/Height, Blender Cycles скрипт + Colab-скрипт `cps/tools/colab/t030_8k_pbr_colab.py`).
- **TouchDesigner & Pro Batch Export (`T-031`, `T-078`):** ZIP-пакеты `/api/patterns/{fid}/td_bundle.zip`, `/api/rugs/{rid}/td_bundle.zip` (с `instances.csv` и `td_loader.py`) и `/api/export/pack.zip`.

## 2. Нейросеть `Latif` (`T-069`, `T-076` + апдейты ML-чата)
- Единый реестр ансамбля `cps/latif_registry.py` (`/api/latif/status` + `/latif` на `carpets.wiki` + бейдж в `/m`): `frame_v2`, `corner_refine_v7`, `field_net_v2`, `wool_mlp_projector.pt` (OOF `Hit@1 63.2%`, `Hit@10 85.5%`, `MRR 0.6987`), `twins_merge`, `motif_incubator`.

## 3. Портал `carpets.wiki` (`T-020`, `T-021`, `T-022`, `T-032`, `T-059`, `T-077`, `T-079`, `T-080`, `T-084`, `T-085`)
- **Редакционный движок и SVG-декодер (`T-020`, `T-077`):** `cps/editorial_engine.py` + 7 статей в `data/articles/` (`status: review`, `noindex,follow` до проверки редактором, строгие ссылки на `data/sources.json`).
- **Интерактив (`T-022`, `T-079`, `T-080`):** викторина `/quiz`, пазл `/puzzle`, генератор ковров `/loom` (`cps/loom_sandbox.py`), интерактивный атлас 7 школ `/atlas` (`cps/school_atlas.py`).
- **UGC, Pro и SEO (`T-021`, `T-032`, `T-059`, `T-084`, `T-085`):** `/contribute` (только открытые лицензии, `pending_review`), `/audit-log`, `/methodology`, `/pro`, `/naxis/filter`, `/sitemap-dynamic.xml`, обрезка `meta description` ≤ 155 симв. в `cps/public_pages.py` и пересобранный `cps/deploy/site`.

## 4. Чек-лист утреннего релиза в `cps-v5`
1. Проверить, завершился ли параллельный ML-чат (`wool_mlp_projector.pt`, `scheme_fit.py`, `audit_policy.py`) и закоммитить его изменения на `exp/google-stack`.
2. Создать PR-ветку `pr/big-update-v12-85` от `origin/cps-v5` и перенести коммиты через `git cherry-pick`.
3. Поднять `#appVer` в `cps/index.html` с `v12.84` → `v12.85` (только в PR-ветке!).
4. Открыть PR через `gh pr create --base cps-v5`, дождаться зелёных `CPS tests` и `Public carpets.wiki CI`, смерджить по команде владельца.
