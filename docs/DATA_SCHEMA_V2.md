# DATA SCHEMA v2 — carpets.wiki + Carpet Studio (`T-001`)

> **Статус:** Спецификация v2.0 (`carpets.wiki/schema/v2`)
> **JSON Schema:** [`cps/schemas/entity_v2.schema.json`](../cps/schemas/entity_v2.schema.json)
> **Реализация (SQLite + валидатор + совместимость):** [`cps/schema_v2.py`](../cps/schema_v2.py)

---

## 1. Архитектурные принципы (из `ops/VISION.md`)

1. **Единые языконезависимые идентификаторы (`id` / `slug`):**
   - Каждая сущность (`source`, `school`, `motif`, `carpet`) имеет стабильный ASCII-идентификатор (например, `carpet:met-447485`, `motif:buta`, `school:qarabag`, `src:kerimov_vol1`).
   - Все человекочитаемые тексты хранятся в локализованном объекте `LocalizedText`:
     ```json
     { "az": "Əjdahalı xalça", "en": "Dragon Carpet", "ru": "Драконовый ковёр" }
     ```
   - Поле `az` (строго азербайджанская латиница, без кириллицы) **обязательно** для всех сущностей. `en` и `ru` опциональны на этапе `draft`, но обязательны для публикации (`status: "published"`).

2. **Жёсткое разделение `physical` vs `attributions[]`:**
   - **`physical`** — проверяемые, объективные характеристики физического предмета: фотографии, лицензии, флаг `publishable`, геометрия Studio (`corners`, `field_bbox`, `borders`), размеры в см, техника плетения (`pile` / `flatweave`), тип узла, плотность, материалы (шерсть/хлопок/шёлк), палитра красителей, матрица узлов и экспорты (`svg_path`, `json_path`).
   - **`attributions[]`** — массив научных, музейных или каталожных интерпретаций. Для одного ковра (особенно по спорным регионам вроде Карабаха / Шуши / драконовых ковров) одновременно хранятся все признанные версии: каждая **обязательно** ссылается на `source_id` из реестра источников и фиксирует `author`, `year`, `school_slug`, `region_label`, `date_range`, `interpretation: {az, en, ru}`, `confidence` (`high | medium | low`) и `status` (`verified | hypothesis | disputed`).
   - Непроверенные гипотезы ИИ никогда не смешиваются с подтверждёнными источниками (`status: "hypothesis"`).

3. **Контроль авторских прав (`publishable`):**
   - Каждый медиа-объект в `physical.media[]` имеет явный флаг `publishable: boolean` и `license` (например, `CC0`, `CC BY-SA 4.0`, `restricted`).
   - Если `publishable: true`, поле `license` не может быть пустым или `restricted`. Материалы Gans-Ruedin и закрытые музейные сканы помечаются `publishable: false` и физически не попадают в публичную сборку carpets.wiki.

---

## 2. Четыре базовые сущности

| Сущность (`entity_type`) | Префикс `id` | Назначение |
|---|---|---|
| `source` | `src:` | Книга, музейный каталог, архив, научная статья, полевое исследование, аукцион |
| `school` | `school:` | Ковровая школа / подгруппа (иерархия `parent_id`, география, `names: {az,en,ru}`) |
| `motif` | `motif:` | Орнамент, композиция или элемент (`role`, `contains_motifs[]`, `svg_path`, `attributions[]`) |
| `carpet` | `carpet:` | Конкретный ковёр: `physical` + `attributions[]` + `motifs_detected[]` |

---

## 3. Слой хранения: SQLite + JSON1 + JSON-экспорт

В отличие от плоских JSON в `cps/rugs.py`, v2 использует лёгкую **SQLite 3** (встроена в Python, 0 внешних зависимостей) с нормализованными связями и быстрым кросс-язычным поиском:

- `sources(id TEXT PRIMARY KEY, type TEXT, tier INT, publishable INT, payload_json TEXT)`
- `schools(id TEXT PRIMARY KEY, parent_id TEXT, slug TEXT UNIQUE, payload_json TEXT)`
- `motifs(id TEXT PRIMARY KEY, slug TEXT UNIQUE, kind TEXT, role TEXT, payload_json TEXT)`
- `carpets(id TEXT PRIMARY KEY, slug TEXT UNIQUE, status TEXT, publishable INT, payload_json TEXT)`
- `carpet_attributions(id INTEGER PRIMARY KEY, carpet_id TEXT, source_id TEXT, school_slug TEXT, year INT, confidence TEXT, status TEXT, payload_json TEXT)`
- `carpet_motifs(carpet_id TEXT, motif_id TEXT, region TEXT, bbox_json TEXT, verified INT)`
- `search_index(entity_type TEXT, entity_id TEXT, lang TEXT, raw_text TEXT, folded_key TEXT)` — токены нормализованы через `az_key()` из `cps/az_names.py` (запросы `xalca`, `Sirvan`, `Buta`, `Qarabag`, `Карабах` находят одну сущность на любом языке).

---

## 4. Обратная совместимость с `cps-v5`

Чтобы не ломать продовую студию (`v12.71`) и 64 автотеста:
1. **`cps/models/dictionary.json` ↔ `motif` v2:**
   - `dictionary_v1_to_motif(item)` переводит любую из 1 060 записей словаря в валидную сущность `motif` v2.
   - `motif_to_dictionary_v1(motif)` возвращает точный формат `{id, type, az, en, ru, tr, role, schools, names}` (с добавленным `en`, не ломая существующих потребителей).
2. **`/api/open/card/<id>.json` (`carpets.wiki/card/v1`) ↔ `carpet` v2:**
   - `carpet_to_open_card_v1(carpet)` собирает обратно-совместимую карточку Studio (берёт основную подтверждённую атрибуцию для `school`/`date`, сохраняет `w`, `h`, `marks`, `license`, `url`, `schema: "carpets.wiki/card/v1"`), а полный массив `attributions` и локализации `{az, en, ru}` отдаёт в расширенном поле `v2`.
