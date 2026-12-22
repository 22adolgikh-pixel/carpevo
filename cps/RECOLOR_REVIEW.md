# T-156 · Быстрая оценка и эталоны раскраски: контракт v1

Для автора T-164. Критерии приёмки — `ops/QA.md`.

## Четыре назначения

| Назначение | Где лежит | Калибратор, счётчик эталонов, шаг 5 |
|---|---|---|
| Быстрая оценка `quick.accept`, `quick.fix`, `skip`; форма `shape` | `data/recolor_reviews.jsonl` | никогда. Карточки ковров не меняются |
| Эталон `reference` | `data/recolor_etalons.jsonl` | да |
| Палитра проекта `style` | `mark.recolor` с `purpose:"style"` | никогда |
| Старые записи без `purpose` (`legacy`) | как были | как раньше, считаются отдельно. Не переклассифицируются |

## Версия оценки

- `input_ver` = sha256[:16] от `[sha256 фото, box (5 знаков), angle, flip, rows и palette схемы]`
- `algo_ver` = sha256[:16] от `["schemefit-v3", параметры калибровки, красители]`
- `ver` = `"q1-"` + sha256[:16] от `[rid, mark_id, scheme_id, input_ver, algo_ver]`

JSON для хэша: `ensure_ascii=False, sort_keys=True, separators=(",",":")`.
Клиент берёт `ver` из `GET /api/revision/recolors` и возвращает без изменений.
Сменилась версия — пара снова в очереди, прежний ответ остаётся историей.

## Событие в `recolor_reviews.jsonl` (только дозапись)

```json
{"v":1,"event":"review","id":"rv_…","batch":"…","action":"quick.accept","reason":"",
 "rid":"…","mark_id":"…","scheme_id":"…","ver":"q1-…","input_ver":"…","algo_ver":"…",
 "variant":{"palette":["#…"],"rows":["01…"]},"who":"…","ts":1766400000,"prev":null}
{"v":1,"event":"undo","id":"un_…","target":"rv_…","batch":"…","who":"…","ts":1766400001}
```

`reason` (только для `quick.fix`, по желанию): `form`, `outline`, `background`, `color`, `scheme`.
Действующий ответ пары — последняя не отменённая запись с текущим `ver`.

## API

`GET /api/revision/recolors?status=pending|accepted|fix|shape|skipped|etalon|bad|all`
У элемента: `ver`, `input_ver`, `algo_ver`, `rateable`, `review` (или `null`), `etalon_kind` (`reference`, `legacy` или `""`). В ответе: `counts`, `undo` (`{batch,n}` или `null`) — переживает F5.

`POST /api/revision/recolors/review`
```json
{"batch":"<id от клиента>","action":"quick.accept","reason":"",
 "items":[{"rid":"…","mark_id":"…","scheme":"…","ver":"q1-…","prev":null}]}
```
Ответ: `{ok, batch, saved, duplicates, failed, results:[{rid,mark_id,ok,id?,duplicate?,error?}]}`.
Ошибки по элементу: `not_found`, `stale_version`, `conflict` (`prev` не совпал с действующим ответом: другая вкладка), `not_rateable`. Оцениваемый вариант (`variant`) сервер вычисляет сам — клиентские палитру и клетки не принимает.
Повтор того же `batch` или того же действия для того же `ver` ничего не добавляет.

`POST /api/revision/recolors/review/undo` `{"batch":"…"}` → `{ok, undone, results}`. Запись, которую уже заменили, не отменяется (`superseded`).

`POST /api/rugs/{rid}/recolor_save` — эталон, по одному, только с `"verified": true`.
`POST /api/rugs/{rid}/recolor_revoke` `{"mark_id","scheme"}` — отзыв, история сохраняется.
`POST /api/revision/recolors/bulk` с `action:"etalon"` — только один элемент и `verified:true`.
`/api/micro/answer` (`type:"recolor"`, `a:"etalon"`) — только с `verified:true`.

## Отбор эталонов

- `reference` и отзыв действуют на пару `(rid, mark_id)`: заменяют все прежние записи этой пары.
- `legacy` дедуплицируются по `(rid, mark_id, scheme_id)`, как раньше.
- `mark.recolor` со стилизацией не считается; сохранённая под ней `base` без `purpose` считается как `legacy`.

## Координаты рамки эталона

У новых записей есть `space`: `raw` — рамка в координатах исходного фото, `rect` — выпрямленного (редактор ковра при включённом выпрямлении, `recolor_save` с `"rect": true`). Записи без `space` калибратор читает как раньше.

## Откат

Старый код не знает `purpose`: после простого отката палитры проекта стали бы эталонами, отозванные — вернулись бы, а сохранение карточки стёрло бы поле `purpose` навсегда. Поэтому **до** запуска старого кода:

1. Остановить Studio.
2. `python cps/tools/recolor_rollback.py --data cps/data` — отчёт без записи.
3. То же с `--apply`. Копии изменяемых файлов и `changes.json` лягут в `cps/data/recolor_rollback_<время>/`.
4. Вернуть предыдущий коммит.

`recolor_reviews.jsonl` можно оставить: старый код его не читает.

## Воспроизвести проверки

```
python -m pytest cps/tests/test_t156_quick_review.py -q
CPS_CHROME=/usr/bin/google-chrome python cps/tests/test_t156_ui.py    # CPS_SHOTS=<папка> — снимки
python cps/tools/t156_measure.py <папка cps>                          # замер до/после на фикстуре
```
