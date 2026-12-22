# T-170 · Сверка legacy, журналов эталонов и актуальности миссии

Дата: 2026-12-22 · Ветка: `fix/t170-mission` · База: `origin/feature/t156-quick-review` (`ce35938`)  
Режим: только локальные расчёты на копии, без слияния, деплоя, платных API и изменения оригинальных данных.

## 1. Сверка четырёх пилотов (`pilot_ids`) на локальной копии

Проверены локальные карточки `cps/data/rugs/{rid}.json` и оба пути журналов (`cps/data/recolor_etalons.jsonl`, `data/recolor_etalons.jsonl`):

| Rug ID | Всего рамок | `confirmed` (`scheme`) | `proposed` | Старый счётчик `marks[].recolor` | Строгий набор (`RE.mark_coloring`) | Шаг 5 (`recolor_pbr`) |
|---|---:|---:|---:|---:|---:|---|
| `azcm_72` | 38 | 6 (6) | 21 | 0 | 0 | `False` |
| `azr_kuba_perepedil26` | 161 | 94 (74) | 3 | 0 | 0 | `False` |
| `cm_6638fc4997` | 89 | 77 (77) | 12 | 0 | 0 | `False` |
| `azcm_117` | 156 | 118 (0) | 9 | 0 | 0 | `False` |

- **Пробел локальной копии:** оба файла `recolor_etalons.jsonl` (`cps/data/` и `data/`) и `cps/models/schemefit_calib_v1.json` локально отсутствуют (находятся на прод VPS), поэтому `legacy=0`, `verified=0`, `revoked=0`. Все четыре сценария строгого режима проверены на изолированных фикстурах.

## 2. Исправления (`cps/recolor_etalons.py`, `cps/latif_next_actions.py`)

1. **`empty_palette_cannot_complete_step5` & `mission_excludes_empty_record`:**
   - В `cps/recolor_etalons.py` добавлена проверка `has_payload(rec)` (`bool(rec.get("rows") and rec.get("palette"))`). Пустые записи исключаются из `State.legacy`, `State.verified`, `State.records`, `State.rids()` и `LNA.load_recolor_etalon_timestamps()`.
   - История явных решений (`decided`, `revoked`) сохраняется отдельно и не теряется.
2. **`newest_revision_across_logs`:**
   - В `State.__init__` сравнение по `ts` (`_ts(rec) >= _ts(prev)`) применено не только к явным записям (`reference`/`revoked`), но и к `legacy`-записям при чтении из двух журналов в произвольном порядке.
3. **`replacement_invalidates_mission`:**
   - В `cps/latif_next_actions.py` (`apply_mission_auto_transition`):
     - Исправлено условие свежести калибровки: `calib_fresh = bool(calib) and (calib_ts >= latest_et) and (n_calib >= len(et_ts))` (заменено ошибочное `or` на `and`). При замене эталона с сохранением числа 15 (`latest_et > trained_ts`) модель теряет актуальность, и цель остаётся на `recolor`.
     - Подключены оба пути журналов через `RE.log_paths(data_dir / "recolor_etalons.jsonl")`.

## 3. Тесты и воспроизведение

```bash
PYTHONPATH=.worktrees/fix-t170 venv/bin/python3 .worktrees/fix-t170/cps/tests/test_t170_mission.py -v
PYTHONPATH=.worktrees/fix-t170 venv/bin/python3 -m unittest discover -s .worktrees/fix-t170/cps/tests -p "test_t156_quick*.py" -v
PYTHONPATH=.worktrees/fix-t170 venv/bin/python3 .worktrees/fix-t170/cps/tests/test_latif_next_actions.py -v
```

- `test_t170_mission.py`: **5/5 OK** (`empty_palette_cannot_complete_step5`, `mission_excludes_empty_record`, `newest_revision_across_logs`, `replacement_invalidates_mission`, `revocation_history_preserved`).
- `test_t156_quick*.py`: **14/14 OK**.
- `test_latif_next_actions.py`: **2/2 OK**.
