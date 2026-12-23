# T-164 · Проверка SchemeFit #69 · 23.12.2026

PR #69 ccf338e от #62 ba49d34. Прежнее расхождение в составе выборки устранено в четырёх контрольных примерах. Итоговая приёмка отложена до T-180.

На временной копии Python-модулей #58, #61, #62, #64–66, #68 с файлами latif_next_actions.py, tools/calibrate_schemefit.py и тестами из #69 прошли 120 тестов pytest (6 вложенных проверок) и отдельно 14 проверок T-156. В числе 120 есть [смешанные входы](t164_mixed.py) — контроль, ручная запись, старый формат и отсутствующая схема. Было 1/4, стало 4/4. В журналах были предупреждения, включая Starlette и ResourceWarning. Это выборочная проверка модулей без полной сборки UI, рабочей базы и деплоя.

## Дополнительный опыт · два эталона, verified_only

| Условие | Найдено при проверке | Ожидалось calib_fresh | Получено |
|---|---:|---|---|
| rect без изменений | 2 | true | true |
| rect заменён одноцветным PNG того же размера | 2 | false | true |
| неизменный raw доступен через raw_resolver вне img_dir | 0 | true | false |

[Новый тест](t164_inputs.py) воспроизводит обе ошибки на синтетических данных. Последний опыт моделирует способ получения файла. Частота на реальных коврах неизвестна.

В cps/tools/calibrate_schemefit.py функция inspect_calibration_dataset проверяет доступность изображения, но в usable_entries отсутствует отпечаток его пикселей. В cps/rugs.py калибровка получает raw_resolver=img_path с поиском в библиотеке. В cps/latif_next_actions.py функция _schemefit_freshness передаёт только каталоги. Следствия — пропуск нужной перекалибровки и повторный запрос сразу после успешного прогона.

## Повтор на копии с реализацией #58 и cps/tests/test_t164_recolor_review.py из #59

```bash
PYTHONPATH=.:cps:cps/tests python -m pytest -qs eval_out/t164_mixed.py eval_out/t164_inputs.py
PYTHONPATH=.:cps:cps/tests T164_STRICT=1 T164_REQUIRE_API=1 python -m pytest -q eval_out/t164_{safety,mixed}.py cps/tests/test_{t164_recolor_review,t166_schemefit_response,t168_t169,t170_mission,border_scale,border_guides,rug_assembler,t157_recon,t174_recon_backup,audit_t155,t178_dataset_freshness,latif_next_actions,schemefit_calib}.py
```

Повтор семи сценариев вместе дал 5 passed, 2 failed. В отдельном прогоне 14 тестов T-156 очистка временных папок отложена на 6 секунд для фоновых потоков.

Критерии T-180 в [заданиях](../ops/ASSIGNMENTS.md). До проверки не использовать один флаг calib_fresh для окончательной приёмки фотографий.
