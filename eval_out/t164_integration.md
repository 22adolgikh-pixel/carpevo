# T-164 · Совместимость на 23 декабря 2026

**Решение — продолжить проверку до выпуска.** В cps-v5 @ 240ab23 изменений нет. [Постановки](../ops/ASSIGNMENTS.md).

| PR | SHA | Что проверялось |
|---|---|---|
| [#58](https://github.com/22adolgikh-pixel/carpevo/pull/58) | ce35938 | Быстрая ревизия и восстановление, базовая копия |
| [#59](https://github.com/22adolgikh-pixel/carpevo/pull/59) | 13efae3 | Строгие тесты до обновления документации |
| [#60](https://github.com/22adolgikh-pixel/carpevo/pull/60) | bad9a2c | Синтетический тест аудита |
| [#61](https://github.com/22adolgikh-pixel/carpevo/pull/61) | 2496136 | Каймы и T-171 |
| [#62](https://github.com/22adolgikh-pixel/carpevo/pull/62) | 93c20fb | T-170 поверх #58 |
| [#63](https://github.com/22adolgikh-pixel/carpevo/pull/63) | b3936d6 | T-166 поверх #58, учтён через #65 |
| [#64](https://github.com/22adolgikh-pixel/carpevo/pull/64) | 92ca2bf | Тонкая кайма |
| [#65](https://github.com/22adolgikh-pixel/carpevo/pull/65) | e983f0a | Итог T-166 поверх #63 |
| [#66](https://github.com/22adolgikh-pixel/carpevo/pull/66) | 2701387 | Модуль recon, backup и тесты проекта |

## Результаты

На отдельной локальной копии #58 с тестом #59 и файлами из указанных PR. Взяты модули и тесты без слияния веток. Для #66 не заменялись index.html и rugs.py из #58. Полная совместная сборка интерфейса и запуск на реальных фотографиях впереди.

```bash
T164_STRICT=1 T164_REQUIRE_API=1 python -m pytest -q cps/tests/test_{t164_recolor_review,t166_schemefit_response,t168_t169,t170_mission,border_scale,rug_assembler,t157_recon,audit_t155}.py
```

78 passed, 2 warnings, 2 subtests passed. В том числе все 35 T-164. Ещё 14/14 из test_t156_quick_review.py прошли с отложенной очисткой TemporaryDirectory до завершения фоновых задач (6 секунд после набора). При первом общем запуске pytest сообщил 92 passed, но фоновые потоки shape_index обращались к удалённым папкам, процесс аварийно завершился. Нужен штатный teardown или отключение прогрева в тестовой среде. Прогон не заменяет полный CI.

## Дополнительные контроли вне 92 тестов

1. В test_t170_mission.py повторить данные test_replacement_invalidates_mission с 15 записями ts=1700000020 и моделью 15 образцов от 1700000010. На том же root вызвать LNA.build_next_actions(data_dir=root, models_dir=root). Воспроизведено: apply_mission_auto_transition предлагает calibrate_schemefit, а build_next_actions возвращает schemefit_calibrated=True. Второй путь сохранил OR и один путь JSONL. T-172.
2. Взять make() и act() из test_t157_recon.py. Создать border_scale.build_scale_contract для rug_id=other и rect_version=obsolete с тем же размером 1000×1600, field_check.field_conflict=True. Передать для X результат estimate_axis_scale для 10 и 30 px с N=5, для Y шаг 3 px. Воспроизведено: act(p, rect, "import_t165", contract=c) применил чужой контракт. X сохранил side_conflict, но потерял оба варианта. field_check отсутствует. Проверять отдельно несовпадения ID и версии и сохранность данных валидного контракта. T-173.
3. По коду #66 каталог recon включён в Git-зеркало. Данные проекта включают автора. Каталог отсутствует в списке restore и снимке recolor_backup.py из #58. Проверка восстановления на чистой копии требуется до использования реальных проектов. T-174.
4. У #58–61, #64 и #66 на проверенных SHA CPS tests прошли, публичный CI упал. У #62, #63, #65 не найдено запусков на их SHA. Для [#66](https://github.com/22adolgikh-pixel/carpevo/actions/runs/51155012456) подтверждено отличие roadmap/index.html в test_committed_site_equals_fresh_build. Для остальных причина отдельно не устанавливалась. T-175.

## Данные

По отчёту #62 на копии 45 proposed у четырёх pilot_ids, включая 21 у azcm_72. У azcm_117 нет привязанных схем среди 118 подтверждённых рамок. Оба журнала и файл модели отсутствуют в том снимке. Актуальные счётчики сервера неизвестны. Перед T-150 сверить снимок, пути и источники, затем посчитать уникальные пригодные эталоны. Не запрашивать повторную ручную работу до сверки. Новые проверки выполнять на копиях без публикации.
