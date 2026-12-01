# Чек-лист переноса готовых улучшений в боевую студию (`cps-v5`)

Вся работа в `exp/google-stack` изолирована от продакшена (правило `AGENTS.md`). Ниже — **4 готовых шага**, которыми ты (или через PR в `cps-v5`) можешь обновить боевую студию прямо сейчас:

---

## Шаг 1. Подключить бесплатную нейросеть границ поля (`field_net_v1`)
**Что даёт:** заменяет слабую эвристику `cand0` в `rug_mesh` (~25% принятия на `hand`) на локальную `ResNet34 + 1D-профили` (`median IoU = 0.9424`, 0.25 с на CPU, **\$0**).
1. Скопировать [cps/field_net.py](file:///Users/dolgikh/carpevo/cps/field_net.py) в ветку `cps-v5` (PR / cherry-pick).
2. Загрузить веса [eval_out/field_net_v1.pt](file:///Users/dolgikh/carpevo/eval_out/field_net_v1.pt) (87.2 MB) в `DATA/field_net_v1.pt` (или на Google Drive как `corner_refine_v5.pt`).
3. В генераторе кандидатов поля в `cps/rugs.py` поставить первым кандидатом (`cand0`):
   ```python
   import field_net
   if field_net.available():
       res = field_net.predict(img_bgr, tta=True)
       # res["has_border"], res["curves"], res["smax_pct"]
   ```

---

## Шаг 2. Загрузить 525 готовых центрированных рамок `xfind` (18 орнаментов)
**Что даёт:** сразу 67 проверенных карточек / 525 точных рамок из полнокаталожного прогона (2 823 ковра), отфильтрованных `gemini-3.8-flash`.
- Файл: [eval_out/xfind_full_upload_pack.json](file:///Users/dolgikh/carpevo/eval_out/xfind_full_upload_pack.json) (`25` групп, `525` рамок в формате `/api/open/xfind_upload`).
- Загрузка на сервер (с ключом записи `CPS_KEY`):
  ```bash
  curl -X POST "https://studio.carpets.wiki/api/open/xfind_upload?key=$CPS_WRITE_KEY" \
    -H "Content-Type: application/json" -d @eval_out/xfind_full_upload_pack.json
  ```

---

## Шаг 3. Загрузить 137 чистых кластеров элементов в «Кучи элементов»
**Что даёт:** 1 623 центрированных zero-shot элемента (медальоны, розетки, мотивы каймы) уже сгруппированы в 137 куч — в `/m` останется только назвать кучу в 1 клик.
- Файл: [eval_out/zeroshot_clusters_v2.json](file:///Users/dolgikh/carpevo/eval_out/zeroshot_clusters_v2.json) (`137` кластеров в формате `/api/open/cluster_upload`).
- Загрузка на сервер (с ключом записи `CPS_KEY`):
  ```bash
  curl -X POST "https://studio.carpets.wiki/api/open/cluster_upload?key=$CPS_WRITE_KEY" \
    -H "Content-Type: application/json" -d @eval_out/zeroshot_clusters_v2.json
  ```

---

## Шаг 4. Когда появятся новые клики в `/m` → обучить `field_net_v2`
- Запустить на Colab T4 [cps/tools/colab/field_net_train_colab.py](file:///Users/dolgikh/carpevo/cps/tools/colab/field_net_train_colab.py) — модель автоматически подтянет новые ручные правки поля с весом `2.0` и обновит веса до `v2`.
