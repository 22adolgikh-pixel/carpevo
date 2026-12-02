# CARPETS.WIKI — Автономный конвейер сбора и кураторства ковров (`cps/tools/crawler`)

Двухзвенный фоновый конвейер, полностью изолированный от `cps/rugs.py` и не выполняющий запись на продовый сервер:

1. **Звено 1 — Harvester (`harvester.py`)**: собирает новые фото и сырые метаданные (приоритет 1 — азербайджанские ковры, приоритет 2 — кавказские) из Wikimedia Commons API, Victoria & Albert Museum Open API v2 и открытых страниц аукционов (Rippon Boswell, Sotheby's, Christie's). Складывает находки в `staging/incoming/<hash_id>/` (`image_raw.jpg`, `meta_raw.json`).
2. **Звено 2 — Curator (`curator.py`)**: прогоняет `staging/incoming/` через мультимодальную модель Gemini Flash (`google-genai` SDK), применяет визуальный Gate 1 (отсекает интерьеры, схемы, подушки, страницы книг, людей), анализирует кадр (`whole`/`cropped`/`fragment`), извлекает датировку, школу и технику, сверяет композицию со словарём `cps/models/dictionary.json` и раскладывает результат в:
   - `staging/ready_cards/<hash_id>/` (`card.json`, `image.jpg`, `meta_raw.json`)
   - `staging/rejected/<hash_id>/` (`reject.json`, `image_raw.jpg`, `meta_raw.json`)

## 1. Подготовка окружения

### 1.1. Ключ Gemini API в `.env`
Добавьте в файл `.env` в корне репозитория (файл в `.gitignore`, в git не попадает):

```env
GEMINI_API_KEY=AIza...ваш_ключ...
# Опционально: переопределение модели (по умолчанию gemini-1.5-flash с авто-фоллбэком на gemini-2.5-flash)
# GEMINI_MODEL=gemini-2.5-flash
```

### 1.2. Установка зависимостей (рекомендуется отдельное окружение через `uv` или `venv`)

```bash
cd /Users/dolgikh/carpevo
uv venv .venv-crawler --python 3.12
uv pip install --python .venv-crawler/bin/python -r cps/tools/crawler/requirements.txt
```

Или через системный `venv`:

```bash
python3 -m venv .venv-crawler
.venv-crawler/bin/pip install -r cps/tools/crawler/requirements.txt
```

## 2. Ручной запуск

- **Первый тестовый прогон (по умолчанию 10 ковров):**
  ```bash
  .venv-crawler/bin/python cps/tools/crawler/run_daily.py
  ```
- **Точечный тест на 5 ссылках из Wikimedia:**
  ```bash
  .venv-crawler/bin/python cps/tools/crawler/run_daily.py --sources wikimedia --limit 5
  ```
- **Суточный прогон (потолок 50 находок/сутки + поиск книг в PDF):**
  ```bash
  .venv-crawler/bin/python cps/tools/crawler/run_daily.py --sources wikimedia,vam,rippon_boswell --limit 50 --with-books
  ```
- **Отдельный поиск приоритетных книг в PDF (сверка с `sources/sources_registry.csv`):**
  ```bash
  .venv-crawler/bin/python cps/tools/crawler/book_hunter.py --max-queries 10 --max-downloads 2
  ```
- **Запуск только Куратора (дообработать `staging/incoming/`):**
  ```bash
  .venv-crawler/bin/python cps/tools/crawler/run_daily.py --skip-harvest --limit 50
  ```

Отчёты каждого прогона сохраняются в `staging/runs/run_<UTC_TIMESTAMP>.json`, состояние дедупликации — в `staging/state/seen.json`.

---

## 3. Регулярный запуск раз в сутки

### Вариант A: `cron` (Linux / macOS)

Откройте таблицу cron (`crontab -e`) и добавьте запуск каждый день в 03:15 ночи (до 50 находок за прогон):

```cron
15 3 * * * cd /Users/dolgikh/carpevo && /Users/dolgikh/carpevo/.venv-crawler/bin/python cps/tools/crawler/run_daily.py --sources wikimedia,vam --limit 50 >> /Users/dolgikh/carpevo/staging/runs/cron.log 2>&1
```

> На macOS убедитесь, что терминалу/cron выданы права **Full Disk Access**, либо используйте `launchd` (Вариант B — он также автоматически догоняет пропущенный запуск после сна ноутбука).

### Вариант B: `launchd` (рекомендуется для macOS)

Создайте файл `~/Library/LaunchAgents/wiki.carpets.crawler.daily.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>wiki.carpets.crawler.daily</string>
  <key>WorkingDirectory</key>
  <string>/Users/dolgikh/carpevo</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/dolgikh/carpevo/.venv-crawler/bin/python</string>
    <string>cps/tools/crawler/run_daily.py</string>
    <string>--sources</string>
    <string>wikimedia,vam</string>
    <string>--limit</string>
    <string>50</string>
  </array>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key>
    <integer>3</integer>
    <key>Minute</key>
    <integer>15</integer>
  </dict>
  <key>StandardOutPath</key>
  <string>/Users/dolgikh/carpevo/staging/runs/launchd.out.log</string>
  <key>StandardErrorPath</key>
  <string>/Users/dolgikh/carpevo/staging/runs/launchd.err.log</string>
</dict>
</plist>
```

Активация и проверка:

```bash
launchctl load -w ~/Library/LaunchAgents/wiki.carpets.crawler.daily.plist
launchctl list | grep wiki.carpets.crawler
# Принудительный разовый прогон для проверки:
launchctl start wiki.carpets.crawler.daily
```

### Вариант C: Antigravity Automations (`/schedule` или `/automation`)

Если вы хотите, чтобы агент сам запускал пайплайн, проверял ошибки и присылал короткую сводку по новым карточкам:

1. В чате Antigravity выполните команду **`/automation`** (или **`/schedule`**).
2. Задайте расписание: **ежедневно в 03:15** (`15 3 * * *`).
3. Укажите инструкцию для автоматизации:
   > Запусти `.venv-crawler/bin/python cps/tools/crawler/run_daily.py --sources wikimedia,vam --limit 50` в `/Users/dolgikh/carpevo`. Не трогай `cps/rugs.py` и не загружай данные на прод. Пришли краткий отчёт: сколько собрано, сколько карточек попало в `staging/ready_cards/`, сколько отсеяно и топ-3 интересных находок.

## 4. Безопасность и лимиты
- Жёсткий потолок `MAX_DAILY_LIMIT = 50` за прогон в коде.
- Вежливые задержки с jitter между запросами и exponential backoff при `429`/`5xx`.
- Аукционные адаптеры никогда не обходят антибот-защиту/CAPTCHA — при `403` или антибот-заглушке источник корректно пропускается.
- Эндпоинты записи продакшена (`/api/open/xfind_upload`, `/api/open/cluster_upload`) полностью отсутствуют в коде.
