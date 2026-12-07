#!/bin/sh
# Пересборка данных из репозитория carpevo (ветка cps-v5), когда в нём появятся новые понятия/описания.
# Запуск из корня этого проекта:  sh tools/rebuild.sh /путь/к/carpevo
set -e
R="${1:?укажите путь к клону carpevo}"
P=$(pwd)
T=$(mktemp -d)
gunzip -c "$R/site/proto/inputs/site_data.json.gz" > "$T/d.json"
gunzip -c "$R/site/proto/inputs/schemes_db_full.json.gz" > "$T/s.json"
( cd "$R/site/proto" && python3 "$P/tools/dump_data.py" "$T/d.json" "$T/s.json" "$T/DATA.json" )
python3 tools/build_db.py "$T/DATA.json" "$R/site/model/sources/museum_photos/thumbs" data
