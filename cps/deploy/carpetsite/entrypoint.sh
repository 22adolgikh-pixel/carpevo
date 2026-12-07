#!/bin/sh
set -e

mkdir -p /data/thumbs
if [ ! -f /data/content.db ] && [ -f /seed_data/content.db ]; then
  cp /seed_data/content.db /data/content.db
fi
if [ -d /seed_data/thumbs ]; then
  cp -n /seed_data/thumbs/* /data/thumbs/ 2>/dev/null || true
fi

exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips="*"
