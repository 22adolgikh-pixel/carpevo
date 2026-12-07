FROM python:3.12-slim AS builder
WORKDIR /build
COPY site ./site
COPY cps/deploy/carpetsite/tools ./tools
RUN set -e && mkdir -p /tmp/b /seed_data && \
    gunzip -c site/proto/inputs/site_data.json.gz > /tmp/b/d.json && \
    gunzip -c site/proto/inputs/schemes_db_full.json.gz > /tmp/b/s.json && \
    (cd site/proto && python3 /build/tools/dump_data.py /tmp/b/d.json /tmp/b/s.json /tmp/b/DATA.json) && \
    python3 /build/tools/build_db.py /tmp/b/DATA.json site/model/sources/museum_photos/thumbs /seed_data

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY cps/deploy/carpetsite/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY cps/deploy/carpetsite/app ./app
COPY cps/deploy/carpetsite/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
COPY --from=builder /seed_data /seed_data
ENV CARPET_DATA=/data
EXPOSE 8000
CMD ["/entrypoint.sh"]
