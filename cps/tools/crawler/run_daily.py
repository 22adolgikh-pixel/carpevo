#!/usr/bin/env python3
"""Daily two-stage autonomous pipeline runner for CARPETS.WIKI.

Runs:
  Stage 1 (Harvester): fetches up to --limit new carpet candidates (default 10 for
                       initial test runs; hard cap 50/day to respect API/IP limits).
  Stage 2 (Curator):   evaluates staging/incoming/ with Gemini Flash against Gate 1
                       and cps/models/dictionary.json, producing CARPETS.WIKI JSON
                       cards in staging/ready_cards/ and rejects in staging/rejected/.

Saves a structured run report into staging/runs/run_<timestamp>.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from cps.tools.crawler.book_hunter import run_book_hunter
from cps.tools.crawler.common import (
    DEFAULT_DAILY_LIMIT,
    MAX_DAILY_LIMIT,
    STAGING_DIR,
    atomic_write_json,
    ensure_staging_dirs,
    load_dotenv_file,
    utc_now_iso,
)
from cps.tools.crawler.curator import DEFAULT_MODEL, run_curator
from cps.tools.crawler.harvester import run_harvester

LOGGER = logging.getLogger("carpets.daily")

# Initial test default = 10 rugs; daily cron/automation can pass --limit 50
DEFAULT_TEST_LIMIT = 10


def print_summary_table(report: Dict[str, Any]) -> None:
    harv = report.get("harvester") or {}
    cur = report.get("curator") or {}
    print("\n" + "=" * 78)
    print(f"CARPETS.WIKI DAILY PIPELINE REPORT  |  {report['started_at']}")
    print("=" * 78)
    print(
        f"Stage 1 (Harvester): harvested={harv.get('harvested_count', 0)} "
        f"| skipped_dups={harv.get('skipped_duplicates', 0)} | errors={harv.get('errors', 0)}"
    )
    print(
        f"Stage 2 (Curator)  : processed={cur.get('processed', 0)} "
        f"| accepted={cur.get('accepted', 0)} | rejected={cur.get('rejected', 0)} "
        f"| errors={cur.get('errors', 0)} | model={cur.get('model_used', '—')}"
    )

    ready = cur.get("ready_cards") or []
    if ready:
        print("\n--- ACCEPTED -> staging/ready_cards/ ---")
        for item in ready:
            print(
                f"  [OK] {item['hash_id']} | frame={item['frame']} | school={item['school'] or '—'} "
                f"| date={item['date'] or '—'} | tech={item['technique'] or '—'} "
                f"| comp={item['composition'] or '—'}"
            )
            print(f"       title: {item['title']}")
            print(f"       url  : {item['source_url']}")

    rejected = cur.get("rejected_items") or []
    if rejected:
        print("\n--- REJECTED -> staging/rejected/ ---")
        for item in rejected:
            print(
                f"  [NO] {item['hash_id']} | cat={item['reject_category']} "
                f"| conf={item['gate_confidence']} | reason={item['reject_reason']}"
            )
            print(f"       url  : {item['source_url']}")
    print("=" * 78 + "\n")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CARPETS.WIKI Daily Harvester + Curator Pipeline")
    p.add_argument(
        "--sources",
        default="wikimedia,vam,cleveland,web_discovery",
        help="Comma-separated harvester sources (wikimedia,vam,cleveland,web_discovery,rippon_boswell,sothebys,christies).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_DAILY_LIMIT,
        help=f"Max new rugs per run (default: {DEFAULT_DAILY_LIMIT}; max: {MAX_DAILY_LIMIT}).",
    )
    p.add_argument(
        "--categories",
        default="",
        help="Optional comma-separated Wikimedia categories override.",
    )
    p.add_argument(
        "--urls",
        nargs="*",
        default=None,
        help="Optional explicit Wikimedia/auction URLs to run end-to-end.",
    )
    p.add_argument("--urls-file", default="", help="Optional file with one URL per line.")
    p.add_argument(
        "--regions",
        default="caucasus",
        help="Comma-separated Eurasian regions: caucasus,persia,anatolia,central_asia,east_turkestan,china or 'all'.",
    )
    p.add_argument(
        "--provider",
        choices=["gemini", "openrouter"],
        default="gemini",
        help="Curator VLM provider ('openrouter' uses free vision models in slow background mode).",
    )
    p.add_argument("--model", default="", help=f"Curator model override (default: {DEFAULT_MODEL}).")
    p.add_argument("--harvest-delay", type=float, default=1.5, help="Delay between HTTP fetches (sec).")
    p.add_argument(
        "--curate-delay",
        type=float,
        default=-1.0,
        help="Delay between VLM calls (sec; auto: 1.0 for gemini, 20.0 for free openrouter).",
    )
    p.add_argument("--staging-dir", default=str(STAGING_DIR), help="Staging root directory.")
    p.add_argument("--skip-harvest", action="store_true", help="Only run Curator on existing staging/incoming/.")
    p.add_argument("--skip-curate", action="store_true", help="Only run Harvester into staging/incoming/.")
    p.add_argument("--with-books", action="store_true", help="Also run Priority PDF Book Hunter (Archive.org + Wikimedia PDFs).")
    p.add_argument("--book-max-downloads", type=int, default=5, help="Max open-access PDFs to download per run.")
    p.add_argument("--dry-run", action="store_true", help="Curate without moving files.")
    p.add_argument("--ignore-seen", action="store_true", help="Ignore seen.json deduplication (testing only).")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    load_dotenv_file()

    effective_limit = max(1, min(int(args.limit), MAX_DAILY_LIMIT))
    if args.limit > MAX_DAILY_LIMIT:
        LOGGER.warning("Requested --limit %d exceeds daily safety cap %d; clamped.", args.limit, MAX_DAILY_LIMIT)

    staging_dir = Path(args.staging_dir)
    dirs = ensure_staging_dirs(staging_dir)
    started_at = utc_now_iso()
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    urls: List[str] = list(args.urls or [])
    if args.urls_file:
        up = Path(args.urls_file)
        if up.exists():
            urls.extend(
                line.strip()
                for line in up.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("#")
            )

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    categories = [c.strip() for c in args.categories.split(",") if c.strip()] or None
    curate_delay = args.curate_delay if args.curate_delay >= 0 else (20.0 if args.provider == "openrouter" else 1.0)

    harv_summary: Dict[str, Any] = {"skipped": True}
    if not args.skip_harvest:
        LOGGER.info("=== Stage 1: Harvester (sources=%s, regions=%s, limit=%d) ===", sources, regions, effective_limit)
        harv_summary = run_harvester(
            sources=sources,
            regions=regions,
            limit=effective_limit,
            delay=args.harvest_delay,
            staging_dir=staging_dir,
            explicit_urls=urls or None,
            categories=categories,
            ignore_seen=args.ignore_seen,
        )

    cur_summary: Dict[str, Any] = {"skipped": True}
    if not args.skip_curate:
        LOGGER.info("=== Stage 2: Curator (provider=%s, limit=%d, delay=%.1fs) ===", args.provider, effective_limit, curate_delay)
        cur_summary = run_curator(
            staging_dir=staging_dir,
            limit=effective_limit,
            model=args.model or None,
            provider=args.provider,
            delay=curate_delay,
            dry_run=args.dry_run,
        )

    books_summary: Dict[str, Any] = {"skipped": True}
    if args.with_books:
        LOGGER.info("=== Stage 3: Book Hunter (max_downloads=%d) ===", args.book_max_downloads)
        books_summary = run_book_hunter(
            staging_dir=staging_dir,
            max_downloads=args.book_max_downloads,
            delay=args.harvest_delay,
        )

    report: Dict[str, Any] = {
        "run_id": f"run_{run_stamp}",
        "started_at": started_at,
        "finished_at": utc_now_iso(),
        "config": {
            "sources": sources,
            "limit": effective_limit,
            "explicit_urls_count": len(urls),
            "dry_run": args.dry_run,
            "with_books": args.with_books,
        },
        "harvester": harv_summary,
        "curator": cur_summary,
        "books": books_summary,
    }
    report_path = dirs["runs"] / f"run_{run_stamp}.json"
    atomic_write_json(report_path, report)
    LOGGER.info("Saved run report to %s", report_path)
    print_summary_table(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
