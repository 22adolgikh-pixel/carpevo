"""Local index of annotations. No source photos, API keys or accounts are stored."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile


def cards(path):
    if path.is_dir():
        for file in sorted(path.glob("*.json")):
            yield json.loads(file.read_bytes())
    else:
        with ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if name.startswith("rugs/") and name.endswith(".json"):
                    yield json.loads(archive.read(name))


def build(db, path, bank):
    records = json.loads(bank.read_bytes())
    if isinstance(records, dict):
        records = records["items"]
    if not records:
        raise ValueError("Empty scheme bank")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if (db.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
                and db.execute("PRAGMA application_id").fetchone()[0] != 1129337669):
            raise ValueError("Choose a separate Carpevo element index")
        db.execute("PRAGMA application_id=1129337669")
        db.execute("CREATE TABLE IF NOT EXISTS schemes (id TEXT PRIMARY KEY, label TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS rugs (rid TEXT PRIMARY KEY, school TEXT, composition TEXT)")
        db.execute("""CREATE TABLE IF NOT EXISTS marks (
                    rid TEXT, pos INTEGER, scheme TEXT, motif TEXT, box TEXT,
                    space TEXT, recolor INTEGER, PRIMARY KEY(rid,pos))""")
        db.execute("CREATE INDEX IF NOT EXISTS by_scheme ON marks(scheme,rid)")
        db.execute("CREATE INDEX IF NOT EXISTS by_motif ON marks(motif,rid)")
        for table in ("marks", "rugs", "schemes"):
            db.execute("DELETE FROM " + table)
        db.executemany("INSERT INTO schemes VALUES (?,?)",
                       ((s["id"], s.get("name") or "") for s in records))
        counts = Counter()
        for r in cards(path):
            rid = r["id"]
            db.execute("INSERT INTO rugs VALUES (?,?,?)", (rid, r.get("school"), r.get("composition")))
            counts["cards"] += 1
            for i, m in enumerate(r.get("marks") or [], 1):
                if m.get("status") != "confirmed":
                    continue
                rect = m.get("rect_box")
                db.execute("INSERT INTO marks VALUES (?,?,?,?,?,?,?)", (
                    rid, i, (m.get("scheme") or "").strip(), (m.get("motif") or "").strip(),
                    json.dumps(rect or m.get("box")), "rect" if rect else "raw" if m.get("box") else "unknown",
                    int(bool(m.get("recolor")))))
                counts["confirmed"] += 1
        if not counts["cards"]:
            raise ValueError("No cards, preserving previous index")
        counts["schemes"] = len(records)
        counts["annotated_cards"], counts["no_scheme"], counts["recolors"] = db.execute(
            "SELECT count(DISTINCT rid),coalesce(sum(scheme=''),0),coalesce(sum(recolor),0) FROM marks").fetchone()
        missing = dict(db.execute("""SELECT scheme,count(*) FROM marks
                    WHERE scheme<>'' AND scheme NOT IN (SELECT id FROM schemes) GROUP BY scheme"""))
        return {**counts, "unknown": missing}


def search(db, rid, limit=10):
    # One vote per shared catalog ID. Repetitions never inflate the rank.
    return db.execute("""WITH links AS (
        SELECT DISTINCT rid, scheme FROM marks JOIN schemes ON schemes.id=marks.scheme
        WHERE scheme IN (SELECT scheme FROM marks WHERE rid=?) AND rid<>?
        ORDER BY rid, scheme)
        SELECT rid, count(*) AS shared, group_concat(scheme) FROM links
        GROUP BY rid ORDER BY shared DESC, rid LIMIT ?""", (rid, rid, limit)).fetchall()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--cards", type=Path)
    parser.add_argument("--bank", type=Path, default=Path(__file__).resolve().parents[1]/"pixel_schemes_bundle_v2.json")
    parser.add_argument("--rid")
    parser.add_argument("--scheme")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.limit <= 100 or not (args.cards or args.rid or args.scheme):
        parser.error("Choose --cards, --rid or --scheme, limit 1..100")
    if not args.cards and not args.db.is_file():
        parser.error("Build the index first")
    db = sqlite3.connect(args.db)
    try:
        if args.cards:
            if db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT IN ('schemes','marks','rugs')").fetchone():
                parser.error("Use a dedicated index database")
            print(json.dumps(build(db, args.cards, args.bank), ensure_ascii=False))
        if args.rid:
            print(json.dumps(search(db, args.rid, args.limit), ensure_ascii=False))
        if args.scheme:
            print(json.dumps(db.execute("""SELECT rid,count(*) FROM marks WHERE scheme=?
                 GROUP BY rid ORDER BY count(*) DESC,rid LIMIT ?""", (args.scheme,args.limit)).fetchall(), ensure_ascii=False))
    finally:
        db.close()


if __name__ == "__main__":
    main()
