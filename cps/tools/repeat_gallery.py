"""Small frozen gallery for testing whether spatial repetition improves rug ranking."""

from pathlib import Path
from cps.tools.cross_rug_eval import inventory

SCHEMES = ("t40_f03", "t104_f04", "t22_f03", "t106_f01", "t32_f04", "t104_f01")


def selection(reverse=False):
    rows = inventory()
    return {
        s: [q for q in rows if q["scheme"] == s][:10][:: (-1 if reverse else 1)]
        for s in SCHEMES
    }


def collect(folder, output, workers=5, reverse=False):
    import cv2
    import json
    from concurrent.futures import ProcessPoolExecutor
    from cps.tools.cross_rug_scan import scan_one
    from cps.tools.cross_rug_pairs import load, filename
    from cps.tools.cross_rug_diagnose import crop

    cv2.setNumThreads(1)
    batches = selection(reverse)
    gallery = sorted(
        {
            (q["rid"], q["space"], q["group"])
            for batch in batches.values()
            for q in batch
        }
    )
    done = set()
    if output.exists():
        for line in output.read_text().splitlines():
            r = json.loads(line)
            if r.get("source") != batches[r["scheme"]][0]["rid"]:
                raise ValueError("Wrong source in cache")
            done.add((r["scheme"], r["rid"], r["space"]))
    jobs = []
    for s, batch in batches.items():
        src = batch[0]
        if not (folder / filename(src)).exists():
            continue
        patch = crop(load(folder, src), src["box"])
        for rid, space, group in gallery:
            if group == src["group"] or (s, rid, space) in done:
                continue
            if (folder / (space + "_" + rid + ".jpg")).exists():
                jobs.append((s, (folder, patch, rid, space, group)))
    with ProcessPoolExecutor(workers) as pool, output.open("a") as f:
        for (s, _), r in zip(jobs, pool.map(scan_one, (args for _, args in jobs))):
            print(
                json.dumps(
                    dict(r, scheme=s, source=batches[s][0]["rid"]), ensure_ascii=False
                ),
                file=f,
                flush=True,
            )


def distinct(hits):
    """Ignore near-duplicate windows on the same element."""
    from cps.tools.repeat_probe import iou

    keep = []
    for h in sorted(hits, key=lambda t: -t["score"]):
        x, y, w, b = h["box"]
        cx, cy = x + w / 2, y + b / 2
        if any(
            iou(h["box"], k["box"]) > 0.15
            or (abs(cx - u) < 0.4 * max(w, p) and abs(cy - v) < 0.4 * max(b, q))
            for k, u, v, p, q in keep
        ):
            continue
        keep.append((h, cx, cy, w, b))
        if len(keep) == 12:
            break
    return keep


def regular(a, b, c):
    """Test whether b is between two similar-sized, evenly spaced neighbours."""
    for axis in (3, 4):
        sizes = [item[axis] for item in (a, b, c)]
        if max(sizes) > 1.4 * min(sizes):
            return False
    return all(
        abs(a[i] + c[i] - 2 * b[i]) <= 0.4 * b[i + 2] + 0.08 * abs(c[i] - a[i])
        for i in (1, 2)
    )


def policies(hits):
    import itertools

    items = distinct(hits)
    if not items:
        return dict(best=-1, mean3=-1, periodic=-1)
    best = items[0][0]["score"]
    mean3 = sum(t[0]["score"] for t in items[:3]) / min(3, len(items))
    support = 0.0
    for a, b, c in itertools.combinations(items, 3):
        if best - c[0]["score"] > 0.16:
            continue
        if regular(a, b, c) or regular(b, a, c) or regular(a, c, b):
            support = max(support, 0.5 * max(0.0, 0.16 - (best - c[0]["score"])))
    return dict(best=best, mean3=mean3, periodic=best + support)


def rerank_top_ten(best, mean3):
    """Only reorder the first ten. The rest keep their original rank."""
    first = sorted((g for g in best if best[g] <= 10), key=mean3.get)
    return {**best, **{g: i for i, g in enumerate(first, 1)}}


def summarize(records, counts, reverse=False):
    batches = selection(reverse)
    gallery = {(q["rid"], q["space"], q["group"]) for b in batches.values() for q in b}
    results = []
    for scheme, batch in batches.items():
        rows = [r for r in records if r["scheme"] == scheme]
        expected = {t for t in gallery if t[2] != batch[0]["group"]}
        if (
            len(rows) != len(expected)
            or {(r["rid"], r["space"], r["group"]) for r in rows} != expected
        ):
            raise ValueError("Incomplete gallery for " + scheme)
        scores = {}
        for r in rows:
            group = scores.setdefault(r["group"], {})
            for key, value in policies(r["hits"]).items():
                group[key] = max(group.get(key, -1), value)
        ranks = {
            k: {
                g: i
                for i, g in enumerate(
                    sorted(scores, key=lambda g: (-scores[g][k], g)), 1
                )
            }
            for k in ("best", "mean3", "periodic")
        }
        ranks["within10"] = rerank_top_ten(ranks["best"], ranks["mean3"])
        for q in batch[1:]:
            results.append(
                dict(
                    scheme=scheme,
                    rid=q["rid"],
                    group=q["group"],
                    confirmed=counts[scheme, q["rid"]],
                    ranks={k: v[q["group"]] for k, v in ranks.items()},
                )
            )
    return dict(
        photos=len(gallery),
        groups=len({t[2] for t in gallery}),
        searches=len(records),
        targets=results,
    )


if __name__ == "__main__":
    import argparse, json, sqlite3

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument(
        "output",
        type=Path,
        help="Private resumable scan JSONL. Use a fresh path per version.",
    )
    ap.add_argument("index", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument(
        "--reverse",
        action="store_true",
        help="Use last instead of first query per scheme, with a new output file",
    )
    args = ap.parse_args()
    collect(args.cache, args.output, args.workers, args.reverse)
    with sqlite3.connect(args.index.resolve().as_uri() + "?mode=ro", uri=True) as db:
        counts = {
            (s, rid): n
            for s, rid, n in db.execute(
                "select scheme,rid,count(*) from marks group by scheme,rid"
            )
        }
    print(
        json.dumps(
            summarize(
                [json.loads(l) for l in args.output.read_text().splitlines()],
                counts,
                args.reverse,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
