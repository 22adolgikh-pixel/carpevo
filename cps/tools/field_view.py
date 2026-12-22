"""Build an offline, read-only viewer from field_scheme_eval JSONL and local inputs."""

import base64
import json
import sys
from pathlib import Path
from cps.tools.field_scheme_eval import field_bounds


def build(card_path, photo_path, bank_path, results_path, out):
    card = json.loads(Path(card_path).read_bytes())
    bank = json.loads(Path(bank_path).read_bytes())
    index = {r["id"]: r for r in (bank["items"] if isinstance(bank, dict) else bank)}
    rows = [json.loads(line) for line in Path(results_path).read_text().splitlines()]
    for row in rows:
        row["grid"] = index[row["scheme"]]["rows"]
        row["name"] = index[row["scheme"]].get("name") or "Табл. 105 · рис. 1"
    rect = field_bounds(card["layout"], (720, 440))
    data = json.dumps(dict(rows=rows, rect=rect), ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    image = base64.b64encode(Path(photo_path).read_bytes()).decode()
    html = Path(__file__).with_suffix(".html").read_text()
    Path(out).write_text(html.replace("__DATA__", data).replace("__PHOTO__", image))


if __name__ == "__main__":
    build(*sys.argv[1:])
