"""Generate a self-contained SVG plate and an interactive study from qara_border.json."""

from pathlib import Path
import json, sys
from itertools import groupby
from html import escape

NAMES = [
    "Кромка и штрихи",
    "Внешний завиток",
    "Мелкий пунктир",
    "Ромбы и пунктир",
    "Главная кайма",
    "Косой штрих",
    "Внутренний завиток",
    "Вход в поле",
]
KEYS = ["edge", "outer", "dash3", "diamond", "main", "dash6", "inner", "end"]
TRACK = ["dash1", "outer", "dash3", "diamond", "main", "dash6", "inner", None]
INK = "#282421"
RED = "#932e24"
MUTED = "#6d6255"
BG = "#f7f3ea"


def fmt(v, n=1):
    return f"{v:.{n}f}".replace(".", ",")


def text(x, y, s, size=20, color=INK, weight=400, anchor="start", serif=False):
    face = "DejaVu Serif" if serif else "DejaVu Sans"
    return f'<text x="{x}" y="{y}" font-family="{face}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>'


def rect(x, y, w, h, fill):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>'


def grid(rows, palette):
    parts = {c: [] for c in range(len(palette))}
    for y, line in enumerate(rows):
        x = 0
        for code, group in groupby(line):
            k = len(list(group))
            parts[int(code)].append(f"M{x} {y}h{k}v1h-{k}z")
            x += k
    return "".join(
        f'<path fill="{palette[j]}" d="{"".join(v)}"/>' for j, v in parts.items() if v
    )


def strip(data, side, length, prefix):
    """Exact fractional band widths. Tile periods use the measured direction."""
    depth = data["depths"][side]
    cuts = [v * depth for v in data["cuts"]]
    defs = []
    shapes = []

    def put(key, y, hh, tw):
        tile = data["tiles"][key]
        ident = prefix + key
        defs.append(
            f'<pattern id="{ident}" patternUnits="userSpaceOnUse" width="{tw}" height="{hh}" viewBox="0 0 {len(tile[0])} {len(tile)}" preserveAspectRatio="none">'
            + grid(tile, data["palette"])
            + "</pattern>"
        )
        shapes.append(
            f'<g transform="translate(0 {y})">'
            + rect(0, 0, length, hh, f"url(#{ident})")
            + "</g>"
        )

    for i, key in enumerate(KEYS):
        y = cuts[i]
        h = cuts[i + 1] - y
        tw = data["periods"][side][TRACK[i]]["px"] if TRACK[i] else 8
        if key == "diamond":
            put(key, y, h * 0.80, tw * 4)
            put("stair", y + h * 0.80, h * 0.20, data["periods"][side]["stair"]["px"])
        elif key == "main":
            shapes.append(rect(0, y, length, h, data["palette"][1]))
            put(key, y + h * 0.035, h * 0.93, tw)
        else:
            put(key, y, h, tw)
    return (
        "<defs>"
        + "".join(defs)
        + "</defs>"
        + rect(0, 0, length, depth, data["palette"][0])
        + "".join(shapes)
    )


def carpet(d):
    W, H = d["width"], d["height"]
    dp = d["depths"]
    out = rect(0, 0, W, H, INK)
    for i, trans in enumerate(
        [
            "",
            "translate(1590 0) rotate(90)",
            "translate(1590 2600) rotate(180)",
            "translate(0 2600) rotate(270)",
        ]
    ):
        n = [W, H][i % 2]
        h = dp[i]
        path = f"M0 0H{n}L{n - dp[(i + 1) % 4]} {h}H{dp[i - 1]}Z"
        out += (
            f'<g transform="{trans}"><defs><clipPath id="clip{i}"><path d="{path}"/></clipPath></defs><g clip-path="url(#clip{i})">'
            + strip(d, i, n, "side" + str(i))
            + "</g></g>"
        )
    w = W - dp[1] - dp[3]
    h = H - dp[0] - dp[2]
    out += rect(dp[3], dp[0], w, h, "#23202a")
    out += text(W / 2, 1225, "П О Л Е", 50, "#e4c890", 600, "middle")
    out += text(
        W / 2, 1330, f"{w:.0f} × {h:.0f} px", 62, "#f8efe1", 400, "middle", True
    )
    out += text(W / 2, 1430, "Орнамент скрыт", 39, "#c2b8ab", 400, "middle")
    return out


def plate(d):
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 1210" width="1600" height="1210">',
        rect(0, 0, 1600, 1210, BG),
    ]

    def t(*args):
        s.append(text(*args))

    t(58, 48, "CARPEVO   /   ГУБА   •   ИССЛЕДОВАНИЕ КАЙМЫ   /   01", 16, RED, 700)
    t(1540, 48, "cm_423a0b4434     /     Рабочая схема", 16, MUTED, 400, "end")
    t(54, 124, "Qaraqaşlı", 66, INK, 400, "start", True)
    t(643, 118, "Восемь полос от кромки к полю", 38, INK, 400, "start", True)
    s.append(rect(58, 151, 1482, 1, "#b9afa0"))
    s.append('<g transform="translate(58 192) scale(.338)">' + carpet(d) + "</g>")
    t(58, 1103, "1590 × 2600 px", 20, INK, 700)
    t(595, 1103, "Пропорции выпрямленного снимка", 16, MUTED, 400, "end")
    t(643, 197, "01    /    ВЕРХНЯЯ СТОРОНА", 16, RED, 700)
    t(1538, 197, "Ширина полосы  ·  px", 16, MUTED, 400, "end")
    s.append(
        '<g transform="translate(644 225) scale(.892)">'
        + strip(d, 0, 628, "top")
        + "</g>"
    )
    cuts = d["cuts"]
    for i, name in enumerate(NAMES):
        a, b = cuts[i : i + 2]
        yy = 225 + 331.5 * 0.892 * (a + b) / 2
        y = 235 + i * 40
        s.append(
            f'<path d="M1206 {yy}H1216L1248 {y - 6}H1260" fill="none" stroke="#96846d" stroke-width="1.2"/>'
        )
        t(1268, y, f"{i + 1:02}", 15, RED, 700)
        t(1301, y, name, 16, INK)
        t(1540, y, fmt((b - a) * 331.5), 16, INK, 700, "end")
    t(644, 562, "Внутри полосы 04 проходит ещё одна линия косых штрихов.", 18, MUTED)
    s.append(rect(644, 589, 896, 1, "#b9afa0"))
    t(644, 632, "02    /    ПОВТОРЫ НА ПРЯМЫХ УЧАСТКАХ", 16, RED, 700)
    examples = [
        (
            "inner",
            "S-образный завиток",
            "Полоса 07  ·  эскиз 19 × 11 клеток",
            "Шаг 47–48 px",
            18,
            2,
        ),
        (
            "stair",
            "Ступенчатый пунктир",
            "Полоса 04  ·  кандидат t135_f11",
            "Шаг 17–22 px",
            18,
            5,
        ),
        (
            "dash3",
            "Мелкий пунктир",
            "Полоса 03  ·  кандидат t135_f03",
            "Шаг 13–17 px",
            18,
            7,
        ),
    ]
    for j, (key, title, note, step, _, count) in enumerate(examples):
        y = [660, 866, 1002][j]
        rows = d["tiles"][key]
        cell = [15, 13, 12][j]
        w = len(rows[0])
        h = len(rows)
        for k in range(count):
            s.append(
                f'<g transform="translate({644 + cell * w * k} {y}) scale({cell})">'
                + grid(rows, d["palette"])
                + "</g>"
            )
        for v in range(w + 1):
            s.append(rect(644 + cell * v, y, 0.7, cell * h, "#b89b78"))
        for v in range(h + 1):
            s.append(rect(644, y + cell * v, cell * w, 0.7, "#b89b78"))
        mid = y + h * cell / 2
        t(1248, mid - 19, title, 19, INK, 700)
        t(1248, mid + 11, note, 15, MUTED)
        t(1248, mid + 39, step, 16, RED, 600)
    t(
        644,
        1103,
        "Сетка выделяет один повтор. Масштаб увеличения у примеров разный.",
        16,
        MUTED,
    )
    s.append(rect(58, 1129, 1482, 1, "#b9afa0"))
    t(
        58,
        1160,
        "Границы взяты из разметки Studio. Шаг измерен на четырёх сторонах. Рисунки и цвета требуют проверки.",
        17,
        INK,
    )
    t(
        58,
        1189,
        "Углы показаны диагональным стыком. Главная кайма основана на QAR-B01. Размер клетки в узлах не установлен.",
        16,
        MUTED,
    )
    return "".join(s) + "</svg>"


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_bytes())
    svg = plate(data)
    Path(sys.argv[2]).write_text(svg)
    if len(sys.argv) > 3:
        html = Path(__file__).with_name("qara_explorer.html").read_text()
        pieces = [strip(data, i, 960, "detail" + str(i)) for i in range(4)]
        for key, val in [
            ("DATA", data),
            ("NAMES", NAMES),
            ("KEYS", KEYS),
            ("TRACKS", TRACK),
            ("PIECES", pieces),
        ]:
            html = html.replace("__" + key + "__", json.dumps(val, ensure_ascii=False))
        Path(sys.argv[3]).write_text(html.replace("__RUG__", carpet(data)))
