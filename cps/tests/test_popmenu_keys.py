"""popMenu(anchor, items) ждёт {label, hint, run} (или {sep}); поля l/d/fn молча давали пустое меню (баг «флажок не работает», v12.95)."""
import re, os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def test_popmenu_items_use_label_run():
    src = open(os.path.join(HERE, "index.html"), encoding="utf-8").read()
    bad = []
    for m in re.finditer(r"popMenu\([^,]+,\s*\[", src):
        depth, i = 1, m.end()
        while i < len(src) and depth:
            depth += {"[": 1, "]": -1}.get(src[i], 0); i += 1
        body = src[m.end():i]
        if re.search(r"\{\s*l\s*:", body) or re.search(r"\bfn\s*:", body):
            bad.append(src.count("\n", 0, m.start()) + 1)
    assert not bad, f"popMenu с ключами l/fn (нужны label/run) в строках: {bad}"

if __name__ == "__main__":
    test_popmenu_items_use_label_run(); print("ok")
