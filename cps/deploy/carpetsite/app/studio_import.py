"""Импорт данных Carpet Pattern Studio (ветка cps-data) в content.db.

Читает data/rugs/*.json (карточки ковров с рамками) и data/work/*.json (схемы).
Создаёт/пересоздаёт таблицы rugs, marks, sync_info; добавляет в schemes те готовые схемы студии,
которых ещё нет в базе сайта. Заметки (user.db) не трогает.
"""
import glob
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time

REPO = os.environ.get('CARPET_STUDIO_REPO', 'https://github.com/22adolgikh-pixel/carpevo')
BRANCH = os.environ.get('CARPET_STUDIO_BRANCH', 'cps-data')
OPEN_LICENSE = re.compile(r'^(CC|Public domain|PD|Open Access)', re.I)


def fetch(dest):
    """Скачивает из GitHub только нужные папки ветки cps-data (без картинок) в dest/data."""
    run = lambda *a, cwd=None: subprocess.run(a, cwd=cwd, check=True, capture_output=True, text=True, timeout=900)
    if os.path.exists(os.path.join(dest, '.git')):
        run('git', 'fetch', '--depth=1', 'origin', BRANCH, cwd=dest)
        run('git', 'checkout', '-f', 'FETCH_HEAD', cwd=dest)
    else:
        os.makedirs(dest, exist_ok=True)
        run('git', 'clone', '--depth=1', '--filter=blob:none', '--sparse', '--branch', BRANCH, REPO, dest)
        run('git', 'sparse-checkout', 'set', 'data/rugs', 'data/work', cwd=dest)
    commit = run('git', 'rev-parse', '--short', 'HEAD', cwd=dest).stdout.strip()
    return os.path.join(dest, 'data'), commit


def _num(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def import_studio(data_dir, db_path, commit='?'):
    db = sqlite3.connect(db_path, timeout=60)
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript('''
    DROP TABLE IF EXISTS rugs; DROP TABLE IF EXISTS marks; DROP TABLE IF EXISTS sync_info;
    CREATE TABLE rugs(id TEXT PRIMARY KEY, title TEXT, source TEXT, museum TEXT, place TEXT, date TEXT, school TEXT,
        composition TEXT, technique TEXT, size TEXT, license TEXT, open INTEGER, url TEXT, w INTEGER, h INTEGER,
        frame TEXT, corners TEXT, field INTEGER, n_marks INTEGER, n_scheme INTEGER, updated INTEGER, has_image INTEGER);
    CREATE TABLE marks(id TEXT, rug TEXT, x REAL, y REAL, bw REAL, bh REAL, motif TEXT, scheme TEXT, grp TEXT, zone TEXT,
        certainty TEXT, by TEXT, at INTEGER);
    CREATE TABLE sync_info(k TEXT PRIMARY KEY, v TEXT);
    ''')
    n_r = n_m = 0
    for p in glob.glob(os.path.join(data_dir, 'rugs', '*.json')):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if not isinstance(d, dict) or not d.get('id'):
            continue
        marks = [m for m in (d.get('marks') or []) if m.get('status') == 'confirmed' and isinstance(m.get('box'), list) and len(m['box']) == 4]
        lay = d.get('layout') or {}
        lic = d.get('license') or ''
        n_scheme = sum(1 for m in marks if m.get('scheme'))
        db.execute('INSERT OR REPLACE INTO rugs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (
            d['id'], d.get('title'), d.get('source'), d.get('museum'), d.get('place'), d.get('date'), d.get('school'),
            d.get('composition'), d.get('technique'), d.get('size'), lic, 1 if OPEN_LICENSE.match(lic) else 0, d.get('url'),
            _num(d.get('w')), _num(d.get('h')), (d.get('auto') or {}).get('frame') or d.get('frame'),
            lay.get('quad_status'), 1 if lay.get('bounds') else 0, len(marks), n_scheme, _num(d.get('updated')),
            1 if d.get('lib_img') else 0))
        n_r += 1
        for m in marks:
            b = m['box']
            db.execute('INSERT INTO marks VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)', (
                m.get('id'), d['id'], b[0], b[1], b[2], b[3], m.get('motif') or None, m.get('scheme') or None,
                m.get('group'), m.get('zone'), m.get('certainty'), m.get('confirmed_by') or m.get('by'), _num(m.get('confirmed_at'))))
            n_m += 1
    db.execute('CREATE INDEX i_marks_rug ON marks(rug)')
    db.execute('CREATE INDEX i_marks_scheme ON marks(scheme)')
    db.execute('CREATE INDEX i_marks_motif ON marks(motif)')

    # схемы студии, которых нет на сайте (только принятые)
    have = {r[0] for r in db.execute('SELECT id FROM schemes')}
    n_s = 0
    for p in glob.glob(os.path.join(data_dir, 'work', '*.json')):
        try:
            w = json.load(open(p))
        except Exception:
            continue
        sid = w.get('id')
        mx = w.get('matrix') or {}
        if not sid or sid in have or not w.get('done') or not mx.get('rows'):
            continue
        meta = w.get('meta') or {}
        name = meta.get('name_az') or meta.get('name') or sid
        s = {'w': mx.get('w') or len(mx['rows'][0]), 'h': mx.get('h') or len(mx['rows']), 'rows': mx['rows'],
             'pal': w.get('palette'), 'n': name, 'tb': w.get('book_table') or w.get('table'), 'fg': w.get('book_fig') or w.get('fig'),
             'sc': None, 'tr': meta.get('translation') or meta.get('name'), 'c': meta.get('carpet'), 'nt': 'схема из студии, ещё не сверена со словарём', 'ka': None, 'cc': []}
        db.execute('INSERT INTO schemes VALUES(?,?,?,?,?,?,?,?)', (sid, s['n'], s['tr'], s['c'], None, s['w'], s['h'], json.dumps(s, ensure_ascii=False)))
        db.execute('INSERT INTO search VALUES(?,?,?,?)', (sid, 'scheme', s['n'], ' '.join(str(s.get(k) or '') for k in ('tr', 'c'))))
        n_s += 1
    for k, v in {'synced_at': time.strftime('%Y-%m-%d %H:%M'), 'commit': commit, 'rugs': n_r, 'marks': n_m, 'new_schemes': n_s}.items():
        db.execute('INSERT INTO sync_info VALUES(?,?)', (k, str(v)))
    db.commit()
    db.close()
    return {'rugs': n_r, 'marks': n_m, 'new_schemes': n_s, 'commit': commit}


def sync_from_github(db_path, cache_dir):
    data_dir, commit = fetch(cache_dir)
    return import_studio(data_dir, db_path, commit)


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 3:
        raise SystemExit('python3 -m app.studio_import ПАПКА_data БАЗА [коммит]  — либо с git: см. app/main.py (кнопка «Обновить из студии»)')
    print(import_studio(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else '?'))
