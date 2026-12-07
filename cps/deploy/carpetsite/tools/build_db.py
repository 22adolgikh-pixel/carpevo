#!/usr/bin/env python3
"""Собирает data/content.db из DATA.json (выгрузка build_proto.py) и копирует миниатюры фото.

python3 tools/build_db.py DATA.json THUMBS_DIR [OUT_DIR=data]
"""
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys


def fname(pid):
    return re.sub(r'[^A-Za-z0-9._-]+', '_', pid)[:80] + '_' + hashlib.md5(pid.encode()).hexdigest()[:6] + '.jpg'


def flat_desc(ds):
    if not ds:
        return ''
    parts = [ds.get('chapter') or '']
    for s in ds.get('sections') or []:
        parts += [s.get('title') or '', s.get('text') or '']
    for m in ds.get('more') or []:
        parts.append(flat_desc(m))
    return ' '.join(p for p in parts if p)


def main(data_path, thumbs_dir, out_dir='data'):
    D = json.load(open(data_path))
    os.makedirs(out_dir, exist_ok=True)
    db_path = os.path.join(out_dir, 'content.db')
    if os.path.exists(db_path):
        os.remove(db_path)
    thumbs_out = os.path.join(out_dir, 'thumbs')
    os.makedirs(thumbs_out, exist_ok=True)

    db = sqlite3.connect(db_path)
    db.executescript('''
    CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT);
    CREATE TABLE concepts(id TEXT PRIMARY KEY, type TEXT, headword TEXT, meaning_ru TEXT, meaning_en TEXT,
        has_desc INTEGER, n_schemes INTEGER, n_photos INTEGER, data TEXT);
    CREATE TABLE concept_class(concept TEXT, cls TEXT);
    CREATE TABLE concept_school(concept TEXT, school TEXT);
    CREATE TABLE schemes(id TEXT PRIMARY KEY, name TEXT, translation TEXT, carpet TEXT, school TEXT, w INTEGER, h INTEGER, data TEXT);
    CREATE TABLE scheme_concept(scheme TEXT, concept TEXT);
    CREATE TABLE photos(idx INTEGER PRIMARY KEY, id TEXT, title TEXT, school TEXT, whole INTEGER, conf TEXT, concept TEXT, thumb TEXT, data TEXT);
    CREATE TABLE relations(a TEXT, type TEXT, b TEXT, why TEXT);
    CREATE TABLE sources(id TEXT PRIMARY KEY, data TEXT);
    CREATE TABLE carriers(concept TEXT, name TEXT, date TEXT, location TEXT, museum TEXT, source_id TEXT, source TEXT);
    CREATE TABLE plates(id TEXT PRIMARY KEY, concept TEXT, title TEXT, src TEXT, data TEXT);
    CREATE VIRTUAL TABLE search USING fts5(id UNINDEXED, kind UNINDEXED, title, body, tokenize='unicode61 remove_diacritics 2');
    ''')

    thumbs_by_idx = {}
    n_thumb = 0
    for i, p in enumerate(D['photos']):
        f = fname(p['id'])
        src = os.path.join(thumbs_dir, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(thumbs_out, f))
            thumbs_by_idx[i] = f
            n_thumb += 1

    for i, p in enumerate(D['photos']):
        db.execute('INSERT INTO photos VALUES(?,?,?,?,?,?,?,?,?)',
                   (i, p['id'], p.get('title'), p.get('type'), 1 if p.get('whole') else 0, p.get('conf'),
                    p.get('concept'), thumbs_by_idx.get(i), json.dumps(p, ensure_ascii=False)))
        db.execute('INSERT INTO search VALUES(?,?,?,?)',
                   (str(i), 'photo', p.get('title') or '', ' '.join(str(p.get(k) or '') for k in ('name_seen', 'place', 'date', 'type', 'group', 'region'))))

    for c in D['concepts']:
        c = dict(c)
        c['ph'] = c.get('ph') or []
        names = ' '.join(n[0] for n in c['nm'])
        m = c['m'] or {}
        db.execute('INSERT INTO concepts VALUES(?,?,?,?,?,?,?,?,?)',
                   (c['id'], c['t'], c['h'], m.get('ru'), m.get('en'), 1 if c.get('ds') else 0,
                    len(c.get('sch') or []), len(c['ph']), json.dumps(c, ensure_ascii=False)))
        for cl in c.get('cl') or []:
            db.execute('INSERT INTO concept_class VALUES(?,?)', (c['id'], cl))
        for sc in (c.get('sc') or {}):
            db.execute('INSERT INTO concept_school VALUES(?,?)', (c['id'], sc.split('/')[0]))
            if '/' in sc:
                db.execute('INSERT INTO concept_school VALUES(?,?)', (c['id'], sc.split('/')[1]))
        for sid in c.get('sch') or []:
            db.execute('INSERT INTO scheme_concept VALUES(?,?)', (sid, c['id']))
        body = ' '.join([names, m.get('ru') or '', m.get('en') or '', flat_desc(c.get('ds'))])
        db.execute('INSERT INTO search VALUES(?,?,?,?)', (c['id'], 'concept', c['h'], body))

    for sid, s in D['schemes'].items():
        db.execute('INSERT INTO schemes VALUES(?,?,?,?,?,?,?,?)',
                   (sid, s.get('n'), s.get('tr'), s.get('c'), s.get('sc'), s['w'], s['h'], json.dumps(s, ensure_ascii=False)))
        for cid in s.get('cc') or []:
            db.execute('INSERT INTO scheme_concept VALUES(?,?)', (sid, cid))
        db.execute('INSERT INTO search VALUES(?,?,?,?)',
                   (sid, 'scheme', s.get('n') or sid, ' '.join(str(s.get(k) or '') for k in ('tr', 'c', 'nt'))))

    for r in D['rel']:
        db.execute('INSERT INTO relations VALUES(?,?,?,?)', (r['from'], r['type'], r['to'], r.get('why')))
    for k, s in D['sources'].items():
        db.execute('INSERT INTO sources VALUES(?,?)', (k, json.dumps(s, ensure_ascii=False)))
    for c in D['carriers']:
        db.execute('INSERT INTO carriers VALUES(?,?,?,?,?,?,?)', tuple(c))
    for p in D['plates']:
        db.execute('INSERT INTO plates VALUES(?,?,?,?,?)',
                   (p['id'], p.get('concept'), p.get('title_raw'), p.get('src'), json.dumps(p, ensure_ascii=False)))

    static = {'classes': D['classes'], 'school_types': D['school_types'], 'school_desc': D['school_desc'],
              'west_open': D['west_open'], 'queue': D['queue'], 'tmap': D['tmap'], 'info': D['meta']}
    for k, v in static.items():
        db.execute('INSERT INTO meta VALUES(?,?)', (k, json.dumps(v, ensure_ascii=False)))
    db.execute('CREATE INDEX i_cc ON concept_class(cls)')
    db.execute('CREATE INDEX i_cs ON concept_school(school)')
    db.execute('CREATE INDEX i_sc ON scheme_concept(concept)')
    db.execute('CREATE INDEX i_sc2 ON scheme_concept(scheme)')
    db.execute('CREATE INDEX i_rel ON relations(a)')
    db.execute('CREATE INDEX i_rel2 ON relations(b)')
    db.execute('CREATE INDEX i_car ON carriers(concept)')
    db.execute('CREATE INDEX i_ph ON photos(concept)')
    db.commit()
    db.execute('VACUUM')
    db.close()
    print('ok', db_path, round(os.path.getsize(db_path) / 1e6, 1), 'МБ;', 'миниатюр', n_thumb, 'из', len(D['photos']))


if __name__ == '__main__':
    main(*sys.argv[1:4])
