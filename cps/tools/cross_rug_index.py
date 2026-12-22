"""Build a private feature cache once, then query an element crop offline."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cps.tools.cross_rug_eval import features, load


def build(folder, output):
    rows, (_, vectors), missing = load(folder)
    if missing:
        raise ValueError(f'{len(missing)} missing files, refusing to replace the index')
    tmp = output.with_suffix(output.suffix + '.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, rows=json.dumps(rows), vectors=vectors, version=1)
    tmp.replace(output)
    return {'indexed':len(rows),'schemes':len({q['scheme'] for q in rows})}


def query(index, crop, rid=None, group=None, limit=5):
    with np.load(index, allow_pickle=False) as db:
        if db['version'].item() != 1:
            raise ValueError('Unsupported feature version')
        rows, vectors = json.loads(db['rows'].item()), db['vectors']
    blocked = {q['group'] for q in rows if q['rid']==rid}
    if group:
        blocked.add(group)
    descriptor = features(crop)[1][0]
    if np.linalg.norm(descriptor)<1e-6:
        return []
    scores = (vectors @ descriptor).max(axis=1)
    best = {}
    for q,score in zip(rows,scores):
        if q['group'] in blocked or q['rid']==rid:
            continue
        s = q['scheme']
        if s not in best or best[s]['similarity'] < score:
            best[s] = dict(q, similarity=float(score))
    return sorted(best.values(),key=lambda v:(-v['similarity'],v['scheme']))[:limit]


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='action',required=True)
    b = sub.add_parser('build')
    b.add_argument('folder',type=Path)
    b.add_argument('index',type=Path)
    q = sub.add_parser('query')
    q.add_argument('index',type=Path)
    q.add_argument('crop',type=Path)
    q.add_argument('--rid',help='exclude this source rug and its known duplicates')
    q.add_argument('--group',help='exclude this duplicate group')
    args = ap.parse_args()
    if args.action=='build':
        print(json.dumps(build(args.folder,args.index)))
    else:
        with Image.open(args.crop) as crop:
            print(json.dumps(query(args.index,crop,args.rid,args.group),ensure_ascii=False))
