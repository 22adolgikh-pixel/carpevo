"""Search the pilot photos from one annotated example without target boxes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
from cps.tools.cross_rug_diagnose import crop, suppress, score, order
from cps.tools.cross_rug_locate import proposals
from cps.tools.cross_rug_pairs import inventory, load


def locate(patch,image,limit=40):
    peaks = proposals(patch,image)[2]
    candidates = suppress(peaks,.65)[:480]
    ranked = order(score(patch,image,candidates),.025)
    return [dict(score=float(value),box=box) for value,box in ranked[:limit]]


def scan_one(job):
    folder,patch,rid,space,group = job
    cv2.setNumThreads(1)
    image=load(folder,dict(rid=rid,space=space))
    return dict(rid=rid,space=space,group=group,hits=locate(patch,image))


def scan(folder,rid,pos,workers=4):
    cv2.setNumThreads(1)  # initialize before loading the source and forking
    rows=inventory()
    src=next(q for q in rows if q['rid']==rid and q['pos']==pos)
    patch=crop(load(folder,src),src['box'])
    targets=sorted({(q['rid'],q['space'],q['group']) for q in rows
                    if q['rid']!=rid and q['group']!=src['group']})
    with ProcessPoolExecutor(workers) as pool:
        for record in pool.map(scan_one,((folder,patch,*t) for t in targets)):
            yield dict(record,source=rid,source_pos=pos)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('rid')
    ap.add_argument('pos',type=int)
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    for row in scan(args.folder,args.rid,args.pos,args.workers):
        print(json.dumps(row,ensure_ascii=False),flush=True)
