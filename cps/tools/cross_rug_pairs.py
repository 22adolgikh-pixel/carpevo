"""Transfer a query to another full image. Score only one reserved target per pair."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
from cps.tools.cross_rug_eval import inventory
from cps.tools.cross_rug_locate import iou, search


def filename(q):
    return q['space']+'_'+q['rid']+'.jpg'


def pairs():
    groups = defaultdict(list)
    for q in inventory():
        groups[q['scheme']].append(q)
    for name,batch in sorted(groups.items()):
        first, last = batch[0], batch[-1]
        assert first['group'] != last['group'] and first['rid'] != last['rid']
        yield first,last
        yield last,first


def load(folder,q):
    # Ignore EXIF rotation, as in the Pillow data loader.
    raw = cv2.imread(str(folder/filename(q)), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    ratio = 720/max(raw.shape)
    return cv2.resize(raw,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)


def test_pair(args):
    folder,src,dst = args
    cv2.setNumThreads(1)
    a = load(folder,src)
    b = load(folder,dst)
    x,y,w,h = src['box']
    H,W = a.shape
    patch = a[round(y*H):round((y+h)*H),round(x*W):round((x+w)*W)]
    result = dict(scheme=src['scheme'],source=src['rid'],target=dst['rid'],
                  source_pos=src['pos'], target_pos=dst['pos'],ranks={})
    if min(patch.shape)<5 or max(patch.shape)>min(b.shape)*2:
        result['skip']='source_size'
        return result
    options = search(patch,b)
    for name,boxes in options.items():
        result['ranks'][name] = next((i for i,p in enumerate(boxes,1)
                                      if iou(p,dst['box'])>=.5),None)
    return result


def main(folder,output,workers):
    done = {}
    if output.exists():
        for line in output.read_text().splitlines():
            q = json.loads(line)
            done[q['scheme'],q['source'],q['target']] = q
    jobs = [(folder,a,b) for a,b in pairs()
            if (a['scheme'],a['rid'],b['rid']) not in done and
            all((folder/filename(t)).exists() for t in [a,b])]
    with ProcessPoolExecutor(workers) as pool, output.open('a') as stream:
        for result in pool.map(test_pair,jobs):
            print(json.dumps(result,ensure_ascii=False),file=stream,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('output',type=Path,help='resumable JSONL, use a new file for each version')
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    main(args.folder,args.output,args.workers)
