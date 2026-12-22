"""Compare proposal coverage and independent ranking policies on fixed pairs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cps.tools.cross_rug_pairs import load, pairs, inventory
from cps.tools.cross_rug_eval import features, unit
from cps.tools.cross_rug_locate import iou, proposals, SCALES


def suppress(peaks, threshold=.3):
    """Greedy NMS over all peaks, identical tie ordering to cross_rug_locate."""
    ranked = sorted(peaks, reverse=True)
    if not ranked:
        return []
    x,y,w,h = np.array([box for _,box in ranked]).T
    area = w*h
    remaining = np.arange(len(x))
    keep = []
    while remaining.size:
        i = remaining[0]
        keep.append(ranked[i])
        r = remaining[1:]
        dx = np.minimum(x[i]+w[i],x[r]+w[r])-np.maximum(x[i],x[r])
        dy = np.minimum(y[i]+h[i],y[r]+h[r])-np.maximum(y[i],y[r])
        inter = np.maximum(dx,0)*np.maximum(dy,0)
        remaining = r[inter/(area[i]+area[r]-inter)<threshold]
    return keep


def descriptor(patch):
    a = np.asarray(Image.fromarray(patch).resize((48,48)),dtype=np.float32)/255
    y,x = np.gradient(a)
    hist = np.stack([np.abs(x),np.abs(y),np.abs(x+y)*.7071,np.abs(x-y)*.7071],axis=-1)
    hist = hist.reshape(6,8,6,8,4).mean((1,3))
    hist /= np.linalg.norm(hist, axis=-1,keepdims=True) + .015
    return unit((hist-hist.mean(axis=(0,1))).ravel())


def crop(image, box):
    x,y,w,h = box
    H,W = image.shape
    return image[round(y*H):round((y+h)*H), round(x*W):round((x+w)*W)]


def rank(ordered, target):
    return next((i for i,(_,b) in enumerate(ordered,1) if iou(b,target)>=.5),None)


def score(patch,image,peaks):
    reference = features(Image.fromarray(patch))[1]
    return [(float((reference @ descriptor(crop(image,b))).max()),z,b) for z,b in peaks]


def order(scored, weight=0.):
    return sorted([(s+weight*z,b) for s,z,b in scored],reverse=True)


def diagnose(args):
    folder,src,dst = args
    cv2.setNumThreads(1)
    patch = crop(load(folder,src),src['box'])
    image = load(folder,dst)
    peaks = proposals(patch,image)[2]
    kept = suppress(peaks)
    scored = score(patch,image,kept[:480])
    runs = {'base':order(scored[:160]), 'deep':order(scored),
            'mixed':order(scored,.025), 'short_mix':order(scored[:160],.025)}
    relaxed = suppress(peaks, .65)
    rescored = score(patch,image,relaxed[:480])
    runs['late'] = suppress(order(rescored),.3)
    runs['late_mix'] = suppress(order(rescored,.025),.3)
    runs['relaxed'] = order(rescored)
    runs['relaxed_mix'] = order(rescored,.025)
    runs['middle'] = suppress(order(rescored,.025),.5)
    runs['middle_shape'] = suppress(order(rescored),.5)
    # The annotation is used only after all predictions have been made.
    target = dst['box']
    before = rank(sorted(peaks,reverse=True),target)
    after = rank(kept,target)
    ranks = {name:rank(items,target) for name,items in runs.items()}
    if (ranks['base'] or 999)<=40:
        cause = 'hit'
    elif before is None:
        cause = 'no_peak'
    elif after is None:
        cause = 'suppression'
    elif after>160:
        cause = 'cutoff'
    else:
        cause = 'ranking'
    def best(items):
        return round(max((iou(b,target) for _,b in items),default=0),4)
    return dict(scheme=src['scheme'],source=src['rid'],target=dst['rid'],cause=cause,
                raw_rank=before,nms_rank=after,raw_iou=best(peaks),nms_iou=best(kept),
                shortlist_iou=best(kept[:160]),ranks=ranks)


def validation_pairs():
    used = {q['group'] for pair in pairs() for q in pair}
    groups = {}
    for q in inventory():
        if q['group'] not in used:
            groups.setdefault(q['scheme'],[]).append(q)
    for scheme,batch in sorted(groups.items()):
        if len(batch)>1:
            assert batch[0]['group'] != batch[-1]['group']
            yield batch[0],batch[-1]
            yield batch[-1],batch[0]


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--validation', action='store_true')
    args=ap.parse_args()
    jobs = validation_pairs() if args.validation else pairs()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(diagnose,((args.folder,a,b) for a,b in jobs)):
            print(json.dumps(row,ensure_ascii=False),flush=True)
