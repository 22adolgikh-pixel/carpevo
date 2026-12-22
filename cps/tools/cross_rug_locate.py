"""CPU localization test. Source mark only, destination annotations used for scoring."""
import argparse
import json
import cv2
import numpy as np
from PIL import Image
from cps.tools.cross_rug_eval import features
from cps.tools.repeat_probe import iou

SCALES = (.5, .63, .79, 1., 1.26, 1.59, 2.)


def proposals(patch, photo, limit=40, scales=SCALES):
    height, width = photo.shape
    pooled, balanced, normalized = [], [], []
    for scale in scales:
        p = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        if min(p.shape) < 5 or max(p.shape) >= min(photo.shape) or p.std() < 1:
            continue
        peaks = []
        for side in (p,p[:,::-1]):
            for k in range(4):
                template = np.rot90(side,k)
                h,w = template.shape
                score = cv2.matchTemplate(photo,template,cv2.TM_CCOEFF_NORMED)
                # Absolute correlation includes inverted colour assignments.
                score = np.abs(score)
                sd = max(float(score.std()), 1e-6)
                avg = float(score.mean())
                for _ in range(limit):
                    _,v,_,(x,y) = cv2.minMaxLoc(score)
                    if v <= 0:
                        break
                    peaks.append((v,[x/width,y/height,w/width,h/height]))
                    normalized.append(((v-avg)/sd, peaks[-1][1]))
                    score[max(0,y-h//2):y+h//2+1,max(0,x-w//2):x+w//2+1] = 0
        pooled.extend(peaks)
        # Give each scale a chance before small patches fill the list.
        per_scale = nms(peaks, limit)
        balanced.extend([(-j + v*.5,box) for j,(v,box) in enumerate(per_scale)])
    return pooled, balanced, normalized


def search(patch, photo, limit=40):
    height, width = photo.shape
    pooled, balanced, normalized = proposals(patch, photo, limit)
    # Recheck the leading locations against the unsigned gradient descriptor.
    reference = features(Image.fromarray(patch))[1]
    reranked = []
    for z,box in nms(normalized, 160):
        x,y,w,h = box
        crop = photo[round(y*height):round((y+h)*height),round(x*width):round((x+w)*width)]
        desc = features(Image.fromarray(crop))[1][0]
        reranked.append((float((reference @ desc).max()),box))
    return {mode:[box for _,box in nms(p,limit)] for mode,p in
            [('pooled',pooled),('balanced',balanced),('normalized',normalized),('directional',reranked)]}


def nms(peaks, limit):
    picked = []
    for v,box in sorted(peaks,reverse=True):
        if all(iou(box,q) < .3 for _,q in picked):
            picked.append((v,box))
            if len(picked)==limit:
                break
    return picked


def read(prefix):
    with open(prefix+'.json',encoding='utf8') as f:
        card = json.load(f)
    im = cv2.imread(prefix+'.jpg',cv2.IMREAD_GRAYSCALE)
    h,w = im.shape
    ratio = 1100/max(h,w)
    return card, cv2.resize(im,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)


def marks(card, scheme):
    return [m for m in card['marks'] if m.get('status')=='confirmed' and
            m.get('scheme')==scheme and m.get('rect_box')]


def run(src, dst, scheme):
    card, im = src
    dest, photo = dst
    seed = marks(card,scheme)[0]
    x,y,w,h = seed['rect_box']
    H,W = im.shape
    predictions = search(im[round(y*H):round((y+h)*H),round(x*W):round((x+w)*W)], photo)
    return [measure(card,dest,scheme,seed,mode,boxes) for mode,boxes in predictions.items()]


def measure(card,dest,scheme,seed,mode,predictions):
    remaining = {m['id']:m['rect_box'] for m in marks(dest,scheme)}
    n = len(remaining)
    matched = {}
    for j,box in enumerate(predictions,1):
        if not remaining:
            break
        key = max(remaining,key=lambda i:iou(box,remaining[i]))
        if iou(box,remaining[key]) >= .5:
            matched[key]=j
            del remaining[key]
    return dict(mode=mode,source=card['id'], destination=dest['id'], scheme=scheme, seed=seed['id'],
                targets=n, hits10=sum(v<=10 for v in matched.values()),hits40=len(matched),
                ranks=matched, boxes=predictions)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source')
    ap.add_argument('target')
    ap.add_argument('--scheme',default='t40_f03')
    args = ap.parse_args()
    cv2.setNumThreads(1)
    a,b = read(args.source),read(args.target)
    print(json.dumps(run(a,b,args.scheme)+run(b,a,args.scheme)))
