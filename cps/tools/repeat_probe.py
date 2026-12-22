"""CPU control experiment. Pass one card JSON and its matching rectified photo.
Requires numpy, scipy and Pillow. No network, model, or database writes.
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve


def iou(a, b):
    x, y, w, h = a
    u, v, p, q = b
    area = max(0, min(x+w, u+p)-max(x, u))*max(0, min(y+h, v+q)-max(y, v))
    return area / (w*h+p*q-area)


def detect(image, seed, mirrors, limit=40):
    x, y, w, h = seed
    patch = image[y:y+h, x:x+w]
    patch = patch - patch.mean()
    norm = np.linalg.norm(patch)
    if norm < 1e-8:
        return []

    def sums(a):
        s = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return s[h:, w:] - s[h:, :-w] - s[:-h, w:] + s[:-h, :-w]

    var = sums(image**2) - sums(image)**2/(w*h)
    denom = norm * np.sqrt(np.maximum(var, 1e-9))
    templates = [patch]
    if mirrors:
        templates.extend([patch[::-1], patch[:, ::-1], patch[::-1, ::-1]])
    scores = np.maximum.reduce([fftconvolve(image, t[::-1, ::-1], mode='valid')
                                for t in templates]) / denom
    scores[var < 1e-8] = -np.inf
    found = []
    while len(found) < limit:
        j, i = map(int, np.unravel_index(scores.argmax(), scores.shape))
        if not np.isfinite(scores[j, i]):
            break
        box = (i, j, w, h)
        if iou(box, seed) < .3:
            found.append(box)
        scores[max(0,j-h//2):j+h//2+1, max(0,i-w//2):i+w//2+1] = -np.inf
    return found


def hits(predictions, truth):
    left = list(truth)
    for p in predictions:
        if not left:
            break
        best = max(left, key=lambda b: iou(p, b))
        if iou(p, best) >= .5:
            left.remove(best)
    return len(truth) - len(left)


def evaluate(card, photo):
    im = photo.convert('L')
    im.thumbnail((900, 900))
    image = np.asarray(im, dtype=float)
    groups = defaultdict(list)
    for m in card['marks']:
        if m.get('status') != 'confirmed' or not m.get('group'):
            continue
        x, y, w, h = m['rect_box']
        if not (0 <= x < x+w <= 1.0001 and 0 <= y < y+h <= 1.0001):
            raise ValueError(m['id'])
        a, b = round(x*im.width), round(y*im.height)
        box = (a, b, round((x+w)*im.width)-a, round((y+h)*im.height)-b)
        if min(box[2:]) < 2:
            raise ValueError(m['id'])
        group = groups[m['group']]
        if all(iou(box, prev) < .92 for _, prev in group):
            group.append((m['id'], box))
    for g, marks in groups.items():
        if len(marks) < 2:
            continue
        seed_id, seed = marks[0]
        truth = [b for _, b in marks[1:]]
        row = dict(rug=card['id'], group=g, seed=seed_id, targets=len(truth))
        for mode, mirrors in [('direct', False), ('mirrors', True)]:
            predictions = detect(image, seed, mirrors)
            for k in (10, 40):
                row[f'{mode}_{k}'] = hits(predictions[:k], truth)
        yield row


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('card')
    ap.add_argument('rectified')
    args = ap.parse_args()
    with open(args.card, encoding='utf8') as f, Image.open(args.rectified) as im:
        for row in evaluate(json.load(f), im):
            print(json.dumps(row))
