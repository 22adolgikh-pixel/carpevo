"""Read-only T-164 retrieval experiment. Input is the unscaled 1236x950 screenshot from PR 73."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CROPS = [(363, 204, 72, 66), (898, 213, 75, 62), (710, 761, 74, 59)]
THRESHOLDS = (40, 47, 54)


def silhouette(mask):
    mask = mask.astype('uint8')
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return np.zeros((64, 64), bool)
    cv2.drawContours(mask, contours, -1, 1, -1)
    x, y, w, h = cv2.boundingRect(mask)
    return cv2.resize(mask[y:y+h, x:x+w], (64, 64), interpolation=cv2.INTER_NEAREST) > 0


def query(image, box, threshold):
    x, y, w, h = box
    bright = (image[y:y+h, x:x+w].max(2) > threshold).astype('uint8')
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    if n < 2:
        raise ValueError('Empty crop')
    main = labels == np.argmax(stats[1:, 4]) + 1
    return silhouette(cv2.morphologyEx(main.astype('uint8'), cv2.MORPH_CLOSE, np.ones((3, 3), 'uint8')))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('screenshot')
    image = cv2.imread(ap.parse_args().screenshot)
    if image is None or image.shape[:2] != (950, 1236):
        ap.error('Expected the original 5_reconstruction_zoom.jpg from PR 73')
    refs = [[query(image, box, t) for t in THRESHOLDS] for box in CROPS]
    bundle = Path(__file__).resolve().parents[1] / 'pixel_schemes_bundle_v2.json'
    ranked = []
    for item in json.loads(bundle.read_text(encoding='utf8'))['items']:
        mask = np.array([[c in '12' for c in row] for row in item['rows']])
        if min(mask.shape) < 4 or not mask.any():
            continue
        shape = silhouette(mask)
        for flip, a in enumerate((shape, np.fliplr(shape))):
            scores = [np.mean([(a & b).sum() / (a | b).sum() for b in group]) for group in refs]
            ranked.append((item['id'], flip, np.array(scores)))
    print(len(ranked)//2, 'schemes')
    for j, box in enumerate(CROPS):
        order = sorted(ranked, key=lambda r: -r[2][j])
        print(box, [(sid, flip, round(float(scores[j]), 3)) for sid, flip, scores in order[:4]])
        print('control', round(float(max(s[j] for sid, _, s in ranked if sid == 't105_f01')), 3))


if __name__ == '__main__':
    main()
