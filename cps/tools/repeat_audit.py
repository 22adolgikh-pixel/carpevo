"""Run as python -m cps.tools.repeat_audit CARD RECTIFIED. JSONL on stdout."""
import argparse
import json
import sys
import time
import cv2
from cps import repeat_rerank as rr
from cps.repeat_guard import guarded_repeats
from cps.tools.repeat_probe import evaluate, iou


def trace_search(image, card, seeds, loose=False, guard=False):
    seed = seeds[0]
    crops = [m["rect_box"] for m in seeds]
    stages = {}

    def collect(frame, event, arg):
        if event == 'return' and frame.f_code is rr.find_hybrid_repeats.__code__:
            for key in ('cv_cands', 'lat_cands', 'sym_cands', 'merged', 'zone_ok',
                        'scale_ok', 'reranked'):
                stages[key] = [c['box'] for c in frame.f_locals.get(key, [])]

    prev = sys.getprofile()
    start = time.perf_counter()
    try:
        sys.setprofile(collect)
        search = guarded_repeats if guard else rr.find_hybrid_repeats
        result = search(
            image, seed['rect_box'], boxes=crops, exclude=crops,
            ref_ids=[m['id'] for m in seeds], card={'layout': card['layout'], 'marks': [dict(m, box=m['rect_box']) for m in seeds]},
            exemplar_zone=seed['zone'], use_quad=False, limit=40 if loose else 80, loose=loose)
    finally:
        sys.setprofile(prev)
    stages['output'] = [c['box'] for c in result['cands']]
    if 'alternate_joint' in result:
        joint = result['alternate_joint']
        stages['joint'] = [c['box'] for c in joint['cands']]
        result['stats']['joint_count'] = len(joint['cands'])
    return stages, result['stats'], round(time.perf_counter()-start, 3)


def ranks(predictions, targets):
    remaining = dict(targets)
    found = {}
    for rank, p in enumerate(predictions, 1):
        if not remaining:
            break
        key = max(remaining, key=lambda k: iou(p, remaining[k]))
        if iou(p, remaining[key]) >= .5:
            found[key] = rank
            del remaining[key]
    return found


def run(card, image, loose=False, pair=False, guard=False):
    from PIL import Image
    for row in evaluate(card, Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))):
        seed = next(m for m in card['marks'] if m['id'] == row['seed'])
        boxes = {seed['id']: seed['rect_box']}
        for m in card['marks']:
            if m.get('status') == 'confirmed' and m.get('group') == row['group']:
                if all(iou(m['rect_box'], b) < .92 for b in boxes.values()):
                    boxes[m['id']] = m['rect_box']
        boxes.pop(seed['id'])
        assert len(boxes) == row['targets'], 'pixel rounding changed duplicate assignment'
        seeds = [seed]
        if pair:
            if len(boxes) < 2:
                continue
            other = next(reversed(boxes))
            seeds.append(next(m for m in card['marks'] if m['id'] == other))
            boxes.pop(other)
            row = dict(group=row['group'], rug=row['rug'], seed=seed['id'],
                       second=other, targets=len(boxes))
        stages, stats, seconds = trace_search(image, card, seeds, loose, guard)
        by_stage = {k: ranks(v, boxes) for k, v in stages.items()}
        yield dict(row, stats=stats, seconds=seconds, loose=loose, truth=list(boxes), ranks=by_stage)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('card')
    ap.add_argument('photo')
    ap.add_argument('--loose', action='store_true')
    ap.add_argument('--reverse', action='store_true', help='choose last seed per group')
    ap.add_argument('--pair', action='store_true', help='first and last distinct examples')
    ap.add_argument('--guard', action='store_true', help='retry saturated joint search')
    args = ap.parse_args()
    cv2.setNumThreads(1)
    with open(args.card, encoding='utf8') as stream:
        card = json.load(stream)
        if args.reverse:
            card['marks'].reverse()
        for result in run(card, cv2.imread(args.photo), args.loose, args.pair, args.guard):
            print(json.dumps(result), flush=True)
