"""Offline retrieval on the frozen pilot. Requires Pillow and NumPy."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

PILOT = Path(__file__).resolve().parents[1] / 'experiments' / 'Carpevo-pilot.ipynb'


def inventory():
    # Read only literal JSON, do not execute notebook code.
    source = ''.join(json.loads(PILOT.read_text())['cells'][1]['source'])
    return json.JSONDecoder().raw_decode(source.split('pilot=', 1)[1])[0]


def unit(v):
    return v / max(np.linalg.norm(v), 1e-6)


def features(crop):
    a = np.asarray(crop.convert('L').resize((48, 48)), dtype=np.float32)/255
    result = []
    for side in (a, a[:, ::-1]):
        for k in range(4):
            y, x = np.gradient(np.rot90(side, k))
            mag = np.hypot(x, y)
            edge = mag.reshape(12, 4, 12, 4).mean((1, 3)).ravel()
            # Unsigned directions allow light/dark reversal. Local normalization
            # reduces the impact of illumination and border contrast.
            hist = np.stack([np.abs(x), np.abs(y), np.abs(x+y)*.7071,
                             np.abs(x-y)*.7071], axis=-1)
            hist = hist.reshape(6, 8, 6, 8, 4).mean((1, 3))
            hist /= np.linalg.norm(hist, axis=-1, keepdims=True) + .015
            result.append((unit(edge-edge.mean()), unit((hist-hist.mean(axis=(0,1))).ravel())))
    return np.stack([v[0] for v in result]), np.stack([v[1] for v in result])


def load(folder):
    batches = defaultdict(list)
    for q in inventory():
        name = q['space'] + '_' + q['rid'] + '.jpg'
        if Path(name).name != name:
            raise ValueError('unexpected filename')
        batches[name].append(q)
    rows, vectors, missing = [], [], []
    for name, batch in sorted(batches.items()):
        if not (folder/name).exists():
            missing.append(name)
            continue
        with Image.open(folder/name) as im:
            for q in batch:
                x,y,w,h = q['box']
                crop = im.crop((int(x*im.width), int(y*im.height),
                                round((x+w)*im.width), round((y+h)*im.height)))
                if min(crop.size) < 5:
                    continue
                f = features(crop)
                if f[0].any():
                    vectors.append(f)
                    rows.append(q)
    if not rows:
        raise ValueError('Empty image cache')
    return rows, [np.stack(dim) for dim in zip(*vectors)], missing


def scores(f):
    return (f[:,0] @ f.reshape(-1, f.shape[-1]).T).reshape(len(f),len(f),8)


def evaluate(rows, similarity):
    by_class = defaultdict(list)
    errors = []
    for i,q in enumerate(rows):
        best = {}
        for j,c in enumerate(rows):
            if q['rid'] == c['rid'] or q['group'] == c['group']:
                continue
            s = c['scheme']
            best[s] = max(best.get(s, -2), float(similarity[i,j]))
        if q['scheme'] not in best or len(best) < 3:
            continue
        top = sorted(best, key=lambda s: (-best[s],s))[:3]
        by_class[q['scheme']].append([q['scheme']==top[0], q['scheme'] in top])
        if q['scheme'] not in top:
            errors.append([q['rid'], q['pos'], q['scheme'], top])
    if not by_class:
        raise ValueError('No queries with eligible examples on other rugs')
    macro = np.mean([np.mean(v,axis=0) for v in by_class.values()],axis=0)
    hits = np.sum([np.sum(v,axis=0) for v in by_class.values()],axis=0)
    return dict(tested=sum(map(len, by_class.values())), classes=len(by_class),
                hits=hits.tolist(), macro=macro.round(5).tolist(),
                per_class={s:[len(v),*np.sum(v,axis=0).tolist()] for s,v in sorted(by_class.items())},
                misses=errors)


def run(folder):
    rows, (edge, hist), missing = load(folder)
    a,b = scores(edge), scores(hist)
    runs = {'single_orientation':a[:,:,0], 'notebook':a.max(axis=2),
            'directional':b.max(axis=2), 'combined':((a+b)*.5).max(axis=2)}
    return dict(loaded=len(rows), rugs=len(set(x['rid'] for x in rows)),
                groups=len(set(x['group'] for x in rows)), missing=missing,
                runs={name:evaluate(rows,s) for name,s in runs.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    print(json.dumps(run(parser.parse_args().cache), ensure_ascii=False))
