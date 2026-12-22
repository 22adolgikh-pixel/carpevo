"""Score an existing scan without treating unlabeled rugs as negatives."""
import argparse
import json
from pathlib import Path

from cps.tools.cross_rug_pairs import inventory, iou


def evaluate_scan(records):
    source,position = records[0]['source'],records[0]['source_pos']
    src=next(q for q in inventory() if q['rid']==source and q['pos']==position)
    expected={(q['rid'],q['space'],q['group']) for q in inventory()
              if q['rid']!=source and q['group']!=src['group']}
    if (len(records)!=len(expected) or
        {(r['rid'],r['space'],r['group']) for r in records}!=expected or
        any((r['source'],r['source_pos'])!=(source,position) for r in records)):
        raise ValueError('Incomplete or mixed scan')
    gallery=sorted(records,key=lambda r:-r['hits'][0]['score'] if r['hits'] else float('inf'))
    by_group={}
    for r in gallery:
        by_group.setdefault(r['group'],r)
    group_rank={g:i for i,g in enumerate(by_group,1)}
    known=[]
    for q in inventory():
        if q['scheme']!=src['scheme'] or q['group']==src['group']:
            continue
        r=next(t for t in gallery if (t['rid'],t['space'])==(q['rid'],q['space']))
        local=next((i for i,h in enumerate(r['hits'],1) if iou(h['box'],q['box'])>=.5),None)
        known.append(dict(rid=q['rid'],pos=q['pos'],group_rank=group_rank[q['group']],
                          local_rank=local))
    top=[dict(rid=r['rid'],space=r['space'],**r['hits'][0])
         for r in list(by_group.values())[:20] if r['hits']]
    return dict(source=src,files=len(records),groups=len(by_group),known=known,review=top)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('results',type=Path)
    args=ap.parse_args()
    rows=[json.loads(line) for line in args.results.read_text().splitlines()]
    print(json.dumps(evaluate_scan(rows),ensure_ascii=False,indent=2))
