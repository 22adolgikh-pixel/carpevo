"""Measure Studio's JS pitch on the PR 73 screenshot. No private data or network.

Run with python cps/tests/t164_photo_period.py from the repository root.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
PHOTO = ROOT / "eval_out/t160/1_search.jpg"
JS = """
const fs=require('node:fs'), html=fs.readFileSync('cps/index.html','utf8');
const code=html.slice(html.indexOf('function rcPeriod('),html.indexOf('// подсказка по ширине:'));
const measure=Function(code+'\\nreturn rcPeriod')();
const inputs=JSON.parse(fs.readFileSync(0,'utf8'));
console.log(JSON.stringify(inputs.map(([width,height,b64])=>{
  const data=Buffer.from(b64,'base64');
  return measure({width,height,getContext:()=>({getImageData:()=>({data})})});
})));
"""


def main():
    import base64
    image = cv2.imread(sys.argv[1] if len(sys.argv)>1 else str(PHOTO))
    assert image is not None and image.shape[:2] == (950,1600)
    rug = image[114:844,699:1145]
    strips = [
        rug[39:78,90:356], rug[95:635,367:406].transpose(1,0,2),
        rug[653:692,90:356], rug[95:635,40:79].transpose(1,0,2),
        rug[18:33,55:391], rug[80:650,413:428].transpose(1,0,2),
        rug[698:714,55:391], rug[80:650,18:34].transpose(1,0,2),
    ]
    inputs, expected = [], []
    for i, strip in enumerate(strips):
        # Same image at two resolutions, then move a narrower window by ±3 px.
        scale = 1600/730 if i%2 else 978/446
        samples = [(strip,1), (strip,scale)]
        samples.extend((strip[3+j:len(strip)-3+j],1) for j in range(-3,4))
        for sample, zoom in samples:
            rgba = cv2.cvtColor(cv2.resize(sample,None,fx=zoom,fy=zoom),cv2.COLOR_BGR2RGBA)
            inputs.append([rgba.shape[1],rgba.shape[0],base64.b64encode(rgba).decode()])
            expected.append((zoom, 3 if i<4 else 4))
    out = subprocess.check_output(['node','-e',JS], cwd=ROOT, input=json.dumps(inputs).encode())
    results = json.loads(out)
    assert len(results)==len(inputs)
    hits = cycles = 0
    for result,(zoom,steps) in zip(results,expected):
        if result['pitch'] is None:
            continue
        assert abs(result['pitch']/zoom - 88.5/steps)<1, result
        if result['cycle'] and abs(result['cycle']/zoom-88.5)<2:
            cycles += 1
        hits += 1
    print(f'{hits}/{len(inputs)} pitch estimates, {cycles} matching colour cycles')
    assert hits >= 60 and cycles >= 60


if __name__ == '__main__':
    main()
