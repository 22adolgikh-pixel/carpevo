from pathlib import Path
import json,base64,numpy as np
def b64(data):return base64.b64encode(data).decode()
s=Path('study.html').read_text()
audit=json.load(open('audit.json'))
obs=[[b64(np.load(f'obs{k}_{j}.npy').clip(0,255).astype('uint8').tobytes()) for j in range(len(side['windows']))] for k,side in enumerate(audit)]
for key,name in [('MODEL_DATA','QAR-B01.json'),('AUDIT_DATA','audit.json')]:
 s=s.replace(key,Path(name).read_text())
import csv
reg=[[] for _ in range(4)]
for r in list(csv.reader(open('registration.csv')))[1:]:reg[int(r[0])].append(list(map(float,r[2:])))
s=s.replace('REG_DATA',json.dumps(reg))
s=s.replace('OBS_DATA',json.dumps(obs))
for p in ['carpet','fiber']:s=s.replace('IMG_'+p.upper(),'data:image/webp;base64,'+b64(Path(p+'.webp').read_bytes()))
Path('Qaraqasli.html').write_text(s)
