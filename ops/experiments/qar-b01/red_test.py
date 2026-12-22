"""Reproduce on the previous QAR-B01 study folder, without rendering."""
import numpy as np
import json
from cps.wool_synth import rgb_to_lab
d=json.load(open('QAR-B01.json'))
grid=np.array([[int(x) for x in line] for line in d['rows']])
mask=(grid==1)|(grid==2)
top=np.load('top.npy')
for count in (1,2):
    estimate=np.zeros_like(top)
    for area in ([mask] if count==1 else [grid==1,grid==2]):
        estimate[area]=np.median(top[area],axis=0)
    e=[]
    for j in range(1,6):
        sample=np.load(f'obs1_{j}.npy')
        e.append(float(np.linalg.norm(rgb_to_lab(estimate[mask])-rgb_to_lab(sample[mask]),axis=-1).mean()))
    print(count, np.round(e,2), round(float(np.mean(e)),2))
