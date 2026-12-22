import json,numpy as np,base64
from PIL import Image
from cps import wool_synth as ws
from solve import solve,lut,pal,full
from chart import matrix
from scipy.ndimage import gaussian_filter
def rows(a):return [''.join(str(i) for i in line) for line in a]
def fill(q,seq):
 return np.vstack([np.concatenate([lut[i][q] for i in seq[:3]],1),np.roll(np.concatenate([lut[i][q] for i in seq[3:]],1)[::-1],63,1)])
q=solve()
tile=full(q)
assert np.array_equal(tile,fill(q,[0,1,2]*2))
sides=json.load(open('audit.json'));d=json.load(open('demo0.json'))
src=np.frombuffer(base64.b64decode(d['grid']),dtype='uint8').reshape(d['h'],d['w'])
W,H=630,1024
grid=src[np.ix_(((np.arange(H)+.5)/H*d['h']).astype(int),((np.arange(W)+.5)/W*d['w']).astype(int))]
base=len(d['pal']);colors=d['pal']+pal
chart={'id':'QAR-B01','status':'draft','basis':'cm_423a0b4434','credit':'Urek Meniashvili, CC BY-SA 3.0, '+d['url'],'palette':pal,'roles':rows(q),'color_keys':lut.tolist(),'rows':rows(tile),'tiles':[]}
for k,side in enumerate(sides):
 a=np.rot90(grid,k)
 patches=[]
 for window in side['windows']:
  pat=fill(q,window['seq'])
  # Undo the coordinate normalization of compare.py
  p=np.roll(pat,-side['shift'],1)
  if side['mirror']:p=p[:,::-1]
  patches.append(p)
 strip=np.concatenate(patches,axis=1)
 offset=126 if k%2==0 else 128
 Y=round(side['y']/1590*W)
 X=np.arange(112,a.shape[1]-112)
 a[Y:Y+56,X]=base+strip[:,(X-offset)%strip.shape[1]]
 chart['tiles'].append(dict(k=k,y=Y,start=112,end=a.shape[1]-112,origin=offset))
assert (grid>=base).sum()==56*((W-224)+(H-224))*2
json.dump(chart,open('QAR-B01.json','w'),indent=2)
np.savetxt('QAR-B01.csv',tile,fmt='%d',delimiter=',')
Image.fromarray(np.array([ws.hex_to_rgb(c) for c in colors],dtype='uint8')[grid]).save('flat.png')
def pile(m,p,s,name):
 im=ws.render_wool_pile(m,p,px_per_knot=s,abrash_strength=.42,pile_plush=.84,age=.1,seed=24)
 rng=np.random.default_rng(21)
 out=np.empty_like(im)
 for i in range(0,len(im),160):
  cut=im[i:i+160]
  n=rng.normal(0,.05,cut.shape[:2]).astype('f')
  shade=1.065+n+1.3*gaussian_filter(n,(1.1,.3))+.044*np.cos(np.arange(im.shape[1])*.009)
  out[i:i+160]=np.clip(cut*shade[...,None],0,255)
 Image.fromarray(out).save(name,quality=87)
pile(tile,pal,14,'fiber.webp')
pile(grid,colors,4,'carpet.webp')
