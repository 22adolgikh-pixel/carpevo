from testborder import metrics
from solve import *
from itertools import product
def field(q):
 upper=np.tile(q,(1,3))
 return np.vstack([upper,np.roll(upper[::-1],63,1)])
def recolor(q,ref):
 # infer only the 4 mutable slots in each half-block, leave the geometry unchanged
 output=np.zeros((56,126),dtype='uint8');seq=[]
 for ix,part in enumerate((ref[:28],np.roll(ref[::-1],63,1)[:28])):
  cells=[]
  for j,t in enumerate(np.split(part,3,1)):
   opts=np.array([rgb[v[q]] for v in lut])
   err=np.abs(opts-t).mean(axis=(1,2,3))
   p=int(err.argmin());cells.append(lut[p][q]);seq.append(p)
  half=np.concatenate(cells,axis=1)
  if ix:output[28:]=np.roll(half[::-1],63,1)
  else:output[:28]=half
 return output,seq
def calc(k,q):
 # hold out the right edge after estimating phase on its leading period
 L=[318,312,318,312][k]
 t=np.rot90(a,k);w0=318
 b=gaussian_filter(t[:310],(.8,.8,0))
 top=full(q)
 refs=[]
 for y in (129,132,135,138,141):
  r=crop(b,[w0,y,L,140])
  for f in (0,1):
   u=r[:,::-1] if f else r
   test=(u[...,0]-u[...,1]>48)&(u[...,1]<84)
   g=(top==1)|(top==2)
   vals=np.fft.irfft((np.fft.rfft(test).conj()*np.fft.rfft(g)).sum(0),n=126)
   for off in np.argsort(vals)[-5:]:
    v=np.roll(u,off,1)
    refs.append((np.abs(v-rgb[top]).mean(),y,f,int(off)))
 _,y,f,off=min(refs)
 print('side',k,'register',y,f,off)
 out=[]
 for i in range(3 if k%2==0 else 6):
  t=crop(b,[w0+L*i,y,L,140]);r=np.roll(t[:,::-1] if f else t,off,1)
  fit,seq=recolor(q,r)
  out.append({'fixed':metrics(top,r),'recolored':metrics(fit,r),'seq':seq})
  print(i,out[-1])
  np.save(f'obs{k}_{i}.npy',r)
 return dict(y=y,mirror=f,shift=off,start=w0,length=L,windows=out)
if __name__=='__main__':
 q=solve();d=[calc(k,q) for k in range(4)]
 json.dump(d,open('audit.json','w'))
