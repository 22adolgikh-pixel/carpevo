from PIL import Image
import numpy as np,json
from scipy import ndimage as nd,optimize as opt
def grid(i,w,h):
 a=np.asarray(Image.open('r%d.jpg'%i)).astype('f')
 return nd.map_coordinates(a.mean(axis=2),np.mgrid[0:a.shape[0]-1:h*1j,0:a.shape[1]-1:w*1j],order=1)
def norm(x):
 v=nd.gaussian_filter(x,1.25)
 return (v-v.mean())/v.std()
ref=norm(grid(1,440,296))
Y,X=np.mgrid[0:296,0:440].astype('f'); best=1e10
for k in [1,3]:
 other=norm(np.rot90(grid(2,296,440),k))
 def score(p):
  x,y,s,t,u,v=p
  return ((ref-nd.map_coordinates(other,[(Y-148)*t+148+y+v*(X-220),(X-220)*s+220+x+u*(Y-148)],order=1,mode='nearest'))**2).mean()
 r=opt.minimize(score,[0,0,1,1,0,0],method='Powell',options={'maxiter':10})
 print(k,r.x,r.fun)
 if r.fun<best:best=r.fun;json.dump([k,*r.x],open('transform.json','w'))
