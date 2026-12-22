import numpy as np, json
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.spatial import cKDTree
from cps import wool_synth as wool
from scipy.optimize import minimize
a=np.asarray(Image.open('r0.jpg')).astype('f') if __import__('os').path.isfile('r0.jpg') else None
w,h=126,56
pal=['#150f1a','#73121b','#c91619','#ffe3a6','#c6ae8b','#f9ae1d']
rgb=np.array([wool.hex_to_rgb(x) for x in pal])
src=np.array([[13,9,16],[81,16,17],[179,16,16],[228,199,152],[155,136,111],[218,148,30],[113,7,8],[228,214,177],[41,16,22],[167,104,31],[117,93,79],[151,24,19]])
idx=np.array([0,1,2,3,4,5,1,3,0,5,4,2],dtype='uint8')
tr=cKDTree(wool.rgb_to_lab(src))
def classify(arr):
 return idx[tr.query(wool.rgb_to_lab(arr))[1]]
xx,yy=np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h)
def crop(b,params):
 x,y,u,v=params
 co=[y+yy*v,x+xx*u]
 return np.stack([map_coordinates(b[...,i],co,order=1) for i in range(3)],-1)
def model():
 im=gaussian_filter(a[:320],(.8,.8,0))
 params=np.array([[312,133,317,140],[629,133,318,140],[947,133,318,140]])
 temp=crop(im,params[1]);tiles=[]
 for i,p in enumerate(params):
  cost=lambda t: ((crop(im,t)-temp)**2).mean()
  p=minimize(cost,p,method='Powell',bounds=[(v-6,v+6) for v in p]).x
  print(p);tiles.append(crop(im,p))
 tile=np.median(tiles,axis=0)
 pattern=classify(tile)
 return pattern,tile
if __name__=='__main__':
 pattern,tile=model()
 for name,arr in [('pattern',rgb[pattern]),('mean',tile)]:
  Image.fromarray(arr.astype('uint8')).resize((w*7,h*7),0).save(name+'.png')
 np.save('pattern.npy',pattern)
