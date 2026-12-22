import numpy as np,json,csv
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
bank=json.load(open('bank.json'))
a=np.asarray(Image.open('r0.jpg')).astype('f')
H=40;P=30
def window(x,y,w,h):
 yy,xx=np.mgrid[:H,:P];return [y+(yy+.5)*h/H,x+(xx+.5)*w/P]
red=gaussian_filter(np.clip((a[:,:,0]-a[:,:,1]-42)/66,0,1),1.4)
target=np.mean([map_coordinates(red,window(x,133,105.3,141),order=1) for x in [218,323,427,532,637,742,847,952,1059,1165,1271]],axis=0)
target-=target.mean();target/=target.std()
def search(m):
 b=np.array([[int(i) if i!='.' else 0 for i in r] for r in m['rows']])
 best=(-1,)
 for k in [0,1]:
  z=np.rot90(b,k);h,w=z.shape
  if w/h<.49 or w/h>999:continue
  for trim in [0,.10]:
   for stretch in [.82,1.,1.2]:
    W=min(480,max(20,round(H*w/h/(1-2*trim)*stretch)))
    tile=z[np.ix_(np.floor((trim+(np.arange(H)+.5)/H*(1-2*trim))*h).astype(int),np.floor((np.arange(W)+.5)*w/W).astype(int))]
    # Fold over the observed geometric period. All source cells retain their class.
    chans=np.array([tile==i for i in np.unique(tile)],dtype='f')
    if len(chans)<2:continue
    chan=chans-chans.mean((1,2),keepdims=True)
    sig=chan.std((1,2),keepdims=True)
    buf=np.pad(chan/sig,((0,0),(0,0),(0,-W%P))).reshape(len(chan),H,-1,P).sum(2)
    for flip in [0,1]:
     u=buf[:,::-1] if flip else buf
     for mirror in [0,1]:
      v=u[:,:,::-1] if mirror else u
      dot=np.fft.irfft((np.fft.rfft(v).conj()*ft).sum(1),n=P)/(H*W)
      score=np.abs(dot).max();ch,phase=np.unravel_index(np.abs(dot).argmax(),dot.shape)
      if score>best[0]:best=(float(score),k*90,flip,mirror,trim,stretch,int(np.unique(tile)[ch]),int(phase),int(np.sign(dot[ch,phase])))
 return best
ft=np.fft.rfft(target)
if __name__=='__main__':
 scores=sorted([(search(m),m['id']) for m in bank],reverse=True)
 with open('ranking.csv','w') as f:
  w=csv.writer(f);w.writerow(['id','score','rotation_ccw','vertical_flip','horizontal_flip','margin','width_scale','layer','phase','polarity'])
  for r,i in scores:w.writerow([i,*r])
 print(len(scores),sum(r[0]<0 for r,i in scores),[(i,round(r[0],3)) for r,i in scores[:15]])
