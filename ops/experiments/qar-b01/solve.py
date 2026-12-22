from derive import *
from chart import full,matrix
from scipy.ndimage import convolve
lut=np.array([[0,1,2,3,4,5,0,3],[0,1,2,3,0,4,5,4],[0,1,2,3,5,0,0,3]])
def solve():
 t=np.load('top.npy');obs=np.stack([np.split(r[:28],3,axis=1) for r in (t,np.roll(t[::-1],63,axis=1))])
 # One class per position across all three colour phases and both half-repeats.
 med=np.array([[22,13,20],[94,16,21],[176,22,20],[224,186,131],[164,142,119],[224,155,35]])
 error=np.linalg.norm(obs[...,None,:]-med[lut][None,:,None,None,:,:],axis=-1)
 cost=np.minimum(error,150).mean((0,1))
 ref=matrix()
 cost+=np.where(np.arange(8)==ref[...,None],-9.,0.)
 cost[:,:,:][:,:,6:]+=np.where((ref>=6)[...,None],-16,20)
 q=cost.argmin(2)
 for _ in range(2):
  nb=convolve(np.eye(8)[q],np.array([[1,2,1],[2,0,2],[1,2,1]])[...,None],mode='nearest')
  q=(cost-nb*2.1).argmin(2)
 q[ref>=6]=ref[ref>=6]
 # Restore thin contour strokes erased by voting. All changes are on the role grid.
 for y in range(28):
  if y<3:q[y,20:]=4
  if 3<=y<=11:q[y,12-y:15-y]=4
  if 4<=y<=17:q[y,14+y:16+y]=2
  if y>=18:q[y,48-y:50-y]=2
  if 9<=y<17:q[y,9+y:12+y]=3
  if 18<=y<26:q[y,43-y:46-y]=3
  if 12<=y<=14:q[y,:2+y]=5
  if 15<=y<=19:q[y,14:20-abs(y-18)]=5
  if 18<=y<=27:q[y,54-y:56-y]=4
  if 19<=y<=27:q[y,56-y:58-y]=0
  if y>=23:q[y,38+y-24:40+y-24]=3
  if y>=20:q[y,y-21 if y>=21 else 0:y-18]=5
 q[:12,0]=5
 return q
if __name__=='__main__':
 m=solve();np.save('roles.npy',m);Image.fromarray(rgb[full(m)].astype('uint8')).resize((882,392),0).save('clean.png')
