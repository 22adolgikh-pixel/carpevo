from derive import *
from chart import matrix,full
from scipy.signal import correlate
from scipy.ndimage import gaussian_filter
def register(a,pattern):
 # Register one period at the bottom. Score only subsequent fixed repeats.
 windows=[]
 for y,h in [(2325,142),(2326,140),(2324,144)]:
  for length in [318]:
   z=crop(a,[0,y,length,h]) # only dimensions
   X,Y=np.meshgrid((np.arange(630)+.5)*length/126,np.arange(56))
   samp=np.stack([map_coordinates(a[:,:,c],[y+h*(Y+.5)/56,X],order=1) for c in range(3)],-1)
   for flip in range(4):
    p=pattern[::1-2*(flip//2),::1-2*(flip%2)]
    ref=rgb[p]
    for phase in range(126):
     i=126
     d=((samp[:,i:i+126]-np.roll(ref,phase,1))**2).mean()
     windows.append((d,phase,flip,y,h,length))
 _,phase,f,y,h,length=min(windows)
 print('registration',phase,f,y,h,length)
 return np.roll(np.array([crop(a,[318+318*k,y,length,h]) for k in [0,1,2]]),-phase,axis=2),f,[318,y,length,h,phase]
def metrics(p,ref):
 v=(p==2)|(p==1)
 b=(ref[...,0]-ref[...,1]>48)&(ref[...,1]<84)
 return [round(float(q),4) for q in (2*(b&v).sum()/(b.sum()+v.sum()),(p==classify(ref)).mean(),np.corrcoef(rgb[p].mean(2).ravel(),ref.mean(2).ravel())[0,1])]
if __name__=='__main__':
 p=full(matrix());r,f,where=register(gaussian_filter(a,(.8,.8,0)),p)
 print('actual right',where[0]+3*where[2])
 r=r[:,::1-2*(f//2),::1-2*(f%2)]
 print('test', [metrics(p,ref) for ref in r])
 print('all phase shifts',np.mean([[metrics(np.roll(p,i,axis=1),ref) for ref in r[1:]] for i in range(1,126)],axis=(0,1)))
 print('top',metrics(p,np.load('top.npy')))
 np.save('hold.npy',r)
 json.dump([f,where],open('where.json','w'))
