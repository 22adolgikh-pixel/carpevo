from reconstruct import *
import base64
def repeat(strip,period):
 # Reconstruct a common repeat from aligned strips. Reserve exceptional details and corner joins.
 a=strip.copy();n=len(a)//period
 stack=a[:n*period].reshape(n,period,-1)
 mode=np.argmax(np.stack([(stack==v).sum(0) for v in range(len(pal))]),0)
 confidence=(stack==mode).mean(0)
 for part in stack:
  sel=(confidence>.57)
  part[sel]=mode[sel]
 strip[:n*period]=stack.reshape(n*period,-1)
def plot(a,x,y,points,color):
 from matplotlib.path import Path as Poly
 xx,yy=np.meshgrid(np.arange(a.shape[1]),np.arange(a.shape[0]))
 pts=np.array(points);a[Poly(pts).contains_points(np.c_[xx.ravel()-x,yy.ravel()-y]).reshape(a.shape)]=color
def handmade():
 # Chart for the elongated hooked variant with a forked lower bar.
 a=np.zeros((49,118),dtype=np.uint8)
 for poly,col in [
 ([(0,12),(13,1),(22,1),(28,6),(28,20),(108,20),(114,25),(114,32),(109,36),(28,36),(28,40),(57,40),(60,37),(76,37),(79,40),(113,40),(113,46),(79,46),(76,49),(60,49),(57,46),(19,46),(15,41),(15,33),(8,33),(8,23),(15,23),(15,12)],8),
 ([(8,9),(15,4),(21,4),(24,7),(24,24),(107,24),(111,27),(111,31),(107,33),(25,33),(22,37),(20,40),(19,33),(13,29),(19,23),(19,9)],4),
 ([(27,27),(99,27),(99,30),(26,30)],7),
 ([(60,41),(75,41),(75,45),(60,45)],3)]:
  plot(a,0,0,poly,col)
 return a
def cells(a):
 return [''.join('0123456789abcdefghijklmnopqrstuv'[x] if x else '.' for x in row) for row in a]
def assemble(n):
 d=json.load(open(f'grid{n}.json'));w,h=d['w'],d['h']
 data=np.load(f'grid{n}.npz');a=data['chart'];area=data['layer'];base=data['base']
 if n:
  for sl in [a[113:-113,53:113],a[113:-113,-113:-53]]:repeat(sl,134)
  for sl in [a[52:109,113:-113].T,a[-109:-52,113:-113].T]:repeat(sl,142)
 else:
  for sl in [a[99:-99,53:98],a[99:-99,-98:-53]]:repeat(sl,112)
  for sl in [a[50:98,98:-98].T,a[-98:-50,98:-98].T]:repeat(sl,114)
  for m in d['marks']:
   no=m['no']
   if no in (60,61,62,63):
    y={63:126,60:442,61:753,62:599}[no];x=222
    b=handmade()
    if no in (60,62):b=b[:,::-1].copy();b[b==8]=3;b[b==4]=7
    m.update(cells=cells(b),fit=[x,y,120,53],custom=True)
    b=resize(b,120,53);mask=b>0
    a[y:y+53,x:x+120][mask]=b[mask];area[y:y+53,x:x+120][mask]=d['marks'].index(m)+1
   if no in (64,65,66,67):
    x,y,bw,bh=m['box'];m.update(cells=cells(base[y:y+bh,x:x+bw]),variant=True)
  for no,cy in [(2,230),(5,386),(3,543),(4,701)]:
   y,x=np.mgrid[-33:34,-33:34]
   sl=a[cy-33:cy+34,250:317]
   for v in np.arange(8)*np.pi/4:
    radius=np.hypot(x-22*np.cos(v),y-22*np.sin(v))
    sl[radius<3.2]=0;sl[radius<2]=8
   sl[np.maximum(abs(x),abs(y))<=5]=0;sl[np.maximum(abs(x),abs(y))<=3]=8;sl[np.maximum(abs(x),abs(y))<=1]=5
   for m in d['marks']:
    if m['no']==no:
     x0,y0,bw,bh=m['fit'];m['cells']=cells(resize(a[y0:y0+bh,x0:x0+bw],75,65))
 # Store the palettes and grid without any reprographic source images.
 d['coverage']=round(float((area>0).mean()*100),1)
 d['used']=int(np.unique(area[area>0]).size)
 d['grid']=base64.b64encode(a.tobytes()).decode()
 d['mask']=base64.b64encode(area.tobytes()).decode()
 json.dump(d,open(f'demo{n}.json','w'))
 np.save('final%d.npy'%n,a)
def render(n):
 a=np.load('final%d.npy'%n)
 S=5;out=np.empty((a.shape[0]*S,a.shape[1]*S,3),dtype='uint8')
 # One continuous pile field to avoid tile seams.
 q=ws.render_wool_pile(a,pal,px_per_knot=S,abrash_strength=.53,pile_plush=.82,age=.12,seed=812+n)
 rng=np.random.default_rng(332+n)
 for y in range(0,len(out),220):
  b=q[y:y+220].astype('f')
  Y,X=np.mgrid[y:y+len(b),:b.shape[1]].astype('f')
  s=1.085+.055*np.cos(4.6*X/b.shape[1]+.8*Y/len(q))+.045*np.sin(.015*X+.0003*Y)+.022*np.sin(.028*Y)
  noise=rng.normal(size=s.shape).astype('f')
  s+=.045*noise+.065*nd.gaussian_filter(noise,(1.25,.34))
  out[y:y+len(b)]=np.clip(b*s[:,:,None],0,255)
 Image.fromarray(out).save(f'pile{n}.webp',quality=89,method=4)
if __name__=='__main__':
 for n in (0,1):assemble(n)
 for n in (0,1):render(n)
