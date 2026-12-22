import numpy as np,json,sys
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from cps import scheme_fit as sf,wool_synth as ws
from pathlib import Path
schemes={s['id']:s for s in json.load(open('motifs.json'))}
pal=['#171322','#371923','#711e29','#a92627','#d93220','#f2692c','#ecaa3c','#e2b675','#ffe6ab','#fff1cf','#a17a48','#746032','#516132','#327166','#7fa396','#8dc6cd','#2f728e','#154577','#162849','#574243','#ab6251','#959481','#5f241e','#c38e4c']
colors=np.array([ws.hex_to_rgb(c) for c in pal])
tree=cKDTree(ws.rgb_to_lab(colors))
def sample(n,w,h):
 im=np.asarray(Image.open('r%d.jpg'%(2*n))).astype('f')
 yy,xx=np.mgrid[0:h,0:w].astype('f');xx=(xx+.5)/w;yy=(yy+.5)/h
 if n:
  k,x,y,s,t,u,v=json.load(open('transform.json'));im=np.rot90(im,k)
  xx,yy=(xx-.5)*s+.5+x/440+u*(yy-.5)*296/440,(yy-.5)*t+.5+y/296+v*(xx-.5)*440/296
 xy=[yy*(im.shape[0]-1),xx*(im.shape[1]-1)]
 rgb=np.stack([nd.map_coordinates(nd.gaussian_filter(q,.85),xy,order=1,mode='nearest') for q in im.transpose(2,0,1)],-1)
 lab=ws.rgb_to_lab(rgb);lab[...,0]=np.clip(lab[...,0]*1.09-2,0,100);lab[...,1:]*=1.07
 a=tree.query(lab)[1];a[lab[...,0]<14]=0
 return a.astype('uint8'),lab
def resize(a,w,h):
 return a[np.ix_(((np.arange(h)+.5)*len(a)/h).astype(int),((np.arange(w)+.5)*a.shape[1]/w).astype(int))]
def fit(g,lab,box):
 x,y,w,h=box;u,v=min(w,54),min(h,54)
 yy,xx=np.mgrid[0:v,0:u];yy=(yy+.5)/v-.5;xx=(xx+.5)/u-.5
 win=-1;top=None
 for k in range(4):
  for f in [0,1]:
   a=sf._apply_d4(g,k,f);r=resize(a,u,v)
   fg=nd.binary_fill_holes(r>0)
   for sx,sy in [(1,1),(.9,.9),(.8,.8),(1,.8),(.8,1),(1.06,1.06)]:
    X=np.round(x+w*(.5+xx*sx)).astype(int);Y=np.round(y+h*(.5+yy*sy)).astype(int)
    offsets=[(0,0),(-.06,0),(.06,0),(0,.06),(0,-.06)]
    xx1=np.clip(X[None]+np.round(np.array([i for i,j in offsets])[:,None,None]*w).astype(int),0,lab.shape[1]-1)
    yy1=np.clip(Y[None]+np.round(np.array([j for i,j in offsets])[:,None,None]*h).astype(int),0,lab.shape[0]-1)
    L=lab[yy1,xx1,0]
    match=(L>21)&fg
    dice=2*match.sum((1,2))/(fg.sum()+(L>21).sum((1,2))+1)
    diff=L-L.mean((1,2),keepdims=True)
    strength=sum(((diff*(r==i)).sum((1,2)))**2/max(1,(r==i).sum()) for i in range(3))/((diff**2).sum((1,2))+1)
    score=dice*.66+strength*.34-.035*abs(np.log((a.shape[1]/a.shape[0])/(w/h)))-.25*(2-sx-sy)
    j=score.argmax()
    if score[j]>win:
     win=score[j];dx,dy=offsets[j];top=a,k,f,float(dice[j]),[round(x+w*(.5+dx-sx/2)),round(y+h*(.5+dy-sy/2)),round(w*sx),round(h*sy)]
 return top
def colorize(a,ref,sid,n):
 # Estimate local thread colours at the centers of chart cells.
 h,w=a.shape
 z=resize(ref,w,h);mask=nd.binary_fill_holes(a>0)
 thread=z.copy()
 for k in [0,1,2]:
  labels,num=nd.label((a==k)&mask)
  for i,sl in enumerate(nd.find_objects(labels)):
   ok=labels[sl]==i+1;pix=z[sl][ok];pick=np.bincount(pix,minlength=len(pal));pick[0]=0
   if pick.sum() and (pick.max()>=.43*len(pix) or len(pix)<12):
    thread[sl][ok]=pick.argmax()
 if sid=='t113_f01':
  thread[(a==0)&mask]=4;thread[a==1]=8;thread[a==2]=11
  yy,xx=np.mgrid[:h,:w];mid=((yy-h*.5)/h)**2+((xx-w*.5)/w)**2<.052
  thread[(a==1)&mid]=10;thread[(a==2)&mid]=6;thread[(a==0)&mid&mask]=11
  thread[(a==2)&~mid]=4;thread[(a==1)&~mid]=8
  thread[(a==1)&mid]=0;thread[(a==2)&mid]=6
  thread[(a==0)&mid&mask]=10
 if sid=='t106_f01':
  thread[a==1]=8;thread[a==2]=6;thread[(a==0)&mask]=4
 if sid=='t35_f05':
  thread[a==1]=8;thread[a==2]=4
 if sid=='t105_f01':
  thread[a==1]=8;thread[a==2]=4
 if sid=='t40_f03' and not n:
  thread[a==1]=8;thread[a==2]=4;thread[mask&(a==0)]=11
 if n:
  thread[(a==1)&(thread<2)]=7
  if sid=='t36_f04':
   yy,xx=np.mgrid[:h,:w];rad=np.abs(yy/h-.5)+np.abs(xx/w-.5)
   thread[(a==1)]=8;thread[a==2]=3
   thread[(a==0)&mask]=6;thread[(a==0)&mask&(rad<.29)]=4
  if sid=='t40_f03':
   thread[a==1]=8;thread[a==2]=3;thread[(a==0)&mask]=6
  if sid=='t114_f02':
   thread[(a==2)]=15;thread[(a==1)]=10;thread[(a==0)&mask]=3
  if sid=='t60_f04':
   thread[a==2]=12;thread[a==1]=10;thread[(a==0)&mask]=7
  if sid=='t106_f03':
   thread[a==1]=7;thread[(a==2)&(thread<2)]=18
  if sid=='t101_f01':
   thread[a==1]=7;thread[a==2]=3
  thread[(a==2)&(thread<2)]=3
 return thread,mask
def customize(n,no,sid,a,b2,base):
 if not n:
  if sid=='t105_f01':return None
  if sid=='t113_f01':
   a=sf.parse_scheme_matrix(schemes[sid]);b2=[204,{2:162,5:318,3:475,4:633}[no],158,136]
  if sid=='t40_f03':
   x,y,w,h=b2;b2=[x+w//2-11,y+h//2-11,22,22]
  if sid=='t106_f01':
   x,y,w,h=b2;b2=[x+w//2-36,y+h//2-36,72,72]
 else:
  if sid=='t106_f03':
   x,y,w,h=b2;b2=[{1:345,2:345,3:514,140:514}[no],{1:391,2:147,3:391,140:147}[no],77,95]
   a=sf._apply_d4(sf.parse_scheme_matrix(schemes[sid]),1,no in (1,2))
  if sid=='t36_f04':
   b2=[{8:347,9:515}[no],269,74,92]
  if sid=='t114_f02':
   b2=[404,148 if no==6 else 389,124,92]
  if sid=='t60_f04':b2=[594 if no==4 else 261,269,78,93]
  if sid=='t54_f01' and no>=65:return None
  if sid=='t40_f03':
   x,y,w,h=b2;b2=[x+w//2-8,y+h//2-8,16,16]
 return a,b2

def build(n):
 r=json.load(open(f'r{n}.json'));w,h=[(570,932),(936,630)][n]
 base,lab=sample(n,w,h)
 chart=base.copy(); layer=np.zeros_like(base)
 marks=[];fitted=[]
 if n:
  r['marks'].append(dict(status='confirmed',scheme='t106_f03',rect_box=[.548,.23,.086,.169]))
 for i,m in enumerate(r['marks']):
  if m['status']!='confirmed':continue
  sid=m['scheme'];b=[round(k*t) for k,t in zip(m['rect_box'],[w,h,w,h])]
  marks.append(dict(no=i+1,s=sid,box=b))
  if not sid:continue
  a,k,f,dice,b2=fit(sf.parse_scheme_matrix(schemes[sid]),lab,b)
  better=customize(n,i+1,sid,a,b2,base)
  if better is None:
   marks[-1]['variant']=True;continue
  a,b2=better
  if n and i+1==140:marks[-1]['inferred']=True
  x,y,bw,bh=b2
  ref=base[y:y+bh,x:x+bw]
  colored,mask=colorize(a,ref,sid,n)
  marks[-1].update(fit=b2,rot=k*90,flip=f,score=round(dice,3),cells=[''.join('0123456789abcdefghijklmnopqrstuv'[v] if ok else '.' for v,ok in zip(row,rr)) for row,rr in zip(colored,mask)])
  fitted.append((bw*bh,len(marks),b2,resize(colored,bw,bh),resize(mask,bw,bh)))
 for _,index,(x,y,bw,bh),g,mask in sorted(fitted,reverse=True):
  m=marks[index-1]
  crop=chart[y:y+bh,x:x+bw];sub=layer[y:y+bh,x:x+bw]
  if m['score']<.51 or (sub[mask]>0).mean()>.7:
   m['skip']=True;continue
  if m['s'] in ['t106_f01','t35_f05','t113_f01','t36_f04','t60_f04','t114_f02']:
   dilation=nd.binary_dilation(mask,iterations=3);crop[dilation&~mask]=0
  crop[mask]=g[mask];sub[mask]=index
 for sid in sorted(set(m['s'] for m in marks)):
  print(n,sid,[(m['no'],m.get('score'),m.get('rot')) for m in marks if m['s']==sid][:6])
 print('uses',sum('fit' in m and not m.get('skip') for m in marks),'area',np.mean(layer>0),flush=True)
 np.savez_compressed('grid%d.npz'%n,chart=chart,layer=layer,base=base)
 json.dump(dict(w=w,h=h,pal=pal,rid=r['id'],marks=marks,url=json.load(open(f'r{2*n}.json'))['url']),open(f'grid{n}.json','w'))
if __name__=='__main__':
 for n in [0,1]:build(n)
