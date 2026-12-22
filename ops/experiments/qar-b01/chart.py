import numpy as np
from matplotlib.path import Path
def matrix():
 # symbolic indices 0 shadow, 1 wine, 2 red, 3 ivory, 4 triangle, 5 inner hook, 6 eye, 7 eye edge
 y,x=np.mgrid[:28,:42]
 a=np.full_like(x,1)
 def put(k,low,high,cond=True):a[(x>=low)&(x<=high)&cond]=k
 put(2,2,9-y,y<10)
 put(5,0,0,y<12)
 put(4,11-y,13-y,y<12)
 put(4,12,40,y<=2)
 put(4,18+y,40,y<24)
 put(2,15-y,15,(y>=5)&(y<=10))
 put(2,15+y-11,16+y-11,(y>10)&(y<=17))
 put(2,21-(y-17),22-(y-17),(y>=17)&(y<=23))
 put(2,14+y,15+y,(y>3)&(y<18))
 put(3,15+y-9,18+y-9,(y>=9)&(y<18)&(x>=17))
 put(3,17,17+y-7,(y>=7)&(y<10))
 put(3,24-(y-18),27-(y-18),(y>=18)&(x>=17))
 put(2,30-(y-18),31-(y-18),y>=18)
 put(5,0,14+y-12,(y>=12)&(y<=14))
 put(5,14,19-abs(18-y),(y>=15)&(y<=22))
 put(5,9+y-20,17-(y-20),(y>=20)&(y<=24))
 put(2,2,11,(y>=16)&(y<=18))
 put(2,2+y-19,5+y-19,(y>=19))
 put(5,0,0,y==19)
 put(5,y-21,y-19,y>=20)
 put(2,0,y-25,y>=25)
 put(0,37-(y-18),39-(y-18),y>=18)
 put(4,34-(y-18),35-(y-18),y>=18)
 put(2,41-(y-18),40-abs(y-22),y>=20)
 put(3,38,38+y-24,(y>=24)&(x>=38+y-26))
 put(2,14+y-24,16+y-24,(y>=24)&(y<26))
 put(2,32,41,(y==27)&(x<35))
 put(1,36,41,(y>=23)&(x>=38-abs(y-26)))
 put(3,38+(y-24),39+(y-24),y>=24)
 put(1,41,41,(y>=11)&(y<23))
 a[abs(x-35)+abs(y-8)<=5]=7;a[abs(x-35)+abs(y-8)<=3]=6
 return a
def full(a):
 upper=np.concatenate([np.array([0,1,2,3,A,B,E,R])[a] for A,B,E,R in [(4,5,0,3),(0,4,5,4),(5,0,0,3)]],axis=1)
 return np.vstack((upper,np.roll(upper[::-1],63,axis=1)))
if __name__=='__main__':
 from derive import rgb,Image
 m=full(matrix())
 Image.fromarray(rgb[m].astype('uint8')).resize((1008,448),0).save('preview.png')
