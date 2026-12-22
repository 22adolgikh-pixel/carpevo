import json,numpy as np,csv
D=json.load(open('QAR-B01.json'))
m=np.array([[int(v) for v in row] for row in D['rows']])
ref=(m==1)|(m==2)
def dice(p,q):
 return 2*(p&q).sum()/(p.sum()+q.sum())
with open('registration.csv','w') as f:
 w=csv.writer(f);w.writerow(['side','window','dx','dy','fixed','local'])
 for k,S in enumerate(json.load(open('audit.json'))):
  scores=[]
  for i,r in enumerate(S['windows']):
   a=np.load(f'obs{k}_{i}.npy')
   red=(a[:,:,0]-a[:,:,1]>48)&(a[:,:,1]<84)
   train=np.s_[4:28,5:-5];test=np.s_[28:52,5:-5]
   _,dx,dy=max((dice(np.roll(red,(dy,dx),(0,1))[train],ref[train]),dx,dy) for dx in range(-5,6) for dy in range(-4,5))
   scores.append([dice(red[test],ref[test]),dice(np.roll(red,(dy,dx),(0,1))[test],ref[test])])
   w.writerow([k,i+1,dx,dy,*scores[-1]])
  print(k,np.mean(scores[1:],axis=0))
