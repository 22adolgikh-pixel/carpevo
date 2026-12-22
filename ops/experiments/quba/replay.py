from finish import *
for n in (0,1):
 d=json.load(open(f'demo{n}.json'))
 a=np.frombuffer(base64.b64decode(d['grid']),dtype=np.uint8).reshape(d['h'],d['w'])
 np.save(f'final{n}.npy',a)
 render(n)
