import numpy as np, json, pathlib,csv
from collections import Counter
import sys
root=pathlib.Path(sys.argv[1])
data=[]
for a in sorted(root.glob('*original')):
 t,tr,e,_=a.name.split('_')
 f,g=[np.load(x/'trace.npz') for x in (a,a.with_name(a.name.replace('original','swap')))]
 assert np.array_equal(f['episode'],g['episode']) and np.array_equal(f['start'],g['start']) and str(f['image_hash'])==str(g['image_hash'])
 assert np.array_equal(np.load(a/'history.npy'),np.load(a.with_name(a.name.replace('original','swap'))/'history.npy'))
 delta=abs(f['state'][0]-g['state'][0])
 assert not (delta[:,:2]>0).any()
 for i,v in enumerate(delta):
  r=dict(task=t,train_seed=tr,eval_seed=e,slot=i,block_distance=float(np.linalg.norm(v[2:4])) if t=='pusht' else 0,angle_delta=float(v[4]) if t=='pusht' else 0)
  data.append(r)
print(len(data),Counter(r['task'] for r in data if r['block_distance']>0 or r['angle_delta']>0),max(r['block_distance'] for r in data),max(r['angle_delta'] for r in data))
with open(sys.argv[2],'x') as f:
 w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
