"""Check all exported alternative action sequences against the simulator on the recorded starts."""
import argparse, json, gzip
from pathlib import Path
import h5py, hdf5plugin, numpy as np
from stable_worldmodel.envs.pusht.env import PushT

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True, help='Prepared Direct workspace')
p.add_argument('--records', type=Path, default=Path(__file__).with_name('branches.jsonl.gz'))
a = p.parse_args()
env = PushT()
hits = 0
seen = set()
with h5py.File(a.root / 'hf/datasets/pusht_expert_train.h5') as h, gzip.open(a.records,'rt') as f:
    for line in f:
        r = json.loads(line)
        key = (r['eval_seed'],r['slot'])
        if key in seen:
            raise ValueError('Duplicate starting slot')
        seen.add(key)
        if not r['angle']:
            continue
        index = int(h['ep_offset'][r['episode']]) + r['start']
        env.reset(seed=1000*r['eval_seed']+r['slot'])
        env._set_state(h['state'][index])
        env._set_goal_state(np.array(r['witness'][-1]+[0.,0.]))
        path = [env._get_obs()[:5]]
        if len(r['actions']) != 25:
            raise ValueError(key)
        for u in r['actions']:
            action = np.array(u, dtype=np.float32)
            if not env.action_space.contains(action):
                raise ValueError('Invalid action')
            obs,_,ok,_,_ = env.step(action)
            path.append(obs['state'][:5])
        if not ok or not np.allclose(path, r['witness'], rtol=0, atol=1e-7):
            raise ValueError(f'Simulator path mismatch for {key}')
        hits += 1
env.close()
if len(seen)!=300 or hits!=230:
    raise ValueError('Coverage changed')
print('Replayed',hits,'alternate targets in 25 steps each, all accepted by the native success function.')
