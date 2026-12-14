"""Create alternate PushT targets without consulting policy actions or outcomes."""
import argparse, csv, hashlib
from pathlib import Path
import numpy as np
import h5py, hdf5plugin
from stable_worldmodel.envs.pusht.env import PushT

def get_pose(env):
    return np.asarray(env._get_obs(),np.float64)

def rollout(env,seed,state,target,actions):
    env.reset(seed=seed)
    env._set_state(state.copy())
    env._set_goal_state(target.copy())
    start=get_pose(env)
    body=np.array([*env.block.velocity,env.block.angular_velocity,env.agent.angular_velocity])
    poses=[start]
    ok=[]
    for u in actions:
        o,_,done,_,_=env.step(u)
        poses.append(o['state'].copy())
        ok.append(done)
    return np.array(poses),body,np.array(ok)

def generate(root,reference,folder,e):
    folder.mkdir(exist_ok=True,parents=True)
    ids=sorted([r for r in csv.DictReader(reference.open()) if r['task']=='pusht' and r['train_seed']=='3072' and int(r['eval_seed'])==e],key=lambda r:int(r['slot']))
    assert len(ids)==100
    dataset=h5py.File(root/'hf/datasets/pusht_expert_train.h5','r')
    env=PushT()
    out=[]
    for i,r in enumerate(ids):
        ep,t=int(r['episode']),int(r['start_step'])
        assert int(r['slot'])==i
        base=int(dataset['ep_offset'][ep])+t
        assert int(dataset['episode_idx'][base+25])==ep
        state=dataset['state'][base]; goal=dataset['state'][base+25]
        expert=dataset['action'][base:base+25]
        seed=1000*e+i
        orig,body,hits=rollout(env,seed,state,goal,expert)
        # Rotate all 25 relative action vectors as a group. Sign order
        # alternates by slot. Select by geometry alone, prior to model calls.
        choice=0
        img=dataset['pixels'][base+25]
        btarget=goal.astype(np.float64)
        bpath=orig
        ctrl=expert
        for mag in [15,30,45,60,90]:
            for sign in ((1,-1) if i%2==0 else (-1,1)):
                deg=mag*sign
                theta=np.deg2rad(deg)
                c,s=np.cos(theta),np.sin(theta)
                u=np.clip(expert@np.array([[c,s],[-s,c]]),-1,1).astype(np.float32)
                q,b,_=rollout(env,seed,state,goal,u)
                assert np.array_equal(q[0],orig[0]) and np.array_equal(body,b)
                if min(np.linalg.norm(q[-1,2:4]-x[2:4]) for x in (goal,q[0])) <= 40:continue
                if (q[:,:4]<0).any() or (q[:,:4]>512).any():continue
                if any(min(sh.bb.left,sh.bb.bottom)<0 or max(sh.bb.right,sh.bb.top)>512 for sh in env.block.shapes):continue
                btarget=q[-1].copy()
                img=env.render().copy()
                # Verify the exact witness in a fresh reset, including native scoring.
                rep,bb,success=rollout(env,seed,state,btarget,u)
                assert np.array_equal(q,rep) and np.array_equal(body,bb) and success[-1]
                assert np.array_equal(img,env.render())
                choice=deg
                bpath=q
                ctrl=u
                break
            if choice:break
        out.append(dict(episode=ep,start=t,angle=choice,init=orig[0],body=body,goal=goal,alt=btarget,
                        expert_hit=hits.any(),witness=bpath,action=ctrl,original_actions=expert,pixels=img))
    env.close();dataset.close()
    d={k:np.stack([r[k] for r in out]) for k in out[0]}
    print(e,'generated',np.count_nonzero(d['angle']),'expert hits',sum(d['expert_hit']),flush=True)
    np.savez_compressed(folder/f'goals_{e}.npz',**d)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ev',type=int,required=True)
    a=p.parse_args()
    generate(a.root,a.reference,a.out,a.ev)
