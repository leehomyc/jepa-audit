"""Run an instrumented copy of the released SADL evaluator, leaving the original tree untouched."""
import argparse, os, pathlib, subprocess, shutil, sys, json, tempfile, time
from pathlib import Path
SHA="45dc31a0c7019231932fe28dce28d49037a8cdda"

def once(a):
    src=a.root/'SADL'
    assert subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()==SHA
    assert not subprocess.check_output(['git','-C',str(src),'diff','HEAD','--','eval','src','evaluate.py'])
    folder=a.out/f'{a.task}_{a.train}_{a.ev}_{a.mode}'
    folder.mkdir(exist_ok=False,parents=True)
    device='cpu' if a.gpu=='cpu' else 'cuda'
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        d=Path(temp)
        for module in ['eval','src','third_party']:
            shutil.copytree(src/module,d/module,ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(src/'evaluate.py',d/'evaluate.py')
        shutil.copy2(Path(__file__).with_name('observer.py'),d/'eval/observer.py')
        def patch(file,before,after):
            p=d/file
            s=p.read_text()
            assert s.count(before)==1,before
            p.write_text(s.replace(before,after))
        k='    world.set_policy(policy)'
        patch('eval/protocol.py',k,k+'\n    import observer\n    observer.install(world, eval_episodes, eval_start_idx)')
        if device=='cpu':
            patch('eval/protocol.py','model = model.to("cuda")','model = model.to("cpu")')
            patch('src/model/config/eval/solver/cem.yaml','device: "cuda"','device: "cpu"')
        k='        prepared["action"] = self.model_history()'
        patch('eval/action_history.py',k,k+'''
        import os
        if self.calls==1:
            np.save(os.path.join(os.environ['AUDIT_PATH'],'history.npy'),prepared["action"])
        if os.environ['AUDIT_MODE']=='swap':
            prepared['goal']=np.roll(prepared['goal'],50,axis=0)
        if os.environ['AUDIT_MODE']=='reachable':
            if self.calls==1:
                with np.load(os.environ['AUDIT_GOALS']) as alt:
                    self._branch_goal=alt['pixels'][:,None].copy()
                    assert self._branch_goal.shape==prepared['goal'].shape
                    assert np.all(np.any((self._branch_goal!=prepared['goal']).reshape(100,-1),axis=1)==(alt['angle']!=0))
            prepared['goal']=self._branch_goal.copy()
        if self.calls in (1,26):
            import hashlib
            with open(os.path.join(os.environ['AUDIT_PATH'],'shown.txt'),'a') as fp:
                print(hashlib.sha256(np.ascontiguousarray(prepared['goal']).tobytes()).hexdigest(),file=fp)
''')
        env=dict(os.environ,AUDIT_PATH=str(folder),AUDIT_TASK=a.task,AUDIT_EV=str(a.ev),AUDIT_MODE=a.mode,HF_HUB_OFFLINE='1',AUDIT_FILM='1' if a.film else '')
        if a.mode=='reachable':
            assert a.task=='pusht' and a.goals is not None
            env['AUDIT_GOALS']=str(a.goals.resolve())
        checkpoint=a.root/'ckpt_json'/'four_task'/f'seed{a.train}'/a.task
        cmd=[sys.executable,'-u',str(d/'evaluate.py'),'--checkpoint',str(checkpoint),'--data-dir',str(a.root/'hf/datasets'),'--task',a.task,'--planner','direct','--seeds',str(a.ev),'--gpu',('' if device=='cpu' else a.gpu),'--output',str(folder/'evaluation.json')]
        with open(folder/'runner.log','w') as f:
            subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        side=json.loads((folder/f'evaluation_seed{a.ev}/evaluation.txt.json').read_text())
        import numpy as np
        with np.load(folder/'trace.npz') as trace:
            assert np.array_equal(trace['native'].any(0),side['metrics']['episode_successes'])
            assert side['num_eval']==100 and side['eval_budget']==50 and side['goal_offset_steps']==25
            assert side['solver_trace']['candidate_sequences']==0 and side['solver_trace']['get_cost_calls']==0
            print(folder.name,trace['native'].any(0).sum(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=lambda x:Path(x).resolve(),required=True)
    p.add_argument('--out',type=lambda x:Path(x).resolve(),required=True)
    p.add_argument('--task',choices=['pusht','tworoom'],required=True)
    p.add_argument('--mode',choices=['original','swap','reachable'],required=True)
    p.add_argument('--train',type=int,required=True)
    p.add_argument('--ev',type=int,required=True)
    p.add_argument('--goals',type=Path)
    p.add_argument('--film',action='store_true')
    p.add_argument('--gpu',default='cpu')
    once(p.parse_args())
