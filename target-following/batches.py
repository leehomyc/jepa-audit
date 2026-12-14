"""Run all arms locally on spare CPU cores. No model or dataset downloads."""
from pathlib import Path
import concurrent.futures as futures
import os, sys, time, subprocess, argparse
p=argparse.ArgumentParser()
p.add_argument('--root',required=True,type=Path)
p.add_argument('--out',required=True,type=Path)
p.add_argument('--workers',type=int,default=4)
p.add_argument('--tasks',nargs='+',choices=['pusht','tworoom'],default=['pusht','tworoom'])
a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
def run(args):
    t,tr,e,mode=args
    name=f'{t}_{tr}_{e}_{mode}'
    d=a.out/name
    if (d/'evaluation.json').exists() and (d/'trace.npz').exists():
        print('Found',name,flush=True)
        return 0
    cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_dual.py')),'--root',str(a.root),'--out',str(a.out),'--task',t,'--train',str(tr),'--ev',str(e),'--mode',mode]
    if tr==3072 and e==0:cmd+=['--film']
    print(time.asctime(),'Start',name,flush=True)
    with (a.out/(name+'.log')).open('w') as log:
        r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    print(time.asctime(),'Completed',name,r.returncode,flush=True)
    return r.returncode
items=[(t,tr,e,m) for e in (0,1,42) for tr in (3072,3073,3074) for m in ['original','swap'] for t in a.tasks]
with futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
    status=list(pool.map(run,items))
print('DONE',len(items),'failures',sum(s!=0 for s in status),flush=True)
sys.exit(int(any(status)))
