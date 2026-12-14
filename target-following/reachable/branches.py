"""Evaluate the eligible reachable goals with the same model and starts."""
import sys, os, argparse, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--goals',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--workers',type=int,default=2)
args=p.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
def run(row):
    tr,e=row
    print('starting',tr,e,flush=True)
    cmd=[sys.executable,'-u',str(Path(__file__).resolve().parent.parent/'run_dual.py'),'--root',str(args.root),'--out',str(args.out),'--task','pusht','--train',str(tr),'--ev',str(e),'--mode','reachable','--goals',str(args.goals/f'goals_{e}.npz')]
    if tr==3072 and e==0:cmd.append('--film')
    with (args.out/f'log_{tr}_{e}.txt').open('w') as f:
        status=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
    print('complete',tr,e,status,flush=True)
    return status
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    codes=list(pool.map(run,[(tr,e) for e in (0,1,42) for tr in (3072,3073,3074)]))
print('Done, errors',sum(c!=0 for c in codes))
sys.exit(int(any(codes)))
