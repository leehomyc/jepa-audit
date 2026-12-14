"""Compress simulator logs into de-identified, independently rescorable trajectories."""
import numpy as np
import json
import argparse
from pathlib import Path
import hashlib
import gzip
import csv
from check import TASKS,TRAIN,EVAL,read,score,summary,require,HERE

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def pack(raw,out,reference):
    out.mkdir(exist_ok=True,parents=True)
    refs=read(reference)
    write(out/'reference.csv',refs)
    records=[]
    batch=[]
    for t in TASKS:
        dim=5 if t=='pusht' else 2
        for tr in TRAIN:
            for e in EVAL:
                p=[raw/f'{t}_{tr}_{e}_{m}' for m in ['original','swap']]
                ck=[]
                for d in p:
                    f=np.load(d/'trace.npz')
                    log=json.loads((d/f'evaluation_seed{e}/evaluation.txt.json').read_text())
                    meta=json.loads((d/'evaluation.json').read_text())
                    require(meta['checkpoint'].endswith(f'/four_task/seed{tr}/{t}') and meta['task']==t and meta['planner']=='direct','Checkpoint identity')
                    require([log[k] for k in ('seed','eval_budget','num_eval','goal_offset_steps','horizon','receding_horizon','action_block')]==[e,50,100,25,5,5,5],'Settings')
                    require(log['action_history_protocol']['mode']=='expert_continuation' and log['episode_split_manifest'] is None,'Start protocol')
                    z=log['solver_trace']
                    require(z['installed'] and z['get_cost_calls']==z['candidate_sequences']==z['candidate_action_steps']==0,'Planner')
                    require(np.array_equal(log['eval_episodes'],f['episode']) and np.array_equal(log['eval_start_steps'],f['start']),'Start IDs')
                    require(np.array_equal(log['metrics']['episode_successes'],f['native'].any(0)),'Score mismatch')
                    require(f['action'].shape==(50,100,2) and np.isfinite(f['action']).all(),'Invalid actions')
                    shown=(d/'shown.txt').read_text().splitlines()
                    require(len(shown)==2 and len(set(shown))==1,'Inconsistent shown goals')
                    if d==p[0]:
                        require(shown[0]==str(f['target_hash']),'Original image mismatch')
                    else:
                        require(shown[0]!=str(f['target_hash']),'No swap')
                    ck.append((f,shown[0]))
                a,b=ck[0][0],ck[1][0]
                for k in ('image_hash','target_hash','target','episode','start'):
                    require(np.array_equal(a[k],b[k]),'Different '+k)
                if t=='pusht':
                    require(np.array_equal(a['body_start'],b['body_start']),'Block velocity mismatch')
                history=np.load(p[0]/'history.npy')
                require(np.array_equal(history,np.load(p[1]/'history.npy')),'Different initial histories')
                require(np.array_equal(a['state'][0],b['state'][0]),'Start mismatch')
                batch.append(dict(task=t,train_seed=tr,eval_seed=e,starts=str(a['image_hash']),
                         history=hashlib.sha256(history.tobytes()).hexdigest(),
                         velocity=hashlib.sha256(a['body_start'].tobytes()).hexdigest() if t=='pusht' else '',
                         goal_A=ck[0][1],goal_B=ck[1][1]))
                for i in range(100):
                    hits=[np.where(f['native'][:,i])[0] for f in (a,b)]
                    records.append(dict(task=t,train_seed=tr,eval_seed=e,slot=i,
                        episode=int(a['episode'][i]),start_step=int(a['start'][i]),target=a['target'][i,:dim].tolist(),
                        original=a['state'][:,i,:dim].tolist(),swap=b['state'][:,i,:dim].tolist(),
                        native_first=[int(h[0])+1 if len(h) else 0 for h in hits]))
    write(out/'batch_hashes.csv',batch)
    with gzip.GzipFile(str(out/'states.jsonl.gz'),'wb',compresslevel=6,mtime=0) as fp:
        for r in records:
            fp.write((json.dumps(r,separators=(',',':'),allow_nan=False)+'\n').encode())
    rows=score(out)
    write(out/'pairs.csv',rows)
    result=summary(rows)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    names=['pairs.csv','reference.csv','batch_hashes.csv','states.jsonl.gz','summary.json']
    (out/'SHA256SUMS').write_text(''.join(hashlib.sha256((out/n).read_bytes()).hexdigest()+'  '+n+'\n' for n in names))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--reference',type=Path,default=HERE/'reference.csv')
    a=p.parse_args()
    pack(a.raw,a.out,a.reference)
