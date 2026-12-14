from check_reachable import results, summary, TRAINS, EVAL, check
from pathlib import Path
import numpy as np
import gzip,hashlib,json,csv,argparse


def gather(base, goals, tests, original, dst):
    dst.mkdir(exist_ok=True,parents=True)
    records=[]
    for e in EVAL:
        with np.load(goals/f'goals_{e}.npz') as d:
            mask=d['angle']!=0
            visible=hashlib.sha256(np.ascontiguousarray(d['pixels'][:,None]).tobytes()).hexdigest()
            paths={}
            native={}
            for tr in TRAINS:
                src=tests/f'pusht_{tr}_{e}_reachable'
                ref=original/f'pusht_{tr}_{e}_original'
                q=np.load(src/'trace.npz')
                a=np.load(ref/'trace.npz')
                meta=json.loads((src/'evaluation.json').read_text())
                check(meta['checkpoint'].endswith(f'/four_task/seed{tr}/pusht') and meta['planner']=='direct','checkpoint')
                check(np.array_equal(np.load(src/'history.npy'),np.load(ref/'history.npy')),'History')
                check((src/'shown.txt').read_text().splitlines()==[visible,visible],'Wrong goal image')
                check(str(q['image_hash'])==str(a['image_hash']) and str(q['target_hash'])==str(a['target_hash']),'Images')
                for k in ['episode','start']:
                    check(np.array_equal(q[k],a[k]) and np.array_equal(a[k],d[k]),k)
                for v in (a,q):
                    check(np.array_equal(v['state'][0],d['init']) and np.array_equal(v['body_start'],d['body']),'Initial physics')
                    check(np.array_equal(v['target'],d['goal']),'Old goal mismatch')
                check(np.array_equal(q['state'][:,~mask],a['state'][:,~mask]),'Unmodified slots changed')
                paths[str(tr)]=q['state']
                native[str(tr)]=q['native']
            for i in range(100):
                r=dict(eval_seed=e,slot=i,episode=int(d['episode'][i]),start=int(d['start'][i]),
                    angle=int(d['angle'][i]),expert_hit=bool(d['expert_hit'][i]))
                if mask[i]:
                    check(np.array_equal(d['witness'][i,-1],d['alt'][i]),'Wrong endpoint')
                    r.update(witness=d['witness'][i,:,:5].tolist(),actions=d['action'][i].tolist(),verified=True,
                        trials={t:v[:,i,:5].tolist() for t,v in paths.items()},
                        native_A={t:int(v[:,i].argmax())+1 if v[:,i].any() else 0 for t,v in native.items()})
                records.append(r)
    with gzip.GzipFile(str(dst/'branches.jsonl.gz'),'wb',mtime=0) as f:
        for r in records:
            f.write((json.dumps(r,separators=(',',':'),allow_nan=False)+'\n').encode())
    rows=results(base,dst)
    with (dst/'pairs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (dst/'summary.json').write_text(json.dumps(summary(rows),indent=2)+'\n')
    (dst/'SHA256SUMS').write_text(''.join(hashlib.sha256((dst/n).read_bytes()).hexdigest()+'  '+n+'\n' for n in ['branches.jsonl.gz','pairs.csv','summary.json']))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for field in ['base','goals','tests','original','dst']:
        p.add_argument('--'+field,required=True,type=Path)
    gather(**vars(p.parse_args()))
