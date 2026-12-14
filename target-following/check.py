"""Recompute both sets of scores for every 50-step rollout. Standard library only."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import argparse
from collections import defaultdict, Counter

HERE = Path(__file__).resolve().parent
TASKS = ('pusht','tworoom')
TRAIN = (3072,3073,3074)
EVAL = (0,1,42)

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def hit(task, state, target):
    if task == 'tworoom':
        return math.dist(state, target) < 16
    angle=abs(state[4]-target[4])
    return math.dist(state[:4],target[:4]) < 20 and min(angle,2*math.pi-angle) < math.pi/9

def first(task,path,target):
    return next((i for i,s in enumerate(path[1:],1) if hit(task,s,target)),0)

def score(root):
    rows=[]
    digests=read(root/'batch_hashes.csv')
    require(len(digests)==18,'Batch coverage')
    for t in TASKS:
        for e in EVAL:
            rr=[r for r in digests if r['task']==t and int(r['eval_seed'])==e]
            require(len(rr)==3 and sorted(int(r['train_seed']) for r in rr)==list(TRAIN),'Batch seeds')
            for key in ('starts','history','velocity','goal_A','goal_B'):
                values={r[key] for r in rr}
                require(len(values)==1 and len(rr[0][key])==(0 if t=='tworoom' and key=='velocity' else 64),'Batch input '+key)
            require(rr[0]['goal_A']!=rr[0]['goal_B'],'Images did not change')
    random={}
    old={}
    for r in read(root/'reference.csv'):
        key=r['task'],int(r['train_seed']),int(r['eval_seed']),int(r['slot'])
        require(key not in old,'Duplicate reference')
        old[key]=r
        t,tr,e,i=key
        flag=int(r['random_A'])
        require(flag in (0,1) and random.setdefault((t,e,i),flag)==flag,'Random reference')
    require(len(random)==600 and len(old)==1800,'Reference coverage')
    traces={}
    with gzip.open(root/'states.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line)
            k=(r['task'],r['train_seed'],r['eval_seed'],r['slot'])
            require(k in old and k not in traces,'Unknown or duplicate key')
            traces[k]=r
    require(len(traces)==1800,'Trace coverage')
    for t in TASKS:
        dim=5 if t=='pusht' else 2
        for tr in TRAIN:
            for e in EVAL:
                for i in range(100):
                    k=t,tr,e,i
                    r=traces[k]
                    j=(i+50)%100
                    donor=traces[t,tr,e,j]
                    orig=old[k]
                    for field in ('episode','start_step'):
                        require(r[field]==int(orig[field]),'Start ID mismatch')
                    A=r['target']
                    B=donor['target']
                    c=r['original']
                    s=r['swap']
                    require(len(c)==len(s)==51 and c[0]==s[0], 'Invalid length or mismatched start')
                    require(all(len(v)==dim and all(map(math.isfinite,v)) for v in [A,B]+c+s),'State dimension')
                    seed0=traces[t,TRAIN[0],e,i]
                    require(A==seed0['target'] and c[0]==seed0['original'][0],'Mismatched checkpoints')
                    ca,cb,sa,sb=[first(t,p,g) for p in (c,s) for g in (A,B)]
                    require([ca,sa]==r['native_first'],'Disagreement with simulator termination')
                    rows.append(dict(task=t,train_seed=tr,eval_seed=e,slot=i,episode=r['episode'],
                        start_step=r['start_step'],donor_slot=j,donor_episode=donor['episode'],
                        donor_step=donor['start_step'],at_A=int(hit(t,c[0],A)),at_B=int(hit(t,c[0],B)),
                        AA=ca,AB=cb,BA=sa,BB=sb,
                        AB_at50=int(hit(t,c[-1],B)),BB_at50=int(hit(t,s[-1],B)),random_A=random[t,e,i],archive_AA=int(orig['archive_AA']),
                        archive_BA=orig['archive_BA']))
    return rows

def aggregate(rows):
    def count(test):
        return sum(int(test(r)) for r in rows)
    hits={k:count(lambda r:r[k]>0) for k in ['AA','AB','BA','BB']}
    return dict(n=len(rows),**hits,
        delta_pp=round(100*(hits['BB']-hits['AB'])/len(rows),2),
        new_only=count(lambda r:r['BB'] and not r['AB']),
        lost=count(lambda r:r['AB'] and not r['BB']),
        both_original_and_replacement_when_swapped=count(lambda r:r['BB']>0 and r['BA']>0),
        replacement_by_original_stop=count(lambda r:0<r['BB']<=(r['BA'] or 50)),
        start_at_B=count(lambda r:r['at_B']),
        BB_excluding_initial=count(lambda r:not r['at_B'] and r['BB']>0),
        AB_excluding_initial=count(lambda r:not r['at_B'] and r['AB']>0),
        AB_at50=count(lambda r:r['AB_at50']), BB_at50=count(lambda r:r['BB_at50']),
        gained_at50=count(lambda r:r['BB_at50'] and not r['AB_at50']),
        lost_at50=count(lambda r:r['AB_at50'] and not r['BB_at50']),
        first_plan_BB=count(lambda r:0<r['BB']<=25),
        first_plan_AB=count(lambda r:0<r['AB']<=25),
        reference_AA_mismatches=count(lambda r:int(r['AA']>0)!=r['archive_AA']),
        reference_BA_trials=count(lambda r:r['archive_BA']!=''),
        reference_BA_mismatches=count(lambda r:r['archive_BA']!='' and int(r['BA']>0)!=int(r['archive_BA'])))

def summary(rows):
    out={}
    for t in TASKS:
        group=[r for r in rows if r['task']==t]
        seeds={str(tr):aggregate([r for r in group if r['train_seed']==tr]) for tr in TRAIN}
        shared=defaultdict(list)
        for r in group:
            shared[r['eval_seed'],r['slot']].append(r)
        require(len(shared)==300 and all(len(v)==3 for v in shared.values()),'Incorrect repeats')
        out[t]=dict(total=aggregate(group),by_train_seed=seeds,
           start_slots=len(shared),distinct_starts=len({(r['episode'],r['start_step']) for r in group}),
           random_A=sum(v[0]['random_A'] for v in shared.values()),
           random_n=len(shared),
           BB_gain_all_three=sum(all(r['BB']>0 and r['AB']==0 for r in v) for v in shared.values()),
           BB_loss_all_three=sum(all(r['AB']>0 and r['BB']==0 for r in v) for v in shared.values()))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=HERE)
    a=p.parse_args()
    for row in (a.dir/'SHA256SUMS').read_text().splitlines():
        digest,f=row.split()
        require(hashlib.sha256((a.dir/f).read_bytes()).hexdigest()==digest,f)
    rows=score(a.dir)
    require(read(a.dir/'pairs.csv')==[{k:str(v) for k,v in r.items()} for r in rows],'Pairs disagree')
    out=summary(rows)
    require(json.loads((a.dir/'summary.json').read_text())==out,'Summary disagrees')
    for task in TASKS:
        d=out[task]
        print(task,d['total'],'random',d['random_A'],'/',d['random_n'])
    print('Validated 1,800 matched pairs, 3,600 rollouts and 180,000 post-action states.')
if __name__=='__main__':
    main()
