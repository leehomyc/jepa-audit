"""Replay first-hit scores for the PushT reachable-target control. Python 3.10+, no dependencies."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HOME = Path(__file__).resolve().parent
TRAINS = (3072, 3073, 3074)
EVAL = (0, 1, 42)


def check(test, message):
    if not test:
        raise ValueError(message)


def paths(path):
    with gzip.open(path, 'rt') as f:
        for line in f:
            yield json.loads(line)


def block(x, y):
    return math.dist(x[2:4], y[2:4])


def hit(x, y, block_only=False):
    angle = abs(x[4] - y[4])
    return (block(x,y) if block_only else math.dist(x[:4],y[:4])) < 20 and min(angle, 2*math.pi-angle) < math.pi/9


def first(trajectory, target, block_only=False):
    return next((i for i, x in enumerate(trajectory[1:],1) if hit(x,target,block_only)), 0)


def results(original, folder):
    base = {(r['train_seed'],r['eval_seed'],r['slot']): r for r in paths(original) if r['task']=='pusht'}
    check(len(base)==900, 'Original coverage')
    seen=set()
    controls = []
    out = []
    for r in paths(folder/'branches.jsonl.gz'):
        e,i = r['eval_seed'],r['slot']
        check(e in EVAL and 0<=i<100 and (e,i) not in seen, 'Slot ID')
        seen.add((e,i))
        if r['angle']==0:
            check('trials' not in r,'Unused slot included')
            continue
        check(abs(r['angle']) in (15,30,45,60,90),'Rotation')
        c = r['witness']
        B = c[-1]
        check(len(c)==26 and len(r['actions'])==25 and all(len(u)==2 and max(map(abs,u))<=1 for u in r['actions']), 'Constructed path')
        check(all(len(x)==5 and all(math.isfinite(k) for k in x) for x in c), 'Witness states')
        check(first(c,B)>0 and hit(c[-1],B) and r['verified'],'Missing witness')
        for tr in TRAINS:
            b = base[tr,e,i]
            check((b['episode'],b['start_step'])==(r['episode'],r['start']),'ID mismatch')
            A = b['target']
            path_a = b['original']
            path_b = r['trials'][str(tr)]
            check(path_a[0]==path_b[0]==c[0] and len(path_b)==51,'Mismatched physical starts')
            check(all(len(x)==5 and all(map(math.isfinite,x)) for x in path_b),'Trial states')
            check(min(block(B,A),block(B,c[0]))>40, 'Insufficient separation')
            check(first(path_b,A)==r['native_A'][str(tr)], 'Native scorer mismatch')
            out.append(dict(train_seed=tr,eval_seed=e,slot=i,episode=b['episode'],start_step=b['start_step'],
                rotation=r['angle'],original_replay=int(r['expert_hit']),A_move=round(block(A,c[0]),5),
                B_move=round(block(B,c[0]),5),matched_move=int(block(A,c[0])>40 and r['expert_hit']),
                AA=first(path_a,A),AB=first(path_a,B),BA=first(path_b,A),BB=first(path_b,B),
                block_AB=first(path_a,B,True),block_BB=first(path_b,B,True),
                BB_at50=int(hit(path_b[-1],B)),AB_at50=int(hit(path_a[-1],B))))
    check(len(seen)==300,'Incomplete screening')
    return out


def tally(rows):
    hits = {k:sum(x[k]>0 for x in rows) for k in ('AA','AB','BA','BB','block_AB','block_BB','AB_at50','BB_at50')}
    return dict(pairs=len(rows),**hits,
                gained=sum(x['BB']>0 and x['AB']==0 for x in rows),
                lost=sum(x['BB']==0 and x['AB']>0 for x in rows),
                median_A_move=round(median(x['A_move'] for x in rows),2),
                median_B_move=round(median(x['B_move'] for x in rows),2))


def summary(rows):
    return dict(starts_screened=300,starts_used=len(rows)//3,total=tally(rows),
        by_training_seed={str(t):tally([r for r in rows if r['train_seed']==t]) for t in TRAINS},
        both_targets_move_over_40_and_expert_hits_A=tally([r for r in rows if r['matched_move']]),
        original_replays_successful_on_eligible_starts=sum(r['original_replay'] for r in rows if r['train_seed']==3072))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=HOME.parent/'states.jsonl.gz')
    p.add_argument('--dir',type=Path,default=HOME)
    a=p.parse_args()
    for line in (a.dir/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split()
        check(hashlib.sha256((a.dir/name).read_bytes()).hexdigest()==digest,name)
    rows=results(a.base,a.dir)
    with (a.dir/'pairs.csv').open() as f:
        check(list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows],'CSV mismatch')
    s=summary(rows)
    check(s==json.loads((a.dir/'summary.json').read_text()),'Summary mismatch')
    print(s['starts_used'],'distinct starts;',s['total'])
