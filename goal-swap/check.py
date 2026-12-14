"""Audit the paired PushT extension with standard Python, or rebuild it from evaluation sidecars."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = (3072, 3073, 3074)
EVAL = (0, 1, 42)
FIELDS = ('train_seed', 'eval_seed', 'slot', 'episode', 'start_step', 'pad',
          'donor_slot', 'donor_episode', 'donor_start_step', 'intact', 'swapped')


def require(test, reason):
    if not test:
        raise ValueError(reason)


def official():
    slots, base, old = {}, {}, {}
    with (HERE.parent / 'results/official/trials.csv').open() as f:
        for r in csv.DictReader(f):
            if r['task'] != 'pusht' or r['training'] != 'four_task':
                continue
            t, e, i = [int(r[k]) for k in FIELDS[:3]]
            state = tuple(int(r[k]) for k in FIELDS[3:6])
            require(slots.setdefault((e, i), state) == state, 'Different starting state')
            target = {'intact': base, 'goal': old}.get(r['condition'])
            if target is not None:
                require((t, e, i) not in target, 'Duplicate original outcome')
                target[t, e, i] = int(r['success'])
    require(len(slots) == 300 and len(base) == 900 and len(old) == 300, 'Missing original data')
    return slots, base, old


def read_sidecar(path, e, slots):
    d = json.loads(path.read_text())
    require((d['seed'], d['num_eval'], d['goal_offset_steps'], d['eval_budget'],
             d['action_block'], d['receding_horizon']) == (e, 100, 25, 50, 5, 5), str(path))
    h, tr = d['action_history_protocol'], d['solver_trace']
    require(h['mode'] == 'expert_continuation' and not h['current_dataset_row_action_used']
            and not h['target_action_visible'] and d['episode_split_manifest'] is None, 'History')
    require(tr['installed'] and tr['get_cost_calls'] == tr['candidate_sequences']
            == tr['candidate_action_steps'] == 0, 'Expected Direct')
    require(len(d['episodes']) == len(d['metrics']['episode_successes']) == 100, 'Missing slots')
    hits = []
    for i, r in enumerate(d['episodes']):
        require(r['env'] == i and (r['episode'], r['start_step'], r['padded_slots']) == slots[e, i],
                'Slot mismatch')
        require((d['eval_episodes'][i], d['eval_start_steps'][i]) == slots[e, i][:2], 'Start mismatch')
        require(r['success'] == d['metrics']['episode_successes'][i], 'Outcome mismatch')
        hits.append(int(r['success']))
    return hits


def rebuild(runs, dest):
    slots, base, old = official()
    rows = []
    for t in TRAIN:
        for e in EVAL:
            prefix = runs / f'{t}_goal_seed{e}'
            if prefix.exists():
                test = read_sidecar(prefix / 'evaluation.txt.json', e, slots)
            else:
                require(t == 3072, f'Missing {prefix}')
                test = [old[t, e, i] for i in range(100)]
            for i, ok in enumerate(test):
                j = (i + 50) % 100
                rows.append((t, e, i, *slots[e, i], j, *slots[e, j][:2], base[t, e, i], ok))
    with dest.open('x', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(FIELDS)
        w.writerows(rows)


def tally(rows):
    p = Counter(rows)
    hit, miss = p[1, 1] + p[1, 0], p[0, 1] + p[1, 1]
    return dict(n=len(rows), intact=hit, swapped=miss, lost=p[1, 0], gained=p[0, 1],
                both=p[1, 1], neither=p[0, 0], drop_pp=round(100*(hit-miss)/len(rows), 2))


def verify(path):
    slots, base, old = official()
    observed, per_start = {}, defaultdict(list)
    with path.open() as f:
        reader = csv.reader(f)
        require(tuple(next(reader)) == FIELDS, 'Unexpected header')
        for row in reader:
            t, e, i, ep, step, pad, j, dep, dstep, a, b = map(int, row)
            k = t, e, i
            require(t in TRAIN and e in EVAL and 0 <= i < 100 and k not in observed, 'Invalid pair')
            require((ep, step, pad) == slots[e, i], 'Start mismatch')
            require(j == (i+50) % 100 and (dep, dstep) == slots[e, j][:2], 'Wrong donor')
            require(a in (0, 1) and b in (0, 1) and base[k] == a, 'Invalid outcome')
            require(k not in old or old[k] == b, 'Previous control changed')
            observed[k] = a, b
            per_start[e, i].append((a, b))
    require(len(observed) == 900 and len({s[:2] for s in slots.values()}) == 300, 'Coverage')
    return dict(overall=tally(list(observed.values())),
                by_training_seed={str(t): tally([v for k, v in observed.items() if k[0] == t])
                                  for t in TRAIN},
                all_three_lost=sum(v.count((1, 0)) == 3 for v in per_start.values()),
                all_three_gained=sum(v.count((0, 1)) == 3 for v in per_start.values()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs', type=Path, help='Directory with TRAIN_goal_seedEVAL/evaluation.txt.json')
    ap.add_argument('--out', type=Path, help='New CSV from --runs')
    args = ap.parse_args()
    if args.runs:
        if not args.out:
            ap.error('Supply --out with --runs')
        rebuild(args.runs, args.out)
        data = verify(args.out)
    else:
        for line in (HERE / 'SHA256SUMS').read_text().splitlines():
            digest, name = line.split()
            require(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
        data = verify(HERE / 'pairs.csv')
        require(data == json.loads((HERE / 'summary.json').read_text()), 'Summary mismatch')
    print(json.dumps(data, indent=2))
