"""Compare evidence scopes at the original planner wakes. No future flight is simulated."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path

from .critical_update_screen import load, rows


def evidence_windows(entries, config):
    names = config['names']
    spans = defaultdict(list)
    for row in entries:
        cal = row['calendar_release']
        end = round((cal['release_ms'] + row['period_ms']) * 1000)
        # Count only evidence within the cycle in which it was logged. Availability
        # is rounded late, invalidation early. This is not a reconstruction of CAS.
        if row.get('observe_accepted') and 'feature_ready_us' in row:
            stop = min(end, row['hold_deadline_us'],
                       row['sample_start_us'] + config['fresh_ms'] * 1000)
            if row.get('command_guard_accepted'):
                stop = min(stop, row['command_guard_start_us'])
            spans[row['vehicle']].append((row['feature_ready_us'], stop))
        if row.get('paired_observe_accepted') and 'new_held_version' in row:
            sample = row['paired_sample_start_us']
            stop = min(end, sample + config['fresh_ms'] * 1000,
                       sample + row['paired_hold_budget_s'] * 1e6,
                       row['command_return_us'] + config['maximum_update_ms'] * 1000)
            spans[row['vehicle']].append((row['slot_return_us'], stop))
    windows = {}
    for name in names:
        intervals = sorted((a, b) for a, b in spans[name] if a < b)
        windows[name] = ([a for a, _ in intervals], [b for _, b in intervals])
    return windows


def ready_at(windows, now, reserve_us):
    ready = set()
    for name, (begins, ends) in windows.items():
        i = bisect_right(begins, now) - 1
        if i >= 0 and ends[i] > now + reserve_us:
            ready.add(name)
    return ready


def audit(trial, reserve_us):
    config = load(trial / 'execution_identity.json')['live_config']
    names = config['names']
    windows = evidence_windows(rows(trial), config)
    counts = Counter()
    with (trial / 'plans.jsonl').open(encoding='utf-8') as stream:
        for index, plan in enumerate(map(json.loads, stream)):
            now = plan['start_us']
            ready = ready_at(windows, now, reserve_us)
            # Rotation depends only on wake index. Never choose a pair after seeing availability.
            target = names[index % len(names)]
            peer = names[(index + 1) % len(names)]
            counts['wakes'] += 1
            counts['original_snapshot'] += plan['snapshot'] is not None
            counts['all_fixed_names'] += len(ready) == len(names)
            counts['rotating_target'] += target in ready
            counts['rotating_pair'] += {target, peer} <= ready
            counts['pair_with_original_snapshot_missing'] += (
                {target, peer} <= ready and plan['snapshot'] is None)
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--reserve-us', type=int, default=1000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.reserve_us < 0:
        parser.error('reserve must be nonnegative')
    trials = sorted(args.runs.glob('*/trial/plans.jsonl'))
    if not trials:
        parser.error('no trial logs found')
    by_run = {p.parent.parent.name: audit(p.parent, args.reserve_us) for p in trials}
    total = dict(sum(by_run.values(), Counter()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(dict(reserve_us=args.reserve_us, runs=by_run, total=total), out, indent=2)
    print(json.dumps(total))
