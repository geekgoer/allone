"""Replay forced retimes and isolated turn updates against pinned historical DPU use."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import ceil, floor
from pathlib import Path

from .audit_local_snapshot import evidence_windows, ready_at
from .audit_retime_preparation import audit
from .critical_update_screen import WINDOWS, load, rows, stage


def us(ms):
    return round(ms * 1000)


@dataclass(frozen=True)
class Use:
    start: int
    end: int
    key: tuple


class BookedDevice:
    def __init__(self, log):
        self.uses = sorted((
            Use(round(row['calendar_finished']['board_start_ms'] * 1000),
                round(row['calendar_finished']['board_done_ms'] * 1000), key)
            for key, row in log.items() if 'board_done_ms' in row['calendar_finished']
        ), key=lambda use: use.start)
        if any(a.end > b.start for a, b in zip(self.uses, self.uses[1:])):
            raise ValueError('Recorded DPU intervals overlap')
        self.starts = [use.start for use in self.uses]

    def overlap(self, start, end, ignore):
        first = max(0, bisect_left(self.starts, start) - 1)
        last = bisect_left(self.starts, end)
        return [use for use in self.uses[first:last] if use.end > start and use.key not in ignore]

    def first_fit(self, start, latest_end, cost, ignore, cursor=0):
        start = max(start, cursor)
        if start + cost > latest_end:
            return None
        for use in self.overlap(start, latest_end, ignore):
            if start + cost <= use.start:
                return start
            start = max(start, use.end)
        return start if start + cost <= latest_end else None


def historical_retimes(trial):
    costs = {(a['target'], a['target_cycle']): a for a in audit(trial)['attempts']}
    counts, events = Counter(), []
    for row in rows(trial):
        trigger = row.get('command_retime_attempt')
        if trigger is None:
            continue
        guard = trigger['guard']
        outcome = guard['status']
        counts[outcome] += 1
        key = row['vehicle'], row['cycle']
        record = dict(vehicle=key[0], cycle=key[1], outcome=outcome,
                      time_us=row['slot_return_us'],
                      nominal_successor_margin_us=row['planned_release_us']
                      + us(row['period_ms']) - row['slot_return_us'])
        if key in costs:
            data = costs[key]
            record.update(first_blocking_vehicle=data['peer'],
                          peer_period_ms=data['window_ms'],
                          peer_post_ms=data['costs_ms']['post_only'],
                          peers_over_period=list(data['fleet_post_over_period']))
        events.append(record)
    events.sort(key=lambda row: row['time_us'])
    return dict(outcomes=counts,
                peer_post_alone_over_period=sum(a['peer_post_ms'] > a['peer_period_ms']
                                               for a in events if 'peer_post_ms' in a),
                first_blockers=Counter(a['first_blocking_vehicle'] for a in events
                                       if 'first_blocking_vehicle' in a),
                original_successor_margin_below_1ms=sum(a['nominal_successor_margin_us'] < 1000 for a in events),
                events=events)


def job_window(log, key, release, start_check, commit, cfg, pre):
    row = log[key]
    v, cycle = key
    previous = log.get((v, cycle - 1))
    successor = log.get((v, cycle + 1))
    if not previous or not successor:
        return 'missing_neighbor_cycle', None
    own_publish = min(row['planned_release_us'], row['actual_publish_us'], release)
    if commit >= own_publish:
        return 'release_lock', None
    # Only consider the observed held version from this vehicle's last job.
    # An in-flight predecessor could change that version before the edited job.
    if previous['slot_return_us'] > start_check:
        return 'predecessor_in_flight', None
    if previous.get('paired_observe_accepted') and 'new_held_version' in previous:
        sample = previous['paired_sample_start_us']
        hold = min(floor(sample + previous['paired_hold_budget_s'] * 1e6),
                   previous['command_return_us'] + us(cfg['maximum_update_ms']))
    elif previous.get('observe_accepted') and 'new_held_version' not in previous and not previous.get('command_may_have_been_sent'):
        sample, hold = previous['sample_start_us'], previous['hold_deadline_us']
    else:
        return 'missing_paired_state', None
    if sample > start_check or commit >= min(hold, sample + us(cfg['fresh_ms'])):
        return 'expired_paired_state', None
    # Same original actuation deadline and same successor. Include re-arm time
    # before the pinned successor; post is outside the shared DPU stage.
    post = us(max(cfg['post_ms'], cfg['command_reserve_ms']))
    finish = min(row['planned_release_us'] + us(row['period_ms']), hold, release + us(cfg['fresh_ms']),
                 successor['planned_release_us'] - us(cfg['rearm_ms']))
    # The next command still has an independent hold check in a real system.
    # Here also enforce the configured maximum gap to its original slot deadline.
    bridge = successor['planned_release_us'] + us(successor['period_ms']) - us(cfg['maximum_update_ms'])
    return None, (max(release + pre, bridge), finish - post)


def turn_candidate(log, device, key, cfg, modes, pre, proposed_at, decision):
    row = log[key]
    old = row['planned_release_us']
    commit = proposed_at + decision
    failures, affected = Counter(), set()
    witnesses = {}
    # Single-interval advances with a pinned following release. These are
    # sensitivity steps for this replay, not the original online period menu.
    for advance in (0, 2000, 4000):
        release = old - advance
        reason, times = job_window(log, key, release, proposed_at, commit, cfg, pre)
        if reason:
            failures[reason] += 1
            continue
        ready, due = times
        for model, cost in modes.items():
            if ready + cost > due:
                failures['own_timing_budget'] += 1
                continue
            start = device.first_fit(ready, due, cost, {key})
            blockers = device.overlap(ready, ready + cost, {key})
            affected.update(use.key for use in blockers)
            if start is not None:
                changed_model = model != cfg['model_id']
                move = ('period_and_model' if changed_model else 'period_only') if advance else (
                    'model_only' if changed_model else 'default_period_model')
                witnesses.setdefault(move, dict(release=release, model=model, start=start, end=start+cost))
                continue
            failures['pinned_dpu'] += 1
            if len(blockers) != 1 or blockers[0].key[0] == key[0]:
                continue
            peer = blockers[0].key
            peer_row = log[peer]
            peer_model = peer_row['model_id']
            if peer_model not in modes:
                continue
            peer_release = peer_row['planned_release_us']
            reason, peer_times = job_window(log, peer, peer_release, proposed_at, commit, cfg, pre)
            if reason:
                failures['peer_' + reason] += 1
                continue
            # A successful pair must fit inside the same local span, bounded
            # by the displaced execution and the target's own timing window.
            lower, upper = min(ready, blockers[0].start), max(due, blockers[0].end)
            bookings = {key: (ready, due, cost), peer: (*peer_times, modes[peer_model])}
            for order in ((key, peer), (peer, key)):
                starts, cursor = {}, lower
                for task in order:
                    a, b, c = bookings[task]
                    booked = device.first_fit(a, min(b, upper), c, {key, peer}, cursor)
                    if booked is None:
                        break
                    starts[task] = booked
                    cursor = booked + c
                if len(starts) == 2:
                    witnesses.setdefault('reordered_pair', dict(release=release, model=model,
                        start=starts[key], end=starts[key]+cost, peer=peer, peer_start=starts[peer],
                        peer_end=starts[peer]+modes[peer_model], order=order))
                    break
    for witness in witnesses.values():
        peer = tuple(witness['peer']) if 'peer' in witness else None
        ignored = {key, peer}
        if device.overlap(witness['start'], witness['end'], ignored) or (
                peer and (device.overlap(witness['peer_start'], witness['peer_end'], ignored) or
                          (witness['start'] < witness['peer_end'] and witness['peer_start'] < witness['end']))):
            raise ValueError('Witness overlaps a pinned DPU interval')
    return dict(witnesses=witnesses, affected=sorted(affected), rejection_checks=failures,
                trigger_before_original_release_us=old-proposed_at,
                commit_margin_to_original_release_us=old-commit)


def turns(trial):
    identity = load(trial / 'execution_identity.json')
    cfg = identity['live_config']
    scene = load(trial / 'prepared_source.json')['original_case']['layouts']
    gates = {v: [g for g in layout['gates'] if g.get('kind') == 'turn'] for v, layout in scene.items()}
    modes = {m['numeric_id']: ceil(m['service_ms'] * 1000) for m in identity['initial_modes']
             if m['numeric_id'] in cfg['candidate_ids']}
    log = {(r['vehicle'], r['cycle']): r for r in rows(trial)}
    device = BookedDevice(log)
    evidence = evidence_windows(log.values(), cfg)
    ledger, events = defaultdict(Counter), []
    for key, r in sorted(log.items(), key=lambda item: item[1]['planned_release_us']):
        ref = identity['reference_start_s'] + (r['planned_release_us'] - identity['origin_us']) / 1e6
        for g in gates[key[0]]:
            for phase, (lower, upper) in WINDOWS.items():
                if not lower <= g['reference_time_s'] - ref <= upper:
                    continue
                status = stage(r)
                at = r['planned_release_us'] - 8000
                previous = log.get((key[0], key[1] - 1))
                paired_at = max(at, previous['slot_return_us']) if previous else at
                original_pre, original_decision = us(cfg['prep_ms']), us(cfg['decision_ms'])
                profiles = {'recorded_1ms': (original_pre, at, 1000),
                            'partial_1ms': (2000, at, 1000),
                            'recorded_original_reserve': (original_pre, at, original_decision),
                            'earlier_original_reserve': (original_pre, at - 10000, original_decision),
                            'paired_event_1ms': (original_pre, paired_at, 1000),
                            'paired_event_partial_1ms': (2000, paired_at, 1000)}
                reports = {}
                for name, (pre, triggered, decision) in profiles.items():
                    result = turn_candidate(log, device, key, cfg, modes, pre, triggered, decision)
                    matching = ready_at(evidence, triggered, decision)
                    result['fleet_evidence_count'] = len(matching)
                    reports[name] = result
                for name, result in reports.items():
                    counter = ledger[f'{phase}:{name}']
                    counter['rows'] += 1
                    counter[status] += 1
                    counter['complete_fleet_evidence'] += result['fleet_evidence_count'] == len(cfg['names'])
                    counter['some_witness'] += bool(result['witnesses'])
                    if result['affected']:
                        counter['earliest_attempt_overlaps_pinned_work'] += 1
                    if result['witnesses']:
                        counter['witness_without_complete_fleet_evidence'] += (
                            result['fleet_evidence_count'] < len(cfg['names']))
                        if status != 'delivered':
                            counter['some_witness_on_historical_miss'] += 1
                    if len(result['witnesses']) == 1 and 'reordered_pair' in result['witnesses']:
                        counter['pair_only_witness'] += 1
                    for action in result['witnesses']:
                        counter[action] += 1
                events.append(dict(vehicle=key[0], cycle=key[1], phase=phase, gate=g['index'],
                                   stage=status, original_release_us=r['planned_release_us'], profiles=reports))
    return dict(counts=ledger, events=events)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--retime-trial', type=Path, required=True)
    p.add_argument('--dispatch-runs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('choose a fresh output')
    paths = sorted(args.dispatch_runs.glob('*/trial/requests.jsonl'))
    if not paths:
        p.error('no original dispatch traces found')
    comparison = {path.parent.parent.name: turns(path.parent) for path in paths}
    aggregate = defaultdict(Counter)
    for trial in comparison.values():
        for name, counts in trial['counts'].items():
            aggregate[name].update(counts)
    result = dict(retime=historical_retimes(args.retime_trial), aggregate=aggregate, runs=comparison)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps(aggregate, indent=2))
