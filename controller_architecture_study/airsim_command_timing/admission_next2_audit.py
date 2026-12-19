"""Attach admission, successor and first-wave evidence to the shared flight audit."""
from bisect import bisect_right
from collections import Counter, defaultdict

import numpy as np

from .admission_next2_history import MS, batches
from .gate_risk_audit import emit
from .local53_fleet_audit import UNUSED_FREQUENCY, api_intervals


REASON=('accepted','window_bound','cannot_finish','new_base_loss','no_reorder_needed',
        'unsafe_donor','successor_loss','reserved_loss','stale','deadline','no_state',
        'busy_check','budget')
FIELDS=('at_ns','available_ns','compute_ns','lock_ns','tag','kind','version','count','revision',
        'reason','donor','b1','b2','affected','base_debt','witness','slack_ns','b1_due_ns','b2_due_ns',
        'b1_finish_ns','b2_finish_ns','b2_after_b1_miss','lane_mask','edf','initial_donor','commit_ns')


def api_peaks(requests):
    intervals=sorted(x for j in requests for x in api_intervals(j))
    if not intervals:
        return {f'peak_{w}ms_us':0 for w in (53,106,212)}
    # The main audit also proves that actual device intervals never overlap.
    starts=[a for a,_ in intervals]
    prefix=[0]
    for a,b in intervals:
        prefix.append(prefix[-1]+b-a)
    def busy(t):
        i=bisect_right(starts,t)-1
        return prefix[i]+min(t,intervals[i][1])-starts[i] if i>=0 else 0
    return {f'peak_{w}ms_us':max(busy(t+w*MS)-busy(t) for a,b in intervals for t in (a,b-w*MS))//1000
            for w in (53,106,212)}


def evidence(raw,row,cmds,planes,trace,reference_batches=None):
    requests={j['tag']:j for j in raw['requests']}
    commands={int(j['tag']):j for j in cmds}
    grouped=defaultdict(list)
    for j in cmds:
        grouped[j['vehicle']].append(j)
    following={}
    for lane in grouped.values():
        base=[]
        for j in reversed(lane):
            following[int(j['tag'])]=base
            if j['role']=='base': base=[j]+base[:1]
    event_rows=[]
    admitted=set()
    checks={}
    a,b,early,_=batches(raw['requests'])
    if a is None and reference_batches:
        a,b,early,_=reference_batches
    mode=row['arm'][1]
    for values in raw['continuity']['next2']:
        assert len(values)==len(FIELDS)
        e=dict(zip(FIELDS,values))
        tag=e['tag']; kind=e['kind']; j=requests[tag]
        reason=REASON[e['reason']]
        if kind==0:
            assert tag not in checks and j['study_role']=='inserted'
            checks[tag]=reason
            if reason=='accepted':
                assert j['frequency_admitted'] and e['commit_ns']<=j['release_ns']
                admitted.add(tag)
            else:
                assert j['status']=='frequency_not_admitted' and 'input_begin_ns' not in j
            previous=requests.get(e['version'])
            successor=following[tag]
            hold=(previous['adopt_server_ns']-raw['server_origin_ns']-
                (raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])+250*MS
                if previous and previous.get('receipt_ns',10**18)<=e['at_ns'] else None)
            e.update(confirmed_hold_ns=hold,first_base_tag=successor[0]['tag'] if successor else None,
                     last_chance=bool(hold and successor and float(successor[0]['release_ms'])*MS>=hold))
        else:
            assert 'visible_ns' in j and j['visible_ns']<=e['at_ns']
            if kind in (2,3):
                assert tag in admitted
        e.update(id=row['id'],block=row['block'],arm=row['arm'],vehicle=j['vehicle'],reason_name=reason,
                 release_ms=j['release_ms'],target_status=j['status'],target_adopt_ms=commands[tag]['adopt_ms'],
                 target_cutoff_ns=j.get('cutoff_ns'),phase=('before' if e['at_ns']<a else
                     'first_batch' if e['at_ns']<b else 'later') if a is not None else 'fixed',
                 affected_vehicles=';'.join(f'Drone{k+1}' for k in range(60) if e['lane_mask']>>k&1))
        donor=e['donor'] or e['initial_donor']
        if donor:
            d=requests[donor]
            successors=following[donor]
            e.update(donor_vehicle=d['vehicle'],donor_status=d['status'],donor_hold_ns=d.get('hold_limit_ns'))
            if e['donor'] and e['b1']:
                assert e['b1']==int(successors[0]['tag']) and (not e['b2'] or e['b2']==int(successors[1]['tag']))
            for i,p in enumerate(successors,1):
                e.update({f'actual_b{i}_{k}':p[k] for k in ('tag','release_ms','on_time','due_ms','adopt_ms','outcome')})
            for i,p in enumerate([commands[tag],*following[tag]]):
                e.update({f'actual_target{i}_{k}':p[k] for k in ('tag','release_ms','on_time','due_ms','adopt_ms','outcome')})
        event_rows.append(e)
    if mode in ('G','Q'):
        assert set(checks)=={j['tag'] for j in requests.values() if j['study_role']=='inserted'}
    cutoff=[]
    for p in planes:
        lane=grouped[p['vehicle']]
        on_time=[j for j in lane if j['on_time']=='True']
        enabled=[j for j in lane if j['enabled']=='True']
        assert len(enabled)==sum(j['board_status'] not in UNUSED_FREQUENCY for j in lane)
        base=[j for j in lane if j['role']=='base']
        enabled_adopted=0
        missed_run=longest=consecutive=0
        missed_after=missed_base_after=None
        for j in enabled:
            adopt=float(j['adopt_ms']) if j['adopt_ms'] else None
            due=float(j['enabled_due_ms'])
            alt=j['enabled_on_time']=='True'
            enabled_adopted+=alt
            if adopt is not None and j['on_time']=='True':
                assert alt
            if j['role']=='base':
                missed_run=0 if j['on_time']=='True' else missed_run+1
                longest=max(longest,missed_run)
                consecutive+=missed_run==2
            cutoff.append(dict(tag=j['tag'],vehicle=j['vehicle'],frozen_due_ms=j['due_ms'],
                               enabled_due_ms=due,adopt_ms=adopt,enabled_on_time=alt))
        if p['terminal_gap']:
            after=int(on_time[-1]['tag']) if on_time else 0
            missed_after=next((j for j in enabled if int(j['tag'])>after and j['on_time']=='False'),None)
            missed_base_after=next((j for j in base if int(j['tag'])>after and j['on_time']=='False'),None)
        ms_after=float(missed_after['release_ms']) if missed_after else None
        phase=('before' if ms_after*MS<a else 'first_batch' if ms_after*MS<b else 'later'
               ) if ms_after is not None and a is not None else ('fixed' if ms_after is not None else None)
        p.update(enabled=len(enabled),enabled_deadline_on_time=enabled_adopted,
                 extra_enabled=sum(j['role']=='inserted' for j in enabled),base_streak=longest,
                 extra_adopted=sum(j['role']=='inserted' and bool(j['adopt_ms']) for j in enabled),
                 base_consecutive_events=consecutive,terminal_first_loss_ms=ms_after,
                 terminal_first_base_ms=float(missed_base_after['release_ms']) if missed_base_after else None,
                 terminal_phase=phase,
                 first_batch_lane=p['vehicle'] in early,
                 first_batch_other=p['vehicle'] not in early and phase=='first_batch',
                 first_gap_before_contact=(p['first_long_ms']<p['contact_lo_ms'] if p['contact_lo_ms'] is not None
                     and p['first_long_ms'] is not None else False))
    for j in requests.values():
        if j['status'] in UNUSED_FREQUENCY:
            assert j['study_role']=='inserted' and all(k not in j for k in ('dpu_start_ns','command_send_ns','adopt_server_ns'))
    emit(trace/f'{row["id"]}_admission_events.csv',event_rows)
    emit(trace/f'{row["id"]}_enabled_deadlines.csv',cutoff)
    status=Counter(j['status'] for j in requests.values())
    base_n=sum(p['base_planned'] for p in planes)
    base_ok=sum(p['base_on_time'] for p in planes)
    summary=dict(base_n=base_n,base_ok=base_ok,all_base_timing=base_n==base_ok,
                 extra_n=sum(p['extra_planned'] for p in planes),extra_ok=sum(p['extra_on_time'] for p in planes),
                 extra_adopted=sum(p['extra_adopted'] for p in planes),
                 enabled=sum(p['enabled'] for p in planes),extra_enabled=sum(p['extra_enabled'] for p in planes),
                 enabled_deadline_on_time=sum(p['enabled_deadline_on_time'] for p in planes),
                 frequency_admitted=len(admitted),frequency_not_admitted=status['frequency_not_admitted'],
                 frequency_withdrawn_ready=status['frequency_withdrawn_ready'],
                 base_consecutive_events=sum(p['base_consecutive_events'] for p in planes),
                 first_batch_other=sum(p['first_batch_other'] for p in planes),
                 first_batch_ms=a/MS if a is not None else None,second_batch_ms=b/MS if b is not None else None,
                 q_checked=sum(e['kind']==1 for e in event_rows),
                 q_accepted=sum(e['kind']==1 and e['reason']==0 for e in event_rows),
                 extra_last_chance_checks=sum(e.get('last_chance',False) for e in event_rows),
                 extra_last_chance_accepted=sum(e.get('last_chance',False) and e['reason']==0 for e in event_rows),
                 **api_peaks(raw['requests']))
    for field,values in (
        ('visible_wait_ms', [(j['dpu_start_ns']-j['visible_ns'])/MS for j in requests.values() if 'dpu_start_ns' in j]),
        ('prepared_to_visible_ms', [(j['visible_ns']-j['ready_ns'])/MS for j in requests.values() if 'visible_ns' in j]),
        ('sample_to_adopt_ms', [float(j['adopt_ms'])-float(j['sample_ms']) for j in cmds if j['adopt_ms'] and j['sample_ms']]),
    ):
        for q in (50,95,99):
            summary[f'{field}_p{q}']=float(np.percentile(values,q)) if values else None
    for kind,label in ((0,'admission'),(1,'next2'),(2,'recheck')):
        good=[e for e in event_rows if e['kind']==kind]
        for field in ('compute_ns','lock_ns'):
            for q in (50,95,99,100):
                summary[f'{label}_{field}_p{q}']=float(np.percentile([e[field] for e in good],q)) if good else None
    return summary
