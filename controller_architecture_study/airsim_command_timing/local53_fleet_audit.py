"""Audit releases, aircraft adoption and physical gates from the frozen campaign."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import traceback

import numpy as np

from .admission_trial_identity import reconcile
from .capacity_study import api_intervals, union
from .frozen_schedule import open_schedule
from .fullroute_plan import gates, reference, write_json
from .gate_rescue19 import command_valid, crossing_contact, geometry, inspect
from .gate_risk import gate_frame
from .gate_risk_audit import emit
from .local53_device_sensitivity import simulate
from .local53_flight_audit import flight_pairs
from .phase_capacity_screen import aligned
from .route_gust_audit import wind_evidence
from .run_exit_period import next_gate_time
from .run_fullroute import read, track_metrics
from .run_single_period_contrast import digest
from .speed_ac_audit import paired
from .turn_score import spatial_score

MS = 1_000_000
UNUSED_FREQUENCY={'frequency_not_admitted','frequency_withdrawn_ready'}


def load_slot(folder, item):
    freeze = folder/'gate3_freeze.json'
    assert digest(freeze)==item['sha256']
    _,rows = open_schedule(freeze)
    row = next(rows)
    assert row['id']==item['id']
    return row


def state_of(folder, row):
    p = folder/'positions'/f'{row["id"]}.json'
    return read(p) if p.is_file() else {}


def swap_audit(out):
    data = defaultdict(list)
    for m in read(out/'analysis/swap_freeze.json')['rows']:
        n = m['slot']
        first = out/f'slot_{n:02d}'
        for prefix,folder in [('first',first),('restored',out/f'swap-restored_{n:02d}')]:
            if not folder.is_dir():
                continue
            row = load_slot(folder,m)
            try:
                ledger,planes,commands,paths,context = inspect(out,folder,row,plane_only=True)
            except (ValueError, AssertionError, KeyError, IndexError, TypeError):
                (out/f'analysis/swap_{prefix}_{n:02d}_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                ledger = dict(slot=n, state=state_of(folder,row).get('state','not_run'),audit_error=True)
                planes,commands,paths,context = [],[],[],None
            for j in commands:
                j['extra'] = j['role']=='B53' and (j['release_ms']-row['phase_ms'])%106==53
            pairs,marks = flight_pairs(row,planes,commands,paths,context) if planes else ([],[])
            p = folder/row['id']
            ledger.update(source=str(p.relative_to(out)),error=read(p/'failure.json')['error'] if
                          (p/'failure.json').is_file() else None, attempt=prefix)
            data['swap_trials'].append(ledger)
            for name,items in [('swap_aircraft',planes),('swap_pairs',pairs),('swap_distances',marks),
                               ('swap_commands',commands),('swap_paths',paths)]:
                data[name].extend(dict(j,attempt=prefix) for j in items)
    for name,rows in data.items():
        emit(out/f'analysis/{name}.csv',rows)


def peak100(intervals):
    merged = []
    for a,b in sorted(intervals):
        if merged and a<=merged[-1][1]:
            merged[-1] = merged[-1][0],max(b,merged[-1][1])
        else:
            merged.append((a,b))
    starts = [a for a,_ in merged]
    prefix = [0]
    for a,b in merged:
        prefix.append(prefix[-1]+b-a)

    def busy(t):
        k = bisect_right(starts,t)-1
        return prefix[k]+min(t,merged[k][1])-starts[k] if k>=0 else 0

    width = 100*MS
    return max((busy(t+width)-busy(t) for a,b in merged for t in (a,b-width)),default=0)//1000


def statuses(commands, start, stop):
    times = [start] + [r['adopt_ms'] for r in commands if r['on_time'] and start<=r['adopt_ms']<=stop] + [stop]
    streak = peak = 0
    for r in commands:
        streak = 0 if r['on_time'] else streak+1
        peak = max(peak,streak)
    missed = next((r for r in commands if not r['on_time']),{})
    return dict(planned=len(commands),adopted=sum(r['adopt_ms'] is not None for r in commands),
                ready=sum(r['ready_ms'] is not None for r in commands), started=sum(r['dpu_start_ms'] is not None for r in commands),
                on_time=sum(r['on_time'] for r in commands),max_miss_streak=peak,
                max_gap_ms=max((b-a for a,b in zip(times,times[1:])),default=None),
                first_miss_tag=missed.get('tag'),first_miss_release_ms=missed.get('release_ms'),
                first_miss_reason=missed.get('outcome'))


def per_lane(c, i, jobs, track, journal, contacts, origin, bounds, known):
    v = c['vehicles'][i]
    a,b = bounds
    events = {e['id']:e for e in journal.get('events',[])}
    lane = [s for s in track if s['host_ns']>=origin]
    commands = []
    last_stamp,previous_tag = None,0
    enabled_next={}
    next2='fleet60_next2' in c
    if next2:
        following=float('inf')
        for j in reversed(jobs):
            if j['status'] not in UNUSED_FREQUENCY:
                enabled_next[j['tag']]=following
                following=j['release_ns']
    for k,j in enumerate(jobs):
        release = j['release_ms']
        nxt = jobs[k+1]['release_ms']*MS if k+1<len(jobs) else float('inf')
        due = min(j.get('cutoff_ns',j['release_ns']+55*MS),nxt)
        e = events.get(j['tag'])
        stamp = j.get('sample_server_ns')
        # PS origin plus the lower clock bound is already the route origin.
        upper = e['adopted_ns']-origin if e else None
        # Compare independent machine-side adoption against a conservative
        # deadline even when the board's acknowledgement arrived late.
        enabled_due=min(j.get('cutoff_ns',j['release_ns']+55*MS),enabled_next.get(j['tag'],nxt))
        qualifying_due=max(due,enabled_due)
        qualified = bool(e and known and 'cutoff_ns' in j and e['expires_ns']==origin+j['cutoff_ns'] and
            upper<=qualifying_due and command_valid(
            dict(j,status='adopted',adoption_upper_ns=upper),e,last_stamp,previous_tag,qualifying_due))
        proof=qualified and upper<=due
        original = j['status']
        receipt = j.get('receipt_ns')
        sampled = j.get('recovery_sample',{})
        status = ('on_time_receipt_late' if receipt is None or receipt>due else 'on_time') if proof else (
            'adoption_late' if e and upper>due else 'adoption_unqualified' if e else original)
        commands.append(dict(tag=j['tag'],wire_id=j['wire_id'],vehicle=v,role=j['study_role'],
            release_ms=release,due_ms=due/MS,outcome=status,board_status=original,
            on_time=proof,sample_ms=(stamp-origin)/MS if stamp is not None else None,
            ready_ms=j['ready_ns']/MS if 'ready_ns' in j else None,
            dispatched_ms=j['dispatch_ns']/MS if 'dispatch_ns' in j else None,
            dpu_start_ms=j['dpu_start_ns']/MS if 'dpu_start_ns' in j else None,
            dpu_done_ms=j['dpu_done_ns']/MS if 'dpu_done_ns' in j else None,
            send_ms=j['command_send_ns']/MS if 'command_send_ns' in j else None,
            received_ms=(e['received_ns']-origin)/MS if e else None,
            adopt_ms=(e['adopted_ns']-origin)/MS if e else None,adopt_upper_ms=upper/MS if e else None,
            receipt_ms=receipt/MS if receipt is not None else None,model=j.get('inferred_model'),previous=previous_tag,
            roll_output=j.get('dnn_output',[None])[0],api_us=j.get('dpu_run_us',0),
            sample_empty=sampled.get('empty'),sample_rpc_timeout=sampled.get('timeout'),
            sample_wrong_version=sampled.get('other_version'),sample_matching=sampled.get('matching'),
            ps_service_us=j.get('ps_dpu_service_us',0)))
        if next2:
            commands[-1].update(enabled_due_ms=enabled_due/MS,enabled_on_time=qualified and upper<=enabled_due,
                                enabled=j['tag'] in enabled_next)
        last_stamp = stamp if stamp is not None else last_stamp
        previous_tag = j['tag'] if e else previous_tag
    first_sim = lane[0]['sim_ns'] if lane else None
    named = [e for e in contacts if first_sim is not None and e['sim_ns']>=first_sim and
             e['object_name'].startswith('FullRoute_')]
    hits = sorted({(e['sim_ns'],e['object_name']):e for e in named}.values(),key=lambda e:e['sim_ns'])
    hit = hits[0] if hits else None
    lo,hi = crossing_contact(track,hit,origin)
    cut = [s for s in lane if not hit or s['sim_ns']<hit['sim_ns']]
    marks = track_metrics(lane,c,i,None)
    before = track_metrics(cut,c,i,None)
    times = [next_gate_time(lane,g,origin) for g in gates(c,i)]
    clean_crosses = [m for m in before['margin_by_gate_m'] if m is not None and m>-c['body_plus_margin_m']]
    center, normal, *_ = gate_frame(c,i,4)
    coverage = bool(lane and len(lane)>2 and lane[-1]['host_ns']>=origin+(c['route_finish_ms']-200)*MS and
                    lane[0]['host_ns']<=origin+100*MS)
    n_ordered = 0
    previous = -1.
    for t,m in zip(times,marks['margin_by_gate_m']):
        if t is None or t<=previous or m is None or m<=-c['body_plus_margin_m']:
            break
        n_ordered += 1
        previous = t
    finished = bool(coverage and n_ordered==4 and (np.asarray(lane[-1]['position'])-center)@normal>.62)
    # With no named event, an independent collision flag prevents a
    # false declaration of no-contact, but does not invent a rod identity.
    physical_known = bool(coverage and (hits or not marks['contacts']))
    curves = [spatial_score(cut,origin,c['layouts'][i],l,h).get('equivalent_cm')
              for l,h in c['score_spans_m'][i]]
    physical_bend = []
    for t in c['bends'][i][0]:
        x = reference(c['layouts'][i],t)[0]
        at = next((q['host_ns'] for q in cut if q['position'][0]>=x),None)
        physical_bend.append((at-origin)/MS if at is not None else None)
    sim_wall = ((lane[-1]['sim_ns']-lane[0]['sim_ns'])/(lane[-1]['host_ns']-lane[0]['host_ns'])
                if len(lane)>1 and lane[-1]['host_ns']>lane[0]['host_ns'] else None)
    steps = np.diff([r['sim_ns'] for r in lane])
    demand = statuses(commands,0,c['duration_ms'])
    before_contact = [r for r in commands if lo is not None and r['due_ms']<=lo]
    first_before = next((r for r in before_contact if not r['on_time']),{})
    summary = dict(vehicle=v,known=physical_known,receipt_known=known,track_coverage=coverage,
        contact=bool(hits) if physical_known or hits else None,third_contact=any('_3_' in e['object_name'] for e in hits),
        foreign_gate_contact=any(not e['object_name'].startswith(f'FullRoute_{v}_') for e in hits),
        contact_lo_ms=lo,contact_hi_ms=hi,first_rod=hit['object_name'] if hit else None,
        contact_sim_ns=hit['sim_ns'] if hit else None,ordered_gates=n_ordered,clean_gates=min(n_ordered,len(clean_crosses)),
        finished=finished if coverage else None,clean_finish=finished and not hits if physical_known else None,
        gate3_ms=times[2],third_cm=100*marks['margin_by_gate_m'][2] if marks['margin_by_gate_m'][2] is not None else None,
        min_cm=100*marks['min_margin_m'] if n_ordered==4 else None,
        bend_cm=mean(curves) if all(x is not None for x in curves) else None,
        window_a=a,window_b=b,precontact_miss_tag=first_before.get('tag'),precontact_miss_cause=first_before.get('outcome'),
        bend_entry_ms=physical_bend[0],bend_exit_ms=physical_bend[1],sim_wall_ratio=sim_wall,
        online_ms=(lane[-1]['host_ns']-lane[0]['host_ns'])/MS if lane else None,
        sample_step_median_ms=float(np.median(steps)/MS) if len(steps) else None,
        api_us=sum(j['api_us'] for j in commands),ps_service_us=sum(j['ps_service_us'] for j in commands),**demand)
    for name,f,l,h in [('difficult',lambda r:a<=r['release_ms']<b,a,b),('straight',lambda r:r['release_ms']<a or r['release_ms']>=b,0,c['duration_ms']),
                       ('base',lambda r:r['role']=='base',0,c['duration_ms']),
                       ('extra',lambda r:r['role']!='base',0,c['duration_ms'])]:
        subset = [r for r in commands if f(r)]
        scope = statuses(subset,l,h)
        if name=='straight':
            chunks = [statuses([r for r in commands if x<=r['release_ms']<y],x,y)
                      for x,y in ((0,a),(b,c['duration_ms']))]
            for key in ('max_gap_ms','max_miss_streak'):
                scope[key]=max(k[key] for k in chunks)
        summary.update({f'{name}_{k}':v for k,v in scope.items()})
    for lead in (1000,360):
        crossing=times[2]
        summary[f'gate3_lead_{lead}_adopted'] = sum(
            r['on_time'] and crossing-lead<=r['adopt_upper_ms']<crossing for r in commands) if crossing is not None else None
    return summary,commands


def summarize_flight(out, folder, row, trace_dir, attempt=None):
    p = folder/row['id']
    reg = state_of(folder,row)
    c = row['case']
    meta = dict(slot=row['order'],id=row['id'],block=row['block'],arm=row['arm'],n=row['n'],
                wind=row['condition'],phase=row['rotation'],planned=row['raw_demand'],
                protected=sum(not j['optional'] for j in row['jobs']),source=str(p.relative_to(out)),
                strict_admission=row['strict_admission']['feasible'],state=reg.get('state','not_run'))
    needed = ['config','result','contact','gates','start_clock','tracks','adoption_wire','wind']
    missing = [f for f in needed if not (p/f'{f}.json').is_file()]
    if missing:
        meta.update(missing=';'.join(missing),error=read(p/'failure.json')['error'] if
                    (p/'failure.json').is_file() else None, unknown=row['n'])
        if meta['state']=='started' and meta['error']:
            meta.update(registration_state='started',state='interrupted')
        return meta,[],{},[]
    cfg,raw,contact,actors,start,tr,wire,wind = (read(p/f'{f}.json') for f in needed)
    origin = start['release_origin_ns']
    assert cfg['jobs']==row['jobs'] and cfg['case']==c and cfg['budget_us']==1000*c['duration_ms']
    assert raw['budget_us']==cfg['budget_us'] and raw['trial_command_span']==32768
    journal,issues = reconcile(raw,wire,reg['nonce'],origin,cfg['trial_command_base'])
    stable = {e['vehicle'] for e in issues}
    trace_name = f'{row["id"]}_{attempt}' if attempt else row['id']
    emit(trace_dir/f'{trace_name}_identity_issues.csv',issues)
    assert len(raw['requests'])==len(row['jobs'])
    job_groups,hit_groups = defaultdict(list),defaultdict(list)
    for tag,(j,f) in enumerate(zip(raw['requests'],row['jobs']),1):
        assert j['tag']==tag and j['wire_id']==cfg['trial_command_base']+tag and j.get('inferred_model',19)==19
        assert all(j[k]==f[k] for k in ('vehicle','release_ms','period_ms','model','optional','study_role'))
        job_groups[j['vehicle']].append(j)
    for e in contact['events']:
        hit_groups[e['vehicle']].append(e)
    geometry(c,actors)
    flags = wind_evidence(wind,dict(Drone2=tr.get('Drone2',[])),origin,row,30)
    del wire,cfg,actors,contact
    aircraft,commands,states = [],[],{}
    clock = raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
    for i,v in enumerate(c['vehicles']):
        track = tr.get(v,[])
        q,cmd = per_lane(c,i,job_groups[v],track,journal[v],hit_groups[v],origin,row['bounds'][v],
                         raw['clock_consistent'] and v not in stable)
        wind_active = [(x['return_ms'],y['return_ms']) for x,y in zip(flags['steps'],flags['steps'][1:])
                       if any(x['vector'])]
        a,b = q['bend_entry_ms'],q['bend_exit_ms']
        q['gust_bend_overlap_ms'] = (sum(max(0,min(b,vv)-max(a,u)) for u,vv in wind_active)
                                     if a is not None and b is not None else None)
        aircraft.append(dict(q,id=row['id'],slot=row['order'],block=row['block'],arm=row['arm'],n=row['n'],
                             shift_ms=row['shifts_ms'][i],wind=row['condition']))
        commands.extend(cmd)
        prior = [s for s in track if origin+(q['window_a']-180)*MS<=s['host_ns']<origin+q['window_a']*MS]
        states[v] = (aligned(track,origin), (origin,prior) if prior else None)
    emit(trace_dir/f'{trace_name}_commands.csv',commands)
    assert sum(j['api_us'] for j in commands)==raw['dpu_us']
    intervals = [t for j in raw['requests'] for t in api_intervals(j)]
    waits = [j['dpu_start_ms']-j['ready_ms'] for j in commands if j['dpu_start_ms'] is not None]
    prepare = [j['ready_ms']-j['release_ms'] for j in commands if j['ready_ms'] is not None]
    ack = [j['receipt_ms']-j['adopt_ms'] for j in commands if j['receipt_ms'] is not None and j['adopt_ms'] is not None]
    pct = lambda a:float(np.percentile(a,95)) if a else None
    actual_bends = [(a['bend_entry_ms'],a['bend_exit_ms']) for a in aircraft
                    if a['bend_entry_ms'] is not None and a['bend_exit_ms'] is not None]
    min_ledgers = sum(a['receipt_known'] for a in aircraft)
    for fields,suffix in [(aircraft,''),([a for a in aircraft if not a['shift_ms']],'_gust_group')]:
        meta.update({key+suffix:value for key,value in dict(
            contact_aircraft=sum(a['contact'] is True for a in fields),
            foreign_gate_contacts=sum(a['foreign_gate_contact'] for a in fields),
            third_contacts=sum(a['third_contact'] for a in fields),
            finished_aircraft=sum(a['finished'] is True for a in fields),
            clean_finished=sum(a['clean_finish'] is True for a in fields),
            unknown=sum(not a['known'] for a in fields),ordered_gates=sum(a['ordered_gates'] for a in fields),
            clean_gates=sum(a['clean_gates'] for a in fields),
            min_cm=min(a['min_cm'] for a in fields) if all(a['min_cm'] is not None for a in fields) else None,
            bend_cm=mean(a['bend_cm'] for a in fields) if all(a['bend_cm'] is not None for a in fields) else None,
            on_time=sum(a['on_time'] for a in fields), adopted=sum(a['adopted'] for a in fields),
            ready=sum(a['ready'] for a in fields), started=sum(a['started'] for a in fields),
            gaps_over250=sum(a['max_gap_ms']>250 for a in fields),largest_gap_ms=max(a['max_gap_ms'] for a in fields),
            peak_miss_streak=max(a['max_miss_streak'] for a in fields)).items()})
    meta.update(dpu_us=raw['dpu_us'],ps_dpu_service_us=sum(a['ps_service_us'] for a in aircraft),
                api_wall_us=union(intervals,0,c['duration_ms']*MS)//1000, peak_100ms_api_us=peak100(intervals),
                queue_p95_ms=pct(waits),queue_max_ms=max(waits,default=None), input_p95_ms=pct(prepare),ack_p95_ms=pct(ack),
                protected_on_time=sum(j['on_time'] for j in commands if j['role']!='overload_optional'),
                overload_optional_on_time=sum(j['on_time'] for j in commands if j['role']=='overload_optional'),
                on_time_ledger_aircraft=min_ledgers, observed_bends=len(actual_bends),
                peak_simultaneous_bends=max((sum(x<=t<y for x,y in actual_bends)
                                             for t,_ in actual_bends),default=None),
                clock_consistent=raw['clock_consistent'],clock_width_ms=clock/MS,
                wind_valid=flags['valid'],wind_max_lag_ms=flags['max_error_ms'],
                all_timing=raw['clock_consistent'] and meta['on_time']==len(commands) and raw['dpu_us']<=raw['budget_us'],
                receipt_issues=len(issues),command_base=raw['requests'][0]['wire_id']-1,
                status_counts=dict(Counter(j['outcome'] for j in commands)))
    return meta,aircraft,states,flags['steps']


def classify(a,b):
    if a.get('contact') is True and b.get('clean_finish') is True: return 'fixed_hit_local_pass'
    if b.get('contact') is True and a.get('clean_finish') is True: return 'fixed_pass_local_hit'
    if a.get('contact') is True and b.get('contact') is True: return 'both_hit'
    if a.get('clean_finish') is True and b.get('clean_finish') is True: return 'both_pass'
    return 'unknown'


def match(a,b):
    if a is None or b is None:
        return {}
    p = paired({'v':a},{'v':b},1)
    return dict(p['aircraft']['v'],passed=p['pass_'])


def pre_match(a,b):
    if a is None or b is None:
        return {}
    t=min(x[-1]['host_ns']-o for o,x in (a,b))-1
    return match(*(aligned(x,o+t) for o,x in (a,b)))


def comparisons(block, by_arm):
    summaries, aircraft = [], []
    for ref in 'EMA':
        left,local = by_arm[ref],by_arm['L']
        a,b = left[0],local[0]
        aa,bb = [{v['vehicle']:v for v in r[1]} for r in (left,local)]
        sa,sb = left[2],local[2]
        wind = bool(a.get('wind_valid') and b.get('wind_valid') and len(left[3])==len(local[3]) and
                    all(abs(x['return_ms']-y['return_ms'])<=20 for x,y in zip(left[3],local[3])))
        rows = []
        for i in range(a['n']):
            v = f'Drone{i+1}'
            u,w = aa.get(v,{}),bb.get(v,{})
            initial = match(sa.get(v,(None,None))[0],sb.get(v,(None,None))[0])
            pre = pre_match(sa.get(v,(None,None))[1],sb.get(v,(None,None))[1]) if ref=='A' else {}
            label = classify(u,w)
            common = label=='both_pass'
            rows.append(dict(block=block,n=a['n'],wind=a['wind'],fixed=ref,vehicle=v,
                fixed_point=a['id'],local_point=b['id'],outcome=label,
                initial=initial,pre_action=pre,strict=bool(wind and initial.get('passed') and
                    (ref!='A' or pre.get('passed'))),
                fixed_contact_lo_ms=u.get('contact_lo_ms'),local_contact_lo_ms=w.get('contact_lo_ms'),
                fixed_precontact_miss=u.get('precontact_miss_cause'),local_precontact_miss=w.get('precontact_miss_cause'),
                fixed_gate3_adopts_360ms=u.get('gate3_lead_360_adopted'),
                local_gate3_adopts_360ms=w.get('gate3_lead_360_adopted'),
                fixed_gate3_adopts_1000ms=u.get('gate3_lead_1000_adopted'),
                local_gate3_adopts_1000ms=w.get('gate3_lead_1000_adopted'),
                fixed_gate3_cm=u.get('third_cm'),local_gate3_cm=w.get('third_cm'),
                delta_bend_cm=w['bend_cm']-u['bend_cm'] if common and
                    u.get('bend_cm') is not None and w.get('bend_cm') is not None else None,
                delta_gate3_cm=w['third_cm']-u['third_cm'] if common and
                    u.get('third_cm') is not None and w.get('third_cm') is not None else None))
        aircraft.extend(rows)
        delta = b.get('dpu_us',0)-a.get('dpu_us',0) if 'dpu_us' in a and 'dpu_us' in b else None
        relative = delta/a['dpu_us'] if delta is not None and a['dpu_us'] else None
        for group,rs in [('all',rows),('strict',[r for r in rows if r['strict']])]:
            vals = {key:[r[key] for r in rs if r[key] is not None] for key in ('delta_bend_cm','delta_gate3_cm')}
            co = Counter(r['outcome'] for r in rs)
            summaries.append(dict(block=block,n=a['n'],wind=a['wind'],fixed=ref,group=group,aircraft=len(rs),
                fixed_hits_local_pass=co['fixed_hit_local_pass'],fixed_pass_local_hits=co['fixed_pass_local_hit'],
                both_hit=co['both_hit'],both_pass=co['both_pass'],unknown=co['unknown'],
                fixed_contacts_local_pass_ids=';'.join(r['vehicle'] for r in rs if r['outcome']=='fixed_hit_local_pass'),
                local_contacts_fixed_pass_ids=';'.join(r['vehicle'] for r in rs if r['outcome']=='fixed_pass_local_hit'),
                dpu_delta_us=delta,dpu_delta_fraction=relative,
                equal_observed_api=abs(relative)<=.03 if ref=='E' and relative is not None else None,
                equal_api=abs(relative)<=.03 if ref=='E' and relative is not None and
                    a.get('started')==a['planned'] and b.get('started')==b['planned'] else None,
                **{key:mean(x) if x else None for key,x in vals.items()},
                **{key+'_n':len(x) for key,x in vals.items()}))
    return summaries,aircraft


def markdown_trials(path, rows):
    head = ('位置','规模','方案','风','登记状态','原需求','按期采用','DPU（毫秒）',
            '碰杆机数','无接触完赛','未知机数','最紧净空（厘米）','整弯横偏（厘米）')
    def number(x, scale=1):
        return f'{x/scale:.2f}' if x is not None else '—'
    lines = ['# 整队逐场结果','',
             '缺失使用「—」。净空和整弯横偏仅在整队都有可评分数据时报告。','',
             '| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']
    for r in rows:
        items=[r['slot'],r['n'],r['arm'],'反风' if r['wind']=='wind-' else '无风',r['state'],
               r.get('planned','—'),r.get('on_time','—'),number(r.get('dpu_us'),1000),
               r.get('contact_aircraft','—'),r.get('clean_finished','—'),r.get('unknown','—'),
               number(r.get('min_cm')),number(r.get('bend_cm'))]
        lines.append('| '+' | '.join(map(str,items))+' |')
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def examples(out, trials, pairs):
    dest=out/'analysis'
    paths={r['id']:r['source'] for r in trials if 'source' in r}
    chosen=[]
    for result in ('fixed_hit_local_pass','fixed_pass_local_hit','both_pass'):
        r=next((p for p in pairs if p['fixed']=='E' and p['outcome']==result),None)
        if r:
            chosen.append(r)
        if len(chosen)==2:
            break
    timeline=[]
    for r in chosen:
        for side in ('fixed','local'):
            path=out/paths[r[f'{side}_point']]
            vehicle=r['vehicle']
            cfg=read(path/'config.json')['case']
            i=cfg['vehicles'].index(vehicle)
            origin=read(path/'start_clock.json')['release_origin_ns']
            anchor=next((r[k] for k in ('fixed_contact_lo_ms','local_contact_lo_ms') if r[k] is not None),
                        1000*cfg['gate_times'][i][2])
            limit=1000*cfg['gate_times'][i][2]+400
            if r[f'{side}_contact_lo_ms'] is not None:
                limit=max(anchor,r[f'{side}_contact_lo_ms'])+260
            tag=dict(block=r['block'],side=side,result=r['outcome'],aircraft=vehicle,source=str(path.relative_to(out)))
            center,normal,right,*_=gate_frame(cfg,i,3)
            for s in read(path/'tracks.json')[vehicle]:
                t=(s['host_ns']-origin)/MS
                if anchor-1500<=t<=limit:
                    xy=np.asarray(s['position'])-center
                    vel=np.asarray(s['velocity'])
                    timeline.append(dict(tag,channel='state',ms=t,along_m=float(xy@normal),
                                         right_m=float(xy@right),right_mps=float(vel@right)))
            jobs=[j for j in read(path/'result.json')['requests'] if j['vehicle']==vehicle and
                  anchor-1500<=j['release_ms']<=limit]
            ev={e['id']:e for e in read(path/'adoption_audit.json')[vehicle]['events']}
            for j in jobs:
                e=ev.get(j['tag'],{})
                timeline.append(dict(tag,channel='command',ms=j['release_ms'],job=j['tag'],status=j['status'],
                    ready_ms=j['ready_ns']/MS if 'ready_ns' in j else None,
                    dpu_start_ms=j['dpu_start_ns']/MS if 'dpu_start_ns' in j else None,
                    adopted_ms=(e['adopted_ns']-origin)/MS if e else None,output=j.get('dnn_output'),
                    dpu_us=j.get('dpu_run_us',0),scheduled_role=j['study_role']))
            for wind in read(path/'wind.json')['rpc']:
                if 'target_ms' in wind:
                    timeline.append(dict(tag,channel='wind',ms=(wind['returned_ns']-origin)/MS,wind=wind['wind']))
            for e in read(path/'contact.json')['events']:
                if e['vehicle']==vehicle and e['object_name'].startswith('FullRoute_'):
                    timeline.append(dict(tag,channel='contact',ms=r[f'{side}_contact_lo_ms'],
                                         sim_ns=e['sim_ns'],rod=e['object_name']))
    emit(dest/'fleet_example_timeline.csv',timeline)


def indices(out):
    paths = []
    for f in out.iterdir():
        if f.name.startswith(('slot_','swap-restored_','technical_','technical-restored_','fleet_','fleet-restored_')):
            paths.extend(p for p in f.rglob('*') if p.is_file() and 'arm_resources' not in p.parts)
    paths.extend(p for p in (out/'runtime').glob('*') if p.is_file())
    paths.extend((out/'analysis').glob('*_freeze.json'))
    emit(out/'analysis/raw_sha256.csv',[dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=digest(p))
                                        for p in sorted(set(paths))])


def run(out, stages):
    d=out/'analysis'
    if 'swap' in stages:
        swap_audit(out)
    replay=out.parent/'central_local53_overload_20261218_001/device_main/n60_f60_buffered1.json'
    if replay.is_file():
        jobs=read(replay)['jobs']
        res={guard:simulate(jobs,guard=guard) for guard in ('55ms','30ms_projected')}
        assert [x['on_time'] for x in res.values()]==[85,17437]
        write_json(d/'old_device_drop_regression.json',res)
    trace_dir=d/'per_trial'
    trace_dir.mkdir(exist_ok=True)
    for stage in stages:
        if stage=='swap' or not (d/f'{stage}_freeze.json').is_file():
            continue
        rows,planes,blocks=[],[],defaultdict(dict)
        all_bases=set()
        for m in read(d/f'{stage}_freeze.json')['rows']:
            folder=out/f'{stage}_{m["slot"]:02d}'
            f = load_slot(folder,m)
            try:
                r=summarize_flight(out,folder,f,trace_dir)
            except (ValueError,AssertionError,KeyError,IndexError,TypeError) as e:
                (d/f'{f["id"]}_audit_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                r=(dict(id=f['id'],slot=m['slot'],n=f['n'],arm=f['arm'],block=f['block'],
                        wind=f['condition'],state=state_of(folder,f).get('state','not_run'),
                        unknown=f['n'],audit_error=repr(e)),[],{},[])
            rows.append(r[0]); planes.extend(r[1]); blocks[f['block']][f['arm']]=r
            base=r[0].get('command_base')
            if base is not None:
                assert base not in all_bases
                all_bases.add(base)
            if stage=='technical':
                restored=out/f'technical-restored_{m["slot"]:02d}'
                if restored.is_dir():
                    alt=summarize_flight(out,restored,load_slot(restored,m),trace_dir,attempt='restored')
                    rows.append(dict(alt[0],attempt='restored'))
                    planes.extend(dict(a,attempt='restored') for a in alt[1])
        emit(d/f'{stage}_trials.csv',rows)
        emit(d/f'{stage}_aircraft.csv',planes)
        if stage=='fleet':
            markdown_trials(d/'fleet_trials.md',rows)
            pair,lanes=[],[]
            for block,rs in blocks.items():
                a,b=comparisons(block,rs)
                pair.extend(a); lanes.extend(b)
            emit(d/'fleet_pairs.csv',pair); emit(d/'fleet_pair_aircraft.csv',lanes)
            examples(out,rows,lanes)
            grouped=[]
            for n in (48,60):
                for ref in 'EMA':
                    matches=[r for r in pair if r['n']==n and r['fixed']==ref and r['group']=='all']
                    completed=[r for r in matches if r['aircraft']>r['unknown']]
                    stats={k:mean(v) if (v:=[r[k] for r in completed if r[k] is not None]) else None
                           for k in ('delta_gate3_cm','delta_bend_cm','dpu_delta_us')}
                    grouped.append(dict(n=n,fixed=ref,blocks_available=len(completed),blocks_planned=len(matches),
                                        equal_api_blocks=sum(r['equal_api'] is True for r in matches),
                                        fixed_hits_local_pass=sum(r['fixed_hits_local_pass'] for r in matches),
                                        fixed_pass_local_hits=sum(r['fixed_pass_local_hits'] for r in matches),**stats))
            emit(d/'fleet_block_summary.csv',grouped)
            augmented,augmented_pairs,augmented_aircraft=[],[],[]
            for m in read(d/'fleet_freeze.json')['rows']:
                folder=out/f'fleet-restored_{m["slot"]:02d}'
                if folder.is_dir():
                    r=summarize_flight(out,folder,load_slot(folder,m),trace_dir,attempt='restored')
                    augmented.append(dict(r[0],attempt='restored'))
                    if r[0].get('command_base') is not None:
                        assert r[0]['command_base'] not in all_bases
                    b=m['block']
                    supplemental=dict(blocks[b],**{m['arm']:r})
                    filtered, per_vehicle=comparisons(b,supplemental)
                    augmented_pairs.extend(p for p in filtered if m['arm'] in (p['fixed'],'L'))
                    augmented_aircraft.extend(p for p in per_vehicle if m['arm'] in (p['fixed'],'L'))
            emit(d/'fleet_supplements.csv',augmented)
            emit(d/'fleet_supplement_pairs.csv',augmented_pairs)
            emit(d/'fleet_supplement_aircraft.csv',augmented_aircraft)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--stage',action='append',choices=('swap','technical','fleet'))
    p.add_argument('--hash-raw',action='store_true')
    a=p.parse_args()
    run(a.out.resolve(),a.stage or ('swap','technical','fleet'))
    if a.hash_raw:
        indices(a.out.resolve())
