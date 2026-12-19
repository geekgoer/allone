"""Reconcile every continuity trial and independently recompute recorded dispatches."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from .continuity_plan import DEFAULT
from .continuity_replay import Job, MS, choose
from .gate_risk_audit import emit
from .local53_fleet_audit import load_slot, match, summarize_flight
from .run_fullroute import read
from .run_single_period_contrast import digest

PAIRS=(('LO','LD'),('LD','LP'),('LO','LP'),('EO','ED'),('ED','EP'),('EO','EP'),
       ('EO','LO'),('ED','LD'),('EP','LP'))
NEXT2_PAIRS=(('LP','LG'),('LG','LQ'),('EP','EQ'),('EQ','LQ'),('EP','LQ'),('LD','LQ'),('AQ','LQ'))


def dispatch_audit(raw,row,commands,planes):
    c=raw['continuity']
    mode=row['arm'][1]
    new_mode=mode in ('G','Q')
    assert c['mode']==mode
    jobs={j['tag']:j for j in raw['requests']}
    cmd={int(j['tag']):j for j in commands}
    p={j['vehicle']:j for j in planes}
    following={}
    following_base={}
    for lane in p:
        items=[j for j in commands if j['vehicle']==lane]
        following.update({int(j['tag']):items[i+1:i+3] for i,j in enumerate(items)})
        if 'next2' in c:
            next_base=[]
            for j in reversed(items):
                following_base[int(j['tag'])]=next_base[:2]
                if j['role']=='base': next_base=[j]+next_base[:1]
        indices={int(j['tag']):i for i,j in enumerate(items)}
        base_count=np.cumsum([j['role']=='base' for j in items])
        width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
        for i,item in enumerate(items):
            j=jobs[int(item['tag'])]
            if 'visible_ns' not in j:
                continue
            successor=next((q for q in items[i+1:] if not new_mode or q['role']=='base'),None)
            if successor:
                assert j['next_release_ns']==jobs[int(successor['tag'])]['release_ns']
            else:
                assert 'next_release_ns' not in j
            previous=j['sample_adopted_id']
            if previous:
                assert previous in indices and indices[previous]<i
                last=jobs[previous]
                assert last['receipt_ns']<=j['visible_ns']
                miss=(int(base_count[i]-(item['role']=='base')-base_count[indices[previous]])
                      if new_mode else i-indices[previous]-1)
                assert j['misses_since_adoption']==miss
                assert j['hold_limit_ns']==last['adopt_server_ns']-raw['server_origin_ns']-width+250*MS
            else:
                assert not j.get('hold_limit_ns')
    seen=set()
    invalid=0
    events=[]
    arrivals=sorted((j['visible_ns'],j['tag']) for j in jobs.values() if 'visible_ns' in j)
    leaves=sorted((j.get('dispatch_guard_ns',j.get('dispatch_ns',2**63-1)),j['tag'])
                  for j in jobs.values() if 'visible_ns' in j)
    arrived=departed=0
    expected=set()
    for event in c['events']:
        at,lock,search,head,edf,selected,critical,displaced,reason,boundary,off,count=event
        tags=c['visible_tags'][off:off+count]
        assert len(tags)==count and len(set(tags))==count and selected in tags
        assert selected not in seen and len({jobs[tag]['vehicle'] for tag in tags})==count
        seen.add(selected)
        assert all(jobs[tag]['visible_ns']<=at for tag in tags)
        assert at<=jobs[selected]['dispatch_ns']
        while arrived<len(arrivals) and arrivals[arrived][0]<=at:
            expected.add(arrivals[arrived][1])
            arrived+=1
        while departed<len(leaves) and leaves[departed][0]<at:
            expected.discard(leaves[departed][1])
            departed+=1
        assert expected==set(tags),(row['id'],selected,sorted(expected-set(tags)),sorted(set(tags)-expected))
        queue=[Job(tag,jobs[tag]['ready_ns'],jobs[tag]['cutoff_ns'],jobs[tag].get('hold_limit_ns',0),
                   jobs[tag].get('next_release_ns',0),jobs[tag].get('misses_since_adoption',0)) for tag in tags]
        candidate,expected_edf,expected_critical,expected_displaced,expected_reason=choose(queue,at,'P' if new_mode else mode)
        if mode!='O':
            assert edf==expected_edf and edf != 0,(row['id'],event,expected_edf)
            assert (selected==candidate or reason in (3,4) and selected==edf),(row['id'],event,candidate)
            assert reason==expected_reason or reason==3 or mode=='Q' and reason==4
            if reason==1:
                assert critical==expected_critical and (mode=='Q' or displaced==expected_displaced) and selected==critical
            if reason==2:
                assert critical==expected_critical
        if mode!='O' and any(jobs[tag]['visible_ns']>at for tag in tags):
            invalid+=1
        if critical or reason or selected!=edf:
            selected_job,edf_job=jobs[selected],jobs[edf] if edf else {}
            e=dict(id=row['id'],mode=mode,time_ns=at,ready_count=count,head=head,edf=edf,selected=selected,
                   critical=critical,displaced=displaced,reason=reason,boundary=boundary,search_ns=search,lock_ns=lock,
                   visible_tags=';'.join(map(str,tags)),receiver=selected_job['vehicle'],edf_vehicle=edf_job.get('vehicle'))
            for label,tag in [('selected',selected),('critical',critical),('edf',edf),('displaced',displaced)]:
                j=jobs.get(tag,{})
                if not j:
                    continue
                v=j['vehicle']
                t=cmd[tag]
                e.update({f'{label}_{k}':value for k,value in dict(vehicle=v,due_ns=j['cutoff_ns'],
                    hold_ns=j.get('hold_limit_ns'),next_release_ns=j.get('next_release_ns'),
                    misses=j.get('misses_since_adoption',0),outcome=t['outcome'],adopt_ms=t['adopt_ms'],
                    service_us=t['ps_service_us'],max_gap_ms=p[v]['max_gap_ms'],clean_finish=p[v]['clean_finish'],
                    after=[dict(tag=x['tag'],outcome=x['outcome'],adopt_ms=x['adopt_ms']) for x in following[tag]]).items()})
                if following_base:
                    e[f'{label}_after_base']=[{k:x[k] for k in ('tag','release_ms','due_ms','adopt_ms','outcome','on_time')}
                                             for x in following_base[tag]]
            events.append(e)
    assert seen=={j['tag'] for j in jobs.values() if 'dispatch_ns' in j}
    durations=[(j['dpu_start_ns'],j['dpu_done_ns']) for j in jobs.values() if 'dpu_start_ns' in j]
    durations.sort()
    assert all(b<=c for (_,b),(c,_) in zip(durations,durations[1:]))
    assert not invalid
    for j in jobs.values():
        if 'command_send_ns' in j:
            assert j['command_send_ns']<j['cutoff_ns']
        if 'dispatch_guard_ns' in j:
            assert 'dpu_start_ns' not in j and 'dispatch_ns' not in j
    stats={}
    for key,idx in [('lock_us',1),('decision_us',2)]:
        values=[e[idx]/1000 for e in c['events']]
        for label,q in [('p50',50),('p95',95),('p99',99),('max',100)]:
            stats[f'{key}_{label}']=float(np.percentile(values,q)) if values else None
    stats.update(dispatches=len(seen),visible_max=max((e[-1] for e in c['events']),default=0),
                 protected_moves=sum(e[8]==1 for e in c['events']),
                 protected_refused=sum(e[8]==2 for e in c['events']),
                 protected_fallback=sum(e[8]==3 for e in c['events']),
                 beyond_edf=sum(e[4]!=e[5] for e in c['events']),
                 protected_adopted=sum(e['reason']==1 and cmd[e['selected']]['on_time']=='True' for e in events),
                 early_rejected=sum('dispatch_guard_ns' in j for j in jobs.values()),
                 wrong_version_rejected=sum(j['status']=='stale_before_dpu' for j in jobs.values()))
    return stats,events


def long_gap(cmd, horizon, on_time=True):
    times=[0]+[float(j['adopt_ms']) for j in cmd if j['adopt_ms'] and
               float(j['adopt_ms'])<=horizon and (not on_time or j['on_time']=='True')]+[horizon]
    gaps=[(a,b) for a,b in zip(times,times[1:]) if b-a>250.]
    return dict(long=len(gaps),long_first_ms=gaps[0][0]+250 if gaps else None,
                gap_max_ms=max(b-a for a,b in zip(times,times[1:])),
                terminal=bool(gaps and gaps[-1][1]==horizon),never=len(times)==2,
                recovered=sum(b<horizon for _,b in gaps),intervals=gaps)


def analyze_plane(plane,cmd):
    d=long_gap(cmd,22140)
    full=long_gap(cmd,22140,False)
    shorter=long_gap(cmd,21600)
    attempts=[j['on_time']=='True' for j in cmd]
    streaks=[]
    length=0
    for ok in attempts+[True]:
        if ok:
            if length:
                streaks.append(length)
            length=0
        else:
            length+=1
    plane.update(long_intervals=d['long'],terminal_gap=d['terminal'],never_adopted=d['never'],
                 recovered_intervals=d['recovered'],first_long_ms=d['long_first_ms'],
                 max_actual_gap_ms=full['gap_max_ms'],max_gap_to_finish_ms=shorter['gap_max_ms'],
                 misses_one=sum(x==1 for x in streaks),misses_two=sum(x>=2 for x in streaks),
                 misses_one_recovered=sum(not a and b and (i==0 or attempts[i-1]) for i,(a,b) in enumerate(zip(attempts,attempts[1:]))),
                 issued=sum(bool(j['send_ms']) for j in cmd),
                 inferred=sum(bool(j['dpu_done_ms']) for j in cmd),
                 result_known=bool(plane['receipt_known']))
    return d['intervals']


def historical_idle(rows, horizon):
    """Count time not inside inference while at least one input could still start."""
    marks=[]
    for j in rows:
        if 'dpu_start_ns' in j:
            marks.extend(((j['dpu_start_ns'],0,1),(j['dpu_done_ns'],0,-1)))
        if 'visible_ns' in j:
            a=j['visible_ns']
            b=min(j.get('dispatch_ns',j.get('dispatch_guard_ns',horizon)),j['cutoff_ns']-7_355_000)
            if a<b:
                marks.extend(((a,1,0),(b,-1,0)))
    busy=waiting=last=idle=use=peak=0
    for t,dq,db in sorted(marks):
        if t>horizon:
            break
        t=max(0,t)
        use+=(t-last)*bool(busy)
        idle+=(t-last)*bool(waiting and not busy)
        waiting+=dq
        busy+=db
        peak=max(peak,waiting)
        last=t
    idle+=(horizon-last)*bool(waiting and not busy)
    use+=(horizon-last)*bool(busy)
    return dict(inference_busy_ms=use/MS,ready_idle_ms=idle/MS,ready_peak=peak)


def trial(out,stage,item,trace,reference_batches=None):
    folder=out/stage/f'slot_{item["slot"]:02d}'
    row=load_slot(folder,item)
    meta,planes,states,wind=summarize_flight(out,folder,row,trace)
    if not planes:
        return meta,[],{},[],[]
    with (trace/f'{row["id"]}_commands.csv').open(encoding='utf-8',newline='') as f:
        cmds=list(csv.DictReader(f))
    raw=read(folder/row['id']/'result.json')
    stats,events=dispatch_audit(raw,row,cmds,planes)
    meta.update(stats)
    by_lane=defaultdict(list)
    for j in cmds:
        by_lane[j['vehicle']].append(j)
    overlap=[]
    for p in planes:
        gaps=analyze_plane(p,by_lane[p['vehicle']])
        lane=by_lane[p['vehicle']]
        missed=next((i for i,j in enumerate(lane) if j['on_time']!='True'),None)
        if missed is not None:
            j=lane[missed]
            source=raw['requests'][int(j['tag'])-1]
            p['first_miss_visible_ms']=source.get('visible_ns',0)/MS if 'visible_ns' in source else None
            p['first_miss_hold_ms']=source.get('hold_limit_ns',0)/MS if 'hold_limit_ns' in source else None
            p['first_miss_previous_tag']=j['previous']
            p['first_miss_after_two']=[dict(tag=k['tag'],outcome=k['outcome'],adopt_ms=k['adopt_ms'])
                                        for k in lane[missed+1:missed+3]]
        for left,right in gaps:
            overlap.extend(((left+250,1),(right,-1)))
    running=maximum=0
    for _,delta in sorted(overlap):
        running+=delta
        maximum=max(running,maximum)
    meta['max_simultaneous_long_gap']=maximum
    for subset,suffix in [(planes,''),([p for p in planes if p['shift_ms']==0],'_wind'),
                          ([p for p in planes if p['shift_ms']!=0],'_others')]:
        meta.update({k+suffix:v for k,v in dict(
            terminal=sum(p['terminal_gap'] for p in subset),
            long_gap=sum(p['max_gap_ms']>250 for p in subset),
            actual_long_gap=sum(p['max_actual_gap_ms']>250 for p in subset),
            recovered=sum(p['recovered_intervals'] for p in subset),never=sum(p['never_adopted'] for p in subset),
            twice_missed=sum(p['misses_two'] for p in subset),
            missed_once_recovered=sum(p['misses_one_recovered'] for p in subset),
            contact=sum(p['contact'] is True for p in subset),clean=sum(p['clean_finish'] is True for p in subset),
            incomplete=sum(p['known'] and p['contact'] is False and not p['clean_finish'] for p in subset),
            unknown_physical=sum(not p['known'] for p in subset),
            api_us=sum(p['api_us'] for p in subset),on_time_cnt=sum(p['on_time'] for p in subset),
            sent=sum(p['issued'] for p in subset),inferred=sum(p['inferred'] for p in subset)).items()})
    first_extra=min((j['release_ns'] for j in raw['requests'] if j['study_role']=='inserted'),default=22140*MS)
    first_miss=min((int(float(j['due_ms'])*MS) for j in cmds if j['on_time']!='True'),default=22140*MS)
    first_gap=min((int(p['first_long_ms']*MS) for p in planes if p['first_long_ms'] is not None),default=22140*MS)
    for label,end in [('before_first_miss',first_miss),('before_long_gap',first_gap),('before_first_extra',first_extra),('full',22140*MS)]:
        meta.update({f'{label}_{k}':v for k,v in historical_idle(raw['requests'],end).items()})
    meta['first_miss_ms']=first_miss/MS
    meta['first_gap_ms']=first_gap/MS
    if 'next2' in raw['continuity']:
        from .admission_next2_audit import evidence
        meta.update(evidence(raw,row,cmds,planes,trace,reference_batches))
    emit(trace/f'{row["id"]}_dispatch_events.csv',events)
    return meta,planes,states,wind,events


def pairs(block,by_arm,comparison=PAIRS):
    summary,aircraft=[],[]
    for x,y in comparison:
        if x not in by_arm or y not in by_arm:
            continue
        a,b=by_arm[x],by_arm[y]
        s,t=a[0],b[0]
        av,bv=({p['vehicle']:p for p in r[1]} for r in (a,b))
        wind=s.get('wind_valid') and t.get('wind_valid') and len(a[3])==len(b[3]) and all(
            abs(p['return_ms']-q['return_ms'])<=20 for p,q in zip(a[3],b[3]))
        rows=[]
        for i in range(60):
            v=f'Drone{i+1}'
            p,q=av.get(v,{}),bv.get(v,{})
            ini=match(a[2].get(v,(None,None))[0],b[2].get(v,(None,None))[0])
            known=p.get('known') and q.get('known')
            def label(r):
                return 'unknown' if not r.get('known') else 'contact' if r['contact'] else 'clean' if r['clean_finish'] else 'incomplete'
            same=known and p['clean_finish'] and q['clean_finish']
            rows.append(dict(block=block,reference=x,candidate=y,vehicle=v,wind_lane=i%7==3,
                initial=ini,strict=bool(wind and ini.get('passed')),reference_result=label(p),candidate_result=label(q),
                change=f'{label(p)}->{label(q)}',reference_gap=p.get('max_gap_ms'),candidate_gap=q.get('max_gap_ms'),
                reference_contact_prior_miss=p.get('precontact_miss_cause'),candidate_contact_prior_miss=q.get('precontact_miss_cause'),
                delta_third_cm=q['third_cm']-p['third_cm'] if same and p['third_cm'] is not None and q['third_cm'] is not None else None,
                delta_bend_cm=q['bend_cm']-p['bend_cm'] if same and p['bend_cm'] is not None and q['bend_cm'] is not None else None))
            if comparison==NEXT2_PAIRS:
                rows[-1].update(reference_min_cm=p.get('min_cm') if same else None,
                                candidate_min_cm=q.get('min_cm') if same else None)
        aircraft.extend(rows)
        for kind,subset in [('all',rows),('strict',[r for r in rows if r['strict']])]:
            counts=Counter(r['change'] for r in subset)
            rec=dict(block=block,reference=x,candidate=y,group=kind,count=len(subset),outcome_counts=dict(sorted(counts.items())))
            for field in ('delta_third_cm','delta_bend_cm'):
                values=[r[field] for r in subset if r[field] is not None]
                rec[field]=float(np.mean(values)) if values else None
                rec[field+'_n']=len(values)
            for field in ('long_gap','terminal','clean','contact','incomplete','api_us','on_time_cnt','clean_wind','clean_others'):
                rec['delta_'+field]=t[field]-s[field] if field in s and field in t else None
            rec['equal_api']=bool(s.get('all_timing') and t.get('all_timing') and abs(rec['delta_api_us'])<=.03*s['api_us'])
            if comparison==NEXT2_PAIRS:
                minima=[(r['reference_min_cm'],r['candidate_min_cm']) for r in subset
                        if r['reference_min_cm'] is not None and r['candidate_min_cm'] is not None]
                rec['delta_team_min_cm']=min(b for a,b in minima)-min(a for a,b in minima) if minima else None
                rec['delta_team_min_n']=len(minima)
            summary.append(rec)
    return summary,aircraft


def run(out,stage,dest,next2=False):
    dest.mkdir(exist_ok=True,parents=True)
    trace=dest/'per_trial'
    trace.mkdir(exist_ok=True)
    frozen_stage='formal' if stage=='supplement' else stage
    prefix='next2' if next2 else 'continuity'
    table=read(out/f'analysis/{prefix}-{frozen_stage}_freeze.json')['rows']
    if stage=='supplement':
        table=[item for item in table if (out/stage/f'slot_{item["slot"]:02d}').is_dir()]
    summary,planes,events=[],[],[]
    groups=defaultdict(dict)
    bases=set()
    boundaries={}
    if next2:
        from .admission_next2_history import batches
        from .frozen_schedule import open_schedule
        formal=read(out/'analysis/next2-formal_freeze.json')['rows']
        for item in formal:
            if item['arm']!='LD':
                continue
            _,frozen=open_schedule(out/'formal'/f'slot_{item["slot"]:02d}'/'gate3_freeze.json')
            boundaries[item['block']]=batches([dict(j,release_ns=j['release_ms']*MS) for j in next(frozen)['jobs']])
    for item in table:
        r=trial(out,stage,item,trace,boundaries.get(item['block']))
        summary.append(r[0])
        if r[0].get('command_base') is not None:
            assert r[0]['command_base'] not in bases
            bases.add(r[0]['command_base'])
        planes.extend(r[1])
        events.extend(r[4])
        groups[item['block']][item['arm']]=r[:4]
    emit(dest/f'{stage}_trials.csv',summary)
    emit(dest/f'{stage}_aircraft.csv',planes)
    emit(dest/f'{stage}_protection_events.csv',events)
    if stage=='formal':
        comparisons,individual=[],[]
        for block,group in groups.items():
            a,b=pairs(block,group,NEXT2_PAIRS if next2 else PAIRS)
            comparisons.extend(a)
            individual.extend(b)
        emit(dest/'formal_pairs.csv',comparisons)
        emit(dest/'formal_pair_aircraft.csv',individual)
    print(stage,len(summary),'registered',sum(r['state']!='not_run' for r in summary),
          'complete logs',sum('dispatches' in r for r in summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    parser.add_argument('--stage',choices=['technical','formal','supplement'],required=True)
    parser.add_argument('--dest',type=Path)
    parser.add_argument('--next2',action='store_true')
    a=parser.parse_args()
    run(a.out.resolve(),a.stage,(a.dest or a.out/'analysis').resolve(),a.next2)
