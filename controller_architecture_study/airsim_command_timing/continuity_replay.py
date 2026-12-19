"""Reconcile old flights and compare scheduler decisions using only logged input visibility."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .admission_trial_identity import reconcile
from .continuity_plan import DEFAULT, OLD
from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .run_fullroute import read
from .run_single_period_contrast import digest

MS=1_000_000
SERVICE=1_355_000
DELIVERY=6*MS
CTRL_STOP=21_600*MS
HORIZON=22_140*MS
SLOTS=(16,19,24,26,28,32,35,38,40)


@dataclass(frozen=True)
class Job:
    tag: int
    ready: int
    due: int
    hold: int
    successor: int
    misses: int
    service: int = SERVICE

    def fits(self, current):
        return current+self.service+DELIVERY<self.due

    def last(self):
        return bool(self.hold and self.misses and
                    (self.successor>=self.hold if self.successor else self.hold<CTRL_STOP))

    def may_wait(self):
        return bool(self.hold and self.misses<=1 and not self.last() and self.successor and
                    self.successor+24*MS+self.service+DELIVERY<self.hold)


def choose(jobs, now, mode):
    ready=sorted((j for j in jobs if j.fits(now)),key=lambda j:(j.due,j.ready,j.tag))
    if not ready:
        return 0,0,0,0,0
    edf=ready[0].tag
    if mode=='D':
        return edf,edf,0,0,0

    def prediction(sequence):
        running=now
        scheduled=set()
        for j in sequence:
            if j.fits(running):
                scheduled.add(j.tag)
                running+=j.service
        return scheduled

    baseline=prediction(ready)
    urgent=min((j for j in ready if j.last() and j.tag not in baseline),
               key=lambda j:(j.due-j.service-DELIVERY,j.hold,j.tag),default=None)
    if urgent is None:
        return edf,edf,0,0,0
    change=prediction([urgent,*[j for j in ready if j.tag!=urgent.tag]])
    losers=[j for j in ready if j.tag in baseline-change]
    if len(losers)>1 or any(not j.may_wait() for j in losers):
        return edf,edf,urgent.tag,0,2
    return urgent.tag,edf,urgent.tag,losers[0].tag if losers else 0,1


def timeline(rows, stamps, origin, clock_width):
    """Only ACK confirmed before this input becomes visible may extend its hold."""
    by_lane=defaultdict(list)
    for r in rows:
        by_lane[r['vehicle']].append(r)
    jobs={}
    for lane in by_lane.values():
        confirmed=[]
        for i,r in enumerate(lane):
            when=r.get('visible_ns')
            if when is not None:
                hold=misses=0
                last=next(((k,stamp) for k,stamp,seen in reversed(confirmed) if seen<=when),None)
                if last and r.get('sample_adopted_id')==lane[last[0]]['tag']:
                    k,stamp=last
                    hold=stamp-origin-clock_width+250*MS
                    misses=i-k-1
                jobs[r['tag']]=Job(r['tag'],r['ready_ns'],r['cutoff_ns'],hold,
                    lane[i+1]['release_ns'] if i+1<len(lane) else 0,misses)
            if r['tag'] in stamps and 'receipt_ns' in r:
                confirmed.append((i,stamps[r['tag']],r['receipt_ns']))
    return jobs,by_lane


def simulate(rows,jobs,mode,service,ends,turnover=0,*,begin=0, stop=None, terminal=None):
    """Keep observed visibility and per-lane versions frozen after the fork."""
    horizon=HORIZON+70*MS if stop is None else stop
    pending = {r['tag']:r for r in rows if r.get('dispatch_ns',horizon)>=begin and r['release_ns']<=horizon}
    events = sorted((max(begin,r['visible_ns']),tag) for tag,r in pending.items() if tag in jobs)
    order = iter(pending)
    head = next(order,None)
    visible={}
    consumed=set()
    records={}
    busy=0
    first_dispatch=None
    swaps=0
    idle_with_ready=0
    peak=0
    time = begin
    i=0
    while (i<len(events) or visible) and time<horizon:
        while i<len(events) and events[i][0]<=time:
            _,tag=events[i]
            visible[tag]=jobs[tag]
            i+=1
        peak=max(peak,len(visible))
        deadline=events[i][0] if i<len(events) else horizon
        while head is not None and (head in consumed or
                (head not in jobs and pending[head].get('input_end_ns',pending[head]['release_ns']+24*MS)<=time)):
            head=next(order,None)
        other=None
        if mode=='O':
            selected=head if head in visible else 0
            if selected:
                peer=next((k for k in range(selected+1,selected+256) if k in pending and
                           k not in consumed and (k in jobs or pending[k].get('input_end_ns',horizon)>time)),None)
                if peer in visible and selected!=peer and visible[peer].fits(time) and visible[selected].fits(time+SERVICE+350_000):
                    a,b=jobs[selected],jobs[peer]
                    ab=a.fits(time) and b.fits(time+SERVICE)
                    first=min(visible.values(),key=lambda j:(j.due,j.ready,j.tag))
                    if not ab or first.tag==peer:
                        # Reuse the original relative end-of-reservation constraint.
                        if time+2*SERVICE+350_000<=ends.get(peer,0):
                            other=selected
                            selected=peer
            elif head is not None and head not in jobs:
                deadline=min(deadline,pending[head].get('input_end_ns',pending[head]['release_ns']+24*MS))
        else:
            selected,edf,_,other,why=choose(visible.values(),time,mode)
            if selected and selected!=edf:
                swaps+=1
            for tag in [k for k,j in visible.items() if not j.fits(time)]:
                records[tag]=(time,False,False)
                consumed.add(tag)
                del visible[tag]
        if not selected:
            if visible:
                until=max((j.due-j.service-DELIVERY for j in visible.values() if j.fits(time)),default=time)
                idle_with_ready+=max(0,min(until,deadline)-time)
            time=max(time+1,deadline)
            continue
        j=visible.pop(selected)
        consumed.add(selected)
        if first_dispatch is None:
            first_dispatch=selected
        if not j.fits(time):
            records[selected]=(time,False,False)
        else:
            execution=service(selected)
            records[selected]=(time,True,time+execution+DELIVERY<j.due)
            time+=execution+turnover
            busy+=execution
        if terminal is not None and terminal in records:
            break
    return records,dict(first_dispatch=first_dispatch,predicted_swaps=swaps,service_ns=busy,
                        idle_with_ready_ns=idle_with_ready,peak_visible=peak)


def reservations(rows):
    t=0
    ends={}
    for j in rows:
        t=max(t,j['release_ns']+24*MS)+SERVICE
        ends[j['tag']]=t
    return ends


def measured_turnover(rows):
    """Inter-inference delay with next dispatched input already visible."""
    work=sorted((r for r in rows if 'dpu_start_ns' in r),key=lambda r:r['dpu_start_ns'])
    return [b['dpu_start_ns']-a['dpu_done_ns'] for a,b in zip(work,work[1:])
            if b['visible_ns']<=a['dpu_done_ns'] and b['dpu_start_ns']>=a['dpu_done_ns']]


def idle_windows(rows,horizon):
    entries=[]
    for r in rows:
        if 'dpu_start_ns' in r:
            entries.extend(((r['dpu_start_ns'],0,1),(r['dpu_done_ns'],0,-1)))
        if 'visible_ns' in r:
            a=r['visible_ns']
            b=min(r.get('dispatch_ns',horizon),r['cutoff_ns']-SERVICE-DELIVERY)
            if a<b:
                entries.extend(((a,1,0),(b,-1,0)))
    last=busy=ready=idle=used=peak=0
    for t,delta,service in sorted(entries):
        if t>horizon:
            break
        used+=(t-last)*bool(busy)
        idle+=(t-last)*bool(ready and not busy)
        ready+=delta
        busy+=service
        peak=max(peak,ready)
        last=t
    used+=(horizon-last)*bool(busy)
    idle+=(horizon-last)*bool(ready and not busy)
    return dict(occupied_ms=used/MS,ready_idle_ms=idle/MS,peak_ready=peak)


def conduct(out):
    manifest={r['slot']:r for r in read(OLD/'analysis/fleet_freeze.json')['rows']}
    preserved={r['path'].replace('\\','/'):r['sha256'].lower()
               for r in csv.DictReader((OLD/'analysis/raw_sha256.csv').open(encoding='utf-8'))}
    from .local53_fleet_audit import load_slot, summarize_flight
    prior = csv.DictReader((OLD/'analysis/fleet_trials.csv').open(encoding='utf-8'))
    reference={int(r['slot']):r for r in prior}
    offline,chain_rows,forks,exact,examples,windows=[],[],[],[],[],[]
    costs,overheads=[],[]
    for slot in SLOTS:
        m=manifest[slot]
        if m['block']<=5:
            p=OLD/f'fleet_{slot:02d}'/m['id']/'result.json'
            old_rows=read(p)['requests']
            costs.extend(r['dpu_done_ns']-r['dpu_start_ns'] for r in old_rows if 'dpu_start_ns' in r)
            overheads.extend(measured_turnover(old_rows))
    quantiles={name:round(np.quantile(costs,q)) for name,q in (('low',.25),('middle',.50),('high',.95))}
    turns={name:round(np.quantile(overheads,q)) for name,q in (('low',.25),('middle',.50),('high',.95))}
    write_json(out/'replay/timing_calibration.json',dict(service_ns=quantiles,turnover_ns=turns,
               service_samples=len(costs),turnover_samples=len(overheads),debug_blocks=[4,5]))
    for slot in SLOTS:
        m=manifest[slot]
        folder=OLD/f'fleet_{slot:02d}'
        row=load_slot(folder,m)
        path=folder/row['id']
        for name in ('result','config','adoption_wire','tracks','contact','wind'):
            f=path/f'{name}.json'
            assert digest(f)==preserved[f.relative_to(OLD).as_posix()]
        summary,aircraft,_,_=summarize_flight(OLD,folder,row,out/'replay')
        for k in ('contact_aircraft','clean_finished','on_time','dpu_us','gaps_over250'):
            assert summary[k]==int(reference[slot][k]),(slot,k)
        raw=read(path/'result.json')
        rows=raw['requests']
        origin=raw['server_origin_ns']
        clock_width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
        wires,issues=reconcile(raw,read(path/'adoption_wire.json'),raw['trial_id'],origin,
                               read(path/'config.json')['trial_command_base'])
        assert not issues
        stamps={e['id']:e['adopted_ns'] for p in wires.values() for e in p['events']}
        jobs,lanes=timeline(rows,stamps,origin,clock_width)
        loaded=[(r['dpu_start_ns'],r['dpu_done_ns']) for r in rows if 'dpu_start_ns' in r]
        loaded.sort()
        assert all(b<=c for (_,b),(c,_) in zip(loaded,loaded[1:]))
        durations={r['tag']:r['dpu_done_ns']-r['dpu_start_ns'] for r in rows if 'dpu_start_ns' in r}
        ends=reservations(rows)
        intervals={k:v for k,v in summary.items() if k in
            ('planned','on_time','contact_aircraft','clean_finished','api_wall_us','queue_p95_ms','gaps_over250','dpu_us')}
        first_lost=min((j['release_ns'] for j in rows if j['tag'] not in stamps),default=HORIZON)
        first_gap=min((e[0]+250*MS for records in wires.values()
            if (times:=[0]+[x['adopted_ns']-origin for x in records['events']]+[HORIZON])
            for e in zip(times,times[1:]) if e[1]-e[0]>250*MS),default=HORIZON)
        extra=min((j['release_ns'] for j in rows if j['study_role']=='inserted'),default=HORIZON)
        scopes={f'{name}_{key}':value for name,end in [('early',first_lost),('before_gap',first_gap),('before_extra',extra),
                ('whole',HORIZON)] for key,value in idle_windows(rows,end).items()}
        exact.append(dict(slot=slot,block=m['block'],arm=m['arm'],visible=len(jobs),visible_missing=len(rows)-len(jobs),
            actual_inferred=len(loaded),first_lost_release_ms=first_lost/MS,first_gap_ms=first_gap/MS,**intervals,**scopes))
        for mode in 'ODP':
            for level,cost in quantiles.items():
                def service(tag):
                    return durations.get(tag,cost)
                attempts,info=simulate(rows,jobs,mode,service,ends,turnover=turns[level])
                waits=[t-jobs[tag].ready for tag,(t,start,_) in attempts.items() if start]
                offline.append(dict(slot=slot,block=m['block'],schedule=m['arm'],mode=mode,level=level,
                    visible=len(jobs),missing=len(rows)-len(jobs),estimated_on_device=sum(x[2] for x in attempts.values()),
                    estimated_rejected=sum(not x[1] for x in attempts.values()),
                    first_rejected_release_ms=min((rows[tag-1]['release_ms'] for tag,e in attempts.items() if not e[2]),default=None),
                    predicted_wait_p95_ms=float(np.percentile(waits,95)/MS) if waits else None,
                    missing_service_ns=cost,turnover_ns=turns[level],**info))
        terminal_planes={a['vehicle'] for a in aircraft if a['known'] and not a['contact'] and not a['finished']}
        for v,lane in lanes.items():
            indices=[i for i,j in enumerate(lane) if j['tag'] in stamps]
            if not indices:
                continue
            k=indices[-1]
            tail=lane[k+1:]
            if m['arm']=='L' and v in terminal_planes and len(tail)>=3:
                j1,j2,j3=tail[:3]
                chain_rows.append(dict(slot=slot,vehicle=v,last_tag=lane[k]['tag'],last_ms=(stamps[lane[k]['tag']]-origin)/MS,
                    latest_hold_ms=(stamps[lane[k]['tag']]-origin+250*MS)/MS,
                    first_status=j1['status'],second_status=j2['status'],first_release_ms=j1['release_ms'],
                    second_release_ms=j2['release_ms'],third_release_ms=j3['release_ms'],
                    missing_after=sum(j['status']=='missing_or_late_sample' for j in tail),
                    first_extra_release_ms=min(j['release_ms'] for j in rows if j['study_role']=='inserted')))
                lower=lane[max(0,k-2)]['release_ns']
                upper=j3['release_ns']+55*MS
                for task in rows:
                    if lower<=task['release_ns']<=upper:
                        windows.append(dict(slot=slot,chain_vehicle=v,tag=task['tag'],vehicle=task['vehicle'],
                            release_ms=task['release_ms'],visible_ns=task.get('visible_ns'),ready_ns=task.get('ready_ns'),
                            dispatch_ns=task.get('dispatch_ns'),dpu_start_ns=task.get('dpu_start_ns'),
                            dpu_done_ns=task.get('dpu_done_ns'),cutoff_ns=task.get('cutoff_ns'),
                            applied_version=task.get('sample_adopted_id'),status=task['status'],
                            adopted_ms=(stamps[task['tag']]-origin)/MS if task['tag'] in stamps else None))
                targets=[('terminal_first',j1),('terminal_second',j2)]
            else:
                targets=[]
            example=next((j for prev,j in zip(lane,lane[1:]) if prev['status']=='late_before_dpu' and
                j['tag'] in stamps and prev.get('visible_ns') is not None),None)
            if example and (slot==16 and v=='Drone16' or targets):
                targets.append(('recovers_after_one',example))
            for name,j in targets:
                tag=j['tag']
                visible=j.get('visible_ns')
                if visible is None:
                    forks.append(dict(slot=slot,vehicle=v,kind=name,tag=tag,known=False))
                    continue
                starts=[0] + [b for a,b in loaded if a<=visible<b]
                now=max(visible,max(starts))
                subset=[r for r in rows if r['release_ns']<=visible+65*MS and r.get('dispatch_ns',HORIZON)>=now
                        and r.get('input_end_ns',HORIZON)>=visible-70*MS]
                results={}
                for mode in 'ODP':
                    attempts,info=simulate(subset,jobs,mode,lambda t:durations.get(t,quantiles['middle']),ends,
                                           turnover=turns['middle'],begin=now,stop=visible+65*MS)
                    picked=attempts.get(tag)
                    results[mode]=(info['first_dispatch'],picked,attempts)
                for mode,(first,picked,attempts) in results.items():
                    other=results['O'][2]
                    forks.append(dict(slot=slot,vehicle=v,kind=name,tag=tag,known=True,mode=mode,first=first,
                        selected_ms=picked[0]/MS if picked else None,device_feasible=bool(picked and picked[2]),
                        peers_newly_late=sum(k!=tag and x[2] and k in attempts and not attempts[k][2] for k,x in other.items()),
                        peers_unresolved=sum(k!=tag and x[2] and k not in attempts for k,x in other.items()),
                        actual_dispatch_ms=j.get('dispatch_ns',0)/MS,original=j['status'],
                        allowed_start_ms=(j['cutoff_ns']-SERVICE-DELIVERY)/MS))
            if slot==16 and v=='Drone16':
                assert [(j['release_ms'],j['status']) for j in lane if 768<=j['release_ms']<=1192]==[
                    (768,'late_before_dpu'),(874,'adopted'),(980,'late_before_dpu'),
                    (1086,'late_before_dpu'),(1192,'missing_or_late_sample')]
                for j in lane:
                    if 550<=j['release_ms']<=1300:
                        examples.append(dict(**{k:j.get(k) for k in ('tag','release_ms','visible_ns','dispatch_ns','dpu_start_ns',
                            'dpu_done_ns','cutoff_ns','status','recovery_sample')},adopt_ms=(stamps[j['tag']]-origin)/MS
                            if j['tag'] in stamps else None))
    assert len(chain_rows)==78 and sum(r['missing_after'] for r in chain_rows)==14286
    for name,rows in [('historical_exact',exact),('historical_chains',chain_rows),('fixed_input',offline),
                      ('forks',forks),('drone16',examples),('historical_chain_windows',windows)]:
        emit(out/f'replay/{name}.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    conduct(p.parse_args().out)
