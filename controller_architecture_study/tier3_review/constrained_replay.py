"""Causal mixed-model EDF calendar and historical admission witnesses."""
import argparse
import csv
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from dataclasses import dataclass, replace
from heapq import heappop,heappush
from pathlib import Path

import numpy as np

from .complement_plan import OUT as OLD
from .constrained_flight import OUT
from .pilot_runtime import read, sha, write
from .prepare import RESULTS
from ..airsim_command_timing.gate_risk_audit import emit
from ..airsim_command_timing.gate_risk import gate_frame

US=1000
MS=1000
HORIZON=335*MS
LIMIT=300
DELIVERY=6*MS
HOLD=250*MS
MISSING=10**15
SOURCES={
 '48开发':RESULTS/'central_48_parallel_20261219_001/fleet48/development',
 '48正式':RESULTS/'central_48_parallel_20261219_001/fleet48/formal',
 '60旧策略':RESULTS/'central_60_continuity_20261219_001/formal',
 '60准入':RESULTS/'central_60_admission_next2_20261219_001/formal',
}
LIGHT=('fleet48_not_committed','frequency_not_admitted','frequency_withdrawn_ready')


@dataclass(frozen=True,slots=True)
class Job:
    tag:int
    lane:str
    rel:int
    ready:int
    due:int
    model:int
    base:bool
    next_release:int=MISSING


def queue(jobs,start,held,cost,gap,*,delivery=DELIVERY,first=None):
    """A nonpreemptive ready EDF queue. Snapshot and predicted successors are immutable."""
    pending=sorted(jobs,key=lambda j:(j.ready,j.tag))
    done={}
    holds=dict(held)
    prior={}
    i=0
    running=[]
    now=start
    while i<len(pending) or running:
        if not running:now=max(now,pending[i].ready)
        while i<len(pending) and pending[i].ready<=now:
            j=pending[i]
            heappush(running,(j.due,j.ready,j.tag,j))
            i+=1
        if first is not None and not done and any(x[2]==first for x in running):
            n=next(k for k,x in enumerate(running) if x[2]==first)
            node=running.pop(n)
            from heapq import heapify
            heapify(running)
            j=node[-1]
        else:
            _,_,_,j=heappop(running)
        earliest=max(now,j.ready,prior.get(j.lane,0))
        # A task explicitly early enough to sample can still need the preceding command.
        if earliest>now:
            future=replace(j,ready=earliest)
            pending.insert(bisect_right([x.ready for x in pending],earliest,i),future)
            continue
        end=earliest+cost[j.model]
        apply=end+delivery
        old=holds.get(j.lane)
        due=min(j.due,j.next_release,old+HOLD if old is not None else MISSING)
        slack=due-apply
        reason=('no_confirmed_old_command' if old is None else
                'device_or_handoff_queue' if slack<0 and j.ready+cost[j.model]+delivery<=due else
                'old_command_or_input' if slack<0 and old+HOLD<=due else 'input_or_deadline' if slack<0 else 'pass')
        done[j.tag]=dict(start=earliest,end=end,adopt_bound=apply,due=due,slack=slack,reason=reason)
        if reason=='pass':
            now=end+gap
            prior[j.lane]=apply
            if j.base:
                # A proved upper bound on adoption cannot extend the hold.
                # Device completion is an earliest possible adoption.
                holds[j.lane]=end
    return done


def pressure_tables(jobs,target,extra_at,extra_ready):
    original=next(j for j in jobs if j.tag==target)
    nxt=original.rel+106*MS
    keep=replace(original,model=25,next_release=nxt)
    model=replace(keep,model=26)
    freq=replace(keep,next_release=extra_at)
    mid=Job(-target,keep.lane,extra_at,extra_ready,min(extra_at+36*MS,nxt),25,False,nxt)
    common=[j for j in jobs if j.tag!=target]
    return dict(K=common+[keep],M=common+[model],H=common+[freq,mid])


def difference(tables,plans,target,stop,*,action):
    baseline=plans['K']
    table={j.tag:j for j in tables[action]}
    new=plans[action]
    shared=baseline.keys()&new.keys()
    changed={k for k in shared if any(new[k][f]!=baseline[k][f] for f in ('end','reason','due'))}
    changed.add(target)
    # Returning to the old busy/idle frontier before the boundary is required.
    unfinished=bool(any(table[k].rel>=stop-45*MS for k in changed))
    harmed=sorted(k for k in changed if baseline[k]['reason']=='pass' and new[k]['reason']!='pass')
    worsened=sorted(k for k in changed if baseline[k]['reason']!='pass' and new[k]['slack']<baseline[k]['slack'])
    guards=[]
    missing=False
    for lane in sorted({table[k].lane for k in changed}):
        affected=sorted((table[k] for k in changed if table[k].lane==lane),key=lambda j:j.rel)
        for edited in affected:
            later=sorted((j for j in table.values() if j.lane==lane and j.base and j.rel>edited.rel),
                         key=lambda j:j.rel)[:2]
            if len(later)<2:missing=True
            guards.extend(q.tag for q in later)
    keys=sorted(set(guards)|changed|({-target} if action=='H' else set()))
    issues=[(k,new[k]['reason'],new[k]['slack']) for k in keys if new[k]['reason']!='pass']
    old_issues=[(k,baseline[k]['reason'],baseline[k]['slack']) for k in keys if k in baseline and baseline[k]['reason']!='pass']
    reason=('closure_open' if unfinished or missing else
            'old_path_unprotected' if old_issues else 'new_loss' if issues else 'pass')
    return dict(ok=reason=='pass',reason=reason,changed=sorted(changed),guards=sorted(set(guards)),harmed=harmed,
                worsened=worsened,first_issue=min(issues,key=lambda r:table[r[0]].rel,default=None),
                first_old_issue=min(old_issues,key=lambda r:table[r[0]].rel,default=None),
                slack=min((new[k]['slack'] for k in keys),default=None))


def calculate(jobs,target,at,free,held,cost,gap,ready,delta=53,first=None,*,baseline=None):
    now=max(at+40,free)
    rel=next(j.rel for j in jobs if j.tag==target)
    mid=rel+delta*MS
    tables=pressure_tables(jobs,target,mid,mid+ready)
    k=baseline if baseline is not None else queue(tables['K'],now,held,cost,gap)
    plans={'K':k,'M':queue(tables['M'],now,held,cost,gap,first=first),
           'H':queue(tables['H'],now,held,cost,gap,first=first)}
    stop=at+HORIZON
    return tables,plans,{a:difference(tables,plans,target,stop,action=a) for a in ('M','H')}


def busy_stats(raw):
    z=sorted((j for j in raw['requests'] if 'dpu_start_ns' in j),key=lambda j:j['dpu_start_ns'])
    gaps=[(j['dpu_start_ns']-a['dpu_done_ns'])//US for a,j in zip(z,z[1:])
          if j.get('visible_ns',MISSING)<=a['dpu_done_ns'] and j['cutoff_ns']-a['dpu_done_ns']>8e6]
    ready=[(j['visible_ns']-j['release_ns'])//US for j in raw['requests'] if 'visible_ns' in j]
    def percent(z):
        return [int(np.percentile(z,k)) for k in (50,95,99)] if z else [0]*3
    return dict(busy_gap_us=percent(gaps),busy_count=len(gaps),ready_us=percent(ready),
                service_us=percent([j.get('ps_dpu_service_us',j['dpu_run_us']) for j in z]),
                dispatch_ns=percent([j.get('dispatch_choice_ns',0) for j in z]))


def committed(j,at,fixed):
    if j['study_role']=='base':
        return True
    if fixed:
        return True
    if j.get('retired_ns',MISSING)<=at and j['status'] in LIGHT:
        return False
    fb=j.get('fleet48_feedback',{})
    if fb.get('commit_ns',MISSING)<=at:
        return fb.get('kept',False)
    return j.get('input_begin_ns',MISSING)<=at or j.get('visible_ns',MISSING)<=at


def extract(raw,cfg):
    jobs=raw['requests']
    rel=[j['release_ns']//US for j in jobs]
    by={j['tag']:j for j in jobs}
    lanes=defaultdict(list)
    for j in jobs:lanes[j['vehicle']].append(j)
    base_neighbor={}
    all_next={}
    for v,z in lanes.items():
        active=[j for j in z if j['study_role']=='base']
        base_neighbor.update({a['tag']:b['release_ns']//US for a,b in zip(active,active[1:])})
        all_next.update({a['tag']:b['release_ns']//US for a,b in zip(z,z[1:])})
    ack=defaultdict(list)
    width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
    origin=raw['server_origin_ns']
    for j in jobs:
        if j.get('receipt_ns') is not None and j.get('adopt_server_ns') is not None:
            ack[j['vehicle']].append((j['receipt_ns']//US,(j['adopt_server_ns']-origin-width)//US,j['tag']))
    for z in ack.values():z.sort()
    active=sorted((j['dpu_start_ns']//US,j['tag']) for j in jobs if 'dpu_start_ns' in j)
    starts=[t for t,k in active]
    fixed=raw.get('fleet48_mode')!='online' and not cfg.get('case',{}).get('fleet60_next2',{}).get('frequency_admit',False)
    if any(j['status'] in LIGHT for j in jobs):
        # A not-committed candidate is never imported by its future status.
        fixed=False
    return jobs,rel,by,base_neighbor,all_next,ack,active,starts,fixed


def trial(path,cohort,cost,profile,limits):
    raw=read(path/'result.json')
    cfg=read(path/'config.json')
    c=cfg['case']
    wear=busy_stats(raw)
    jobs,rels,by,base_next,all_next,ack,active,starts,fixed=extract(raw,cfg)
    lane_ix={v:i for i,v in enumerate(c['vehicles'])}
    frames={v:gate_frame(c,i,3) for v,i in lane_ix.items()}
    h={}
    for j in jobs:
        h[j['vehicle'],j['release_ms']]=j
    edges=[]
    detailed=[]
    successors=[]
    nearest=[]
    rejected=[]
    events=Counter(j['status'] for j in jobs)
    handoff,slow_gap=profile['gap']
    nominal_ready,slow_ready=profile['ready']
    width=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])//US
    reserved=-1
    seen_gate=set()
    model_nominal={k:v[0] for k,v in cost.items()}
    model_slow={k:v[1] for k,v in cost.items()}
    for j in jobs:
        t=j['release_ns']//US
        v=j['vehicle']
        g=c['gate_times'][lane_ix[v]][2]*1000
        if j['study_role']!='base' or base_next.get(j['tag'])!=t+106*MS:
            continue
        if not g-795<=t/MS<=g+106:
            continue
        e=dict(source=cohort,trial=path.name,vehicle=v,gate=3,tag=j['tag'],wire_id=j['wire_id'],
            release_us=t,nominal_gate_ms=g,status=j['status'],wind_sign=c.get('wind_direction'),
            observed_model=j.get('inferred_model'),note='missing_visible',source_path=str(path),
            history_original_cutoff_us=j.get('cutoff_ns',0)//US,history_board_clock_width_us=width)
        edges.append(e)
        if not {'visible_ns','sample_server_ns','sample_adopted_id','position','velocity'}<=j.keys():
            continue
        at=j['visible_ns']//US
        aclk=bisect_right(ack[v],(at,MISSING,MISSING))-1
        center,normal,right,*_=frames[v]
        p=np.asarray(j['position'])
        z=np.asarray(j['velocity'])
        remain=float(normal@(center-p))
        eta=remain/max(float(z@normal),1.)*1000
        lat=float(right@(p-center))
        slope=float(right@z)
        threatened=(slope if lat>=0 else -slope)
        started=j.get('dispatch_ns',j.get('dpu_start_ns',MISSING))//US
        e.update(note='preliminary',at_us=at,dispatch_us=started,eta_ms=eta,side_m=lat,side_rate=slope,
                 state_class='shrinking' if threatened>.05 else 'other',previous=j['sample_adopted_id'],
                 raw_sha=sha(path/'config.json') if not limits.get('fast') else limits['config_sha'])
        if remain<=0:
            e['note']='already_crossed'
            continue
        if aclk<0 or ack[v][aclk][2]!=j['sample_adopted_id']:
            e['note']='unconfirmed_version'
            continue
        if at>=started:
            e['note']='cannot_change_after_dispatch'
            continue
        m=h.get((v,j['release_ms']+53))
        if m and committed(m,at,fixed):
            e['note']='midpoint_already_committed'
            continue
        if eta<56:
            e['note']='too_late_for_physical_response'
            continue
        held={}
        for lane,a in ack.items():
            k=bisect_right(a,(at,MISSING,MISSING))-1
            if k>=0: held[lane]=a[k][1]
        b=bisect_left(starts,at)-1
        running=active[b] if b>=0 and by[active[b][1]]['dpu_done_ns']//US>at else None
        pending=[]
        left=bisect_left(rels,at-55*MS)
        right_=bisect_left(rels,at+HORIZON)
        for k in jobs[left:right_]:
            ktag=k['tag']
            r=rels[ktag-1]
            if ktag!=j['tag'] and (not committed(k,at,fixed) or
               k.get('dispatch_ns',MISSING)//US<at or k.get('retired_ns',MISSING)//US<at):
                continue
            if m and ktag==m['tag']:continue
            vis=k.get('visible_ns',MISSING)//US
            clk=k.get('sample_server_ns',0)
            visible=vis<=at and clk>0
            available=vis if visible else max(at,r+nominal_ready)
            d=min(r+55*MS,(clk-raw['server_origin_ns'])//US-width+36*MS) if visible else r+36*MS
            next_ = base_next.get(ktag,MISSING)
            next_job=h.get((k['vehicle'],all_next.get(ktag,MISSING)//MS))
            if next_job and committed(next_job,at,fixed) and (m is None or next_job['tag']!=m['tag']):
                next_=min(next_,all_next[ktag])
            pending.append(Job(ktag,k['vehicle'],r,available,d,int(k['model']),k['study_role']=='base',next_))
        if not pending or len(pending)>LIMIT or not any(p.tag==j['tag'] for p in pending):
            e['note']='local_cap_or_missing'
            continue
        if running:
            ra=by[running[1]]
            mm=ra.get('inferred_model',ra['model'])
            free=max(at,running[0]+model_nominal[mm]+handoff)
            slow_free=max(at,running[0]+model_slow[mm]+slow_gap)
        else:
            free=at
            slow_free=at
        target=j['tag']
        e.update(jobs=len(pending),lanes=len({p.lane for p in pending}),running_tag=running[1] if running else None)
        observed=queue(pending,max(at+40,free),held,model_nominal,handoff)
        actual=j.get('receipt_ns') is not None and j.get('adoption_upper_ns',MISSING)<=j.get('cutoff_ns',0)
        e.update(history_pred_pass=observed[target]['reason']=='pass',history_real_pass=actual)
        tables,plans,dc=calculate(pending,target,at,free,held,model_nominal,handoff,nominal_ready)
        k=plans['K'][target]
        e.update(note='evaluated',K=k['reason']=='pass',M=dc['M']['ok'],H=dc['H']['ok'],K_slack_us=k['slack'],
                 M_slack_us=dc['M']['slack'],H_slack_us=dc['H']['slack'],H_reason=dc['H']['reason'],
                 H_issue=dc['H']['first_issue'],M_reason=dc['M']['reason'],M_issue=dc['M']['first_issue'],
                 H_affected=len(dc['H']['changed']),M_affected=len(dc['M']['changed']))
        # A pass at the single target is weaker than a pass for every
        # affected protected obligation in the union of the three trials.
        guards=set(dc['H']['guards']+dc['M']['guards']+dc['H']['changed']+dc['M']['changed'])
        e['K_protected']=all(plans['K'][tag]['reason']=='pass' for tag in guards)
        e['K_affected_obligations']=len(guards)
        e['K_min_protected_slack_us']=min((plans['K'][tag]['slack'] for tag in guards),default=None)
        e['H_first_old_issue']=dc['H']['first_old_issue']
        e['M_first_old_issue']=dc['M']['first_old_issue']
        def snapshot():
            return dict(e,device_source=str(path),confirmed_hold=held,free_us=free,
                        baseline_slots=[dict(tag=q.tag,lane=q.lane,rel=q.rel,ready=q.ready,due=q.due,
                        model=q.model,base=q.base,next_release=q.next_release) for q in pending],tables={
                a:[dict(tag=q.tag,lane=q.lane,model=q.model,ready=q.ready,due=plans[a][q.tag]['due'],base=q.base,
                        release=q.rel,actual_source_tag=q.tag if q.tag>0 else target) for q in tables[a]]
                for a in ('K','M','H')},verdict=dc)
        if e['K'] and e['M'] and e['H'] and (not nearest or abs(dc['H']['slack'])<nearest[0]):
            nearest=[abs(dc['H']['slack']),snapshot()]
        if e['K'] and e['M'] and not e['H'] and dc['H']['first_issue']:
            severity=abs(dc['H']['first_issue'][2])
            if not rejected or severity<rejected[0]:
                rejected=[severity,snapshot()]
        if not e['K'] or not e['M'] or e['H']:
            continue
        issue=dc['H']['first_issue']
        resource=issue and issue[1]=='device_or_handoff_queue' and dc['H']['reason']=='new_loss'
        e['resource_fork']=bool(resource)
        if not resource or width>max(1,abs(issue[2])):
            continue
        e['timing_rescue']=next((dt for dt in (47,59) if calculate(pending,target,at,free,held,
                    model_nominal,handoff,nominal_ready,dt,baseline=plans['K'])[2]['H']['ok']),None)
        slow=[replace(p,ready=max(at,p.rel+slow_ready)) if by[p.tag].get('visible_ns',MISSING)//US>at else p
              for p in pending]
        _,sp,sd=calculate(slow,target,at,slow_free,held,model_slow,slow_gap,slow_ready)
        e['slow_K']=sp['K'][target]['reason']=='pass'
        e['slow_M']=sd['M']['ok']
        e['slow_H']=sd['H']['ok']
        # A retained local fork also needs a separate extension. Only candidates
        # with the common trailing queue resolved can be counted here.
        stable=e['slow_K'] and e['slow_M'] and not e['slow_H'] and e['timing_rescue'] is None
        e['robust']=bool(stable and sd['H']['first_issue'] and sd['H']['first_issue'][0]==issue[0])
        e['chosen_disjoint']=bool(e['robust'] and at>=reserved and v not in seen_gate)
        if e['chosen_disjoint']:
            reserved=at+HORIZON
            seen_gate.add(v)
        for arm in ('K','M','H'):
            f=dc.get(arm,{})
            keep={target,abs(issue[0]),*f.get('guards',[]),*f.get('changed',[])}
            if arm=='H':keep.add(-target)
            for tag in sorted(keep & plans[arm].keys()):
                q=next(q for q in tables[arm] if q.tag==tag)
                successors.append(dict(trial=path.name,tag=target,arm=arm,checked_tag=tag,checked_vehicle=q.lane,
                    model=q.model,request_release_us=q.rel,ready_us=q.ready,guarded=tag in f.get('guards',[]),
                    **plans[arm][tag]))
        detailed.append(dict(snapshot(),target_issue=issue))
    if nearest:
        detailed.append(dict(nearest[1],boundary_control=True))
    if rejected:
        detailed.append(dict(rejected[1],diagnostic_reject=True))
    return edges,detailed,successors,wear,events,dict(
        trial=path.name,source=cohort,aircraft=len(lane_ix),planned=len(jobs),paths={
            k:dict(path=str(path/f'{k}.json'),present=(path/f'{k}.json').exists())
            for k in ('config','result','adoption_wire','tracks','wind','contact','gates')},
        result_sha256=sha(path/'result.json'),config_sha256=limits['config_sha'],origin_ns=raw['server_origin_ns'],
        clock_width_us=width,policy=raw['ready_policy'])


def calibration():
    old=read(OLD/'runtime/profile.json')['costs']
    costs={int(m):[round(v['median_us']),v['service_us']] for m,v in old.items()}
    profile={}
    # Development only. The two 60-aircraft records are prior pressure
    # calibration data and excluded from source counts below.
    for n,source in ((48,SOURCES['48开发']),(60,RESULTS/'central_60_admission_next2_20261219_001/technical')):
        files=sorted(source.glob('**/result.json'))
        if n==48:
            files=[f for f in files if f.parent.name.endswith('_C')]
        metrics=[busy_stats(read(f)) for f in files[:2]]
        if not metrics:
            raise FileNotFoundError(source)
        profile[n]=dict(gap=[round(np.median([r['busy_gap_us'][i] for r in metrics])) for i in (0,1)],
                        ready=[min(24000,round(np.median([r['ready_us'][i] for r in metrics]))) for i in (0,1)],
                        calibration=[str(f) for f in files[:2]], metrics=metrics)
    return costs,profile


def run(out,dest=None,test_limit=None):
    dest=dest or out/'replay'
    dest.mkdir(exist_ok=True,parents=True)
    costs,profile=calibration()
    index=[]; details=[]; witnesses=[]; successors=[]; ledger=[]; errors=[]
    for source,folder in SOURCES.items():
        files=sorted(folder.glob('**/config.json'))
        for f in files[:test_limit]:
            path=f.parent
            if not (path/'result.json').exists():
                index.append(dict(trial=path.name,source=source,result_sha256=None,config_sha256=sha(f),status='missing_result'))
                continue
            try:
                a,b,q,w,e,meta=trial(path,source,costs,profile[int(source[:2])],dict(fast=True,config_sha=sha(f)))
                index.append(dict(meta,**w,status_counts=dict(e),status='read'))
                ledger.extend(a); details.extend(b); successors.extend(q)
                witnesses.extend({k:v for k,v in x.items() if k not in ('tables','verdict')} for x in b)
                print(source,path.name,len(a),sum(x.get('note')=='evaluated' for x in a),
                      sum(bool(x.get('resource_fork')) for x in a),flush=True)
            except (KeyError,ValueError,AssertionError,OSError) as exc:
                errors.append(dict(trial=path.name,source=source,error=repr(exc)))
                print(source,path.name,repr(exc),flush=True)
    emit(dest/'source_index.csv',index)
    emit(dest/'opportunities.csv',ledger)
    emit(dest/'witnesses.csv',witnesses)
    emit(dest/'successors.csv',successors)
    write(dest/'device_candidates.json',details)
    write(dest/'calibration.json',dict(profiles=profile,cost_us=costs,errors=errors))
    synopsis=[]
    for source in SOURCES:
        z=[r for r in ledger if r['source']==source]
        synopsis.append(dict(source=source,planned_points=len(z),gates=len({(r['trial'],r['vehicle']) for r in z}),
            visible=sum('at_us' in r for r in z),evaluated=sum(r['note']=='evaluated' for r in z),
            K=sum(bool(r.get('K')) for r in z),M=sum(bool(r.get('M')) for r in z),
            K_protected=sum(bool(r.get('K_protected')) for r in z),
            old_path_blocks=sum(r.get('K') and r.get('M') and not r.get('H') and not r.get('K_protected') for r in z if 'K' in r),
            H=sum(bool(r.get('H')) for r in z),
            forks=sum(bool(r.get('resource_fork')) for r in z),robust=sum(bool(r.get('robust')) for r in z),
            disjoint=sum(bool(r.get('chosen_disjoint')) for r in z),statuses=dict(Counter(r['note'] for r in z)),
            original_prediction_mismatches=sum('history_pred_pass' in r and r['history_pred_pass']!=r['history_real_pass'] for r in z)))
    write(dest/'resources.json',synopsis)
    pressure=[]
    for chosen in details:
        cohort=chosen['source']
        j=[Job(**q) for q in chosen['baseline_slots']]
        prof=profile[int(cohort[:2])]
        cases=[('as_recorded',j,prof['gap'][0],prof['ready'][0]),
            ('all25_pressure_only',[replace(q,model=25) for q in j],prof['gap'][0],prof['ready'][0]),
            ('p95_handoff',j,prof['gap'][1],prof['ready'][1])]
        for source,jobs,gap,ready in cases:
            for delta in (47,53,59):
                tb,ds,v=calculate(jobs,chosen['tag'],chosen['at_us'],chosen['free_us'],chosen['confirmed_hold'],
                                  {k:c[0] for k,c in costs.items()},gap,ready,delta)
                pressure.append(dict(trial=chosen['trial'],tag=chosen['tag'],source=cohort,sensitivity=source,H_offset_ms=delta,
                    K=ds['K'][chosen['tag']]['reason']=='pass',M=v['M']['ok'],H=v['H']['ok'],
                    minimum_M_us=v['M']['slack'],minimum_H_us=v['H']['slack'],H_reason=v['H']['reason'],
                    H_first=v['H']['first_issue'],M_first=v['M']['first_issue']))
    emit(dest/'boundary_sensitivity.csv',pressure)
    print(synopsis,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--dest',type=Path)
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    run(a.out,a.dest,a.limit)
