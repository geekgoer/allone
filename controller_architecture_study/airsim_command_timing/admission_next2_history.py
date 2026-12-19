"""Reconcile the historical 60-aircraft campaign and calibrate busy service."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from heapq import heappop, heappush
from pathlib import Path

import numpy as np

from .continuity_plan import DEFAULT as HISTORY, ROOT
from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .run_fullroute import read


DEFAULT = ROOT/'central_60_admission_next2_20261219_001'
MS = 1_000_000
SERVICE = 1_355_000


def load(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def stats(values):
    return dict(n=len(values), median=int(np.median(values)), mean=int(np.mean(values)),
                p95=int(np.percentile(values,95)), p99=int(np.percentile(values,99)))


def batches(requests):
    inserted=[j for j in requests if j['study_role']=='inserted']
    if not inserted:
        return None,None,set(),{}
    first_by_lane={}
    for j in inserted:
        first_by_lane.setdefault(j['vehicle'],j['release_ns'])
    first=min(first_by_lane.values())
    early={v for v,r in first_by_lane.items() if r<first+106*MS}
    stop=min(r for v,r in first_by_lane.items() if v not in early)
    return first,stop,early,first_by_lane


def forecast(jobs, states, start, profile, *, at=None, exclude=0, first=0, slow=False):
    step,infer=profile['step_ns'],profile['infer_ns']
    ready=profile['slow_ready_ns' if slow else 'ready_ns']
    margin=profile['margin_ns']
    holds={v:s[0] for v,s in states.items()}
    adopted={}
    refs={j['tag']:j for j in jobs}
    now_at=start if at is None else at
    when={j['tag']:j.get('visible_ready',max(now_at,j['release_ns']+ready)) for j in jobs}
    ordered=sorted((when[tag],tag) for tag in refs if tag not in (exclude,first))
    outcomes={}
    queue=[]
    now,depth,k=start,0,0

    def run(tag):
        nonlocal now,depth
        j=refs[tag]
        lane=j['vehicle']
        begin=max(now,when[tag],adopted.get(lane,0))
        depth=depth if begin==now else 0
        bucket=sum(depth>=n for n in (1,2,4,8,16))
        end=begin+infer+6*MS+margin[bucket]
        due=min(j['due'],holds.get(lane) or j['due'])
        if end>=due:
            outcomes[tag]=(0,due,due-end)
            if 'visible_ready' not in j and end<j['due']:
                now=begin+step
                depth+=1
            return
        outcomes[tag]=(end,due,due-end)
        now=begin+step
        depth+=1
        adopted[lane]=end
        if j['study_role']=='base':
            holds[lane]=max(holds.get(lane,0),j['release_ns']+250*MS)

    if first:
        run(first)
    while k<len(ordered) or queue:
        if not queue and ordered[k][0]>now:
            now=ordered[k][0]
            depth=0
        while k<len(ordered) and ordered[k][0]<=now:
            at,tag=ordered[k]
            heappush(queue,(refs[tag]['due'],at,tag))
            k+=1
        run(heappop(queue)[2])
    return outcomes


def compare(jobs, states, free, horizon, target, kind, profile, slow=False, at=None):
    refs={j['tag']:j for j in jobs}
    if target not in refs:
        return dict(verdict='target_unavailable')
    promote=kind=='promote'
    before=forecast(jobs,states,free,profile,at=at,exclude=0 if promote else target,slow=slow)
    after=forecast(jobs,states,free,profile,at=at,first=target if promote else 0,slow=slow)
    losses=[j for j in jobs if j['tag']!=target and j['due']<=horizon and before[j['tag']][0] and
            not after[j['tag']][0]]
    result=dict(verdict='accepted',losses=';'.join(str(j['tag']) for j in losses),
                slack_ns=after[target][2],base_debt=sum(j['tag']!=target and j['due']<=horizon and
                    j['study_role']=='base' and not before[j['tag']][0] for j in jobs))
    if not after[target][0]:
        result['verdict']='cannot_finish'
    elif promote and before[target][0]:
        result['verdict']='no_reorder_needed'
    elif losses and (not promote or len(losses)>1 or losses[0]['study_role']!='base'):
        result['verdict']='new_loss'
    elif losses:
        donor=losses[0]
        h,version=states.get(donor['vehicle'],(0,0))
        b1,b2=donor['b1'],donor['b2']
        f1,d1,_=after.get(b1,(0,0,0))
        f2,d2,_=after.get(b2,(0,0,0))
        result.update(donor=donor['tag'],b1=b1,b2=b2,hold_ns=h,
                      b1_due_ns=min(h,d1),b1_end_ns=f1,b2_due_ns=d2,b2_end_ns=f2,
                      b2_survives_missed_b1=bool(f2 and f2<h))
        if not(version and donor.get('visible_ready') and donor.get('misses_since_adoption')==0):
            result['verdict']='uncertain_donor'
        elif ((b1 and not 0<f1<min(h,d1)) or (b2 and not 0<f2<d2) or
              (not b1 and h<21600*MS) or (b1 and not b2 and refs[b1]['release_ns']+250*MS<21600*MS)):
            result['verdict']='successor_loss'
    return result


def counterfactual(out, history):
    """Freeze observed input at each decision; earlier approvals only reserve demand."""
    dest=out/'replay'
    calibration=read(dest/'calibration.json')
    profiles={'old':dict(calibration,step_ns=SERVICE,infer_ns=SERVICE,margin_ns=[0]*6),
              'mean':dict(calibration,margin_ns=[0]*6),'margin':calibration}
    trials=load(history/'analysis/formal_trials.csv')
    moves=defaultdict(list)
    for e in load(dest/'historical_protection.csv'):
        moves[e['id']].append((int(e['time_ns']),int(e['selected']),int(e['displaced'] or 0)))
    result=[]
    horizon_checks=[]
    for t in trials:
        if t['arm'] not in ('LD','LP','EP'):
            continue
        raw=read(history/'formal'/f'slot_{int(t["slot"]):02d}'/t['id']/'result.json')
        rows=raw['requests']
        releases=[j['release_ns'] for j in rows]
        a,b,_,_=batches(rows)
        lane=defaultdict(list)
        for j in rows:
            lane[j['vehicle']].append(j)
        ack=defaultdict(list)
        ack_times={}
        width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
        for v,items in lane.items():
            b1=b2=0
            for offset in range(len(items)-1,-1,-1):
                j=items[offset]
                j.update(b1=b1,b2=b2,original_next=items[offset+1]['release_ns'] if offset+1<len(items) else 10**18)
                if j['study_role']=='base':
                    b1,b2=j['tag'],b1
                if 'receipt_ns' in j:
                    ack[v].append((j['receipt_ns'],j['adopt_server_ns']-raw['server_origin_ns']-width+250*MS,j['tag']))
            ack[v].sort()
            ack_times[v]=[r[0] for r in ack[v]]
        active=sorted((j['dpu_start_ns'],j['dpu_done_ns']) for j in rows if 'dpu_start_ns' in j)
        starts=[r[0] for r in active]
        candidates=[(j['release_ns']-4*MS,j['tag'],0,'insert') for j in rows
                    if j['study_role']=='inserted' and a<=j['release_ns']<b]
        candidates.extend((at,tag,donor,'promote') for at,tag,donor in moves[t['id']])
        selected=defaultdict(set)
        for at,tag,old_donor,kind in sorted(candidates):
            horizon=at+212*MS
            original=rows[tag-1]
            if old_donor:
                other=rows[old_donor-1]
                tail=other['b2'] or other['b1']
                if tail:
                    horizon=max(horizon,rows[tail-1]['release_ns']+55*MS)
            states={}
            for v in lane:
                offset=bisect_left(ack_times[v],at)-1
                states[v]=ack[v][offset][1:] if offset>=0 else (0,0)
            running_index=bisect_left(starts,at)-1
            running=active[running_index][0] if running_index>=0 and active[running_index][1]>at else None
            common=[]
            for j in rows[bisect_left(releases,at-55*MS):bisect_left(releases,horizon)]:
                visible=j.get('visible_ns',10**18)<=at
                ended=min(j.get('dispatch_ns',10**18),j.get('dispatch_guard_ns',10**18),
                          j.get('input_end_ns',10**18) if 'visible_ns' not in j else 10**18)
                if j['tag']!=tag and ended<at:
                    continue
                if j['tag']==tag and kind=='promote' and not visible:
                    raise AssertionError('historical dispatch target was not yet visible')
                job=dict(j,due=min(j['original_next'],j['cutoff_ns'] if visible else j['release_ns']+36*MS))
                if visible:
                    job['visible_ready']=j['ready_ns']
                common.append(job)
            for name,profile in profiles.items():
                jobs=common if kind=='promote' else [j for j in common if j['tag']==tag or
                    j['study_role']=='base' or j['tag'] in selected[name]]
                free=max(at+profile['infer_ns']//2,running+profile['step_ns']) if running is not None else at
                v=compare(jobs,states,free,horizon,tag,kind,profile,at=at)
                normal=v['verdict']
                if normal=='accepted' and name=='margin':
                    v=compare(jobs,states,free,horizon,tag,kind,profile,True,at)
                if kind=='insert' and v['verdict']=='accepted':
                    selected[name].add(tag)
                actual=lambda k: rows[k-1]['status'] if k else ''
                # This status is used only after prediction to quantify error.
                result.append(dict(id=t['id'],block=t['block'],arm=t['arm'],dataset='train' if int(t['block'])<=5 else 'holdout',
                    kind=kind,profile=name,tag=tag,vehicle=original['vehicle'],at_ns=at,
                    shadow_actual=original['status'],original_donor=old_donor,orig_b1=rows[old_donor-1]['b1'] if old_donor else 0,
                    b1_actual=actual(v.get('b1')),b2_actual=actual(v.get('b2')),n=len(jobs),normal=normal,**v))
                # Measure whether trouble can move beyond the online horizon.
                # Sample the first request of each first-wave lane, then check
                # every historical promotion with a named likely donor.
                if name!='margin' or not (old_donor or kind=='insert' and original['release_ns']<a+106*MS):
                    continue
                extended=list(jobs)
                extended.extend(dict(j,due=min(j['original_next'],j['release_ns']+36*MS))
                    for j in rows[bisect_left(releases,horizon):] if j['study_role']=='base')
                unbounded=compare(extended,states,free,22140*MS+55*MS,tag,kind,profile,at=at)
                if unbounded['verdict']=='accepted':
                    unbounded=compare(extended,states,free,22140*MS+55*MS,tag,kind,profile,True,at)
                horizon_checks.append(dict(id=t['id'],block=t['block'],kind=kind,tag=tag,
                    local_verdict=v['verdict'],full_verdict=unbounded['verdict'],local_jobs=len(jobs),
                    full_jobs=len(extended),local_horizon_ns=horizon,full_losses=unbounded.get('losses')))
    emit(dest/'counterfactual.csv',result)
    summary=Counter((r['kind'],r['dataset'],r['profile'],r['verdict']) for r in result)
    emit(dest/'counterfactual_summary.csv',[dict(kind=k,dataset=d,profile=p,verdict=v,n=n)
         for (k,d,p,v),n in sorted(summary.items())])
    emit(dest/'counterfactual_horizon_check.csv',horizon_checks)
    print('Counterfactual decisions:',len(result), 'profiles:', len(profiles),flush=True)


def main(out, history):
    dest=out/'replay'
    dest.mkdir(exist_ok=True, parents=True)
    trials=load(history/'analysis/formal_trials.csv')
    assert len(trials)==30 and sum(int(r['planned']) for r in trials)==402606
    assert sum(int(r['on_time']) for r in trials)==324126
    protection=[r for r in load(history/'analysis/formal_protection_events.csv') if r['reason']=='1']
    assert len(protection)==97
    emit(dest/'historical_protection.csv',protection)
    periods=Counter()
    chains, chain_detail, examples, first_windows = [], [], [], []
    spans=defaultdict(list)
    visibility = []
    for t in trials:
        raw=read(history/'formal'/f'slot_{int(t["slot"]):02d}'/t['id']/'result.json')
        rows=raw['requests']
        a,b,early,lane_first=batches(rows)
        block=int(t['block'])
        group='train' if block in (4,5) else 'holdout'
        starts=sorted((r for r in rows if 'dpu_start_ns' in r),key=lambda j:j['dpu_start_ns'])
        current=[]
        for left,right in zip(starts,starts[1:]):
            start,end,nxt=left['dpu_start_ns'],left['dpu_done_ns'],right['dpu_start_ns']
            if right['visible_ns']<=end and end+SERVICE+6*MS<right['cutoff_ns']:
                assert start<=end<=nxt
                step=nxt-start
                current.append(step)
                spans[group,'turnover'].append(nxt-end)
                spans[group,'inference'].append(end-start)
                for n in (1,2,4,8,16,32):
                    if len(current)>=n:
                        spans[group,n].append(sum(current[-n:]))
            else:
                current.clear()
        if group=='train':
            visibility.extend(r['visible_ns']-r['release_ns'] for r in rows if 'visible_ns' in r)
        if t['arm'] not in ('LD','LP'):
            continue
        cmd=load(history/'analysis/per_trial'/f'{t["id"]}_commands.csv')
        lanes=defaultdict(list)
        for r in cmd:
            lanes[r['vehicle']].append(r)
        first_batch=[r for r in rows if r['study_role']=='inserted' and a<=r['release_ns']<b]
        arrivals=sorted(j['visible_ns'] for j in rows if 'visible_ns' in j)
        departures=sorted(j.get('dispatch_guard_ns',j.get('dispatch_ns',10**18)) for j in rows if 'visible_ns' in j)
        for r in first_batch:
            first_windows.append(dict(id=t['id'],block=block,arm=t['arm'],tag=r['tag'],vehicle=r['vehicle'],
               release_ms=r['release_ns']/MS,first_ms=a/MS,second_ms=b/MS,visible=r.get('visible_ns'),status=r['status']))
        for v,jobs in lanes.items():
            last=max((i for i,j in enumerate(jobs) if j['on_time']=='True'),default=-1)
            if last+2>=len(jobs):
                continue
            start=float(jobs[last+1]['release_ms'])*MS
            anchor=float(jobs[last]['adopt_ms'])*MS if last>=0 else 0
            if anchor+250*MS>=21600*MS:
                continue
            period='before' if start<a else 'first_batch' if start<b else 'later'
            periods[t['arm'],period]+=1
            chains.append(dict(id=t['id'],block=block,arm=t['arm'],vehicle=v,first_group=v in early,
                before_own=start<lane_first[v],period=period,release_ms=start/MS,actual_gap_ms=anchor/MS+250,
                first_status=jobs[last+1]['outcome'],second_status=jobs[last+2]['outcome'],
                first_role=jobs[last+1]['role'],second_role=jobs[last+2]['role'],
                first_tag=jobs[last+1]['tag'],last_adopt_ms=anchor/MS,first_ms=a/MS,second_ms=b/MS))
            if period=='first_batch' and start<lane_first[v]:
                for ordinal,cmd_row in enumerate(jobs[last+1:last+3],1):
                    j=rows[int(cmd_row['tag'])-1]
                    at=j.get('visible_ns')
                    guard=j.get('dispatch_guard_ns',j.get('dispatch_ns'))
                    slack=None if guard is None else j['cutoff_ns']-guard-SERVICE-6*MS
                    queue=(bisect_right(arrivals,at)-bisect_left(departures,at)) if at is not None else None
                    chain_detail.append(dict(id=t['id'],block=block,arm=t['arm'],vehicle=v,ordinal=ordinal,
                        tag=j['tag'],release_ns=j['release_ns'],visible_ns=at,guard_ns=guard,
                        hold_ns=j.get('hold_limit_ns'),cutoff_ns=j.get('cutoff_ns'),start_slack_ns=slack,
                        queue_at_visible=queue,wait_ns=guard-at if guard is not None and at is not None else None,
                        status=j['status'],previous=j.get('sample_adopted_id')))
        if int(t['slot'])==3:
            for tag in (2175,2176,2177,2246):
                examples.append(rows[tag-1])
    assert [periods['LD',k] for k in ('before','first_batch','later')]==[9,40,15]
    assert sum(n for (m,_),n in periods.items() if m=='LP')==68
    assert sum(r['arm']=='LD' and r['period']=='first_batch' and r['before_own'] for r in chains)==40
    emit(dest/'historical_terminal.csv',chains)
    emit(dest/'historical_first_batch_misses.csv',chain_detail)
    emit(dest/'historical_first_batch.csv',first_windows)
    assert examples[-1]['tag']==2246 and examples[-1]['status']=='late_before_dpu'
    write_json(dest/'drone53.json',examples)
    mean_step=round(stats(spans['train',1])['mean']/1000)*1000
    summary=[]
    for (group,n),values in spans.items():
        row=dict(dataset=group,window=n,**stats(values))
        if isinstance(n,int):
            row.update(p95_under_old_ns=max(0,row['p95']-n*SERVICE),
                       p95_under_mean_ns=max(0,row['p95']-n*mean_step))
        summary.append(row)
    emit(dest/'service_calibration.csv',summary)
    # Estimate one cumulative margin by depth. Do not add a per-job tail bound.
    margins=[max(0,int(np.percentile(spans['train',n],85))-n*mean_step) for n in (1,2,4,8,16,32)]
    margins=list(np.maximum.accumulate(margins).astype(int))
    config=dict(step_ns=mean_step,infer_ns=stats(spans['train','inference'])['median'],
                ready_ns=int(np.percentile(visibility,50)),slow_ready_ns=int(np.percentile(visibility,90)),
                margin_ns=[int(x) for x in margins],margin_percentile=85,
                history='/'.join(history.parts),train_blocks=[4,5],holdout_blocks=[6,7,8])
    write_json(dest/'calibration.json',config)
    print('Historical planned/adopted: 402606/324126. Terminal LD: 9/40/15. LP: 68. Promotions: 97.')
    print(config)
    counterfactual(out,history)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    p.add_argument('--history',type=Path,default=HISTORY)
    a=p.parse_args()
    main(a.out,a.history)
