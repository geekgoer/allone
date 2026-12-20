"""Replay local decisions using only then-visible data and unchanged flight records."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from heapq import heappop, heappush
from pathlib import Path

import numpy as np

from .pilot_offline import HISTORY, TIMES, phase
from .pilot_runtime import OUT, read, write
from ..airsim_command_timing.gate_risk_audit import emit


RESULTS=HISTORY.parent
OPTIONS={'keep':(25,),'once26':(26,),'once30':(30,),'twice25':(25,25),'twice28':(28,28)}


def edf(ready,now):
    """Nonpreemptive single DPU. Values in integer microseconds."""
    todo=sorted(ready); queue=[]; end={}; start={}; i=0
    while i<len(todo) or queue:
        if not queue:now=max(now,todo[i][0])
        while i<len(todo) and todo[i][0]<=now:
            r,d,k,c=todo[i]; heappush(queue,(d,k,c)); i+=1
        _,k,c=heappop(queue); start[k]=now; now+=c; end[k]=now
    return start,end


def peak(intervals,window):
    from ..airsim_command_timing.parallel48_audit import peak as roll
    return roll([(a*1000,b*1000) for a,b in intervals],window)


def run(out,dest):
    dest.mkdir(parents=True,exist_ok=True)
    frozen=read(out/'offline/freeze.json'); records=defaultdict(dict)
    for r in frozen['records']:
        if r['core'] and r['arm']=='A' and r['index'] is not None:records[r['trial']][r['tag']]=r
    p=RESULTS/'central_tier3_policy_review_20261220_001/held_results.csv'
    with p.open(encoding='utf-8') as f:
        prior={r['window_ms']:{k:float(r[k]) for k in ('once26','twice25','twice28','slow30')}
               for r in csv.DictReader(f) if r['trial']=='pooled'}
    with (dest.parent/'offline/all_models_errors.csv').open(encoding='utf-8') as f:
        grouped={(r['trial'],int(r['tag'])):r['group'] for r in csv.DictReader(f) if r['model']=='19'}
    p99=read(out/'runtime/profile.json')['costs']; cost={int(m):r['service_us']+80 for m,r in p99.items()}
    median={int(m):r['median_us'] for m,r in p99.items()}
    candidate_rows=[]; choices=[]; runtime=[]
    for trial,by_tag in records.items():
        raw=read(HISTORY/'fleet48/formal'/trial/'result.json'); jobs=raw['requests']; origin=raw['server_origin_ns']
        def cost_of(j):return cost[j['model']]
        real=[(j['visible_ns']//1000,j['cutoff_ns']//1000-6000,j['tag'],cost_of(j)) for j in jobs if 'visible_ns' in j and 'cutoff_ns' in j]
        nominal={j['tag']:(j['release_ns']//1000+24000,j['release_ns']//1000+30000,j['tag'],cost_of(j)) for j in jobs}
        by={j['tag']:j for j in jobs}; lanes=defaultdict(list)
        for j in jobs:lanes[j['vehicle']].append(j['tag'])
        order={v:{k:i for i,k in enumerate(tags)} for v,tags in lanes.items()}
        for policy in ('historical','fixed26','switch','new_only'):
            assigned={q:(TIMES[policy][phase(by_tag[q]['tau_s'])] if q in by_tag else 25)
                      if policy!='historical' else by[q]['model'] for _,_,q,_ in real}
            inputs=[(r,d,q,cost[assigned[q]]) for r,d,q,_ in real]
            start,end=edf(inputs,0); intervals=sorted((a,end[q],q,assigned[q]) for q,a in start.items())
            starts=[a for a,_,_,_ in intervals]; possible=0; rush=0
            for visible,due,q,_ in inputs:
                pos=bisect_right(starts,visible)-1
                if pos<0:continue
                a,b,peer,m=intervals[pos]
                if a<visible<b and cost[m]>cost[assigned[q]] and by[q]['vehicle']!=by[peer]['vehicle']:
                    possible+=1; rush+=int(due<b+cost[assigned[q]])
            runtime.append(dict(trial=trial,policy=policy,jobs=len(inputs),service_us=sum(x[-1] for x in inputs),
                 deadline_misses=sum(end[q]>due for _,due,q,_ in inputs),min_slack_us=min(due-end[q] for _,due,q,_ in inputs),
                 shorter_arrivals_under_longer_estimated=possible,deadline_pressure_among_intersections=rush,
                 **{f'peak{w}_us':peak([(a,b) for a,b,_,_ in intervals],w) for w in (53,106,180)}))
        for tag,meta in by_tag.items():
            j=by[tag]; visible=j.get('visible_ns')
            if visible is None:continue
            now=visible//1000; release=j['release_ns']//1000; due=j['cutoff_ns']//1000-6000
            tags=lanes[j['vehicle']]; index=order[j['vehicle']][tag]; follow=tags[index+1:index+3]
            if len(follow)!=2:continue
            # Running work and completed work are facts visible at the trigger.
            # All future readiness uses the original 24 ms envelope. At most
            # two successors of every lane are pending in this 250 ms check.
            known=[x for x in jobs if x.get('dpu_start_ns',10**20)<=visible<x.get('dpu_done_ns',-1)]
            busy=max([now]+[max(now,x['dpu_start_ns']//1000+cost_of(x)) for x in known])
            fixed=[]; ids=set()
            for x in jobs:
                if x['release_ns']//1000>release+265000:break
                q=x['tag']; rel=x['release_ns']//1000
                if q==tag or rel+55000<now or x.get('dpu_start_ns',10**20)<=visible:continue
                if x.get('visible_ns',10**20)<=visible and x.get('cutoff_ns'):
                    row=(x['visible_ns']//1000,x['cutoff_ns']//1000-6000,q,cost_of(x))
                else:row=nominal[q]
                fixed.append(row); ids.add(q)
            window=(min(500,100*(int(meta['tau_s']*10)+1))-100,min(500,100*(int(meta['tau_s']*10)+1)))
            historic=prior[f'({window[0]},{window[1]}]']; state=grouped[trial,tag]; outward=state in ('single_out','multi_out')
            predictions={'keep':None,'once26':historic['once26'],'once30':historic['slow30'],
                         'twice25':historic['twice25'],'twice28':historic['twice28']}
            # Compare against the same local calendar with a normal-cost control.
            base=(now,due,tag,cost[25]); bst,ben=edf([*fixed,base],busy)
            dmap={q:d for _,d,q,_ in fixed}; rows=[]
            for name,models in OPTIONS.items():
                added=(now,due,tag,cost[models[0]]); second=0
                extra=[]
                if len(models)==2:
                    # Future fresh input cannot become available before release;
                    # the 24 ms conservative ready reservation is not an oracle.
                    rel2=release+53000; second=-tag
                    next_rel=by[follow[0]]['release_ns']//1000
                    extra=[(rel2+24000,min(rel2+36000,next_rel)-6000,second,cost[models[1]])]
                ss,ee=edf([*fixed,added,*extra],busy)
                touched={q for q in ids if ss[q]!=bst[q] or ee[q]!=ben[q]}
                affected={by[q]['vehicle'] for q in touched}|{j['vehicle']}
                protected=set(follow)
                for v in affected-{j['vehicle']}:
                    last=max((q for q in touched if by[q]['vehicle']==v),key=lambda q:by[q]['release_ns'])
                    after=lanes[v][order[v][last]+1:order[v][last]+3]
                    protected.update(after[:2])
                bad=len([q for q in touched|protected if q in ee and ee[q]>dmap[q] and ee[q]>ben[q]])
                target_safe=ee[tag]<due and (not extra or ee[second]<extra[0][1])
                # Any propagation to the far edge invalidates this local result.
                closure=not any(by[q]['release_ns']//1000>=release+215000 for q in touched)
                feasible=target_safe and not bad and closure and all(q in ee for q in protected)
                src_time=meta['gate_ms']; latest=max(ee[tag],ee.get(second,0))+6000
                rows.append(dict(trial=trial,vehicle=j['vehicle'],tag=tag,action=name,decision_us=now,
                    tau_ms=1000*meta['tau_s'],outward=outward,cost_us=sum(median[m] for m in models),
                    incremental_us=sum(median[m] for m in models)-median[25],loss=predictions[name],
                    feasible=feasible,reason='accepted_calendar' if feasible else 'target_deadline' if not target_safe else
                        'peer_or_successor' if bad else 'closure_or_missing_successor',affected=len(affected),
                    peer_wait_us=max([0]+[ss[q]-bst[q] for q in touched if by[q]['vehicle']!=j['vehicle']]),
                    next2_min_slack_us=min((dmap[q]-ee[q] for q in protected if q in ee),default=None),
                    forecast_apply_us=latest,before_observed_gate_after_review=None if src_time is None else latest<src_time*1000))
            eligible=[r for r in rows if r['feasible'] and r['loss'] is not None and r['cost_us']<=2*median[25]]
            time=min(eligible,key=lambda r:(r['loss'],r['cost_us'])) if eligible else rows[0]
            pick=lambda arm:next((r for r in eligible if r['action']==arm),rows[0])
            state_time=next((r for r in eligible if r['action']=='twice28'),time)
            selected={'time':time,'outward':pick('once30') if outward else pick('once26'),
                      'time_and_state':state_time if outward and phase(meta['tau_s'])!=0 else time}
            for kind,chunk in selected.items():
                alternatives=sorted((r for r in eligible if r is not chunk),key=lambda r:(r['loss'],r['cost_us']))
                choices.append(dict(chunk,policy=kind,second=alternatives[0]['action'] if alternatives else None,
                    gain_vs_once26=None if chunk['loss'] is None else historic['once26']-chunk['loss']))
            candidate_rows.extend(rows)
        del raw,jobs
    emit(dest/'shadow_options.csv',candidate_rows); emit(dest/'shadow_choices.csv',choices)
    emit(dest/'historical_device_load.csv',runtime)
    write(dest/'shadow_summary.json',dict(options=len(candidate_rows),decisions=len(choices)//3,
        rejection=dict(Counter(r['reason'] for r in candidate_rows)),
        chosen={p:dict(Counter(x['action'] for x in choices if x['policy']==p)) for p in ('time','outward','time_and_state')},
        interpretation='Independent what-if installations. Historical device summary uses observed releases, no synthetic flight results.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=OUT); p.add_argument('--dest',type=Path)
    a=p.parse_args();run(a.out,a.dest or a.out/'analysis/shadow')
