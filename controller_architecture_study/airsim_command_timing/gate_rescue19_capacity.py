"""Estimate 45-way device demand from the actual three-aircraft schedules and service measurements."""
import argparse
from collections import defaultdict
import csv
import heapq
import json
from pathlib import Path
import shutil

import numpy as np

from .base19_trials import BUDGET_US
from .gate_rescue19 import ANCHOR, MODELS, WINDOW, aligned, anchor, crossing_contact, lane, read
from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .route_gust_audit import wind_evidence
from .run_fullroute import track_metrics
from .run_single_period_contrast import digest

HORIZON=22140
N=45


def load(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def measured_costs(out):
    groups=defaultdict(list)
    for row in load(out/'analysis/command_adoptions.csv'):
        if row['valid']=='True' and row['service_us'] and row['dpu_us']:
            groups[int(row['model'])].append((int(row['dpu_us']),int(row['service_us']),
                                             (float(row['ready_ms'])-int(row['release_ms']))*1000))
    prior=load(out.parent/'central_phase_capacity_20261218_001/offline/seven_costs.csv')
    historical={int(r['model']):r for r in prior}
    profile=read(out/'runtime/seven_profile.json')['costs']
    costs={}
    for m in MODELS:
        p=profile[str(m)]; h=historical[m]; items=groups[m]
        med=np.median(items,axis=0) if items else [float(h['api_p50_us']),float(h['service_p50_us']),24000]
        costs[m]=dict(model=m,n=len(items),api_us=round(med[0]),service_us=round(med[1]),ready_us=max(0,round(med[2])),
                      reservation_api_us=p['api_us'],reservation_service_us=p['service_us']+80,
                      source='current flight valid commands' if items else 'historical board mixed replay; ready reservation')
    return costs


def fixed_model(action):
    if action=='A': return 19,106
    if action=='Equal': return 19,99
    parts=action[1:].split('/')
    return (int(parts[0]) if len(parts)==2 else 19,int(parts[-1]))


def whole(action):
    return 'F'+(action[1:]+'/106' if action.startswith('M') else action[1:])


def make_jobs(action,k=45,mixed=False):
    rows=[]; events=[]
    for i in range(N):
        phase=i*106//N
        if mixed and i>=k:
            seq,a,b=lane('A',phase,HORIZON)
        elif action.startswith(('B','M')):
            # Batches shift the reservation window only. No shifted wind
            # or shifted physical trajectory is assumed by this estimate.
            group=i//k; batches=(N+k-1)//k; delta=(2*group-batches+1)*1000
            seq,a,b=lane(action,phase,HORIZON,(WINDOW[0]+delta,WINDOW[1]+delta))
            events.extend(((a,1),(b,-1)))
        else:
            model,period=fixed_model(action)
            seq=[(t,period,model) for t in range(i*period//N,HORIZON,period)]
        rows.extend((t*1000,min(36000,p*1000)-6000,m,i) for t,p,m in seq)
    overlap=0; count=0
    for _,change in sorted(events):
        count+=change; overlap=max(overlap,count)
    return rows,overlap


def integrate(start,end,queries):
    total=np.r_[0,np.cumsum(end-start)]
    index=np.searchsorted(end,queries,side='right')
    clipped=np.minimum(index,len(start)-1)
    return total[index]+np.where(index<len(start),np.clip(queries-start[clipped],0,end[clipped]-start[clipped]),0)


def replay(jobs,costs,reserved):
    # Earliest device deadline among available inputs; a started whole
    # inference occupies the serial device to completion.
    waiting=[]
    def parameters(q):
        t,due,model,plane=q
        c=costs[model]
        ready=t+(24000 if reserved else c['ready_us'])
        return (ready,t+due,t,plane,model,c['reservation_service_us'] if reserved else c['service_us'],
                c['reservation_api_us'] if reserved else c['api_us'])
    arrivals=sorted(map(parameters,jobs))
    idx=0; time=0; missed=[]; records=[]
    while idx<len(arrivals) or waiting:
        if not waiting and arrivals[idx][0]>time: time=arrivals[idx][0]
        while idx<len(arrivals) and arrivals[idx][0]<=time:
            ready,due,t,i,m,service,api=arrivals[idx]
            heapq.heappush(waiting,(due,t,i,m,ready,service,api)); idx+=1
        due,t,i,m,ready,service,api=heapq.heappop(waiting)
        start=time; time+=service
        records.append((start,time,t,ready,due,api))
        if time>due: missed.append((i,t,m,time-due))
    a=np.array(records,dtype=np.int64)
    out=dict(requests=len(a),service_ms=float(np.sum(a[:,1]-a[:,0])/1000),api_ms=float(a[:,5].sum()/1000),
             service_demand_pct=float(np.sum(a[:,1]-a[:,0])/HORIZON*.1),
             max_wait_ms=float(np.max(a[:,0]-a[:,3])/1000),min_slack_ms=float(np.min(a[:,4]-a[:,1])/1000),
             misses=len(missed),first_miss=missed[0] if missed else None,old_api_budget_ok=bool(a[:,5].sum()<=BUDGET_US))
    for ms in (45,100,180):
        width=ms*1000
        t=np.unique(np.maximum(0,np.r_[a[:,0],a[:,1]-width]))
        busy=integrate(a[:,0],a[:,1],t+width)-integrate(a[:,0],a[:,1],t)
        out[f'peak_busy_{ms}ms_pct']=float(max(busy)*100/width)
        order=np.argsort(a[:,2],kind='stable')
        rel=a[order,2]; work=np.r_[0,np.cumsum((a[:,1]-a[:,0])[order])]
        end=np.searchsorted(rel,rel+width,side='left')
        begin=np.searchsorted(rel,rel,side='left')
        out[f'peak_released_{ms}ms_pct']=float(max(work[end]-work[begin])*100/width)
    return out


def capacity(out):
    costs=measured_costs(out); emit(out/'analysis/device_costs.csv',list(costs.values()))
    passed=sorted({r['role'] for r in load(out/'analysis/per_plane.csv') if r.get('clean_finish')=='True' and r.get('admitted_valid')=='True'})
    local=[a for a in passed if a.startswith(('B','M'))]
    scenarios={a:(a,45,False) for a in ('A','F53','F57','F60','F90','Equal',*(f'F{m}/106' for m in MODELS if m!=19))}
    for action in local:
        for k in (9,27,45):
            scenarios[f'{action}_overlap{k}']=(action,k,False)
        full=whole(action); scenarios[f'fixed_nine_{full}']=(full,9,True)
        scenarios.setdefault(full,(full,45,False))
        low=costs[19]['api_us']; seq,*_=lane(action,23,HORIZON)
        target=sum(costs[m]['api_us'] for _,_,m in seq)
        eq=min(range(53,107),key=lambda p:(abs(len(range(23%p,HORIZON,p))*low-target),-p))
        scenarios[f'{action}_equal_api_F{eq}']=(f'F{eq}',45,False)
    output=[]
    for label,(action,k,mix) in scenarios.items():
        jobs,overlap=make_jobs(action,k,mix)
        for bounded in (False,True):
            stats=replay(jobs,costs,bounded)
            output.append(dict(scenario=label,action=action,N=N,window_max_active=overlap,model_mixture=mix,
                               basis='calibrated reservation' if bounded else 'observed median estimate',**stats))
    emit(out/'analysis/capacity.csv',output)
    return output


def reproduction(out):
    """Compare the original 45-lane hazard with all the three-lane base flights."""
    old,i=anchor()
    originals=[v for k,v in enumerate(old['vehicles']) if old['layouts'][k]==old['layouts'][i]
               and old['initial_offsets'][k]==old['initial_offsets'][i]]
    runs=[(ANCHOR,originals,'historical_45')]
    for r in load(out/'analysis/per_plane.csv'):
        if r['role'] in ('A','A2') and r['known']=='True':
            runs.append((Path(r['evidence']),[r['aircraft']],'current_3'))
    # Old trace is loaded once. Each new trial is released before the next.
    rows=[]; old_returns=None
    for path in dict.fromkeys(p for p,v,g in runs):
        lines=[(v,g) for p,v,g in runs if p==path]
        cfg=read(path/'config.json'); case=cfg['case']; raw=read(path/'result.json')
        tracks=read(path/'tracks.json'); contact=read(path/'contact.json')
        origin=read(path/'start_clock.json')['release_origin_ns']
        w=read(path/'wind.json')
        wind=wind_evidence(w,dict(Drone2=tracks[next(iter(tracks))]),origin,dict(wind=w['schedule']),30)
        returns=[s['return_ms'] for s in wind['steps']]
        if path==ANCHOR: old_returns=returns
        for vehicles,kind in lines:
            for v in vehicles:
                j=case['vehicles'].index(v)
                jobs=[r for r in raw['requests'] if r['vehicle']==v and WINDOW[0]<=r['release_ms']<WINDOW[1]]
                hit=next((r for r in contact['events'] if r['vehicle']==v and '_3_' in r['object_name']),None)
                lo,hi=crossing_contact(tracks[v],hit,origin)
                states={str(t):aligned(tracks[v],origin+t*1_000_000) for t in (0,8400,8800,9300,9500)}
                latencies=[(r['adopt_server_ns']-origin)/1e6-r['release_ms'] for r in jobs if r.get('adopt_server_ns')]
                waits=[(r['dpu_start_ns']-r['ready_ns'])/1e6 for r in jobs if r.get('dpu_start_ns')]
                entry=dict(trial=str(path),kind=kind,aircraft=v,phase_ms=case['initial_phase_ms'][j],
                           rod=hit['object_name'] if hit else None,contact_lo_ms=lo,contact_hi_ms=hi,
                           window_adoption_p50_ms=float(np.median(latencies)) if latencies else None,
                           window_adoption_p95_ms=float(np.percentile(latencies,95)) if latencies else None,
                           window_wait_p95_ms=float(np.percentile(waits,95)) if waits else None,
                           wind_return_max_error_ms=wind['max_error_ms'],
                           wind_return_difference_old_ms=max(abs(a-b) for a,b in zip(old_returns,returns)) if old_returns else None,
                           cross_run_wind_matches=bool(old_returns and max(abs(a-b) for a,b in zip(old_returns,returns))<=20 and w['schedule']==read(ANCHOR/'wind.json')['schedule']))
                net=track_metrics(tracks[v],case,j,None)['margin_by_gate_m'][2]
                entry['third_cm']=100*net if net is not None else None
                for t,state in states.items():
                    if state:
                        entry.update({f'{t}_y_m':state['position'][1],f'{t}_vy_mps':state['velocity'][1]})
                rows.append(entry)
    emit(out/'analysis/anchor_comparison.csv',rows)


def confirmation_gate(out):
    d=out/'analysis'
    path=d/'confirmation_selection.json'
    if not path.is_file(): return dict(eligible=False,reason='no eligible local action before confirmation')
    action=read(path)['holdout_action']
    planes=[r for r in load(d/'per_plane.csv') if r['stage']=='confirmation' and r['role']==action]
    pairs=[r for r in load(d/'paired_outcomes.csv') if r['stage']=='confirmation' and r['action']==action]
    rescued=[r for r in pairs if r['wind']=='-1' and r['outcome']=='rescue']
    clean=[r for r in planes if r['clean_finish']=='True' and r['admitted_valid']=='True' and r['wind_valid']=='True']
    return dict(eligible=len(rescued)>=3 and len(clean)==6,action=action,reverse_rescues=len(rescued),
                clean_valid=len(clean),planned=6,rescue_slots=[int(r['slot']) for r in rescued],
                reason='threshold met' if len(rescued)>=3 and len(clean)==6 else 'frozen repeated rescue threshold not met')


def freeze_native(out):
    gate=confirmation_gate(out); write_json(out/'analysis/confirmation_gate.json',gate)
    if not gate['eligible']: return
    folder=out/'native_replay'
    if (folder/'replay_freeze.json').exists(): return
    folder.mkdir(exist_ok=False)
    action=gate['action']; fixed=read(out/'analysis/confirmation_selection.json')['fixed_action']
    vectors=[]; scenarios={}; sources=[]
    for index,slot in enumerate(gate['rescue_slots'][:2],1):
        trial=out/f'slot_{slot:02d}'/f'rescue_{slot:02d}'
        raw=read(trial/'result.json')
        rows=[r for r in raw['requests'] if r['status']=='adopted' and r.get('raw237')]
        source=dict(trial=str(trial),sha256=digest(trial/'result.json'))
        sources.append(source)
        by=defaultdict(list)
        for r in rows:
            vector=len(vectors); vectors.append(r['raw237'])
            by[r['vehicle']].append((r['release_ms']*1000,vector,r))
        for arm,configuration,k in (('all_high',whole(action),45),('best_fixed',fixed,45),('staged',action,9)):
            jobs,_=make_jobs(configuration,k)
            frozen=[]
            lanes=sorted(by)
            for release,due,model,plane in jobs:
                stream=by[lanes[plane%len(lanes)]]
                # Match route time to the closest observed RAW237 packet.
                # The sources remain actual measured inputs, not new flights.
                _,vector,r=min(stream,key=lambda x:abs(x[0]-release))
                ready=release+max(0,(r['ready_ns']-r['release_ns'])//1000)
                frozen.append(dict(vehicle=plane,priority=plane,release_us=release,ready_us=ready,model=model,
                                   input=vector,source_tag=r['tag'],source_vehicle=r['vehicle'],device_due_us=release+due))
            frozen.sort(key=lambda r:(r['ready_us'],r['release_us'],r['priority']))
            for tag,r in enumerate(frozen,1): r['id']=tag
            name=f'source{index}_{arm}_buffered1'
            path=folder/(name+'.json')
            write_json(path,dict(jobs=frozen,edf=True,record_output=True))
            scenarios[name]=dict(sha256=digest(path),input_source=source,action=configuration)
    assert len(vectors)<10000
    with (folder/'raw237.bin').open('xb') as f:
        np.array([len(vectors)],dtype='<u4').tofile(f)
        np.array(vectors,dtype='<f4').tofile(f)
    binary=out.parent/'central_45_seven_segment_20261216_001/runtime/capacity_replay'
    shutil.copyfile(binary,folder/'capacity_replay')
    names=['capacity_replay','raw237.bin',*(name+'.json' for name in scenarios)]
    (folder/'SHA256SUMS.txt').write_text(''.join(f'{digest(folder/n)}  {n}\n' for n in names),encoding='ascii',newline='\n')
    write_json(folder/'replay_freeze.json',dict(scenarios=scenarios,sources=sources,private_staging=True,
               duration_us=HORIZON*1000,vectors_sha256=digest(folder/'raw237.bin'),binary_sha256=digest(binary)))


def audit_native(out):
    folder=out/'native_replay'; plan=read(folder/'replay_freeze.json'); rows=[]
    assert digest(folder/'raw237.bin')==plan['vectors_sha256']
    for name,spec in plan['scenarios'].items():
        path=folder/(name+'.json'); assert digest(path)==spec['sha256']
        jobs={r['id']:r for r in read(path)['jobs']}
        log=folder/(name+'.jsonl')
        if not log.exists():
            rows.append(dict(scenario=name,state='not_run',planned=len(jobs))); continue
        with log.open(encoding='utf-8') as f:
            header=json.loads(next(f))
            assert header['buffered'] and tuple(r['id'] for r in header['metadata']['models'])==MODELS
            raw=[json.loads(line) for line in f]
        assert len({r['id'] for r in raw})==len(raw) and all(r['id'] in jobs for r in raw)
        succeeded=[r for r in raw if r['outcome']=='completed']
        assert all(r['model']==jobs[r['id']]['model'] for r in succeeded)
        misses=[r for r in raw if r['outcome']!='completed' or r['end_us']>jobs[r['id']]['device_due_us']]
        rows.append(dict(scenario=name,state='complete' if len(raw)==len(jobs) else 'incomplete',planned=len(jobs),
                         completed=len(succeeded),expired=sum(r['outcome']=='expired_before_service' for r in raw),
                         device_misses=len(misses)+len(jobs)-len(raw),api_ms=sum(r['api_end_us']-r['api_start_us'] for r in succeeded)/1000,
                         service_ms=sum(r['service_us'] for r in succeeded)/1000,
                         max_ready_wait_ms=max((r['begin_us']-jobs[r['id']]['ready_us'] for r in raw),default=0)/1000,
                         evidence=str(log),sha256=digest(log)))
    emit(out/'analysis/native_capacity.csv',rows)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path)
    p.add_argument('--native',choices=('freeze','audit'))
    args=p.parse_args()
    if args.native=='freeze': freeze_native(args.out)
    elif args.native=='audit': audit_native(args.out)
    else:
        capacity(args.out)
        reproduction(args.out)
        write_json(args.out/'analysis/confirmation_gate.json',confirmation_gate(args.out))


if __name__=='__main__': main()
