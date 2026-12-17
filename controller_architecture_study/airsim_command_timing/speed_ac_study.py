"""Retimed true-DPU three-aircraft A/C experiment with per-speed static finalists."""
import argparse
from collections import Counter
from copy import deepcopy
from itertools import permutations, product
from math import ceil
from pathlib import Path
from statistics import mean, median

import numpy as np

from .collision_study import contact_journal
from .fullroute_plan import VEHICLES, reference, gates, write_json
from .gate_duration_teacher import native_window
from .gate_guard_audit import rotation
from .joint18_catalog import RESULTS
from .run_fullroute import fly, read
from .run_joint_policy import score
from .run_single_period_contrast import digest
from .turn_score import spatial_score


FORMAL=RESULTS/'central_strong_schedule_formal_20261208_001'
DEV=RESULTS/'central_strong_schedule_dev_20261208_001'
SPEEDS=(1.,1.25,1.5)
TAIL_MS=540
BUDGET=75000
HERE=Path(__file__).parent


def retime(case,k):
    c=deepcopy(case)
    c['route_finish_ms']=round(case['duration_ms']/k)
    c['duration_ms']=c['route_finish_ms']+TAIL_MS
    c['physical_gate_audit']=True
    for field in ('bends','gate_times'):
        c[field]=(np.array(case[field])/k).tolist()
    for old,layout in zip(case['layouts'],c['layouts']):
        for z in layout['segments']:
            z['start_time']/=k; z['duration']/=k
            z['coefficients']=(np.array(z['coefficients'])*k**np.arange(6)).tolist()
        last=layout['segments'][-1]
        p=reference(old,old['duration']); v=reference(old,old['duration'],1)*k
        # Extensions continue on the existing final straight. The physical QP/DNN
        # lookahead still uses 20 intervals of 0.1 s through the observation tail.
        layout['segments'].append(dict(start_time=old['duration']/k,duration=3.,
            heading_orientation=last['heading_orientation'],coefficients=np.c_[p,v,np.zeros((3,4))].tolist()))
        layout['duration']=old['duration']/k+3.
    return c


def physical_budget(case):
    entries=[]
    for k in (*SPEEDS,5.,10.):
        best=(0.,0,0.,0)
        for i,r in enumerate(case['layouts']):
            for p in r['segments']:
                t=np.linspace(0.,p['duration'],1001)
                acc=np.array([np.polynomial.polynomial.polyval(t,np.polynomial.polynomial.polyder(x,2)) for x in p['coefficients']])*k*k
                axis,j=np.unravel_index(np.argmax(abs(acc[:2])),acc[:2].shape)
                if abs(acc[axis,j])>best[0]:
                    best=(float(abs(acc[axis,j])),i,float(p['start_time']+t[j]),int(axis))
        peak,plane,t,axis=best
        entries.append(dict(k=k,speed_mps=1.6*k,original_route_s=24/k,peak_axis_mps2=peak,
                            excess_over_6=max(0.,peak-6),aircraft=VEHICLES[plane],axis=axis,
                            peak_x_m=float(reference(case['layouts'][plane],t)[0]),
                            min_bend_radius_m=(1.6*k)**2/3))
    return entries


def table(case,configs,optional=False):
    rows=[]; horizon=case['duration_ms']
    for i,(p,m) in enumerate(configs):
        for t in range(case['initial_phase_ms'][i],horizon,p):
            segment=2*sum(t>=b*1000 for _,b in case['bends'][i])+int(any(a*1000<=t<b*1000 for a,b in case['bends'][i]))
            base=dict(vehicle=case.get('vehicles',VEHICLES)[i],release_ms=t,period_ms=p,model=m,priority=i,segment=segment)
            rows.append(base)
            if optional and t+180<horizon:
                rows.append(dict(base,release_ms=t+90,optional=True))
    return sorted(rows,key=lambda r:(r['release_ms'],r['priority']))


def nominations(case,plan,budget,fixed_candidates=None):
    horizon=case['duration_ms']; costs=plan['costs']; errors=plan['phase_mse']
    def prices(c):
        return sum(ceil((horizon-phase)/p)*costs[str(m)]['api_us'] for phase,(p,m) in zip(case['initial_phase_ms'],c))
    def local(c):
        # One release per plane in any 55-ms window; zero phases make their
        # coincident start the exact maximum, not merely an upper bound.
        return sum(costs[str(m)]['service_us']+80 for _,m in c)
    assert case['initial_phase_ms']==[0,0,0]
    valid=lambda c:prices(c)<=budget and local(c)<=6000 and all(p+55<=250 for p,_ in c)
    weights=[]; unit=[]
    for bends in case['bends']:
        turn=sum(b-a for a,b in bends)
        weights.append(dict(straight=horizon/1000-turn,entry=turn/2,exit=turn/2))
        quality={m:sum(w*mean(errors[f'{s}/{d}'][str(m)] for d in ('outward','other'))
                       for s,w in weights[-1].items())/(horizon/1000) for m in range(1,19)}
        frontier=[m for m in quality if not any(costs[str(j)]['api_us']<=costs[str(m)]['api_us'] and quality[j]<=quality[m]
                  and (costs[str(j)]['api_us']<costs[str(m)]['api_us'] or quality[j]<quality[m]) for j in quality)]
        unit.append([(p,m,quality[m]) for p in range(70,196,5) for m in frontier
                     if valid(((p,m),(195,5),(195,5)))])
    picks={}
    if fixed_candidates is None:
        fixed_candidates={n:tuple(zip(*plan['fixed_specs'][n])) for n in ('mixed','small80','fixed105')}
    for n,c in fixed_candidates.items():
        if valid(c): picks[n]=c
    modes={False:None,True:None}; counts=Counter()
    for a,b,c in product(*unit):
        cfg=tuple((p,m) for p,m,_ in (a,b,c)); reserve=prices(cfg)
        if reserve>budget or local(cfg)>6000: continue
        mixed=len(set(cfg))>1; counts['heterogeneous' if mixed else 'uniform']+=1
        if cfg in picks.values(): continue
        key=(a[2]+b[2]+c[2],reserve,tuple(m for p,m in cfg),tuple(p for p,m in cfg))
        old=modes[mixed]
        if old is None or key<old[0]: modes[mixed]=(key,cfg)
    for name,mode in (('uniform_ranked',False),('mixed_ranked',True)):
        if modes[mode]: picks[name]=modes[mode][1]
    result={name:dict(config=c,reserve_us=prices(c),service_55ms_us=local(c),jobs=table(case,c)) for name,c in picks.items()}
    return dict(tables=result,per_plane_nominations=[len(x) for x in unit],joint_checked=dict(counts),weights=weights)


def freeze(out,budget=BUDGET):
    out.mkdir(parents=True,exist_ok=True)
    old=read(FORMAL/'joint_policy_freeze.json'); dev=read(DEV/'joint_policy_freeze.json')
    checks=[]; rates={}
    for k in SPEEDS:
        a,b=(retime(p['case'],k) for p in (dev,old))
        for route in (a,b):
            for i,r in enumerate(route['layouts']):
                source=(dev if route is a else old)['case']['layouts'][i]
                window=native_window(r)
                for sec in (0.,*[(x+y)/2 for x,y in (dev if route is a else old)['case']['bends'][i]],23.7):
                    ref=window.window(sec/k,horizon=1,include_body_rates=False)[0]
                    for d,key in enumerate(('position','velocity','acceleration')):
                        np.testing.assert_allclose(getattr(ref,key),reference(source,sec,d)*k**d,atol=1e-9)
                x=[reference(r,t) for t in np.linspace(0,r['duration']-1,4201)]
                for offset in (0.,.02):
                    trace=[dict(host_ns=j*10_000_000,position=(p+[0,offset,0]).tolist()) for j,p in enumerate(x)]
                    vals=[spatial_score(trace,0,r,reference(r,t)[0])['equivalent_cm'] for t,_ in route['bends'][i]]
                    np.testing.assert_allclose(vals,[100*offset]*2,atol=.005)
                    checks.append(dict(k=k,source='dev' if route is a else 'formal',aircraft=VEHICLES[i],offset_m=offset,scores=vals))
        rates[str(k)]=dict(dev=a,formal=b,nominations=nominations(a,old,budget),
                          Cdev=table(a,[(180,9)]*3,True),Cformal=table(b,[(180,9)]*3,True))
    data=dict(rates=rates,calibration='configs/thrust_calibration.json',budget_us=budget,tail_ms=TAIL_MS,
              costs=old['costs'],phase_mse=old['phase_mse'],price_per_100us=old['price_per_100us'],
              dev_starts=[old['initial_conditions'][i] for i in (0,4)],formal_starts=old['initial_conditions'],
              speed_order=[list(x) for x in permutations(map(str,SPEEDS))],feasibility=physical_budget(old['case']),score_checks=checks,
              inputs={str(p):digest(p) for p in (FORMAL/'joint_policy_freeze.json',DEV/'joint_policy_freeze.json')})
    path=out/'freeze.json'
    if path.exists(): raise FileExistsError(path)
    write_json(path,data)


def freeze_equal_time(parent,out,k):
    original=read(parent/'freeze.json')
    key=str(k); profile=original['rates'][key]
    budget=round(original['budget_us']/k)
    old=read(FORMAL/'joint_policy_freeze.json')
    profile['nominations']=nominations(profile['dev'],old,budget)
    original.update(budget_us=budget,rates={key:profile},speed_order=[[key]]*6,
                    comparison='Equal nominal-route DPU allowance per second; reuse the 1x result',
                    primary_freeze_sha256=digest(parent/'freeze.json'))
    out.mkdir(parents=True,exist_ok=True)
    path=out/'freeze.json'
    if path.exists(): raise FileExistsError(path)
    write_json(path,original)


def flight_score(path,case,costs,*,raw_data=None):
    if not all((path/f).is_file() for f in ('result.json','adoption_audit.json','tracks.json','contact.json')):
        return dict(finished=False,timing=False,contact=None,error=read(path/'failure.json') if (path/'failure.json').exists() else 'missing files')
    raw_data=read(path/'result.json') if raw_data is None else raw_data
    cfg=read(path/'config.json')
    tracks=read(path/'tracks.json')
    result=score(path,raw=raw_data,cfg=cfg,tracks=tracks)
    origin=raw_data['server_origin_ns']; vehicles=case.get('vehicles',VEHICLES)
    first_sim={v:next((r['sim_ns'] for r in tracks.get(v,[]) if r['host_ns']>=origin-15_000_000),None) for v in vehicles}
    events=[e for e in read(path/'contact.json')['events'] if first_sim.get(e['vehicle']) is not None
            and e['sim_ns']>=first_sim[e['vehicle']]]
    bar_events=[e for e in events if e['object_name'].startswith('FullRoute_')]
    cutoff=min((e['sim_ns'] for e in events),default=float('inf'))
    gate_points=[]; values=[]; tail=[]
    limit=case['route_finish_ms']; speeds={}
    for i,vehicle in enumerate(vehicles):
        lane=[r for r in tracks[vehicle] if r['host_ns']>=raw_data['server_origin_ns'] and r['sim_ns']<cutoff]
        for gate,margin in zip(gates(case,i),result['quality'][vehicle]['gates']['margin_by_gate_m']):
            if margin is not None:
                gate_points.append(dict(vehicle=vehicle,gate=gate.index,cm=margin*100))
        if lane:
            last=list(gates(case,i))[-1]; axis=rotation(last.orientation)[:,0]
            tail.append(float(axis@(np.array(lane[-1]['position'])-last.center))>.62)
            speeds[vehicle]=median(r['velocity'][0] for r in lane)
        spans=case.get('score_spans_m')
        for j,(l,h) in enumerate(spans[i] if spans else case['bends'][i],1):
            v=spatial_score(lane,origin,case['layouts'][i],l,h) if spans else spatial_score(
                lane,origin,case['layouts'][i],reference(case['layouts'][i],l)[0])
            values.append(dict(vehicle=vehicle,bend=j,**v))
    inferred=[j for j in raw_data['requests'] if 'dpu_run_us' in j]
    waits=[(j['dpu_start_ns']-j['ready_ns'])/1e6 for j in inferred]
    decisions=[r['joint_decision']['decision_us'] for r in raw_data['requests'] if 'joint_decision' in r]
    deadline_ms=cfg['deadline_ms']
    slack=[(min(j['cutoff_ns'],j['release_ns']+deadline_ms*1e6)-j['adoption_upper_ns'])/1e6 for j in inferred
           if j.get('status')=='adopted' and 'adoption_upper_ns' in j]
    unknown_contact=any(r['collision'] for v,lane in tracks.items() for r in lane if v in vehicles and r['host_ns']>=origin)
    finished=(not events and not unknown_contact and len(gate_points)==4*len(vehicles) and len(tail)==len(vehicles) and all(tail)
              and all(q['gates']['aperture_crossings']==4 for q in result['quality'].values()))
    timing=result['clock_consistent'] and result['on_time']==result['planned'] and result['dpu_us']<=result['budget_us']
    reserved=sum(costs[str(r['model'])]['api_us'] for r in raw_data['requests'] if r['status']!='unused_opportunity')
    return dict(finished=finished,timing=timing,contact=bool(events) if events or not unknown_contact else None,
                events=events,bar_events=bar_events,gate_points=gate_points,turns=values,
                min_cm=min(g['cm'] for g in gate_points) if finished else None,
                bend_cm=mean(x['equivalent_cm'] for x in values) if all('equivalent_cm' in x for x in values) else None,
                dpu_us=result['dpu_us'],dpu_us_per_s=result['dpu_us']*1000/limit,
                accounted_reservation_us=reserved,budget_us=result['budget_us'],
                actual_minus_reservation_us=result['dpu_us']-reserved,
                dpu_us_per_active_s=result['dpu_us']*1000/case['duration_ms'],
                route_dpu_us=sum(r['dpu_run_us'] for r in inferred if r['release_ms']<limit),
                tail_dpu_us=sum(r['dpu_run_us'] for r in inferred if r['release_ms']>=limit),
                queue_ms=dict(median=median(waits),maximum=max(waits)) if waits else None,
                adoption_slack_ms=dict(minimum=min(slack),median=median(slack)) if slack else None,
                decision_us=max(decisions,default=0),online={k:result[k] for k in ('added_updates','decisions','contested','different_from_edf','models')},
                planned=result['planned'],on_time=result['on_time'],clock_consistent=result['clock_consistent'],
                saturated_requests=sum(bool(r.get('saturated_input_channels',0)) for r in inferred),
                denied=Counter(r['status'] for r in raw_data['requests']),forward_speed_mps=speeds)


def run(out,args):
    import airsim
    f=read(out/'freeze.json'); profiles=f['rates']; costs=f['costs']
    supplements=out/'static_neighbors_freeze.json'
    if supplements.exists():
        for k,new in read(supplements).items():
            profiles[k]['nominations']['tables'].update(new)
    args.joint18=True; args.jump_options=('-b','192.168.125.1')
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    log=(args.blocks or out/'Blocks_speed')/'Saved/Logs/Blocks.log'
    def run_one(name,speed,route,mode,setup,jobs):
        case=deepcopy(profiles[speed][route]); case['initial_offsets']=setup
        path=out/name
        if path.exists():
            r=flight_score(path,case,costs)
            if (path/'result.json').is_file() and not (path/'flight_score_recomputed.json').exists():
                write_json(path/'flight_score_recomputed.json',r)
            return r
        cfg=dict(costs=costs,ready_policy='edf' if mode=='A' else 'joint18_v1')
        if mode=='C': cfg.update(phase_mse=f['phase_mse'],bends=case['bends'],price_per_100us=f['price_per_100us'],joint_dispatch='sigma')
        start=log.stat().st_size
        try:
            fly(args,client,path,case,jobs,f['budget_us'],joint18=cfg,mode='PIPE')
        except Exception as e:
            path.mkdir(exist_ok=True); write_json(path/'failure.json',dict(error=repr(e)))
        finally:
            events=contact_journal(log,start)
            write_json(path/'contact.json',dict(events=events))
            with log.open('rb') as src:
                src.seek(start); (path/'contact.log').write_bytes(src.read())
        r=flight_score(path,case,costs); write_json(path/'flight_score.json',r)
        print(name,{k:r.get(k) for k in ('finished','timing','contact','bend_cm','min_cm','on_time','dpu_us','error')},flush=True)
        if r['contact'] is None and isinstance(r.get('error'),dict):
            transport=(path/'board.log').read_text(encoding='utf-8',errors='replace') if (path/'board.log').exists() else ''
            if any(x in transport for x in ('No route to host','Connection timed out','Connection refused','Connection reset')):
                raise ConnectionError(f'Board transport lost at {name}; preserve the attempt before resuming')
        return r
    choices={}; boards={}
    for speed,p in profiles.items():
        boards[speed]=selected={}; tag=speed.replace('.','p')
        dev_c=[run_one(f'dev_{tag}_C_{i+1}',speed,'dev','C',s,p['Cdev']) for i,s in enumerate(f['dev_starts'])]
        candidates=p['nominations']['tables']
        pairs={name:[] for name in candidates}
        for i,start in enumerate(f['dev_starts']):
            ordered=list(candidates.items())
            if i: ordered.reverse()
            for name,row in ordered:
                pairs[name].append(run_one(f'dev_{tag}_{name}_{i+1}',speed,'dev','A',start,row['jobs']))
        pairs['C']=dev_c
        eligible=[n for n in p['nominations']['tables'] if all(r['finished'] and r['timing'] and r['bend_cm'] is not None for r in pairs[n])]
        key=lambda n:(-mean(r['min_cm'] for r in pairs[n]),mean(r['dpu_us'] for r in pairs[n]),n)
        if eligible:
            best=min(mean(r['bend_cm'] for r in pairs[n]) for n in eligible)
            ordered=sorted((n for n in eligible if mean(r['bend_cm'] for r in pairs[n])<=best+1),key=key)
        else:
            ordered=sorted(p['nominations']['tables'],key=lambda n:(-sum(r['finished'] for r in pairs[n]),
                sum(r.get('planned',1)-r.get('on_time',0) for r in pairs[n]),
                mean([r['bend_cm'] for r in pairs[n] if r['finished'] and r.get('bend_cm') is not None] or [1.e9]),
                sum((r.get('dpu_us') or 100000) for r in pairs[n]),n))
        chosen=ordered[0]; choices[speed]=dict(name=chosen,qualified=bool(eligible),runner_up=ordered[1] if len(ordered)>1 else None)
        selected.update(pairs)
    write_json(out/'dev_selection.json',dict(choices=choices,flights=boards))
    calendar=[]
    for b,order in enumerate(f['speed_order']):
        for k in order:
            for arm in ('AC' if (b+list(profiles).index(k))%2==0 else 'CA'):
                r=profiles[k]; name=choices[k]['name']
                fixed=table(r['formal'],r['nominations']['tables'][name]['config'])
                calendar.append(dict(id=f'formal_{b+1:02d}_{k.replace(".","p")}_{arm}',block=b+1,k=k,arm=arm,
                                     jobs=fixed if arm=='A' else r['Cformal']))
    write_json(out/'formal_freeze.json',calendar)
    for r in calendar:
        run_one(r['id'],r['k'],'formal',r['arm'],f['formal_starts'][r['block']-1],r['jobs'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','run','neighbors','equal-time')); p.add_argument('out',type=Path)
    p.add_argument('--sim-host',default='192.168.77.1'); p.add_argument('--port',type=int,default=41593)
    p.add_argument('--binary'); p.add_argument('--jump',default='vitis-vm'); p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    p.add_argument('--blocks',type=Path); p.add_argument('--base',type=Path)
    p.add_argument('--rate',type=float,choices=(1.25,1.5))
    a=p.parse_args()
    if a.action=='freeze': freeze(a.out)
    elif a.action=='run': run(a.out,a)
    elif a.action=='equal-time':
        if a.base is None or a.rate is None: p.error('equal-time requires --base and --rate')
        freeze_equal_time(a.base,a.out,a.rate)
    else:
        f=read(a.out/'freeze.json'); fixed=read(FORMAL/'joint_policy_freeze.json')['fixed_specs']; supplement={}
        for k,r in f['rates'].items():
            known=r['nominations']['tables']; extra={}; case=r['dev']
            for name,(period,models) in fixed.items():
                if name in known: continue
                for step in range(5,41,5):
                    c=list(zip([p+step for p in period],models)); j=table(case,c)
                    reserve=sum(f['costs'][str(z['model'])]['api_us'] for z in j)
                    if reserve<=f['budget_us'] and max(p for p,m in c)+55<=250:
                        extra[name+'_tail_fit']=dict(config=c,reserve_us=reserve,jobs=j,reason='first common 5 ms increment paying for observation tail')
                        break
            supplement[k]=extra
        write_json(a.out/'static_neighbors_freeze.json',supplement)
