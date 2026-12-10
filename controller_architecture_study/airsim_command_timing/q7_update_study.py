"""Q7 development triage and prospective equal-budget schedule tests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
import sys
from threading import Lock

import numpy as np
import scipy

# Load the QP runtime's numerical packages first, then expose the existing
# AirSim RPC dependencies without replacing NumPy with the other venv's build.
_client=Path('F:/Airsim/AirSim/PythonClient')
sys.path[:0]=[str(_client),str(_client/'.venv/Lib/site-packages')]

from .fullroute_plan import write_json
from .q7_update_plan import fixed, grouped_cases, make_tables, table_info
from .run_fullroute import read


def freeze_run(out,name,plan):
    p=out/(name+'_freeze.json')
    if p.exists():
        if read(p)!=json.loads(json.dumps(plan,allow_nan=False)):
            raise ValueError(f'frozen phase differs: {p}')
    else:
        write_json(p,plan)


def run_trials(out,f,ports,name,plan):
    from .q7_update_flight import fly, q7
    freeze_run(out,name,plan)
    root=out/'flights'; root.mkdir(exist_ok=True)
    output=Lock()
    def worker(port,queue):
        teacher=q7(); results={}
        for spec in queue:
            name=spec['id']; path=root/name
            if path.exists():
                r=read(path/'report.json')
                if r['spec']!=spec:
                    raise ValueError(f'changed frozen trial {name}')
            else:
                route=f['routes'][spec['route']][spec['speed']]
                r=fly(port,route,spec,path,out/f'Blocks_{port}/Saved/Logs/Blocks.log',teacher)
            results[name]=r
            with output:
                print(name,r['outcome'],r['timing_valid'],r.get('worst_cm'),r.get('error',''),flush=True)
        return results
    with ThreadPoolExecutor(max_workers=len(ports)) as pool:
        jobs=[pool.submit(worker,p,plan[i::len(ports)]) for i,p in enumerate(ports)]
        return {k:r for job in jobs for k,r in job.result().items()}


def initial_pair(a,b):
    p,q=(r.get('initial') for r in (a,b))
    if p is None or q is None:
        return dict(matched=False)
    dist=lambda k:float(np.linalg.norm(np.array(p[k])-q[k]))
    u,v=map(np.array,(p['quaternion'],q['quaternion']))
    angle=float(2*np.arccos(np.clip(abs(u@v)/(np.linalg.norm(u)*np.linalg.norm(v)),0,1)))
    position,velocity=dist('position'),dist('velocity')
    return dict(matched=position<=.035 and velocity<=.18 and angle<=.09,position_m=position,velocity_mps=velocity,angle_rad=angle)


def preflight(out,f,ports):
    route=f['routes']['dev']['1.0']
    table=fixed(route['horizon_ms'],80)
    plan=[dict(id=f'preflight_{i}',route='dev',speed='1.0',initial=1,offset=0.,wind=0,label='F80',table=table) for i in (1,2)]
    runs=list(run_trials(out,f,ports[:1],'preflight',plan).values()); paired=initial_pair(*runs)
    same_scores=[abs(a-b) for a,b in zip(runs[0].get('score_cm',[]),runs[1].get('score_cm',[])) if a is not None and b is not None]
    timing=all(r['timing_valid'] for r in runs)
    passed=timing and paired['matched'] and bool(same_scores) and max(same_scores)<=1.0
    result=dict(passed=passed,states=paired,timing=timing,finished=[r['finished'] for r in runs],score_deltas_cm=same_scores,
                outcomes=[r['outcome'] for r in runs])
    write_json(out/'preflight_result.json',result)
    return result


def indexed(rows):
    return {(r['spec']['initial'],r['spec']['wind']):r for r in rows}


def select(rows,label,speed):
    return [r for r in rows.values() if r['spec']['label']==label and r['spec']['speed']==speed]


def n_calls(run):
    return sum(c['kind']=='route' and 'adopted_ms' in c for c in run['commands'])


def compare(left,right):
    a,b=indexed(left),indexed(right)
    pairs=[]
    for key in sorted(a.keys()&b.keys()):
        u,v=a[key],b[key]; ok=initial_pair(u,v)
        qa=u['timing_valid'] and v['timing_valid'] and ok['matched']
        both=qa and u['finished'] and v['finished']
        delta=v['worst_cm']-u['worst_cm'] if both and None not in (u['worst_cm'],v['worst_cm']) else None
        saving=1-n_calls(v)/n_calls(u) if both and n_calls(u)>0 else None
        pairs.append(dict(initial=key[0],wind=key[1],first=u['spec']['id'],second=v['spec']['id'],
                          first_outcome=u['outcome'],second_outcome=v['outcome'],qualified=qa,states=ok,
                          first_calls=n_calls(u),second_calls=n_calls(v),delta_cm=delta,saving=saving,
                          rescue=qa and u['outcome']=='bar_contact' and v['finished'],
                          harm=u['finished'] and not v['finished']))
    scored=[p for p in pairs if p['delta_cm'] is not None]
    qualified=[p for p in pairs if p['qualified']]
    return dict(pairs=pairs,qualified=len(qualified),matched_starts=len(set(p['initial'] for p in qualified)),
                scored=len(scored),scored_starts=len(set(p['initial'] for p in scored)),
                delta_median_cm=median(p['delta_cm'] for p in scored) if scored else None,
                saving_median=median(p['saving'] for p in scored) if scored else None,
                rescues=sum(p['rescue'] for p in pairs),harms=sum(p['harm'] for p in pairs),
                useful_scores=sum(p['delta_cm']<-1. for p in scored))


def quality(rows,ref):
    bundle=compare(ref,rows)
    qualified=bool(rows and all(r['finished'] and r['timing_valid'] and n_calls(r)==len(r['spec']['table']) for r in rows))
    delta=bundle['delta_median_cm']
    good=qualified and bundle['scored_starts']>=2 and delta is not None and delta<=1.0
    return dict(passed=good,all_complete_and_timely=qualified,complete=sum(r['finished'] and r['timing_valid'] for r in rows),
                worst_median_cm=median([r['worst_cm'] for r in rows if r['worst_cm'] is not None] or [1e9]),**bundle)


def omitted_midpoint(out,f,ports):
    fixed_cases=[read(p) for p in sorted((out/'flights').glob('fixed_*/report.json'))]
    by_speed={}
    for speed,route in f['routes']['dev'].items():
        if not route['feasible']:
            continue
        def scores(label):
            return [r for r in fixed_cases if r['spec']['speed']==speed and r['spec']['label']==label]
        good={p:quality(scores(f'F{p}'),scores('F40'))['passed'] for p in (40,80,160)}
        # When 160 passed, the original run added the slower 200 ms check.
        # A faster midpoint cannot displace the passing 160/200 ms baseline.
        if good[160] and (not good[80] or not good[40]):
            p=120 if not good[80] else 60
            by_speed[speed]={f'F{p}':table_info(route,fixed(route['horizon_ms'],p))}
    cases=grouped_cases(f,'dev',by_speed,'midpoint')
    if cases:
        runs=run_trials(out,f,ports,'midpoint',cases)
        write_json(out/'midpoint_quality.json',{s:{k:quality(select(runs,k,s),[r for r in fixed_cases
                    if r['spec']['speed']==s and r['spec']['label']=='F40']) for k in tables} for s,tables in by_speed.items()})


def stages(out,f,ports,whole_bend=True):
    routes=f['routes']['dev']
    schedules=lambda numbers:{s:{f'F{p}':table_info(r,fixed(r['horizon_ms'],p)) for p in numbers[s]}
                               for s,r in routes.items() if r['feasible'] and numbers.get(s)}
    dev={s:f['base_periods'] for s,r in routes.items() if r['feasible']}
    rows=run_trials(out,f,ports,'fixed',grouped_cases(f,'dev',schedules(dev),'fixed'))
    def assess_fixed(rows,s,p):
        return quality(select(rows,f'F{p}',s),select(rows,'F40',s))
    extra={}
    for s,ps in dev.items():
        good={p:assess_fixed(rows,s,p)['passed'] for p in ps}
        if good[160]:
            extra[s]=[200]
        else:
            extra[s]=[120] if good[80]!=good[160] else [60] if good[40]!=good[80] else []
    rows|=run_trials(out,f,ports,'fixed_extra',grouped_cases(f,'dev',schedules(extra),'extra'))
    choices={}; fixed_eval={}; candidate={}; compare_calls={}
    for s,periods in dev.items():
        tested=periods+extra[s]; data={p:assess_fixed(rows,s,p) for p in tested}
        good=[p for p in tested if data[p]['passed']]
        p=max(good) if good else min(tested,key=lambda p:(-data[p]['complete'],len(select(rows,f'F{p}',s)[0]['spec']['table']),data[p]['worst_median_cm']))
        choices[s]=dict(period=p,qualified=bool(good)); fixed_eval[s]=data
        t=make_tables(routes[s],p,whole_bend=whole_bend); compare_calls[s]=t
        candidate[s]={key:t[key] for key in ('Bsave','Bequal','AN') if t[key]['times_ms']!=t['A']['times_ms']}
    write_json(out/'fixed_choices.json',dict(chosen=choices,statistics=fixed_eval))
    suffix='_whole_bend' if whole_bend else ''
    freeze_run(out,'schedule_tables'+suffix,compare_calls)
    row_b=run_trials(out,f,ports,'partition_and_equal'+suffix,grouped_cases(f,'dev',candidate,'dev'+suffix))
    details={}; selected=None
    for s,q in choices.items():
        a=select(rows,f'F{q["period"]}',s); dense=select(rows,'F40',s)
        arrays={key:select(row_b,key,s) or a for key in ('Bsave','Bequal','AN')}
        save,equal,uniform=(arrays[k] for k in ('Bsave','Bequal','AN'))
        savings=compare(a,save); eq=compare(a,equal); against_uniform=compare(uniform,save)
        save_good=quality(save,dense); uniform_good=quality(uniform,dense)
        same_count=all(len(x['spec']['table'])==len(y['spec']['table']) for x,y in zip(save,uniform))
        assert same_count
        save_gate=(q['qualified'] and save_good['passed'] and savings['qualified']>=4 and savings['matched_starts']>=2
                   and savings['delta_median_cm'] is not None and savings['delta_median_cm']<=1.
                   and savings['saving_median'] is not None and savings['saving_median']>=.10 and not uniform_good['passed']
                   and against_uniform['qualified']>=4 and against_uniform['matched_starts']>=2
                   and (against_uniform['rescues']>0 or (against_uniform['delta_median_cm'] or 0)<-1.))
        equal_gate=(eq['qualified']>=4 and eq['matched_starts']>=2 and not eq['harms']
                    and (eq['rescues']>=2 or eq['useful_scores']>=2 and (eq['delta_median_cm'] or 0)<-1.))
        details[s]=dict(fixed=q,save_vs_fixed=savings,equal_vs_fixed=eq,save_vs_uniform=against_uniform,
                         save_quality=save_good,uniform_quality=uniform_good,save_gate=save_gate,equal_gate=equal_gate,
                         uniform_in_fixed_pool=uniform_good['passed'] and len(uniform[0]['spec']['table'])<len(a[0]['spec']['table']))
        if not selected and (save_gate or equal_gate):
            selected=(s,'Bsave' if save_gate else 'Bequal')
    result=dict(development=details,chosen=selected,holdout=None,passed_to_multi=False)
    receipt=out/('decision'+suffix+'.json')
    write_json(receipt,result)
    if selected and whole_bend:
        speed,arm=selected; period=choices[speed]['period']; table=make_tables(f['routes']['holdout'][speed],period)
        # All three comparisons use the same initial states and physical time basis.
        labels=('A',arm,'AN') if arm=='Bsave' else ('A',arm)
        maps={speed:{k:table[k] for k in labels}}
        hold=run_trials(out,f,ports,'holdout',grouped_cases(f,'holdout',maps,'holdout'))
        a,b=(select(hold,k,speed) for k in ('A',arm)); d=compare(a,b)
        u=compare(select(hold,'AN',speed),b) if arm=='Bsave' else d
        good=(u['qualified']>=4 and u['matched_starts']>=2 and not d['harms'] and not u['harms'] and
              (u['rescues']>=2 or u['useful_scores']>=2 and (u['delta_median_cm'] or 0)<-1.))
        if arm=='Bsave':
            good=bool(good and (d['saving_median'] or 0)>=.10 and all(r['finished'] and r['timing_valid'] for r in b))
        result.update(holdout=dict(against_fixed=d,against_uniform=u),passed_to_multi=good)
        write_json(receipt,result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('preflight','all','midpoint','highspeed','sensitivity','board-screen')); p.add_argument('out',type=Path)
    p.add_argument('--ports',type=int,nargs='+',default=[41610]); a=p.parse_args()
    if a.action in ('highspeed','sensitivity','board-screen'):
        from . import speed_ac_proxy
        if a.action=='highspeed':
            speed_ac_proxy.airsim_baseline(a.out,a.ports)
        elif a.action=='sensitivity':
            speed_ac_proxy.airsim_sensitivity(a.out,a.ports)
        else:
            speed_ac_proxy.run_board_screen(a.out,a.ports[0])
        return
    f=read(a.out/'freeze.json')
    for by_speed in f['routes'].values():
        for route in by_speed.values():
            # The held-out shape comes from Drone1, while all closed-loop runs
            # use Drone2. Preserve the local curve and place bars in its lane.
            route['sim_offset']=f['routes']['dev']['1.0']['offset']
    first=preflight(a.out,f,a.ports)
    print('Preflight:',first,flush=True)
    if first['passed'] and a.action=='all':
        if (a.out/'partition_and_equal_freeze.json').exists() and not (a.out/'decision.json').exists():
            stages(a.out,f,a.ports,whole_bend=False)
        stages(a.out,f,a.ports)
        omitted_midpoint(a.out,f,a.ports)
    elif first['passed'] and a.action=='midpoint':
        omitted_midpoint(a.out,f,a.ports)


if __name__=='__main__':
    main()
