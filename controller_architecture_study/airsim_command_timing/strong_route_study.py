"""Freeze development and held-route tables for the centralized DNN study."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import mean, median

from .fullroute_plan import SPEED, VEHICLES, calendar, reference, write_json
from .joint18_catalog import RESULTS
from .joint_policy_acceptance import inspect
from .run_fullroute import read
from .run_single_period_contrast import digest


FIRST=RESULTS/'central_joint_policy_20261208_001'
RECOVERY=RESULTS/'central_joint_policy_20261208_recovery_001'
REF=RESULTS/'central_joint_policy_20261208_001_ref'
ARM='6b334c11cc78763c2a4350f0a5a0c7e8e8cbd4cf0a2c5a6234b8c1b2cca705f3'
ORDER=('ABC','BCA','CAB','CBA','BAC','ACB')
HERE=Path(__file__).parent


def fixed(case, periods, models):
    model=dict(zip(VEHICLES,models))
    return [dict(j,model=model[j['vehicle']]) for j in calendar(case,periods)]


def stats(jobs, plan):
    rows=[j for j in jobs if not j.get('optional')]
    costs=plan['costs']
    reserve=sum(costs[str(r['model'])]['api_us'] for r in rows)
    nearby=max(sum(costs[str(j['model'])]['service_us']+80 for j in rows
                   if 0<=j['release_ms']-r['release_ms']<55) for r in rows)
    gaps={}
    for plane in VEHICLES:
        times=[r['release_ms'] for r in rows if r['vehicle']==plane]
        assert times[0]==0 and times==sorted(set(times))
        gaps[plane]=max(b-a for a,b in zip(times,times[1:]))
    return dict(calls=len(rows),api_reservation_us=reserve,peak_55ms_service_us=nearby,
                max_gap_ms=gaps,eligible=reserve<=plan['budget_us'] and nearby<=6000 and max(gaps.values())+55<=250,
                model_counts=dict(Counter(r['model'] for r in rows)))


def slot_key(case, plane, release):
    for k,(start,end) in enumerate(case['bends'][plane]):
        anchor=round(start*1000/180)*180
        offset=(release-anchor)//180
        if -1<=offset<19:
            return f'{k}:{offset}'
    return 'straight'


def learn(plan, runs):
    models=plan['costs']
    templates={}
    for i,name in enumerate(VEHICLES):
        phases={}
        for raw in runs:
            rows={r['tag']:r for r in raw['requests']}
            for r in rows.values():
                if r['vehicle']!=name or r['status']!='adopted' or r.get('optional') or r['release_ms']+180>=24000:
                    continue
                if r['release_ms']%180:
                    continue
                end=rows.get(r['tag']+6)
                mid=rows.get(r['tag']+3)
                if not (end and mid and end['vehicle']==mid['vehicle']==name and
                        end['release_ms']==r['release_ms']+180 and end['status']=='adopted'):
                    continue
                if mid['status'] not in ('adopted','unused_opportunity'):
                    continue
                key=slot_key(plan['case'],i,r['release_ms'])
                phases.setdefault(key,[]).append((mid['status']=='adopted',end['inferred_model']))
        templates[name]={}
        for key,samples in phases.items():
            cost=lambda m:models[str(m)]['api_us']
            counts=Counter(m for _,m in samples)
            n=len(samples)
            votes=sum(x for x,_ in samples)
            templates[name][key]=dict(n=n,votes=votes,mid=votes>n/2,model=min(counts,key=lambda m:(-counts[m],cost(m),m)))
    return templates


def replay_table(case, templates):
    base=fixed(case,[180]*3,[9]*3)
    jobs=[]
    used={}
    for i,name in enumerate(VEHICLES):
        lane=[r for r in base if r['vehicle']==name]
        jobs.append(lane[0].copy())
        for a,b in zip(lane,lane[1:]):
            key=slot_key(case,i,a['release_ms'])
            p=templates[name].get(key,{'n':0,'model':9,'mid':False,'votes':0})
            used[name,key]=p['n']
            model=p['model'] if p['n']>=2 else 9
            if p['n']>=2 and p['mid']:
                jobs.append(dict(a,release_ms=a['release_ms']+90,model=model))
            jobs.append(dict(b,model=model))
    return jobs, [dict(aircraft=k[0],cell=k[1],samples=v) for k,v in sorted(used.items())]


def prepared(plan, case, name, straight, templates):
    learned,coverage=replay_table(case,templates)
    if name=='learned':
        rows=learned
    else:
        rows=[]
        for i,plane in enumerate(VEHICLES):
            def turn(r):
                return any(a-.18<=r['release_ms']/1000<b+.45 for a,b in case['bends'][i])
            lane=sorted([r for r in learned if r['vehicle']==plane and turn(r)]+[
                r for r in straight if r['vehicle']==plane and not turn(r)],key=lambda r:r['release_ms'])
            rows.append(lane[0])
            for a,b in zip(lane,lane[1:]):
                if b['release_ms']-a['release_ms']>195:
                    rows.append(dict(a,release_ms=(a['release_ms']+b['release_ms'])//2))
                rows.append(b)
    output=[]
    for plane in VEHICLES:
        lane=sorted((r for r in rows if r['vehicle']==plane),key=lambda r:r['release_ms'])
        for j,r in enumerate(lane):
            period=lane[j+1]['release_ms']-r['release_ms'] if j+1<len(lane) else r['release_ms']-lane[j-1]['release_ms']
            output.append(dict(r,period_ms=period))
    output.sort(key=lambda j:(j['release_ms'],j['priority']))
    # On either route, reduce high-cost model substitutions in the least
    # supported cells before deleting any demonstrated midpoint.
    reserve=sum(plan['costs'][str(r['model'])]['api_us'] for r in output)
    reductions=[]
    candidates=[]
    for r in output:
        old=plan['costs'][str(r['model'])]['api_us']
        if old<=plan['costs']['9']['api_us']:
            continue
        key=slot_key(case,r['priority'],max(0,(r['release_ms']-1)//180*180))
        support=templates[r['vehicle']].get(key,{}).get('n',0)
        candidates.append((key!='straight',support,-old,r['release_ms'],r['priority'],r))
    for _,_,neg,t,_,r in sorted(candidates,key=lambda x:x[:5]):
        if reserve<=plan['budget_us']:
            break
        reductions.append(dict(vehicle=r['vehicle'],release_ms=t,proposed_model=r['model'],installed_model=9))
        r['model']=9
        reserve+=plan['costs']['9']['api_us']+neg
    return output,dict(coverage=coverage,budget_reductions=reductions)


def identity():
    paths=[HERE/p for p in ('turn_score.py','run_joint_policy.py','joint_policy_acceptance.py','strong_route_study.py')]
    paths=[p.relative_to(Path.cwd()) if p.is_absolute() else p for p in paths]
    return dict(arm_sha256=ARM,scoring_sha256={p.as_posix():digest(p) for p in paths})


def save_plan(out, plan):
    path=out/'joint_policy_freeze.json'
    if path.exists():
        raise FileExistsError(path)
    out.mkdir(parents=True,exist_ok=True)
    write_json(path,plan)


def freeze_development(out):
    original=FIRST/'joint_policy_freeze.json'
    plan=read(original)
    case=plan['case']
    inputs=[FIRST/'1_C/result.json',RECOVERY/'2_C/result.json',RECOVERY/'3_C/result.json']
    templates=learn(plan,[read(p) for p in inputs])
    assert all(templates.values())
    fixed_specs={'fixed105':([105]*3,[9]*3),'small80':([80]*3,[5]*3),
                 'mixed':([80,80,100],[5,5,9])}
    arms={name:fixed(case,*spec) for name,spec in fixed_specs.items()}
    maps={}
    for k in ('learned','bend_only'):
        arms[k],maps[k]=prepared(plan,case,k,arms['fixed105'],templates)
    checks={k:stats(j,plan) for k,j in arms.items()}
    assert all(q['eligible'] for q in checks.values()),checks
    profile=read(Path(next(k for k in plan['sources'] if k.endswith('phase_summary.json'))))
    affordable={}
    for model,cost in plan['costs'].items():
        grid=[]
        for period in range(70,196,5):
            j=fixed(case,[period]*3,[int(model)]*3)
            if len(j)*cost['api_us']<=plan['budget_us']:
                grid.append(period)
        affordable[model]=grid
    # Reuse the two previously frozen nominal fixed105 flights. Every new
    # candidate uses the same nominal reset and counterbalanced ordering.
    slots=[f'dev{i}_{k}' for i,items in enumerate((('small80','learned','mixed','bend_only'),
                                                   ('bend_only','mixed','learned','small80')),1) for k in items]
    samples=[REF/f'ref_{i}_A' for i in (1,2)]
    evidence=inputs+[original,*[p/'config.json' for p in samples],*[p/'result.json' for p in samples]]
    plan.update(arms=arms,trials={s:dict(arm=s.split('_',1)[1]) for s in slots},comparison_slots=slots,
                experiment_identity=identity(),templates=templates,template_mapping=maps,
                fixed_specs=fixed_specs,checked=checks,affordable_uniform_grid_ms=affordable,
                prior_fixed=[p.as_posix() for p in samples],
                route_table_anchor='absolute 180 ms cells relative to nearest nominal bend start',
                target_actual_us=mean(read(p)['dpu_us'] for p in inputs),
                winner_rule='within 5% of C if available, within 1 cm of best eligible score, highest worst clearance, then actual cost',
                nominee_source='18 board costs; only candidate diversity and development fit nominate alternatives')
    assert len(profile['models'])==18
    plan['sources'].update({p.as_posix():digest(p) for p in evidence})
    save_plan(out,plan)


def dev_scores(out, plan):
    scores={}
    for k in plan['arms']:
        folders=[Path(p) for p in plan['prior_fixed']] if k=='fixed105' else [out/f'dev{i}_{k}' for i in (1,2)]
        measured=[flight(p,plan['costs']) for p in folders]
        okay=all(r.get('flight_complete') and r.get('budget_met') and r.get('clock_consistent') and
                 r.get('team_bend_cm') is not None and r['on_time']==r['planned'] for r in measured)
        row=dict(flights=measured,paths=[p.as_posix() for p in folders],eligible=okay)
        if okay:
            dpu=mean(r['dpu_us'] for r in measured)
            row.update(mean_bend_cm=mean(r['team_bend_cm'] for r in measured),
                       mean_worst_gate_cm=mean(r['worst_gate']['margin_cm'] for r in measured),mean_dpu_us=dpu,
                       near_c=abs(dpu-plan['target_actual_us'])<=.05*plan['target_actual_us'])
        scores[k]=row
    return scores


def winner(scores, names):
    good=[k for k in names if scores[k]['eligible']]
    if not good:
        raise ValueError('no complete and feasible development table')
    similar=[k for k in good if scores[k]['near_c']]
    group=similar or good
    best=min(scores[k]['mean_bend_cm'] for k in group)
    eligible=[k for k in group if scores[k]['mean_bend_cm']<=best+1]
    chosen=min(eligible,key=lambda k:(-scores[k]['mean_worst_gate_cm'],scores[k]['mean_dpu_us'],k))
    reasons={k:('selected' if k==chosen else 'incomplete or timing/budget failure' if k not in good else
                'not within 5% of C cost' if k not in group else 'outside 1 cm envelope' if k not in eligible else
                'lower clearance or higher cost') for k in names}
    return chosen,reasons


def freeze_formal(out, dev):
    source=dev/'joint_policy_freeze.json'
    plan=read(source)
    scores=dev_scores(dev,plan)
    a,why_a=winner(scores,plan['fixed_specs'])
    b,why_b=winner(scores,('learned','bend_only',a))
    nonconstant,_=winner(scores,('learned','bend_only')) if any(scores[k]['eligible'] for k in ('learned','bend_only')) else (None,{})
    report=dev/'selection.json'
    if report.exists():
        raise FileExistsError(report)
    write_json(report,dict(A=a,B=b,best_nonconstant=nonconstant,scores=scores,A_reasons=why_a,B_reasons=why_b))
    case=deepcopy(plan['case'])
    bends=[[(5.2,8.2),(14.1,17.1)],[(6.65,9.65),(17.55,20.55)],[(9.2,12.2),(19.3,22.3)]]
    amplitudes=[[-.95,1.07],[1.10,-.89],[1.03,-1.08]]
    up,down=[s['coefficients'][1] for s in case['layouts'][0]['segments'][1:3]]
    for i,span in enumerate(bends):
        t=0.
        sections=[]
        for (a0,b0),scale in zip(span,amplitudes[i]):
            sections.extend(((t,a0,[0.]*6),(a0,a0+1.5,[scale*v for v in up]),(a0+1.5,b0,[scale*v for v in down])))
            t=b0
        sections.append((t,24.,[0.]*6))
        case['layouts'][i]['segments']=[dict(start_time=l,duration=r-l,heading_orientation=[1,0,0,0],
            coefficients=[[SPEED*l,SPEED,0,0,0,0],side,[-3,0,0,0,0,0]]) for l,r,side in sections]
        case['gate_times'][i]=[2.,span[0][0]+2.07,span[1][0]+2.07,23.7]
    case['bends']=bends
    table_a=fixed(case,*plan['fixed_specs'][a])
    table_b,detail=(table_a,{}) if b==a else prepared(plan,case,b,fixed(case,[105]*3,[9]*3),plan['templates'])
    base=fixed(case,[180]*3,[9]*3)
    grid=sorted(base+[dict(j,release_ms=j['release_ms']+90,optional=True) for j in base
                     if j['release_ms']+180<24000],key=lambda j:(j['release_ms'],j['priority']))
    offsets=[[(0.,0.)]*3]
    for k in range(5):
        delta=[[.045,.10],[-.04,-.09],[0.,0.]] if k<3 else [[-.045,.10],[.035,-.08],[.01,0.]]
        shift=k%3
        offsets.append(delta[shift:]+delta[:shift])
    trials={f'{i:02d}_{arm}':dict(arm=arm,initial_offsets=offsets[i-1]) for i,order in enumerate(ORDER,1) for arm in order}
    plan.update(case=case,arms=dict(A=table_a,B=table_b,C=grid),trials=trials,comparison_slots=list(trials),
                A=a,B=b,geometry=dict(bends=bends,amplitudes=amplitudes),initial_conditions=offsets,
                experiment_identity=identity(),B_mapping=detail)
    plan['checks']={k:stats(j,plan) for k,j in plan['arms'].items()}
    assert all(s['eligible'] for s in plan['checks'].values()),plan['checks']
    plan['sources'].update({p.as_posix():digest(p) for p in (source,report)})
    save_plan(out,plan)


def flight(path, costs):
    if not path.is_dir():
        return dict(error='unstarted')
    result=inspect(path)
    if 'dpu_us' not in result:
        return result
    raw=read(path/'result.json')
    gates=[dict(aircraft=v,gate=i,margin_cm=m) for v,q in result['per_plane'].items()
           for i,m in enumerate(q['gate_margins_cm'],1) if m is not None]
    result.update(worst_gate=min(gates,key=lambda m:m['margin_cm']) if len(gates)==12 else None,
                  bend_gates_cm=[m for m in gates if m['gate'] in (2,3)],
                  straight_gates_cm=[m for m in gates if m['gate'] in (1,4)],
                  reserved_us=sum(costs[str(r['model'])]['api_us'] for r in raw['requests'] if r['status']!='unused_opportunity'),
                  min_adoption_slack_ms=min(((r['cutoff_ns']-r['adoption_upper_ns'])/1e6 for r in raw['requests']
                                             if 'adoption_upper_ns' in r),default=None))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('development','formal','score'))
    p.add_argument('out',type=Path)
    p.add_argument('--development',type=Path)
    a=p.parse_args()
    if a.action=='development':
        freeze_development(a.out)
    elif a.action=='formal':
        freeze_formal(a.out,a.development)
    else:
        plan=read(a.out/'joint_policy_freeze.json')
        write_json(a.out/'formal_summary.json',{s:flight(a.out/s,plan['costs']) for s in plan['comparison_slots']})


if __name__=='__main__':
    main()
