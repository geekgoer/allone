"""Freeze equal-cost release changes and paired Model 16 flights."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from .block_reallocation import (BUDGET_US, PROFILE, allocation, assign_shape,
    content_hash, fixed_equivalent, fleet_case, freeze_stage, technical_rows, wind)
from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .recovery_slack_trials import b1, declared, profile_with_service, role_of
from .run_fullroute import read
from .run_single_period_contrast import digest


RESULTS=Path('controller_architecture_study/results')
PRIOR=RESULTS/'central_45_recovery_slack_20261215_001'
SERVICE=2374
NOISE_M=.015
NEIGHBOR_MS=24


def candidates(case,jobs,profile,neighbor=NEIGHBOR_MS):
    extra=[i for i,j in enumerate(jobs) if j['recovery_role']=='extra']
    settings=[]
    counts=[]
    for r in (i for i in extra if jobs[i].get('optional')):
        receive=jobs[r]
        nearby=sorted((i for i in extra if not jobs[i].get('optional') and
                    jobs[i]['vehicle']!=receive['vehicle'] and
                    abs(jobs[i]['release_ms']-receive['release_ms'])<=neighbor),
                    key=lambda i:(abs(jobs[i]['release_ms']-receive['release_ms']),i))[:4]
        eligible=[]
        for d in nearby:
            q=list(jobs)
            q[d]=dict(q[d],optional=True)
            q[r]=dict(q[r],optional=False)
            result=check_calendar(q,profile,BUDGET_US)
            counts.append(dict(receiver=r,donor=d,receiver_key=receive['logical_job_id'],
                               donor_key=jobs[d]['logical_job_id'],feasible=result['feasible'],
                               reason=result['reason'],first_failed=result['first_failed']))
            if result['feasible']:
                eligible.append(d)
        if eligible:
            settings.append(dict(receiver=r,donors=eligible))
    return settings,counts


def greedy(jobs,options,profile):
    state=list(jobs)
    used=set()
    applied=[]
    for option in sorted(options,key=lambda q:min(jobs[i]['release_ms'] for i in (q['receiver'],*q['donors']))):
        r=option['receiver']
        for d in option['donors']:
            if d in used:continue
            new=list(state)
            new[d]=dict(new[d],optional=True)
            new[r]=dict(new[r],optional=False)
            if check_calendar(new,profile,BUDGET_US)['feasible']:
                state=new
                used.add(d)
                applied.append(dict(donor=d,receiver=r,donor_key=jobs[d]['logical_job_id'],
                                    receiver_key=jobs[r]['logical_job_id']))
                break
    return applied


def baseline(original,profile):
    cal=profile_with_service(profile,SERVICE)
    case,jobs,meta=b1(original['case'],original['jobs'],profile,SERVICE)
    if case.get('recovery',{}).get('reserve_service_us')!=SERVICE:
        raise ValueError('2374 us initial table refused: '+str(meta))
    opts,checked=candidates(case,jobs,cal)
    aa,ajobs,period=fixed_equivalent(case,cal,sum(not j.get('optional') for j in jobs))
    ac,ajobs=declared(aa,ajobs,'observe',service=SERVICE)
    return ac,ajobs,case,jobs,opts,dict(static=meta,fixed_period_ms=period,
        fixed_calls=len(ajobs),b_calls=sum(not j.get('optional') for j in jobs),
        eligible_options=opts,whole_table_checks=checked,greedy=greedy(jobs,opts,cal))


def configure(case,mode,options=(),fixture=''):
    q=deepcopy(case)
    q['isolated_trial']=True
    rc=q['recovery']
    rc.update(exchange=False,admission=mode in ('online','pressure'),test_action=fixture)
    if mode=='online':
        rc.update(reassign=list(options),gate3_time_s=[g[2] for g in q['gate_times']],
                  half_width_m=q['width_m']/2-q['body_plus_margin_m'],noise_m=NOISE_M,floor_m=.18)
    return q


def technology(profile):
    candidate=technical_rows()[1]
    base=deepcopy(candidate['case'])
    # Use the old three-lane geometry with all ordinary grid jobs enabled.
    raw=[dict(j,optional=False) for j in candidate['jobs']]
    case,jobs=declared(base,raw,'static',service=SERVICE)
    cal=profile_with_service(profile,SERVICE)
    example=None
    for i,j in enumerate(jobs):
        if j['recovery_role']!='extra':continue
        lane=case['vehicles'].index(j['vehicle'])
        lead=case['gate_times'][lane][2]*1000-j['release_ms']
        if not 220<=lead<=550:continue
        q=list(jobs)
        q[i]=dict(j,optional=True)
        opts,_=candidates(case,q,cal)
        if not opts:continue
        example=(q,[dict(opts[0],donors=opts[0]['donors'][:1])])
        break
    if not example:
        raise ValueError('no technical transfer fits original geometry')
    q,opts=example
    return [dict(candidate,id=f'tech_{name}',arm=name,batch='technical',block=i,order=i,
                 case=configure(case,mode,opts,fixture),jobs=q)
            for i,(name,mode,fixture) in enumerate(
                (('static','static',''),('transfer','online','transfer'),
                 ('reject','online','stale'),('auto','online','')),1)]


def develop(profile):
    old=read(PRIOR/'formal/gate3_freeze.json')['rows']
    selection=('formal_1_calm_Bq','formal_2_plus_Bq','formal_4_minus_Bq')
    rows=[]
    for block,key in enumerate(selection,1):
        original=next(r for r in old if r['id']==key)
        ac,aj,bc,bj,options,meta=baseline(original,profile)
        methods={'A':(configure(ac,'static'),aj),'B':(configure(bc,'static'),bj),
                 'C':(configure(bc,'online',options),bj)}
        order='ABC'[block-1:]+'ABC'[:block-1]
        for index,arm in enumerate(order,1):
            case,jobs=methods[arm]
            rows.append(dict(original,id=f'dev_{block}_{arm}',arm=arm,block=block,order=index,
                             batch='development',case=case,jobs=jobs,static_candidates=meta))
    return rows


def formal(profile, online_mode, shadow_b=False):
    rows=[]
    seeds=((4.32,-1,211),(4.46,1,212),(4.39,1,213),(4.51,-1,214),(4.35,1,215),(4.44,-1,216))
    weather=('calm','wind+','wind-')
    for block,(depth,direction,seed) in enumerate(seeds,1):
        c=fleet_case('single',depth,direction,seed,2)
        if block>=4:
            # Keep the same two physical routes and mirror each pair. Move the
            # cohort boundary by assigning the second route to different UAV pairs.
            from .large_pool_flight import geometry
            pattern=(0,1,0,1,1,0)
            src=deepcopy(c)
            for i in range(45):
                k=2*pattern[(i//2+block)%6]+i%2
                for key in ('layouts','bends','gate_times','score_spans_m','initial_offsets'):
                    c[key][i]=deepcopy(src[key][k])
            geometry(c)
        c=assign_shape(c,'standard')
        full,segs,off,_=allocation(c,profile,{},quantity=39)
        disabled={(v,t) for (v,part),s in segs.items() if (v,part) in off for t in s['slots']}
        base=[dict(j,optional=(j['vehicle'],j['release_ms']) in disabled) for j in full]
        ac,aj,bc,bj,opts,meta=baseline(dict(case=c,jobs=base),profile)
        methods={'A':(configure(ac,'static'),aj),'B':(configure(bc,'static'),bj),
                 'C':(configure(bc,online_mode,opts),bj)}
        for condition in weather[(block-1)%3:]+weather[:(block-1)%3]:
            k=weather.index(condition)
            order=list('AC' if (block+k)%2 else 'CA')
            if not shadow_b and k==(block-1)%3:
                order.insert((block-1)//2, 'B')
            target=sorted(g[2] for g in c['gate_times'])[25 if block%2 else 12]
            signal=wind(round(target*1000),{'calm':0,'wind+':1,'wind-':-1}[condition],
                        0 if block%2 else 600)
            name={'calm':'calm','wind+':'plus','wind-':'minus'}[condition]
            for i,arm in enumerate(order,1):
                case,jobs=methods[arm]
                rows.append(dict(id=f'formal_{block}_{name}_{arm}',arm=arm,batch='formal',block=block,order=i,
                    case=case,jobs=jobs,direction=direction,seed=seed,shape='single',condition=condition,
                    wind=signal,layout_sha256=content_hash(c),targets=c['vehicles'],static_candidates=meta))
    return rows


def screen(out):
    profile=profile_with_service(read(PROFILE),SERVICE)
    saved=read(PRIOR/'formal/gate3_freeze.json')['rows']
    rows=[]
    for item in saved:
        if item['arm']!='B1' or item['condition']!='calm':continue
        options,full=candidates(item['case'],item['jobs'],profile)
        rows.append(dict(layout=item['block'],individual=sum(x['feasible'] for x in full),
                         checks=full,greedy=greedy(item['jobs'],options,profile)))
    write_json(out/'audit/candidate_screen.json',rows)


def freeze(out,stage):
    profile=read(PROFILE)
    mode=None
    shadow=False
    if stage=='technical':
        rows=technology(profile)
    elif stage=='development':
        rows=develop(profile)
    else:
        audit=read(out/'analysis/development/online_audit.json')
        source=[x for x in audit['runs'] if x['arm']=='C']
        mode='online' if any(x.get('installed',0) for x in source) else 'pressure'
        shadow=not any(x.get('installed',0) or x.get('withdrawals',0) for x in source)
        rows=formal(profile,mode,shadow)
    for row in rows:
        outcome=check_calendar(row['jobs'],profile_with_service(profile,SERVICE),BUDGET_US)
        if not outcome['feasible']:
            raise ValueError((row['id'],outcome['reason'],outcome['first_failed']))
    binary=out/'runtime/arm_resources/ps_central_admission'
    freeze_stage(out/stage,rows,stage,service_calibration_us=SERVICE,
        binary_sha256=digest(binary),online_admission=True,online_mode=mode,b_shadow_only=shadow,
        max_neighbor_ms=NEIGHBOR_MS,noise_m=NOISE_M)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('screen','technical','development','formal'))
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.stage=='screen':
        screen(args.output)
    else:
        freeze(args.output,args.stage)
