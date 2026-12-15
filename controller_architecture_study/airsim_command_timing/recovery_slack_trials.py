"""Freeze the Route B recovery experiment, with one physical route per paired block."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from .block_reallocation import (
    BUDGET_US, PROFILE, allocation, assign_shape, content_hash, fixed_equivalent, fleet_case,
    freeze_stage, logical_table, technical_rows, wind, windows,
)
from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .gate_risk_trials import route_table
from .run_fullroute import read
from .run_single_period_contrast import digest

OLD=Path('controller_architecture_study/results/central_45_block_reallocation_20261214_001')
ARMS=('Aeq','Bq','B1','B2','C6')


def declared(case,jobs,mode,*,service=0,fixture='',at=-1):
    from .recovery_slack_audit import role
    copy=deepcopy(case)
    copy.pop('gate_risk',None)
    copy['recovery']=dict(mode=mode,reserve_service_us=service,exchange=mode in ('base','slack'),
                          admission=mode in ('base','slack'),test_action=fixture,test_release_ms=at)
    rows=[]
    for j in jobs:
        current=dict(j)
        current.pop('risk_window',None)
        current['recovery_role'],current['serving_gates']=role(copy,current)
        rows.append(current)
    return copy,rows


def profile_with_service(profile,service):
    p=deepcopy(profile)
    p['costs']['16']['service_us']=service-80
    return p


def b1(case,original,profile,target):
    p=profile_with_service(profile,target)
    wanted=sum(not j.get('optional') for j in original)
    options=[]
    for phase in ('standard','interleaved','gate_crossing','cohort_staggered'):
        c=assign_shape(case,phase)
        if phase=='cohort_staggered':
            c['initial_phase_ms']=[4*((i*17)%45) for i in range(45)]
        full=route_table(c)
        used={}
        for j in original:
            if j['period_ms']==90 and not j.get('optional'):
                v=j['vehicle']
                lane=case['vehicles'].index(v)
                epoch=(j['release_ms']-case['initial_phase_ms'][lane]-90)//180
                used[v,epoch]=True
        rows=[]
        for j in full:
            j=dict(j,logical_job_id=f"{j['vehicle']}:{j['release_ms']}")
            kind,gates=role_of(c,j)
            if kind=='extra':
                v=j['vehicle']; lane=c['vehicles'].index(v)
                epoch=(j['release_ms']-c['initial_phase_ms'][lane]-90)//180
                j['optional']=not used.get((v,epoch),False)
            rows.append(j)
        check=check_calendar(rows,p,BUDGET_US)
        drops=[]
        by_key={(j['vehicle'],j['release_ms']):i for i,j in enumerate(rows)}
        for _ in range(100):
            if check['feasible'] or check['first_failed'] is None:
                break
            failure=check['first_failed']['release_us']//1000
            neighbors=[j for j in rows if j['period_ms']==90 and not j.get('optional') and
                       failure-65<=j['release_ms']<=failure and role_of(c,j)[0]=='extra']
            if not neighbors:break
            # Avoid sacrificing an early corrective update if both occur in the same busy neighborhood.
            cut=max(neighbors,key=lambda j:by_key[j['vehicle'],j['release_ms']])
            cut['optional']=True
            drops.append(cut['logical_job_id'])
            check=check_calendar(rows,p,BUDGET_US)
        enabled=sum(not j.get('optional') for j in rows)
        info=dict(phase=phase,reserve_service_us=target,enabled=enabled,removed=drops,feasible=check['feasible'],
                  first_failed=check['first_failed'],slack_us=check['min_slack_us'])
        options.append((info,c,rows))
    feasible=[v for v in options if v[0]['feasible']]
    if not feasible:
        # Smaller bounded change still protects the original same-command limits.
        if target>2129:
            c,rows,meta=b1(case,original,profile,2129)
            return c,rows,dict(meta,target_rejected=target,failed=[x[0] for x in options])
        return case,original,dict(phase='original',reserve_service_us=2129,options=[x[0] for x in options])
    info,c,rows=min(feasible,key=lambda q:(abs(q[0]['enabled']-wanted),-q[0]['slack_us']))
    c,rows=declared(c,rows,'static',service=info['reserve_service_us'])
    return c,rows,dict(chosen=info,options=[x[0] for x in options])


def role_of(case,job):
    from .recovery_slack_audit import role
    return role(case,job)


def technical():
    raw=technical_rows()[1]
    variants=(('original','observe','','Drone1'),('swap','base','swap','Drone1'),
              ('withdraw','slack','withdraw','Drone1'),('automatic','slack','','Drone1'))
    rows=[]
    for k,(name,mode,fixture,target) in enumerate(variants,1):
        case,jobs=raw['case'],raw['jobs']
        at=next(j['release_ms'] for j in jobs if j['vehicle']==target and
                not j.get('optional') and role_of(case,j)[0]=='extra')
        q,j=declared(case,jobs,mode,fixture=fixture,at=at)
        rows.append(dict(raw,id='tech_'+name,arm=name,batch='technical',block=k,order=k,case=q,jobs=j,segments=[]))
    return rows


def make_row(original,arm,profile,service):
    if arm=='B1':
        case,jobs,meta=b1(original['case'],original['jobs'],profile,service)
    else:
        mode={'Aeq':'observe','Bq':'observe','B2':'base','C6':'slack'}
        case,jobs=declared(original['case'],original['jobs'],mode[arm])
        meta={}
    return dict(original,case=case,jobs=jobs,arm=arm,id=original['id']+'_'+arm,static_candidates=meta,segments=[])


def develop(profile,service):
    old=read(OLD/'formal/gate3_freeze.json')['rows']
    selection=('formal_1_minus_Bq','formal_3_calm_Bq','formal_3_plus_Bq','formal_4_calm_Bq')
    rows=[]
    for i,name in enumerate(selection,1):
        r=next(x for x in old if x['id']==name)
        arms=ARMS[1:]; k=i-1
        for j,arm in enumerate(arms[k:]+arms[:k],1):
            rows.append(make_row(dict(r,id=f'dev_{i}',batch='development',block=i,order=j),arm,profile,service))
    return rows


def formal(profile,service,arms):
    rows=[]
    seeds=((4.31,1,191),(4.48,-1,192),(4.40,1,193),(4.53,-1,194),(4.36,-1,195),(4.45,1,196))
    for i,(severity,direction,seed) in enumerate(seeds,1):
        c=assign_shape(fleet_case('single',severity,direction,seed,2),'standard')
        full,segments,off,_=allocation(c,profile,{},quantity=39)
        active={(v,t) for (v,part),s in segments.items() if (v,part) in off for t in s['slots']}
        base=[dict(j,optional=(j['vehicle'],j['release_ms']) in active) for j in full]
        a,ajobs,_=fixed_equivalent(c,profile,sum(not j.get('optional') for j in base))
        fixed={}
        for arm in arms:
            q,items=(a,ajobs) if arm=='Aeq' else (c,base)
            fixed[arm]=make_row(dict(id='unused',case=q,jobs=items),arm,profile,service)
        conds=('calm','wind+','wind-')
        for ci,condition in enumerate(conds[(i-1)%3:]+conds[:(i-1)%3]):
            target=sorted(c['gate_times'][k][2] for k in range(45))[25 if i%2 else 12]
            signal=wind(round(target*1000),{'calm':0,'wind+':1,'wind-':-1}[condition],0 if i%2 else 600)
            arm_start=(i+ci-1)%len(arms)
            order=arms[arm_start:]+arms[:arm_start]
            if i%2==0:
                order=order[::-1]
            name={'calm':'calm','wind+':'plus','wind-':'minus'}[condition]
            for j,arm in enumerate(order,1):
                q=fixed[arm]
                rows.append(dict(q,id=f'formal_{i}_{name}_{arm}',batch='formal',block=i,order=j,seed=seed,
                    shape='single',direction=direction,condition=condition,wind=signal,
                    layout_sha256=content_hash(c),targets=c['vehicles']))
    return rows


def freeze_experiment(out,stage):
    if (out/stage/'gate3_freeze.json').exists():
        return
    history=read(out/'audit/historical/audit.json') if (out/'audit/historical/audit.json').exists() else {}
    service=history.get('continuous_service_us',{}).get('p95') or 2250
    service=min(2600,max(2129,round(service)))
    profile=read(PROFILE)
    selected=ARMS
    if stage=='formal':
        data=read(out/'analysis/development/audit.json')['runs']
        acted=[r for r in data if r['arm'] in ('B2','C6') and (r.get('withdrawals') or r.get('reordered'))]
        if not acted:
            selected=ARMS[:3]
    rows=technical() if stage=='technical' else develop(profile,service) if stage=='development' else formal(profile,service,selected)
    for r in rows:
        reserve=r['case']['recovery']['reserve_service_us']
        p=profile_with_service(profile,reserve) if reserve else profile
        limits=check_calendar(r['jobs'],p,BUDGET_US)
        r['recovery_offline_check']={k:v for k,v in limits.items() if k!='rows'}
    runtime=out/'runtime/arm_resources/ps_central_admission'
    freeze_stage(out/stage,rows,stage,service_calibration_us=service,binary_sha256=digest(runtime),
                 methods=list(selected),strategy='recovery',recovery_source_sha256=digest(Path(__file__)))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('technical','development','formal'))
    p.add_argument('out',type=Path)
    a=p.parse_args()
    freeze_experiment(a.out,a.stage)
