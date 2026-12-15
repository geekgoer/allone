"""Build the technical cases, choose a fixed baseline and freeze the 45-UAV comparison."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from .block_reallocation import BUDGET_US, allocation, assign_shape, content_hash, fleet_case, wind
from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .gate3_timing import freeze as freeze_layout
from .online_admission_trials import baseline, configure, technology
from .recovery_slack_trials import declared
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_study import table
from .time_joint_study import MODELS, OLD


FLOW=('calm','wind+','wind-')
NAMES={'calm':'calm','wind+':'plus','wind-':'minus'}


def cfg(case,jobs,options=(),sigma=False,admission=False,fixture=''):
    case=configure(case,'online',options,fixture)
    case['recovery'].update(time_joint=True,time_joint_order=sigma,admission=admission,
        half_width_m=(case['width_m']-case['bar_m'])/2-case['body_plus_margin_m'])
    return case


def fixed(case,profile,mixture,target):
    """Screen all common-model periods, plus one admitted per-aircraft mix."""
    n=len(case['vehicles'])
    options=[]
    all_rows=[]
    for model in (*MODELS,0):
        assignment=[(3 if i%5==0 else 16) if model==0 else model for i in range(n)]
        for period in range(90,196):
            q=dict(case,initial_phase_ms=[period*i//n for i in range(n)])
            approx=sum(((q['duration_ms']-1-i)//period+1)*profile['costs'][str(m)]['api_us']
                       for i,m in zip(q['initial_phase_ms'],assignment))
            row=dict(model=model,period=period,api_us=approx)
            if approx>BUDGET_US:
                row['reason']='whole_flight_budget'
            elif any(profile['costs'][str(m)]['service_us']+80>=6000 for m in assignment):
                row['reason']='single_job_device_window'
            elif abs(approx-target)>target*.05:
                row['reason']='not_near_cost'
            else:
                all_rows.append((model,assignment,q,row))
            options.append(row)
    chosen={}
    for model,assignment,q,row in sorted(all_rows,key=lambda x:abs(x[3]['api_us']-target)):
        if model in chosen:
            row['reason']='greater_cost_difference'
            continue
        jobs=table(q,[(row['period'],m) for m in assignment])
        result=check_calendar(jobs,profile,BUDGET_US)
        row['reason']=result['reason'] or 'feasible'
        if result['feasible']:
            chosen[model]=(q,jobs)
    q,jobs=chosen[mixture]
    q,jobs=declared(q,jobs,'observe')
    return cfg(q,jobs),jobs,options


def menu(case,jobs,opts,profile):
    """Evaluate every eligible model offline; limit the online list to supported cheap edits."""
    cost=profile['costs']; phases=profile['phase_mse']; report=[]
    for phase,errors in phases.items():
        for m in MODELS:
            c=cost[str(m)]
            dominated=[j for j in MODELS if cost[str(j)]['api_us']<c['api_us'] and
                       errors[str(j)]<=errors[str(m)]]
            report.append(dict(phase=phase,model=m,dominated_by=dominated,mse=errors[str(m)],
                api_us=c['api_us'],service_us=c['service_us']+80,
                reason='cannot_fit_one_job' if c['service_us']+80>=6000 else 'dominated' if dominated else 'tested_frontier'))
    retained=list(opts)
    extra=[k for k,g in enumerate(jobs) if g['recovery_role']=='extra' and not g.get('optional')]
    for k,j in enumerate(jobs):
        if j.get('optional') or j['model']!=16 or j['recovery_role']!='base':
            continue
        v=case['vehicles'].index(j['vehicle'])
        near=min(case['gate_times'][v][h]*1000-j['release_ms'] for h in (1,2) if
                 case['gate_times'][v][h]*1000>=j['release_ms']) if j['release_ms']<=case['gate_times'][v][2]*1000 else 999
        if 200<=near<=345 and v%2==0:
            # ID3 gives nearly the old ID7 entry proxy accuracy for a much
            # smaller cost increase. ID7 remains a technology/screening case.
            nearby=sorted((i for i in extra if jobs[i]['vehicle']!=j['vehicle'] and
                           j['release_ms']-24<=jobs[i]['release_ms']<j['release_ms']),
                          key=lambda i:j['release_ms']-jobs[i]['release_ms'])[:3]
            retained.append(dict(receiver=k,donors=nearby,model=3))
    # At a blocked midpoint allow a joint T/c move when the fixed-time
    # counterfactual fits and release is early enough to affect gate three.
    joint=[]
    for option in opts:
        k=option['receiver']; j=jobs[k]
        v=case['vehicles'].index(j['vehicle'])
        if v%3 or not 170<=case['gate_times'][v][2]*1000-j['release_ms']<=440:continue
        options=[]
        for d in option['donors']:
            after=list(jobs); after[k]=dict(j,optional=False,model=3)
            after[d]=dict(after[d],optional=True)
            if check_calendar(after,profile,BUDGET_US)['feasible']:
                options.append(d)
        if options:
            joint.append(dict(receiver=k,donors=options,model=3,require_donor=True))
    joint_keys={x['receiver'] for x in joint}
    return [x for x in retained if x['receiver'] not in joint_keys]+joint,report


def method_rows(source,profile,arms,mixture,block,stage,key,signal,condition):
    ac,aj,bc,bj,opts,meta=baseline(source,profile)
    target=sum(profile['costs'][str(j['model'])]['api_us'] for j in bj if not j.get('optional'))
    ac,aj,screen=fixed(bc,profile,mixture,target)
    choices,models=menu(bc,bj,opts,profile)
    plans={'A':(ac,aj),'C':(cfg(bc,bj,choices,True,True),bj),
           'S':(cfg(bc,bj,choices,False,True),bj),'B':(cfg(bc,bj,opts,False,True),bj)}
    if 'M' in arms:
        mc,mj,_=fixed(bc,profile,3,target)
        plans['M']=(mc,mj)
    for n,arm in enumerate(arms,1):
        c,j=plans[arm]
        if arm in ('C','S'):
            c['recovery']['edited_api_cap_us']=round(target*1.008)
        yield dict(source,id=f'{stage}_{block}_{key}_{arm}',block=block,order=n,arm=arm,
            batch=stage,case=c,jobs=j,condition=condition,wind=signal,targets=c['vehicles'],
            layout_sha256=content_hash(source['case']),fixed_screen=screen,model_screen=models)


def tech(profile):
    examples=technology(profile)
    source=next(q for q in examples if q['arm']=='transfer')
    old=source['case']['recovery']['reassign'][0]
    raw=source['jobs']
    r=old['receiver']; d=old['donors'][0]
    active=next(i for i,j in enumerate(raw) if not j.get('optional') and
                j['recovery_role']=='base' and j['vehicle']=='Drone1' and 10500<j['release_ms']<10800)
    variants=(('control',[],False,''),('rate',[old],False,'transfer'),
              ('model',[dict(receiver=active,donors=[],model=3)],False,'transfer'),
              ('joint',[dict(receiver=r,donors=[d],model=3,require_donor=True)],False,'transfer'),
              ('sigma',[],True,'time_sigma'),('guard',[dict(receiver=active,donors=[],model=7)],False,''))
    for i,(name,options,sigma,fixture) in enumerate(variants,1):
        c=cfg(source['case'],raw,options,sigma,False,fixture)
        yield dict(source,id=f'tech_{name}',block=i,order=i,arm=name,case=c)


def develop(profile):
    old=read(OLD/'formal/gate3_freeze.json')['rows']
    for block,(name,condition) in enumerate(zip(('1_calm','2_plus','4_minus'),FLOW),1):
        source=next(x for x in old if x['id']==f'formal_{name}_C')
        # Restore the previous pre-admission route table before selecting resources.
        grip=deepcopy(source)
        yield from method_rows(grip,profile,('ABCM','BCMA','CMAB')[block-1],16,block,'dev',NAMES[condition],
                               source['wind'],condition)


def formal(profile,mixture):
    for i,(depth,direction,seed) in enumerate(((4.30,1,221),(4.49,-1,222),(4.37,1,223),
                         (4.52,1,224),(4.34,-1,225),(4.43,-1,226)),1):
        case=assign_shape(fleet_case('single',depth,direction,seed,2),'standard')
        full,segments,off,_=allocation(case,profile,{},quantity=39)
        inactive={(v,t) for (v,k),p in segments.items() if (v,k) in off for t in p['slots']}
        base=[dict(j,optional=(j['vehicle'],j['release_ms']) in inactive) for j in full]
        row=dict(case=case,jobs=base,direction=direction,seed=seed,shape='single',segments=[])
        # Construct the calendar once per layout, then duplicate it across wind conditions.
        options={r['arm']:r for r in method_rows(row,profile,'ABCS',mixture,i,'formal','calm',[], 'calm')}
        for k in range(3):
            w=(k+i-1)%3; cond=FLOW[w]
            order=('AC' if (i+w)%2 else 'CA')
            if k==0:order='BS'+order if i%2 else order+'SB'
            gate=sorted(g[2] for g in case['gate_times'])[25 if i%2 else 12]
            signal=wind(round(gate*1000),{'calm':0,'wind+':1,'wind-':-1}[cond],0 if i%2 else 600)
            for n,arm in enumerate(order,1):
                yield dict(options[arm],id=f'formal_{i}_{NAMES[cond]}_{arm}',order=n,condition=cond,wind=signal)


def freeze(out,stage):
    folder=out/stage
    if (folder/'gate3_freeze.json').exists():return
    path=out/'runtime/time_joint_profile.json'
    profile=read(path)
    selected=16
    if stage=='technical':rows=list(tech(profile))
    elif stage=='development':rows=list(develop(profile))
    else:
        dev=read(out/'analysis/development/time_joint_audit.json')
        alternatives=[j for j in dev['runs'] if j['arm']=='M' and j['finished'] and j['timing']]
        reference=[j for j in dev['runs'] if j['arm']=='A' and j['finished'] and j['timing']]
        if len(alternatives)==len(reference)==3 and sum(a['min_cm'] for a in alternatives)>sum(r['min_cm'] for r in reference) and (
            abs(sum(a['dpu_us'] for a in alternatives)/sum(r['dpu_us'] for r in reference)-1)<=.03):
            selected=3
        rows=list(formal(profile,selected))
    for r in rows:
        q=check_calendar(r['jobs'],profile,BUDGET_US)
        if not q['feasible']:raise ValueError((r['id'],q['reason'],q['first_failed']))
    freeze_layout(folder,rows,stage,0,profile_path=path,time_joint=True,selected_fixed_model=selected,
                  binary_sha256=digest(out/'runtime/arm_resources/ps_central_admission'))
    sim=read(folder/'sim_model16.json')
    for v,xyz in zip(rows[0]['case']['vehicles'],rows[0]['case']['offsets']):
        for a,t in zip('XYZ',xyz):sim['Vehicles'][v][a]=t
    write_json(folder/'sim_model16.json',sim)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('technical','development','formal'))
    p.add_argument('out',type=Path)
    a=p.parse_args()
    freeze(a.out,a.stage)
