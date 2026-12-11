"""Frozen mirror and link stages for the 24-aircraft admission review."""
import argparse
from pathlib import Path
from shutil import copyfile

from .fullroute_plan import write_json
from .large_pool_flight import run_case, safe_budget, scene
from .run_fullroute import read
from .run_single_period_contrast import digest
from .six_model_flight import audit_development, check_deployment
from .speed_ac_study import table


def freeze(out,prior):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'deployment_source.json').exists():return
    for path in ('profile/profile.json','runtime/arm_resources/ps_central_admission',
                 'runtime/board_binary.txt','runtime/goldens_board.json'):
        target=out/path
        target.parent.mkdir(parents=True,exist_ok=True)
        copyfile(prior/path,target)
    old=read(prior/'development_freeze.json')
    rows={r['key']:r for r in old['rows'] if r['direction']==-1}
    order=('rate','low','model','rate_repeat')
    design=dict(old,rows=[dict(rows[k],id='mirror_'+k) for k in order])
    write_json(out/'development_freeze.json',design)
    write_json(out/'deployment_source.json',dict(prior=str(prior),old_design_sha256=digest(prior/'development_freeze.json'),
               board_sha256=digest(out/'runtime/arm_resources/ps_central_admission'),order=order))


def fly_stage(out,args,client,profile):
    check_deployment(out)
    if args.stage=='six-mirror':
        rows=read(out/'development_freeze.json')['rows']
        for r in rows:
            run_case(out,args,client,r['id'],r['case'],r['config'],profile)
        audit_development(out)
    else:
        run_link(out,args,client,profile)


def check_calendar(jobs,profile,budget,input_us=24000,running_until=0):
    rows=[]; finish=running_until; api=0; last={}
    prior_hold_reject=None
    for tag,j in enumerate(jobs,1):
        if j.get('optional'):continue
        r=j['release_ms']*1000; plane=j['vehicle']; m=j['model']
        cost=profile['costs'][str(m)]; api+=cost['api_us']
        # The earliest admissible sample is at release; its 36 ms freshness
        # expires before the 55 ms command deadline. Board time includes clock bounds.
        due=min(r+55000,r+36000,last.get(plane,r)+250000)
        ready=r+input_us
        start=max(ready,finish)
        service=cost['service_us']+80; finish=start+service
        if plane in last and r+55000>last[plane]+250000 and prior_hold_reject is None:prior_hold_reject=tag
        rows.append(dict(tag=tag,vehicle=plane,release_us=r,ready_us=ready,start_us=start,end_us=finish,
                         model=m,api_us=cost['api_us'],service_us=service,command_due_us=due,
                         device_due_us=due-6000,slack_us=due-6000-finish))
        last[plane]=r
    first=next((j for j in rows if j['slack_us']<=0),None)
    reason=('total_api_budget' if api>budget else 'held_command_release_grid' if prior_hold_reject else
            'fixed_order_deadline' if first else None)
    return dict(feasible=reason is None,reason=reason,first_failed=first,hold_tag=prior_hold_reject,
                min_slack_us=min(j['slack_us'] for j in rows),reserved_us=api,budget_us=budget,rows=rows)


def freeze_link(out,diagnostic=False):
    profile=read(out/'profile/profile.json')
    rows=[]; windows={}; candidate_checks={}
    for n in ((24,) if diagnostic else (12,24)):
        case=scene(n,'reverse',4.75,1,4,True)
        case.update(fixed_order_calendar=True,initial_phase_ms=[180*i//n for i in range(n)])
        if diagnostic:case['initial_phase_ms']=[90*i//n for i in range(n)]
        for kind in (('mixed','online') if diagnostic else ('base',) if n==12 else ('base','online')):
            cfg=[(90,7) if kind=='mixed' and i%3==0 else (180,16) for i in range(n)]
            jobs=table(case,cfg,kind=='online')
            budget,old=safe_budget(case,jobs,profile)
            new=check_calendar(jobs,profile,budget)
            for a in jobs:
                if sum(k['service_us'] for k in new['rows'] if abs(a['release_ms']*1000-k['release_us'])<55000)==old['max_neighbor_service_us']:
                    window=[r for r in new['rows'] if abs(a['release_ms']*1000-r['release_us'])<55000]
                    windows[f'{n}_{kind}']=dict(anchor=a,old=old,window=window)
                    break
            rows.append(dict(id=f'{kind}_{n}',n=n,key=kind,case=case,config=cfg,jobs=jobs,budget_us=budget,
                             feasible=new['feasible'],first_failed=new['first_failed'],min_slack_us=new['min_slack_us']))
            write_json(out/f'calendar_{n}_{kind}.json',new)
        if n==24:
            for k,cfg in dict(rate=[(90,16)]*n,old_mixed=[(90,7) if i%3==0 else (180,16) for i in range(n)],
                            long7=[(180,7)]*n,mid7=[(150,7)]*n,fast7=[(120,7)]*n,
                            full7=[(90,7)]*n).items():
                choices={}
                for rate in (90,180):
                    q=dict(case,initial_phase_ms=[rate*i//n for i in range(n)])
                    jobs=table(q,cfg)
                    budget,_=safe_budget(q,jobs,profile)
                    s=check_calendar(jobs,profile,budget)
                    choices[rate]={a:b for a,b in s.items() if a!='rows'}
                candidate_checks[k]=choices
    write_json(out/'link_freeze.json',dict(rows=rows,profile_sha256=digest(out/'profile/profile.json')))
    write_json(out/'old_rejection_window.json',windows)
    write_json(out/'fixed_candidate_checks.json',candidate_checks)
    source=Path('controller_architecture_study/results/central_speed_ac_20261210_001/Blocks_speed/diagnostic_settings.json')
    sim=read(source);t=sim['Vehicles']['Drone1']
    sim['Vehicles']={f'Drone{i+1}':dict(t,Y=-66.+12*i) for i in range(24)}
    write_json(out/'sim_fleet24.json',sim)


def run_link(out,args,client,profile):
    frozen=read(out/'link_freeze.json')
    if digest(out/'profile/profile.json')!=frozen['profile_sha256']:raise ValueError('link profile changed')
    actual=set(client.listVehicles())
    expected={f'Drone{i+1}' for i in range(24)}
    result=dict(vehicles=sorted(actual),missing_vehicles=sorted(expected-actual),attempts={})
    write_json(out/'link_summary.json',result)
    if expected-actual:return
    for row in frozen['rows']:
        if not row['feasible']:
            result['preflight_rejection']=row;break
        s=run_case(out,args,client,row['id'],row['case'],row['config'],profile,row['key']=='online')
        result['attempts'][row['id']]=s
        p=out/row['id']
        if (p/'result.json').exists():
            rr=read(p/'result.json')['requests']
            bad=next((r for r in rr if r['status'] not in ('adopted','unused_opportunity')),None)
            result['first_bad_'+row['id']]=bad
        write_json(out/'link_summary.json',result)
        if not(s.get('finished') and s.get('timing')):break


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);p.add_argument('prior',type=Path,nargs='?')
    p.add_argument('--diagnostic',action='store_true');a=p.parse_args()
    (freeze(a.out,a.prior) if a.prior else freeze_link(a.out,a.diagnostic))
