"""Freeze 45-aircraft controls and exercise the mixed-cost Route B calendar."""
from argparse import ArgumentParser
from collections import Counter
from itertools import permutations
from math import ceil
from pathlib import Path
from statistics import median

import numpy as np

from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .gate_risk import gate_frame
from .gate_risk_trials import BUDGET_US, DEV, case, fly_row, prepare, route_table
from .large_pool_flight import scene
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_study import table


HOLDOUT=(('single',4.24,1,73),('single',4.36,-1,74),('reverse',4.44,1,75),
         ('reverse',4.44,-1,76),('reverse',4.56,1,77),('reverse',4.56,-1,78))
A_LABELS=('156','164','173','180','3x190','mix3','mix7','7x190','mixed_T')
B_LABELS=('route16','route3','route7')
MODEL_ACTION={'mid':1,'m3':2,'m7':3,'combo':None}


def static_grid(c,label):
    n=len(c['vehicles'])
    if label.isdigit():
        periods=[int(label)]*n; models=[16]*n
    elif label in ('3x190','7x190'):
        periods=[190]*n; models=[int(label[0])]*n
    elif label=='mixed_T':
        periods=[144,162,180]*(n//3); models=[16]*n
    else:
        up=3 if label=='mix3' else 7
        take=10 if up==3 else 6
        order=sorted(range(n),key=lambda i:-sum(b-a for a,b in c['bends'][i]))
        high=set(order[:take])
        periods=[190 if i in high else 173 for i in range(n)]
        models=[up if i in high else 16 for i in range(n)]
    return periods,models


def qualification(jobs,profile):
    check=check_calendar(jobs,profile,BUDGET_US)
    return {k:v for k,v in check.items() if k!='rows'}


def static(c,label,profile):
    n=len(c['vehicles'])
    periods,models=static_grid(c,label)
    configs=list(zip(periods,models))
    direct=[p*i//n for i,p in enumerate(periods)]
    candidates=[direct]
    if len(set(configs))>1:
        for shift in (0,13,41,79):
            candidates.append([p*i//n if m==16 else (p*i//n+shift)%p
                               for i,(p,m) in enumerate(configs)])
    rows=[]
    for p in candidates:
        q=dict(c,initial_phase_ms=p)
        jobs=table(q,configs)
        check=qualification(jobs,profile)
        rows.append((q,jobs,check))
    return max(rows,key=lambda item:(item[2]['feasible'],item[2].get('min_slack_us') or -1e6))


def mixed_route(c,label,profile):
    rows=route_table(c)
    if label=='route16':
        return c,rows,qualification(rows,profile)
    model=int(label[-1])
    time={v:[round(x*1000) for x in loc[1:3]] for v,loc in zip(c['vehicles'],c['gate_times'])}
    jobs=list(rows)
    eligible=[i for i,j in enumerate(rows)
              if j['period_ms']==180 and any(t-1080<=j['release_ms']<t-720 for t in time[j['vehicle']])]
    # Give a route-only strategy the same opportunity to spend on model choice.
    for i in eligible:
        old=jobs[i]
        jobs[i]=dict(old,model=model)
        if not qualification(jobs,profile)['feasible']:
            jobs[i]=old
    return c,jobs,qualification(jobs,profile)


def calibrated_effects(action_dir,risk_fit):
    if not (action_dir/'action_effects.json').exists():
        return {},[]
    raw=read(action_dir/'action_effects.json')
    combo=read(action_dir/'combination_freeze.json')['model']
    action_ids=dict(MODEL_ACTION,combo=4 if combo==3 else 5)
    admitted={}
    proof=[]
    for shape,blocks in (('single',{1,2}),('reverse',{3,4})):
        for kind,number in action_ids.items():
            p=[a for a in raw if a['block'] in blocks and a['arm']==kind and a['qualifies']]
            good=[a for a in p if a['target_gain_cm'] is not None and a['target_gain_cm']>=1.0
                  and a['next_gate_gain_cm'] is not None and a['next_gate_gain_cm']>=-1.30
                  and a['fleet_min_gain_cm'] is not None and a['fleet_min_gain_cm']>=-1.30
                  and min(x for x in a['peer_gate_deltas'].values() if x is not None)>=-1.30]
            evidence=dict(window=shape,action=kind,action_id=number,eligible=len(p),good=len(good),
                          observed_ids=[x['id'] for x in p],admitted=False)
            if len(good)>=2 and len(good)==len(p):
                gain=min(a['target_gain_cm'] for a in good)
                refs=[a['state'] for a in good]
                family=f'{shape}/{2 if shape=="single" else 3}'
                rated=[a['bend_gain_cm'] for a in good if a['bend_gain_cm'] is not None]
                admitted.setdefault(family,[]).append(dict(action=number,gain_cm=gain,
                    bend_gain_cm=median(rated) if rated else 0.,tau_min=.75,tau_max=1.35,
                    max_abs_ey=max(abs(s['ey_m']) for s in refs)+.02,
                    max_abs_vy=max(s.get('relative_speed_mps',abs(s['growth_mps'])) for s in refs)+.05))
                evidence['admitted']=True
            proof.append(evidence)
    return admitted,proof


def risk_grid(c, jobs, mode):
    if not mode.get('enable'):
        return jobs
    keyed={(j['vehicle'],j['release_ms']):j for j in jobs}
    grid=[dict(j) for j in jobs]
    for first in grid[:]:
        if first['model']!=16 or first['period_ms']!=180:
            continue
        i=first['priority'];v=first['vehicle'];t=first['release_ms']
        second=keyed.get((v,t+180))
        if second is None or second['model']!=16 or (v,t+90) in keyed:
            continue
        for g in (2,3):
            left=round(c['gate_times'][i][g-1]*1000)-t
            if not 720+180<left<=1440:
                continue
            center,n,_,width,height=gate_frame(c,i,g)
            first['risk_window']=dict(mid_release=t+90,second_release=t+180,gate=g,center=center.tolist(),
                                      nx=float(n[0]),ny=float(n[1]),half_width=width,half_height=height,
                                      body=c['body_plus_margin_m'],key=f"{c['shape']}/{g}")
            grid.append(dict(vehicle=v,release_ms=t+90,model=16,optional=True,
                             period_ms=180,priority=i,segment=first['segment']))
            break
    grid.sort(key=lambda j:(j['release_ms'],j['priority']))
    tags={(j['vehicle'],j['release_ms']):i for i,j in enumerate(grid)}
    for j in grid:
        if (m:=j.get('risk_window')) is not None:
            m['mid']=tags[j['vehicle'],m.pop('mid_release')]
            m['second']=tags[j['vehicle'],m.pop('second_release')]
    return grid


def wind(c,block,gust):
    gate=2 if block<=3 else 3
    cohort=(block-1)%3
    idx=sorted(range(45),key=lambda i:(c['gate_times'][i][gate-1],i))[cohort*15:cohort*15+15]
    lead=1800+(-150,0,150)[cohort]
    onset=round(1000*median(c['gate_times'][i][gate-1] for i in idx))-lead
    sign=(1 if block%2 else -1) if gust else 0
    return dict(wind=[[onset+t,[0.,sign*w,0.]] for t,w in
                      ((-250,0),(0,1),(50,2),(100,3),(150,4),(1000,0))],
                target_gate=gate,targets=[c['vehicles'][i] for i in idx],onset_ms=onset,
                condition='gust' if gust else 'calm')


def make_row(id,arm,label,block,definition,profile,gust=False,rule=None):
    c=case(45,definition)
    if arm in ('A','Aeq'):
        c,jobs,check=static(c,label,profile)
    else:
        c,jobs,check=mixed_route(c,label,profile)
    mode=dict(rule or {},enable=arm=='C3' and (rule or {}).get('enable',True))
    c['gate_risk']=mode if arm=='C3' else dict(enable=False)
    if arm=='C3':
        jobs=risk_grid(c,jobs,mode)
    return dict(id=id,arm=arm,label=label,block=block,case=c,jobs=jobs,admission=check,
                **wind(c,block,gust))


def prepare_formal(out):
    prepare(out,45)
    dest=out/'formal_design.json'
    source=out/'risk_fit.json'
    if dest.exists():
        return
    fit=read(source)
    device=out/'device/model_summary.json'
    profile_path=out/'profile/profile.json'
    profile=read(profile_path)
    if device.exists():
        for row in read(device)['rows']:
            if row['phase']!='all' or row['n']!=row['ok'] or row['model'] not in (16,3,7):
                continue
            cost=profile['costs'][str(row['model'])]
            cost['api_us']=max(cost['api_us'],ceil(row['api_p99_us']))
            cost['service_us']=max(cost['service_us'],ceil(row['service_p99_us']))
        write_json(profile_path,profile)
    effects,proof=calibrated_effects(out/'actions',fit)
    # Estimator, its low-margin threshold and action table are selected without
    # access to any outcome in the six holdout layouts.
    method=fit['selected']
    comparison=fit['metrics']['select'][method]['alarms']
    # The 10% budget is the default when broader screening does not decrease
    # precision on development. Both fixed budgets are reported on holdout.
    percentile=max(('.05','.1'),key=lambda q:(comparison[str(float(q))]['recall'],float(q)))
    rule=dict(enable=True,dispatch=True,method=method,pad_m=fit['pad_m'],
              threshold_m=fit['warning_quantiles_m'][str(float(percentile))],coefficients=fit['coefficients'],
              effects=effects,dispatch_resolution_us=3000)
    write_json(dest,dict(development=DEV,holdout=HOLDOUT,rule=rule,effect_screen=proof,
               risk_sha256=digest(source),profile_sha256=digest(profile_path),
               device_sha256=digest(device) if device.exists() else None))


def rank(scores, choices):
    def key(label):
        rows=[r for r in scores[label] if r.get('finished') and r.get('timing') and r.get('contact') is False]
        margins=[r['min_cm'] for r in rows if r.get('min_cm') is not None]
        bends=[r['bend_cm'] for r in rows if r.get('bend_cm') is not None]
        costs=[r['dpu_us'] for r in rows if r.get('dpu_us') is not None]
        return len(rows),median(margins) if margins else -1e6,-median(bends) if bends else -1e6,-median(costs) if costs else -1e9
    return max(choices,key=key),{k:key(k) for k in choices}


def smoke(out,args,client,profile):
    from .run_joint_policy import score
    marker=out/'runtime_fixture.json'
    f=read(marker)
    if 'rows' not in f:
        c=case(3,DEV[0])
        base=route_table(c)
        active_cost=qualification(base,profile)['reserved_us']
        def fixture(name,action,limit):
            # Deliberate test values exercise the real transport and calendar.
            # These values are never used as action evidence or formal parameters.
            rule=dict(enable=True,dispatch=False,method='current',threshold_m=10.,pad_m=0.,
                      effects={f'single/{gate}':[dict(action=action,gain_cm=2.,bend_gain_cm=0.,
                          tau_min=.20,tau_max=1.8,max_abs_ey=10.,max_abs_vy=10.)] for gate in (2,3)})
            c3=dict(c,gate_risk=rule,api_budget_us=limit)
            return dict(id=name,arm='C3',case=c3,jobs=risk_grid(c3,base,rule))
        f['rows']=[fixture('install_mixed',4,BUDGET_US),fixture('retain_budget',4,active_cost),
                   dict(id='original',arm='B',case=dict(c,gate_risk=dict(enable=False)),jobs=base)]
        write_json(marker,f)
    for r in f['rows']:
        fly_row(out,args,client,profile,r)
    results={}
    for r in f['rows']:
        idx=r['id']
        path=out/idx
        if not (path/'result.json').exists():
            continue
        rows=read(path/'result.json')['requests']
        checked=score(path)
        results[idx]=dict(decisions=dict(Counter(x['risk_decision']['status'] for x in rows if 'risk_decision' in x)),
            adopted_edits=dict(Counter(x['inferred_model'] for x in rows
                                      if 'risk_application' in x and x['status']=='adopted')),
            original_preserved=all(x['status']=='adopted' for x in rows if not r['jobs'][x['tag']-1].get('optional')),
            on_time=checked['on_time'],planned=checked['planned'])
    write_json(out/'fixture_results.json',results)


def campaign(out,args,client,profile):
    design=read(out/'formal_design.json')
    if (design['risk_sha256']!=digest(out/'risk_fit.json') or
            design['profile_sha256']!=digest(out/'profile/profile.json')):
        raise ValueError('gate-risk inputs differ from freeze')
    if set(client.listVehicles())!={f'Drone{i+1}' for i in range(45)}:
        raise ValueError('expected isolated 45-aircraft roster')
    def execute(r):
        print('TRIAL',r['id'],r['admission']['feasible'],flush=True)
        return fly_row(out,args,client,profile,r)
    launch=out/'freeze.json'
    if not launch.exists():
        candidates={label:[] for label in (*A_LABELS,*B_LABELS)}
        for i,d in enumerate(design['development'],1):
            ordered=A_LABELS[i-1:]+A_LABELS[:i-1]
            for arm,labels in (('A',ordered),('B',B_LABELS)):
                for label in labels:
                    r=make_row(f'static_{i}_{label}',arm,label,i,d,profile)
                    # Leave inadmissions as first-run records with explicit cause.
                    candidates[label].append(execute(r))
        a,a_rank=rank(candidates,A_LABELS)
        b,b_rank=rank(candidates,B_LABELS)
        for i,g in ((1,False),(3,True)):
            d=design['development'][i-1]
            for arm in ('B','C3'):
                execute(make_row(f'check_{i}_{arm}',arm,b,i,d,profile,g,design['rule']))
        eq_candidates=('156','164','170','173','180')
        b_cost=median([r['dpu_us'] for r in candidates[b] if r.get('finished')]) if any(
            r.get('finished') for r in candidates[b]) else 0
        def expected(label):
            val=[]
            for d in design['development']:
                _,_,check=static(case(45,d),label,profile)
                if check['feasible']:
                    val.append(check['reserved_us'])
            return (median(val) if val else 1e20)
        eq=min(eq_candidates,key=lambda label:abs(expected(label)-b_cost))
        shortlist=[dict(id=f'formal_{i}_{condition}_{arm}',block=i,condition=condition,arm=arm,label=a if arm=='A' else b)
                    for i,order in enumerate(permutations(('A','B','C3')),1)
                    for condition in (('calm','gust') if i%2 else ('gust','calm'))
                    for arm in (order if condition=='calm' else order[::-1])]
        rows=[make_row(r['id'],r['arm'],r['label'],r['block'],design['holdout'][r['block']-1],profile,
                       r['condition']=='gust',design['rule']) for r in shortlist]
        if len({r['id'] for r in rows})!=36:
            raise ValueError('core formal schedule differs from 36 unique slots')
        eq_rows=[make_row(f'equal_{i}_{cond}_Aeq','Aeq',eq,i,d,profile,cond=='gust')
                 for i,d in enumerate(design['holdout'],1) for cond in ('calm','gust')]
        binary=digest(out/'runtime/arm_resources/ps_central_admission')
        write_json(launch,dict(design_sha256=digest(out/'formal_design.json'),binary_sha256=binary,
                   a=a,b=b,eq=eq,ranking=dict(a=a_rank,b=b_rank),rows=rows,equal=eq_rows))
    freeze=read(launch)
    if (freeze['design_sha256']!=digest(out/'formal_design.json') or
            freeze['binary_sha256']!=digest(out/'runtime/arm_resources/ps_central_admission')):
        raise ValueError('formal freeze inputs changed')
    results={r['id']:execute(r) for r in freeze['rows']}
    repeat=[]
    for cond in ('calm','gust'):
        pairs=[(results[f'formal_{i}_{cond}_A'],results[f'formal_{i}_{cond}_C3']) for i in range(1,7)]
        ratios=[(c['dpu_us']-a['dpu_us'])/a['dpu_us'] for a,c in pairs if a.get('finished') and c.get('finished')]
        if len(ratios) and abs(np.mean(ratios))>.03 and freeze['a']!=freeze['eq']:
            repeat.extend(r for r in freeze['equal'] if r['condition']==cond)
    for r in repeat:
        results[r['id']]=execute(r)
    write_json(out/'formal_scores.json',results)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('out',type=Path)
    args=p.parse_args()
    prepare_formal(args.out)
