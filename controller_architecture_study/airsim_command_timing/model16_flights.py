"""Fly frozen phase-balanced fixed and online rate allocations with one model."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean

from .fleet24 import check_calendar
from .fullroute_plan import reference, write_json
from .large_pool_flight import geometry, job_grid, run_case, safe_budget, scene
from .run_fullroute import read
from .run_single_period_contrast import digest
from .six_model_flight import check_deployment
from .speed_ac_study import table


BUCKET=24
SOURCE=Path('controller_architecture_study/results/central_speed_ac_20261210_001/Blocks_speed/diagnostic_settings.json')


def bucket(release_ms):
    epoch,t=divmod(release_ms,180)
    return epoch*8+t//BUCKET


def trial(c,arm,members=(),period=180):
    q=dict(c)
    n=len(c['vehicles']); opts=table(c,[(180,16)]*n,True)
    if arm=='M':q['rate_fixed_members']=list(members)
    if arm=='C':
        q['rate_quota']=dict(Counter(str(bucket(j['release_ms'])) for j in opts
                                     if j.get('optional') and j['vehicle'] in members))
    return dict(case=q,key=arm,config=[(period,16)]*n,members=list(members),adaptive=arm=='C')


def fixed_jobs(t):
    return job_grid(t['case'],t['config'],t['adaptive'])


def assessment(row,profile):
    jobs=fixed_jobs(row)
    budget,_=safe_budget(row['case'],jobs,profile)
    return check_calendar(jobs,profile,budget)


def setup_case(n,shape,level,direction,seed,period=180):
    c=scene(n,shape,level,direction,seed,True)
    c.update(fixed_order_calendar=True,initial_phase_ms=[period*i//n for i in range(n)])
    geometry(c)
    return c


def freeze(out,n,diagnostic=False,anchor=False):
    dest=out/'design.json'
    if dest.exists():return
    p=read(out/'profile/profile.json')
    base=setup_case(n,'reverse',4.75,1,4)
    score={v:max(abs(reference(layout,(a+b)/2,2)[1]) for a,b in bends)
           for v,layout,bends in zip(base['vehicles'],base['layouts'],base['bends'])}
    trials={}; choices=[]
    for k in tuple(dict.fromkeys((max(1,n//6),max(1,n//6-1),n//6+1))):
        # Divide the phase cycle into K pieces, giving each a fixed representative.
        pieces=[[v for i,v in enumerate(base['vehicles']) if (k*i)//n==j] for j in range(k)]
        members=[]
        for part in pieces:
            v=max(part,key=lambda v:(score[v],-int(v[5:])))
            members.append(v)
        r=assessment(trial(base,'M',members),p)
        trials[k]=dict(k=k,members=members,admission={a:b for a,b in r.items() if a!='rows'})
        if r['feasible']:choices.append(k)
    k=choices[0] if choices else None
    members=trials[k]['members'] if k else []
    period=round(180*n/(n+k)) if k else None
    rows=[dict(trial(base,'base'),id=f'base_{n}',direction=1)] if anchor else []
    if not anchor and k:
        rows.append(dict(trial(base,'base'),id=f'base_{n}',direction=1))
        for d in (1,-1):
            c=setup_case(n,'reverse',4.75,d,4)
            uniform=setup_case(n,'reverse',4.75,d,4,period)
            for arm in (('M','C','A') if d==1 else ('A','C','M')):
                r=trial(uniform,arm,period=period) if arm=='A' else trial(c,arm,members)
                rows.append(dict(r,id=f'dev_{d:+d}_{arm}',direction=d))
    sim=read(SOURCE);t=sim['Vehicles']['Drone1']
    sim['Vehicles']={f'Drone{i+1}':dict(t,Y=-66.+12*i) for i in range(n)}
    write_json(out/'sim_model16.json',sim)
    write_json(dest,dict(n=n,diagnostic=diagnostic,anchor=anchor,k=k,members=members,tested=trials,uniform_period_ms=period,
               flights=rows,profile_sha256=digest(out/'profile/profile.json')))


def fly_rate(out,args,client,profile):
    check_deployment(out)
    f=read(out/'design.json')
    if f['profile_sha256']!=digest(out/'profile/profile.json'):raise ValueError('profile differs from freeze')
    inferred=sorted(client.listVehicles())
    roster={f'Drone{i}' for i in range(1,f['n']+1)}
    if set(inferred)!=roster:
        write_json(out/'sim_roster_failure.json',dict(expected=sorted(roster),got=inferred))
        return
    for r in f['flights']:
        s=run_case(out,args,client,r['id'],r['case'],r['config'],profile,r['adaptive'])
        if r['key']=='base' and not (s.get('finished') and s.get('timing')):return
    m={}; adopted_elsewhere=set()
    if f['anchor'] or not f['k']:return
    for r in f['flights'][1:]:
        path=out/r['id']
        s=read(path/'measurement.json') if (path/'measurement.json').exists() else {}
        m[r['direction'],r['key']]=s
        if r['key']=='C' and (path/'result.json').exists():
            rr=read(path/'result.json')['requests']
            if any(j.get('rate_selection')=='installed' and j['status']=='adopted' and j['vehicle'] not in f['members'] for j in rr):
                adopted_elsewhere.add(r['direction'])
    def eligible(row):
        return row.get('finished') and row.get('timing')
    technical=out/'technical_supplement.json'
    failed=m[-1,'M']
    reasons=set(failed.get('denied',{}))-{'adopted'}
    if failed.get('contact') is False and not eligible(failed) and reasons and reasons<={
            'adoption_unconfirmed','missing_or_late_sample'}:
        original=next(r for r in f['flights'] if r['direction']==-1 and r['key']=='M')
        supplement=dict(original,id='supplement_-1_M')
        if not technical.exists():write_json(technical,dict(row=supplement,original=original['id']))
        retried=run_case(out,args,client,supplement['id'],supplement['case'],supplement['config'],profile)
        if eligible(retried):m[-1,'M']=retried
    paired=[(m[d,'M'],m[d,'C']) for d in (1,-1) if eligible(m[d,'M']) and eligible(m[d,'C'])]
    gap=mean((b['dpu_us']-a['dpu_us'])/a['dpu_us'] for a,b in paired) if paired else None
    pass_=len(paired)==2 and len(adopted_elsewhere)==2
    m_members=f['members']
    calibration=out/'cost_calibration.json'
    if pass_ and gap < -.03:
        dev_m=[r for r in f['flights'] if r['key']=='M']
        extra=[sum((j['release_ms']-r['case']['initial_phase_ms'][j['priority']])%180==90
                   for j in fixed_jobs(r)) for r in dev_m]
        api=profile['models']['16']['timing_us']['run_api_wall_us']['50']
        reduction=round(mean(a['dpu_us']-b['dpu_us'] for a,b in paired)/(api*mean(extra)/f['k']))
        k=max(0,f['k']-max(1,reduction))
        members=[f['members'][i*f['k']//k] for i in range(k)]
        rows=[dict(trial(r['case'],'M',members),id=f"calibrated_{r['direction']:+d}_M",
                   direction=r['direction']) for r in dev_m]
        checked=[run_case(out,args,client,r['id'],r['case'],r['config'],profile) for r in rows]
        calibrated=mean((m[r['direction'],'C']['dpu_us']-s['dpu_us'])/s['dpu_us']
                        for r,s in zip(rows,checked)) if all(map(eligible,checked)) else None
        write_json(calibration,dict(rows=rows,gap=calibrated,original_gap=gap,k=k))
        if calibrated is not None:
            for r,s in zip(rows,checked):m[r['direction'],'M']=s
            m_members=members
            gap=calibrated
    all_uniform=all(eligible(m[d,'A']) for d in (1,-1))
    def quality(arm):
        bends=[m[d,arm]['bend_cm'] for d in (1,-1)]
        return mean(m[d,arm]['min_cm'] for d in (1,-1)),-mean(bends) if None not in bends else float('-inf')
    second=bool(all_uniform and all(eligible(m[d,'M']) for d in (1,-1)) and quality('A')>quality('M'))
    write_json(out/'development_gate.json',dict(eligible=pass_,pairs=len(paired),cost_gap=gap,
               cost_matched=gap is not None and abs(gap)<=.03,fixed_members=m_members,
               technical_supplement=technical.exists(),
               adopted_outside_fixed=sorted(adopted_elsewhere),second_static=second))
    if not pass_ or f['diagnostic']:return
    formal=out/'formal.json'
    if not formal.exists():
        rows=[]
        for idx,(shape,level,seed) in enumerate((('single',4.20,21),('reverse',4.25,22),('reverse',4.55,23))):
            for j,d in enumerate((1,-1)):
                block=idx*2+j+1
                c=setup_case(f['n'],shape,level,d,seed)
                # Cyclically exchange the route roles before flying every arm of a block.
                shift=(idx*5+j*4)%f['n']
                for key in ('layouts','bends','gate_times','score_spans_m','initial_offsets'):
                    c[key]=c[key][shift:]+c[key][:shift]
                geometry(c)
                orders=('MCA','CAM','AMC','MAC','CMA','ACM')
                arms=orders[block-1] if second else ('MC' if block%2 else 'CM')
                for arm in arms:
                    q=c if arm!='A' else dict(c,initial_phase_ms=[f['uniform_period_ms']*i//f['n'] for i in range(f['n'])])
                    r=trial(q,arm,m_members if arm=='M' else f['members'],
                            f['uniform_period_ms'] if arm=='A' else 180)
                    rows.append(dict(r,id=f'formal_{block:02d}_{arm}',block=block,direction=d))
        write_json(formal,dict(rows=rows,design_sha256=digest(out/'design.json'),runtime=read(out/'runtime/flight_hashes.json')))
    for r in read(formal)['rows']:
        run_case(out,args,client,r['id'],r['case'],r['config'],profile,r['adaptive'])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);p.add_argument('n',type=int);p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--anchor',action='store_true');a=p.parse_args()
    freeze(a.out,a.n,a.diagnostic,a.anchor)
