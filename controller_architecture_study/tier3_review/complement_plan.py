"""Freeze single-lane model, timing and symmetric multi-bend contrasts."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np

from .pilot_runtime import OUT as PREVIOUS, read, sha, write
from .prepare import ALL, RESULTS
from ..airsim_command_timing.base19_trials import configure
from ..airsim_command_timing.control_boundary_plan import step_index
from ..airsim_command_timing.fullroute_plan import gates, reference
from ..airsim_command_timing.gate_rescue19 import ANCHOR
from ..airsim_command_timing.gate_risk import gate_frame
from ..airsim_command_timing.model_segment_trials import lane_geometry, window_anchor
from ..airsim_command_timing.speed_contact_plan import lane, min_bar_gap

OUT = RESULTS/'central_dnn_complement_20261220_001'
MODELS = (19,25,26,27,28,30)
VEHICLE = 'Drone2'
DT = 106
PROFILE = PREVIOUS/'v2/runtime/profile.json'


def case(shape, direction, seed, technical=False):
    source = lane_geometry(direction,[0,0,0],0.)
    c = {k:[source[k][1]] for k in ('layouts','bends','gate_times','score_spans_m')}
    c.update({k:source[k] for k in ('width_m','height_m','bar_m','body_plus_margin_m','speed_mps',
                                   'duration_ms','route_finish_ms')})
    rng = Random(seed)
    c.update(vehicles=[VEHICLE],offsets=[[0.,0.,0.]], direction=direction, shape=shape, seed=seed,
             initial_offsets=[[direction*rng.uniform(-.035,.035),direction*rng.uniform(-.055,.055)]],
             initial_phase_ms=[26],isolated_trial=True,fixed_order_calendar=True,physical_gate_audit=True)
    if shape != 'single':
        # Same magnitude of slope change in the two formal bends.
        span=1.5*5.**2*.45/4.4
        geometry = ((34.,span,.45*direction),(55.,span,0.))
        if shape == 'development':
            geometry = ((34.,10.,.32*direction),(54.,11.8,-.36*direction))
        layout,zones,refs,spans = lane('reverse',0.,5.,geometry)
        c.update(layouts=[layout],bends=[[[a/5,b/5] for a,b in zones]],
                 gate_times=[[x/5 for x in refs]],score_spans_m=[spans])
        if shape == 'multi':
            c['gate_times'][0][1:3] = [(a+.38*(b-a))/5 for a,b in zones]
            peaks=[reference(layout,(a+b)/10,2)[1] for a,b in zones]
            np.testing.assert_allclose(peaks,[direction*4.4,-direction*4.4],atol=1e-6)
    opening=1.770 if technical else 1.620
    c['gate_widths']={VEHICLE:{str(k):opening+c['bar_m'] for k in ((3,) if shape=='single' else (2,3))}}
    c['fleet48_gates']=[[np.r_[x[0][:2],x[1][:2]].tolist() for x in
                        (gate_frame(c,0,2),gate_frame(c,0,3))]]
    return c


def wind(c, sign, jitter=0):
    anchor=round(c['gate_times'][0][2]*1000)
    ref=round(lane_geometry(1,[0,0,0],0.)['gate_times'][1][2]*1000)
    return [[t+anchor-ref+jitter,[0.,sign*abs(v[1]),0.]]
            for t,v in read(ANCHOR/'wind.json')['schedule']]


def slots(c, gate, lead=795):
    start=window_anchor(c['gate_times'][0][gate-1],c['initial_phase_ms'][0],lead)
    return list(range(start,start+12*DT,DT))


def short_rows(stage, strongest=26, add29=False, background=25, other=()):
    if stage=='tech':
        definitions=[('single',1,0,20000),('single',-1,0,20000)]
        arms=(25,25,30)
    elif stage=='screen':
        definitions=[('single',d,w,22000+i) for d in (1,-1) for i,w in enumerate((0,1,-1))]
        definitions.extend(('development',d,0,22003) for d in (1,-1))
        arms=MODELS+((29,) if add29 else ())
    elif stage=='timing':
        definitions=[('single',d,d,22120) for d in (1,-1)]
        arms=()
    else:
        definitions=[('single',d,w,22830+i) for d in (1,-1) for i,w in enumerate((0,1,-1))]
        arms=tuple(dict.fromkeys((28,30,strongest,*other)))
    planned=[]
    for block,(shape,direction,sign,seed) in enumerate(definitions,1):
        c=case(shape,direction,seed,stage=='tech')
        g=round(c['gate_times'][0][2]*1000)
        actions=[]
        if stage=='timing':
            for lead in (355,143):
                for a in ('keep','mid','large','extra'):
                    actions.append((a,lead,False))
        else:
            k=(block-1)%len(arms)
            actions=[(m,795,False) for m in arms[k:]+arms[:k]]
            if stage=='screen':
                actions+=[(25,795,True)]+([(30,795,True)] if block in (1,4) else [])
        for order,(arm,lead,repeat) in enumerate(actions,1):
            base=range(c['initial_phase_ms'][0],g+1000,DT)
            switch=slots(c,3,lead)[0]
            stop=switch+12*DT if stage!='timing' else switch+DT
            picked={t:background for t in base}
            if stage=='timing':
                picked[switch]={'keep':25,'mid':26,'large':30,'extra':25}[arm]
                if arm=='extra': picked[switch+53]=25
            else:
                picked.update({t:arm for t in base if switch<=t<stop})
            end=max(g+950,stop+2*DT)
            assert len({step_index(t,0) for t in picked})==len(picked)
            planned.append(dict(id=f'{stage}_{block:02}_{order:02}',stage=stage,block=block,arm=str(arm),
                lead=lead,case=c,gate=3,begin=switch,stop=stop,end=end,repeat=repeat,background=background,
                wind_sign=sign,wind=wind(c,sign,0 if stage!='holdout' else (0,41,-37)[(block-1)%3]),
                jobs=sorted(picked.items())))
    return planned


def job_grid(c, action, fixed_model=25, period=DT, extra_count=11):
    phase=c['initial_phase_ms'][0]
    base=list(range(phase,c['duration_ms'],period))
    windows=[slots(c,g) for g in (2,3)]
    assert windows[1][0]-windows[0][-1]>=3*DT
    changes={}
    additions=[]
    if action in ('route','reverse','uniform','joint','period','matched_period'):
        assert period==DT
    if action in ('route','reverse','uniform'):
        model=(30,28) if c['direction']==1 else (28,30)
        if action=='reverse':model=model[::-1]
        if action=='uniform':model=(fixed_model,)*2
        changes={t:m for times,m in zip(windows,model) for t in times}
    if action in ('period','joint','matched_period'):
        pools=[sorted((t for t in w if t+DT in base),
                      key=lambda t:abs(t+53-w[6])) for w in windows]
        count=extra_count
        candidates=[t for pair in zip(*pools) for t in pair][:count]
        additions=[t+53 for t in candidates]
        if action=='joint':
            # Freeze an explicit once-middle versus half-period choice for
            # only the same decision positions as T-only.
            for t in candidates[:2]:
                additions.remove(t+53)
                changes[t]=26
        if action=='matched_period':
            additions=[t+53 for t in candidates[2:]]
    assert all(t-53 in base and t+53 in base for t in additions)
    times=sorted(base+additions)
    background=25 if action in ('route','reverse','uniform','period','joint','matched_period') else fixed_model
    jobs=[dict(vehicle=VEHICLE,priority=0,release_ms=t,original_release_ms=t,
        period_ms=times[i+1]-t if i+1<len(times) else period,model=changes.get(t,background),
        optional=False,recovery_role='base',study_role='inserted' if t in additions else 'base',
        serving_gates=[g for g,w in zip((2,3),windows) if w[0]<=t<=w[-1]+53],
        segment=sum(t>=w[0] for w in windows)) for i,t in enumerate(times)]
    return jobs


def predicted(jobs, costs):
    return sum(costs[str(x['model'])]['median_us'] for x in jobs)


def candidate_grid(c,costs):
    target=predicted(job_grid(c,'route'),costs)
    candidates=[]
    for m in ALL:
        cost=costs[str(m)]['median_us']
        nominal=round(c['duration_ms']*cost/target)
        for t in sorted(set((53,60,80,90,99,106,120,150,180))|{nominal+k for k in range(-2,3)}):
            if 48<=t<=190:
                jobs=job_grid(c,'fixed',m,t)
                value=predicted(jobs,costs)
                candidates.append(dict(model=m,period=t,count=len(jobs),estimated_us=value,
                                       ratio=value/target))
    return target,candidates


def validate_geometry(c):
    layout=c['layouts'][0]
    for seg in layout['segments'][1:]:
        t=seg['start_time']
        for k in (0,1,2):
            np.testing.assert_allclose(reference(layout,t-1e-9,k),reference(layout,t,k),atol=1e-6)
    assert layout['duration']-c['duration_ms']/1000>=2.
    turns=[]
    for gate,span in zip((2,3),c['bends'][0]):
        acceleration=reference(layout,sum(span)/2,2)[1]
        turns.append(dict(gate=gate,interval_s=span,at_gate_s=c['gate_times'][0][gate-1],
                          signed_peak_mps2=float(acceleration),fixed_releases_ms=slots(c,gate)))
    gate_rows=[]
    for gate in gates(c,0):
        gap=min_bar_gap(c,0,gate)
        assert min(gap.values())>0, gap
        v=reference(layout,c['gate_times'][0][gate.index-1],1)
        yaw=2*np.arctan2(gate.orientation[3],gate.orientation[0])
        assert v[0]*np.cos(yaw)+v[1]*np.sin(yaw)>0
        gate_rows.append(dict(gate=gate.index,center=gate.center.tolist(),yaw_rad=float(yaw),reference_gap=gap))
    return dict(turns=turns,gates=gate_rows)


def realtime_rows(stage, costs, selection=None):
    result=[]
    searched=[]
    for block in range(1, (2 if stage in ('rttech','dev') else 6)+1):
        direction=1 if block<=(1 if stage in ('rttech','dev') else 3) else -1
        sign=(0,1,-1)[(block-1)%3] if stage=='formal' else (0 if stage=='rttech' else direction)
        seed=(23730+(block-1)%3 if stage=='formal' else 23360+block%2)
        c=case('development' if stage=='dev' and direction==-1 else 'multi',direction,seed,stage=='rttech')
        target,grid=candidate_grid(c,costs)
        searched.extend(dict(x,block=block,target_us=target) for x in grid)
        count=min(range(1,25),key=lambda n:abs(predicted(job_grid(c,'period',extra_count=n),costs)-target))
        if stage=='rttech':
            arms=[('tech','fixed',25,106)]
        elif stage=='dev':
            arms=[('route','route',25,106),('reverse','reverse',25,106),('period','period',25,106),
                  ('joint','joint',25,106),('fixed19','fixed',19,106)]
            for model in (19,25,26,28,30):
                near=min((x for x in grid if x['model']==model),key=lambda x:abs(x['ratio']-1))
                arms.append((f'budget{model}','fixed',model,near['period']))
        else:
            assert selection
            eq=selection[str(direction)]
            fixed_models=tuple(dict.fromkeys((19,26,28,30,eq.get('strongest',26))))
            arms=[(f'fixed{m}','fixed',m,106) for m in fixed_models]
            arms+=[('fixed_budget','fixed',eq['model'],eq['period']),('uniform','uniform',eq['uniform'],106),
                   ('route','route',25,106),('reverse','reverse',25,106),('period','period',25,106),
                   ('joint','joint',25,106),('matched_period','matched_period',25,106)]
            k=(block-1)%len(arms)
            arms=arms[k:]+arms[:k]
        aliases={}
        for name,action,m,t in arms:
            j=job_grid(c,action,m,t,count)
            sig=tuple((x['release_ms'],x['model']) for x in j)
            if sig in aliases:
                aliases[sig]['aliases'].append(name)
                continue
            cc=configure(c,j,65)
            cc.update(fleet48_mode='fixed',fleet48_dispatch='D',api_budget_us=c['duration_ms']*1000)
            cc['recovery'].update(hetero_grid=True,half_width_m=.81-c['body_plus_margin_m'])
            row=dict(id=f'{stage}_{block:02}_{name}',case=cc,jobs=j,block=block,arm=name,batch=stage,
                     aliases=[name],order=len(aliases)+1,wind=wind(c,sign,0 if stage!='formal' else (0,42,-34)[(block-1)%3]),
                     wind_sign=sign,windows=[slots(c,g) for g in (2,3)],target_api_us=target,
                     reserved_api_us=predicted(j,costs),model_counts=dict(Counter(x['model'] for x in j)))
            aliases[sig]=row
            result.append(row)
        if stage=='formal':
            first=next(x for x in aliases.values() if 'fixed19' in x['aliases'])
            result.append(dict(first,id=f'{stage}_{block:02}_repeat19',aliases=['repeat19'],
                               order=len(aliases)+1,arm='repeat19'))
    return result,searched


def freeze(out, stage, rows):
    p=out/'freeze'
    p.mkdir(exist_ok=True)
    f=p/f'{stage}.json'
    with f.open('x',encoding='utf-8') as stream:
        import json
        json.dump(rows,stream,indent=2,allow_nan=False)
    (p/f'{stage}.sha256').write_text(sha(f)+'\n',encoding='ascii')
    print(stage,len(rows),sha(f))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('tech','screen','holdout','timing','rttech','dev','formal'))
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--strongest',type=int,default=26)
    p.add_argument('--selection',type=Path)
    p.add_argument('--add29',action='store_true')
    p.add_argument('--background',type=int,default=25)
    a=p.parse_args()
    if a.stage in ('rttech','dev','formal'):
        rows,grid=realtime_rows(a.stage,read(PROFILE)['costs'],read(a.selection) if a.selection else None)
    else:
        rows=short_rows(a.stage,a.strongest,a.add29,a.background)
        grid=None
    freeze(a.out,a.stage,rows)
    if grid is not None:
        write(a.out/'freeze'/f'{a.stage}_fixed_search.json',grid)
    if a.stage in ('tech','rttech'):
        c=rows[0]['case']
        write(a.out/'freeze'/f'{a.stage}_geometry.json',
              [dict(gate=g.index,center=g.center.tolist(),axes=g.orientation.tolist(),
                    reference_clearance=min_bar_gap(c,0,g)) for g in gates(c,0)])
