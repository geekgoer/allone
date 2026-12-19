"""Freeze three-aircraft model/time crossovers and genuine segment contention."""
import argparse
from copy import deepcopy
from math import ceil
from pathlib import Path
from shutil import copyfile

from .base19_trials import BUDGET_US, configure, freeze_campaign
from .base19_segment import ARMS
from .fleet24 import check_calendar
from .fullroute_plan import gates, reference, write_json
from .gate_rescue19 import ANCHOR, acceleration, scene
from .run_fullroute import read
from .run_single_period_contrast import digest


ROOT=Path('controller_architecture_study/results')
DEFAULT=ROOT/'central_model_segment_3_20261219_001'
PRIOR=ROOT/'central_45_base19_risk_segment_20261216_001'
OLD=ROOT/'central_45_seven_segment_20261216_001'
DT=106
STAGES=('model-development','model-holdout','segment-development','segment-holdout')


def lane_geometry(direction, shifts, initial):
    c=scene()
    c['offsets']=[[0.,y,0.] for y in (-52.,0.,52.)]
    for i, layout in enumerate(c['layouts']):
        for seg in layout['segments']:
            seg['coefficients'][1]=[direction*x for x in seg['coefficients'][1]]
        first,*tail=layout['segments']
        dt=shifts[i]/1000
        first['duration']+=dt
        for seg in tail:
            seg['start_time']+=dt
            seg['coefficients'][0][0]+=5*dt
            for d in (0,1,2):
                assert max(abs(reference(layout,seg['start_time']-1e-8,d)-reference(layout,seg['start_time'],d)))<1e-6
        tail[-1]['duration']-=dt
        g1,g2,g3,g4=c['gate_times'][i]
        c['gate_times'][i]=[g1,g2+dt,g3+dt,g4]
        c['bends'][i]=[[a+dt,b+dt] for a,b in c['bends'][i]]
        c['score_spans_m'][i]=[[a+5*dt,b+5*dt] for a,b in c['score_spans_m'][i]]
        c['initial_offsets'][i]=[direction*(x+initial*(k==0)) for k,x in enumerate(c['initial_offsets'][i])]
        assert len(list(gates(c,i)))==4 and abs(acceleration(layout)-4.4)<.01
    c['direction']=direction
    c.update(isolated_trial=True,fixed_order_calendar=True)
    return c


def releases(c, base_phase, changes, insertions=()):
    jobs=[]
    for i,v in enumerate(c['vehicles']):
        phase=base_phase[i]%DT
        base=list(range(phase,c['duration_ms'],DT))
        extra={t for lane,t in insertions if lane==i}
        ts=sorted(set(base)|extra)
        assert all(t-DT//2 in base and t+DT//2 in base for t in extra)
        for k,t in enumerate(ts):
            section=2*sum(t>=b*1000 for _,b in c['bends'][i])+int(any(a*1000<=t<b*1000 for a,b in c['bends'][i]))
            jobs.append(dict(vehicle=v,priority=i,release_ms=t,original_release_ms=t,
                period_ms=ts[k+1]-t if k+1<len(ts) else DT, model=changes.get((i,t),19),
                optional=False,recovery_role='base',study_role='inserted' if t in extra else 'base',
                serving_gates=[3] if (i,t) in changes or t in extra else [],segment=section))
    return sorted(jobs,key=lambda j:(j['release_ms'],j['priority']))


def window_anchor(gate,phase,lead):
    aim=round(gate*1000)-lead
    return phase+DT*round((aim-phase)/DT)


def gust(direction,shift=0):
    src=read(ANCHOR/'wind.json')['schedule']
    return [[t+shift,[0.,-abs(v[1])*direction,0.]] for t,v in src]


def model_rows(stage,lead_frozen=320):
    dev=stage=='model-development'
    for index in range(6):
        direction=1 if index<3 else -1
        block=index+1
        lead=(520,360,240)[index%3] if dev else lead_frozen
        phase=((17,33,61,61,33,17) if dev else (8,43,79,79,43,8))[index]
        c=lane_geometry(direction,[0,0,0],0 if dev else (-.012,.008,.020)[index%3])
        c['initial_phase_ms']=[phase]*3
        roles=['once19','once22','twice19']; roles=roles[index%3:]+roles[:index%3]
        anchor=window_anchor(c['gate_times'][0][2],phase,lead)
        changes={(roles.index('once22'),anchor):22}
        jobs=releases(c,[phase]*3,changes,[(roles.index('twice19'),anchor+DT//2)])
        expected={r:[(anchor,19),(anchor+53,19)] if r=='twice19' else [(anchor,22 if r=='once22' else 19)] for r in roles}
        for i,r in enumerate(roles):
            own=[j for j in jobs if j['priority']==i]
            assert [(j['release_ms'],j['model']) for j in own if anchor<=j['release_ms']<anchor+DT]==expected[r]
            assert [j['release_ms'] for j in own if j['study_role']=='base']==list(range(phase,c['duration_ms'],DT))
        signal=gust(direction, (0 if index%3 else 85) if dev else (65,-60,115)[index%3])
        calm=(dev and index in (0,3)) or (not dev and index in (2,5))
        if calm: signal=[[t,[0.,0.,0.]] for t,_ in signal]
        condition='calm' if calm else 'wind-' if direction>0 else 'wind+'
        c=bind_config(c,jobs)
        yield dict(id=f'{stage}_{block:02d}',batch=stage,arm='triple',order=block,block=block,phase_ms=phase,
            direction=direction,condition=condition,case=c,jobs=jobs,wind=signal,
            roles=dict(zip(c['vehicles'],roles)),bounds={v:[anchor,anchor+DT] for v in c['vehicles']},
            targets=c['vehicles'],stagger_ms=[0,0,0],anchor=anchor,lead_ms=lead)


def bind_config(c,jobs):
    c=configure(c,jobs,65,sigma=False)
    c['recovery'].update(hetero_grid=True,half_width_m=.81-c['body_plus_margin_m'])
    return c


def cut_profiles():
    rows=read(OLD/'segmentation/probe_summary.json')
    result={}
    for cut in (4,5):
        items={r['method']:r['timing'] for r in rows if r['model']==22 and r['cut']==cut and
               r['source']=='probe_development' and r['count']==r['matching']==96}
        assert 'split' in items and 'insert19' in items,items.keys()
        result[cut]=items
    return result


def segment_rows(stage,choices):
    dev=stage=='segment-development'
    for index,(separation,phase,cut) in enumerate(choices):
        direction=1 if index%2==0 else -1
        long=index%3; short=(long+1)%3; other=(long+2)%3
        shifts=[0]*3; shifts[long]=-separation; shifts[other]=1650
        c=lane_geometry(direction,shifts,0 if dev else (-.018,.011,.025)[index])
        pshort=(23,39,77)[index%3] if dev else (51,68,89)[index]
        first=window_anchor(c['gate_times'][short][2],pshort,265)
        slots=[first-DT,first,first+DT]
        phases=[0]*3; phases[short]=pshort; phases[long]=pshort-phase; phases[other]=pshort+39
        c['initial_phase_ms']=[x%DT for x in phases]
        jobs=releases(c,phases,{(long,t-phase):22 for t in slots})
        c=bind_config(c,jobs)
        windows=[dict(long=[c['vehicles'][long],t-phase],short=[c['vehicles'][short],t]) for t in slots]
        model_slots={(j['vehicle'],j['release_ms']):j['model'] for j in jobs}
        assert all(model_slots[tuple(w['long'])]==22 and model_slots[tuple(w['short'])]==19 for w in windows)
        signal=gust(direction,0 if dev else (77,-48,113)[index])
        if index==0 and dev: signal=[[t,[0.,0.,0.]] for t,_ in signal]
        cutdata=estimated_cut(cut)
        arms=('yield',) if dev else tuple(ARMS[(index+j)%4] for j in range(4))
        for order,arm in enumerate(arms,1):
            q=deepcopy(c)
            q['recovery'].update(segment_mode=arm,segments=[cutdata],segment_mechanism=arm!='whole',
                segment_shadow=arm=='whole',segment_guard_us=350,segment_ready_prediction_us=4400,
                segment_window_start_us=(slots[0]-phase)*1000,segment_window_end_us=(slots[-1]-phase+24)*1000)
            yield dict(id=f'{stage}_{index+1:02d}_{arm}',batch=stage,arm=arm,order=4*index+order if not dev else index+1,
                block=index+1,condition='calm' if index==0 and dev else 'wind-' if direction>0 else 'wind+',
                direction=direction,case=q,jobs=jobs,wind=signal,windows=windows,mirror=direction,roles_swapped=long!=0,
                phase_ms=phase,gap_ms=separation,cut=cut,long_model=22,targets=c['vehicles'])


def estimated_cut(cut):
    # Same declared budgets as the last true-board study for cut 4; cut 5
    # derives the budgets from the same validated standalone probe series.
    items=cut_profiles()[cut]
    row=items['insert19']; regular=items['split']
    def metric(entry,key): return ceil(entry[key]['p99'])+80
    tail=metric(regular,'tail_service_us')
    return dict(model=22,cut=cut,front_us=metric(regular,'front_service_us'),tail_us=tail,
                resumed_us=max(tail,metric(row,'tail_service_us')),api_us=metric(regular,'front_api_us')+
                max(metric(regular,'tail_api_us'),metric(row,'tail_api_us')))


def freeze(out,stage,selection=None):
    rt=out/'runtime'
    arm=rt/'arm_resources'
    binary=arm/'ps_central_admission'
    profile=rt/'seven_profile.json'
    if stage.startswith('model'):
        rows=list(model_rows(stage,selection['lead_ms'] if selection else 320))
    else:
        choices=(selection['choices'] if selection else [(0,0,5),(200,1,5),(400,1,5),
            (600,2,4),(1650,1,4),(400,0,5),(600,4,5),(200,2,5)])
        if stage=='segment-holdout': assert selection and len(choices)==3
        rows=list(segment_rows(stage,choices))
    target=out/stage
    freeze_campaign(target,rows,stage,profile,binary,planner_sha256=digest(Path(__file__)),
        prior_route_sha256=digest(ANCHOR/'config.json'),selection=selection)
    tr=target/'runtime'
    (tr/'arm_resources').mkdir(exist_ok=True,parents=True)
    for dest in ('board_binary.txt','goldens_board.json'):
        if (rt/dest).exists(): copyfile(rt/dest,tr/dest)
    copyfile(binary,tr/'arm_resources/ps_central_admission')
    assert all(check_calendar(r['jobs'],read(profile),BUDGET_US)['feasible'] for r in rows)
    if stage.startswith('model'):
        assert len(rows)==6 and all({*r['roles'].values()}=={'once19','once22','twice19'} for r in rows)
    write_json(target/'schedule_summary.json',[{k:v for k,v in r.items() if k not in ('jobs','case','admission')} |
        dict(planned=len(r['jobs'])) for r in rows])
    print(stage,len(rows),'frozen positions',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=STAGES)
    p.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    p.add_argument('--selection',type=Path)
    a=p.parse_args()
    freeze(a.out,a.stage,read(a.selection) if a.selection else None)
