"""Freeze the control-capacity experiment and the common physical step grid."""
import argparse
from pathlib import Path
import random

from .fullroute_plan import write_json
from .gate_duration_study import TARGET
from .gate_guard_audit import observed_rates
from .joint18_catalog import BUNDLE, RESULTS
from .run_fullroute import read
from .run_single_period_contrast import digest

OLD=RESULTS/'central_gate_duration_20261209_001'
GEOMETRY=RESULTS/'central_gate_guard_20261209_001/development_summary.json'
DLL='Blocks_joint18/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll'
STEP=3_000_064
DECISION=17600
END=20800
PERIODS=(20,40,60,80,120,160,200)
CAL=Path('configs/thrust_calibration.json')
SEED=1210


def step_index(ms,origin):
    return int(round((ms-origin)*1_000_000/STEP))


def commands(spec,start):
    common=list(range(start+80,DECISION,80))
    period=spec['period']
    switch=spec.get('switch',DECISION)
    restore=spec.get('restore',END+1)
    before=[(t,'M5') for t in common+list(range(DECISION,switch,80))]
    active=[(t,spec['controller']) for t in range(switch,min(restore,END+1),period)]
    if restore<=END:
        active+=list((t,'M5') for t in range(restore,END+1,80))
    return before+active


def initial(source,block,ms):
    f=source/f'{block}_F'
    data=read(f/'result.json')
    r=next(x for x in data['requests'] if x['vehicle']==TARGET and x['release_ms']==ms)
    held=next(x for x in data['requests'] if x['tag']==r['sample_adopted_id'])
    rates=observed_rates(read(f/'tracks.json')[TARGET],r['sample_server_ns'])
    assert rates is not None
    return {k:r[k] for k in ('position','velocity','quaternion')}|dict(tag=r['tag'],old_id=r['sample_adopted_id'],
             release_ms=ms,sample_ms=(r['sample_server_ns']-data['server_origin_ns'])/1e6,
             held=held['command_rates_throttle'],common=r['command_rates_throttle'],angular_velocity=rates)


def scaled_wind(base,peak):
    return [[t,[peak/4*x for x in v]] for t,v in base]


def make_trial(block,controller,period,wind,**extra):
    return dict(block=block,controller=controller,period=period,wind=wind,**extra)


def freeze(out):
    out.mkdir(parents=True,exist_ok=False)
    previous=read(OLD/'duration_freeze.json')
    blocks=('b01','b03','b05')
    assert all(previous['cases'][b]['wind']==previous['wave'] for b in blocks)
    anchors={b:initial(OLD,b,16800) for b in blocks}
    earlier={b:initial(OLD,b,16000) for b in blocks[:2]}
    for a in anchors.values():
        assert a['tag']==632 and a['old_id']==629 and 0<=a['sample_ms']-16800<=10
    baseline={}
    for b in blocks[:2]:
        for wind,rep in [(4,1),(-4,1),(0,1),(4,2)]:
            baseline[f'{b}_M5_80_{wind}_{rep}']=make_trial(b,'M5',80,wind,stage='baseline')
    grid={}
    rng=random.Random(SEED)
    for i,b in enumerate(blocks[:2]):
        for controller in (('M5','Q3.5') if i==0 else ('Q3.5','M5')):
            order=list(PERIODS)
            rng.shuffle(order)
            for period in order:
                if controller=='M5' and period==80:
                    continue
                grid[f'{b}_{controller}_{period}_4']=make_trial(b,controller,period,4,stage='period')
    wind_grid={}
    for b in blocks[:2]:
        for wind in (3,2):
            for controller in ('M5','Q3.5'):
                for period in (80,40):
                    wind_grid[f'{b}_{controller}_{period}_{wind}']=make_trial(b,controller,period,wind,stage='wind')
        for wind in (0,-4):
            wind_grid[f'{b}_Q3.5_80_{wind}']=make_trial(b,'Q3.5',80,wind,stage='wind')
    paths=[OLD/'duration_freeze.json',OLD/DLL,GEOMETRY,CAL,BUNDLE/'dpu_model_registry.json',BUNDLE/'normalization.json']
    paths.extend(OLD/f'{b}_F'/n for b in blocks for n in ('result.json','tracks.json','gates.json'))
    write_json(out/'freeze.json',dict(case=previous['case'],anchors=anchors,earlier=earlier,wind=previous['wave'],
                geometry=read(GEOMETRY)['geometry_trace'],seed=SEED,baseline=baseline,period_grid=grid,wind_grid=wind_grid,
                step_ns=STEP,decision_ms=DECISION,end_ms=END,budget_us=75000,hashes={str(p):digest(p) for p in paths},
                selection='prefer 4 then 3 then 2 m/s; budgeted deployed first, lower reservation then fewer changes, longer period, lower model ID',
                holdout_offsets_m=[0.,.02,-.02]))


def audit(out):
    plan=read(out/'freeze.json'); periods={}
    assert [len(plan[k]) for k in ('baseline','period_grid','wind_grid')]==[8,26,20]
    assert all(digest(Path(k))==v for k,v in plan['hashes'].items())
    for group in ('baseline','period_grid','wind_grid'):
        for name,s in plan[group].items():
            anchor=plan['anchors'][s['block']]
            origin=anchor['sample_ms']; seq=commands(s,anchor['release_ms'])
            assert seq[:9]==[(t,'M5') for t in range(16880,17600,80)]
            assert seq[9]==(DECISION,s['controller'])
            release=[(t,step_index(t,origin)) for t,_ in seq]
            wind=[(t,step_index(t,origin)) for t,_ in scaled_wind(plan['wind'],s['wind'])]
            assert abs(origin-16800)<=10 and all(abs(origin+k*STEP/1e6-t)<=1.501 for t,k in release+wind)
            assert all(b-a==s['period'] for (a,_),(b,_) in zip(seq[9:],seq[10:]))
            assert len({k for _,k in release})==len(release)
            assert all(abs(b-a)>=6 for (_,a),(_,b) in zip(release,release[1:]))
            assert seq[-1][0]<=END and wind[-1][0]==19150
            assert not any(scaled_wind(plan['wind'],s['wind'])[-1][1])
            periods[name]=len(seq)
    for b in ('b01','b03'):
        assert all(plan['baseline'][f'{b}_M5_80_4_1'][k]==plan['baseline'][f'{b}_M5_80_4_2'][k]
                   for k in ('period','controller','wind','block'))
    write_json(out/'schedule_audit.json',dict(verified_source_files=len(plan['hashes']),planned_rows=periods,
        paired_slot_policy='Match planned time, not row number; process wind before sample on equal tick.',
        deployment_reservations_us={p:73800+(2880//p-36)*82 for p in (20,40,60,80)}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    if not a.check:
        freeze(a.out)
    audit(a.out)
