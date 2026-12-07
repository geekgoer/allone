"""Freeze, run, and score single-aircraft model switchback."""
from argparse import ArgumentParser
from pathlib import Path

from environment import Gate
from gate_route import segment_gate_crossing
from .fullroute_plan import write_json
from .joint18_catalog import RESULTS
from .joint18_single_stage import ARMS, SOURCE, assess_stage
from .run_exit_period import aligned_state, difference
from .run_fullroute import read
from .run_single_dnn_actions import trial
from .run_single_period_contrast import digest, STATE_LIMITS

LANE='bend_1500'
ORDERS=(('fixed5','fixed9','state','point'),('point','state','fixed9','fixed5'),
        ('fixed9','point','fixed5','state'),('state','fixed5','point','fixed9'))
ARMS={**{k:ARMS[k] for k in ('fixed5','fixed9')}, 'point':dict(model=9,begin_ms=2460,end_ms=3860),
      'state':dict(model=9,begin_ms=2460,end_ms=3960)}


def freeze(out):
    plan=read(SOURCE)
    route=plan['routes'][LANE]
    reversal=route['reversal_s']
    # Historical samples suggest the previous command still carries lateral speed
    # here. This comparison does not use historical final clearance to choose a cut.
    state=dict(earliest_ms=3760,default_ms=3960,reversal_s=reversal,
               direction=1.,lookahead_s=.34,vy_min=.84)
    names=[dict(id=f'{i:02d}_{a}',arm=a,condition=i//3) for i,o in enumerate(ORDERS,1) for a in o]
    old=RESULTS/'central_joint18_stage2_20261207_001'
    refs=[SOURCE]+sorted((old/'single').glob('*bend_1500_entry9.json'))
    repeat=[x['window_dpu_us']/1000 for k,x in read(old/'single_summary.json')['records'].items()
            if k.endswith('bend_1500_fixed5') and x['delivery_ok']]
    plan.update(calendars={'100':plan['model_tables']['5']},arms=ARMS,rule=state,
        conditions=[[0.,0.],[.02,.10]],trials=names,device_noise_ms=max(repeat)-min(repeat),
        sources={x.as_posix():digest(x) for x in refs})
    if (out/'switch_freeze.json').exists():
        raise FileExistsError('frozen switchback already exists')
    write_json(out/'switch_freeze.json',plan)


def score(raw, plan, arm):
    rules=raw['decisions']
    installed=[d for d in rules if d.get('outcome')=='installed']
    assert len(installed)<=1 and (arm=='state' or not rules)
    selected=plan['arms'][arm].copy()
    if installed:
        selected['end_ms']=installed[0]['future_release_ms']
        assert installed[0]['known_ns']<selected['end_ms']*1e6
        assert installed[0]['observed']==installed[0]['last_adopted']
    result=assess_stage(dict(raw,decisions=[{**d,'started_ns':d['known_ns'],
                                           'finished_ns':d.get('finished_ns',d['known_ns'])}
                                          for d in rules]),dict(plan,arms={arm:selected}),LANE,arm)
    route=plan['routes'][LANE]
    xyz=raw['trace']
    gate=Gate(1,route['gate_center'],route['gate_orientation'])
    crossing=next((p for a,b in zip(xyz,xyz[1:]) if (p:=segment_gate_crossing(a['position'],b['position'],gate))),None)
    apex_x=1.6*route['reversal_s']
    apex=None
    for a,b in zip(xyz,xyz[1:]):
        x,y=a['position'][0],b['position'][0]
        if x<apex_x<=y:
            alpha=(apex_x-x)/(y-x)
            apex=dict(y_m=a['position'][1]+alpha*(b['position'][1]-a['position'][1]),
                      vy_mps=a['velocity'][1]+alpha*(b['velocity'][1]-a['velocity'][1]))
            break
    rows=raw['requests']
    end=next((r for p,r in zip(rows,rows[1:]) if p['model']==9 and r['model']==5),None)
    if end and 'adopt_server_ns' in end:
        result['switch']=dict(release_ms=end['release_ns']/1e6,adopt_upper_ms=end['adoption_upper_ns']/1e6,
                              input_vy_mps=end['velocity'][1])
    if crossing:
        net=plan['geometry']
        result['gate_side_cm']=100*((net['width_m']-net['bar_m'])/2-net['body_m']-abs(crossing.lateral_offset))
        result['gate_vertical_cm']=100*((net['height_m']-net['bar_m'])/2-net['body_m']-abs(crossing.vertical_offset))
    origin=raw['server_origin_ns']
    result.update(apex=apex,decisions=rules,
        pre_cut=aligned_state(xyz,origin+3725_000_000,origin+3760_000_000,50_000_000))
    return result


def rescore(out):
    plan=read(out/'switch_freeze.json')
    records={}
    for t in plan['trials']:
        p=out/'single'/t['id']
        if p.with_suffix('.json').exists():
            records[t['id']]=score(read(p.with_suffix('.json')),plan,t['arm'])
        elif p.with_suffix('.failure.json').exists():
            records[t['id']]=read(p.with_suffix('.failure.json'))
    compare={}
    for a,b in (('fixed5','fixed9'),('fixed5','point'),('fixed5','state'),('point','state'),('fixed9','state')):
        pairs=[]
        for i in range(1,5):
            f,g=(records.get(f'{i:02d}_{x}') for x in (a,b))
            if f is None or g is None:
                continue
            field='pre_first_release' if 'fixed9' in (a,b) else 'pre_cut' if a=='point' else 'pre_state'
            same=[r.get(field) for r in (f,g)]
            d=difference(*same) if all(same) else None
            margins=[r.get('margin_cm') for r in (f,g)]
            scores=[r.get('space',{}).get('equivalent_cm') for r in (f,g)]
            eligible=bool(d and all(v<=lim for v,lim in zip(d,STATE_LIMITS)) and
                          all(r.get('delivery_ok') and r.get('flight_ok') for r in (f,g)) and None not in scores+margins)
            pairs.append(dict(block=i,condition=i//3,eligible=eligible,delta_state=d,
                gain_cm=scores[0]-scores[1] if None not in scores else None,
                margin_delta_cm=margins[1]-margins[0] if None not in margins else None,
                api_delta_ms=g['api_ms']-f['api_ms'] if 'api_ms' in f and 'api_ms' in g else None,
                switch_a=f.get('switch'),switch_b=g.get('switch')))
        valid=[r for r in pairs if r['eligible']]
        enough=len(valid)>=2 and all(r['margin_delta_cm']>=-1.30 for r in valid)
        promote=enough and (sum(r['gain_cm']>=1. for r in valid)>=2 or sum(
            abs(r['gain_cm'])<=1. and r['api_delta_ms']<-plan['device_noise_ms'] for r in valid)>=2)
        compare[a+'>'+b]=dict(pairs=pairs,qualified=promote)
    write_json(out/'switch_summary.json',dict(records=records,comparisons=compare))


def run(out,args):
    import airsim
    plan=read(out/'switch_freeze.json')
    assert all(digest(Path(f))==h for f,h in plan['sources'].items())
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    if not client.ping():
        raise RuntimeError('independent Blocks unavailable')
    args.width,args.direction=plan['geometry']['width_m'],1
    args.joint18=True
    args.output=out/'single'
    args.output.mkdir(exist_ok=True)
    route=plan['routes'][LANE]
    for t in plan['trials']:
        name,arm=t['id'],t['arm']
        p=args.output/name
        if p.with_suffix('.json').exists() or p.with_suffix('.failure.json').exists():
            continue
        prepared=dict(route,bend_period_ms=100,stage_upgrade=plan['arms'][arm],adoption_audit=True,
                      initial_delta=plan['conditions'][t['condition']],
                      gate=Gate(1,route['gate_center'],route['gate_orientation']))
        if arm=='state':
            prepared['state_switchback']=plan['rule']
        try:
            trial(args,client,LANE,False,'reference',name,prepared)
        except Exception as e:
            write_json(p.with_suffix('.failure.json'),dict(failure=repr(e)))
        rescore(out)
        r=read(out/'switch_summary.json')['records'][name]
        print(name,r.get('failure'),r.get('delivery_ok'),r.get('switch'),
              r.get('space',{}).get('equivalent_cm'),r.get('margin_cm'),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','run','rescore'))
    p.add_argument('out',type=Path)
    p.add_argument('--binary')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    a=p.parse_args()
    if a.mode=='run':
        run(a.out,a)
    else:
        (freeze if a.mode=='freeze' else rescore)(a.out)
