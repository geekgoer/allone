"""Independent single-aircraft development contrast for one extra DPU update."""

import argparse
from collections import Counter
import hashlib
from math import atan2, cos, dist, sin
from pathlib import Path
from statistics import median

import numpy as np

from environment import Gate
from gate_route import segment_gate_crossing
from .fullroute_plan import SPEED, reference, write_json
from .run_exit_period import aligned_state, difference
from .run_fullroute import read
from .run_single_dnn_actions import BODY, HEIGHT, THICKNESS, trial


MS = 1_000_000
ANCHOR = 3960
OBSERVE = ANCHOR+60
GATE_SECONDS = (ANCHOR+500)/1000
WIDTH = 2.2
STATE_LIMITS = (.035,.18,.09)
NOISE_CM = 1.30
ORDER = (
    ('straight_long','straight_short','bend_long','bend_short'),
    ('bend_short','bend_long','straight_short','straight_long'),
    ('straight_short','straight_long','bend_long','bend_short'),
)


def plan_route(shift_time):
    turn=ANCHOR/1000
    end=6.5
    parts=[(0,end,[0.]*6)]
    if shift_time:
        def shift(y,delta):
            return [y,0,0,10*delta/shift_time**3,-15*delta/shift_time**4,6*delta/shift_time**5]
        parts=[(0,turn-shift_time,[0.]*6),(turn-shift_time,turn,shift(0,.68)),
               (turn,turn+shift_time,shift(.68,-.68)),(turn+shift_time,end,[0.]*6)]
    layout=dict(duration=end,segments=[dict(start_time=a,duration=b-a,heading_orientation=[1,0,0,0],
        coefficients=[[SPEED*a,SPEED,0,0,0,0],y,[-3,0,0,0,0,0]]) for a,b,y in parts])
    for start,_,_ in parts[1:]:
        for k in (0,1,2):
            assert dist(reference(layout,start-1e-8,k),reference(layout,start,k))<1e-6
    times=np.linspace(0,end,6501)
    peaks=[max(abs(reference(layout,t,k)[1]) for t in times) for k in (1,2)]
    pos,vel=reference(layout,GATE_SECONDS),reference(layout,GATE_SECONDS,1)
    yaw=atan2(vel[1],vel[0])
    return dict(layout=layout,shift_time_s=shift_time,anchor_ms=ANCHOR,reference_gate_s=GATE_SECONDS,
                bend_span_m=2*SPEED*shift_time,reversal_s=turn if shift_time else None,
                peak_vy_mps=float(peaks[0]),peak_ay_mps2=float(peaks[1]),
                gate_center=pos.tolist(),gate_orientation=[cos(yaw/2),0,0,sin(yaw/2)],gate_yaw=yaw)


def calendar(short):
    middle=(0,135,270,405) if short else (0,180,360)
    return [*range(0,ANCHOR,180),*(ANCHOR+t for t in middle),*range(ANCHOR+540,ANCHOR+1441,180)]


def freeze(out):
    folder=out/'freeze'
    folder.mkdir()
    assert min(WIDTH,HEIGHT)>THICKNESS+2*BODY
    plans={n:plan_route(t) for n,t in (('straight',0.),('bend_1500',1.5),('bend_2000',2.))}
    protocol=dict(routes=plans, order=ORDER, anchor_ms=ANCHOR, observation_ms=OBSERVE,
                  gate_s=GATE_SECONDS, geometry=dict(width_m=WIDTH,height_m=HEIGHT,bar_m=THICKNESS,body_m=BODY),
                  model=5,wind_mps=[0,0,0],long=calendar(False),short=calendar(True),
                  state_limits=STATE_LIMITS,engineering_reference_cm=NOISE_CM)
    write_json(folder/'protocol.json',protocol)
    write_json(folder/'sha256.json',{'protocol.json':digest(folder/'protocol.json')})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crossing(track,gate,origin):
    for a,b in zip(track,track[1:]):
        hit=segment_gate_crossing(a['position'],b['position'],gate)
        if hit is not None:
            fraction=dist(a['position'],hit.point)/dist(a['position'],b['position'])
            return dict(estimate_ns=a['host_ns']-origin+fraction*(b['host_ns']-a['host_ns']),
                        lo_ns=a['host_begin_ns']-origin,hi_ns=b['host_end_ns']-origin)
    return None


def event(row,gate,width,relative_to_ms=ANCHOR):
    result={k:row.get(k) for k in ('tag','previous_tag','status','command_wire','receiver_accepted')}
    for field in ('release_ns','dpu_done_ns','command_send_ns','adoption_upper_ns'):
        result[field.replace('_ns','_ms')]=(row[field]/MS-relative_to_ms) if field in row else None
    stamp=row.get('adoption_upper_ns')
    result['sample_to_adoption_ms']=((row['adopt_server_ns']-row['sample_server_ns'])/MS
                                     if 'adopt_server_ns' in row else None)
    result['gate_relation']=('unconfirmed' if stamp is None else 'no_crossing' if gate is None else
                             'before' if stamp<gate['lo_ns'] else
                             'after' if stamp-width>gate['hi_ns'] else 'uncertain')
    return result


def early_command(rows,gate,width,release_ms=ANCHOR+135,relative_to_ms=ANCHOR):
    early=next((r for r in rows if r['release_ns']==release_ms*MS),None)
    if early is None:
        return dict(status='unpublished')
    result=event(early,gate,width,relative_to_ms)
    if 'adopt_server_ns' not in early:
        return result
    old=max((r for r in rows if 0<r.get('adopt_server_ns',0)<early['adopt_server_ns']),
            key=lambda r:r['adopt_server_ns'],default=None)
    if old is None or old['tag']!=early.get('sample_adopted_id') or old['tag']!=early['previous_tag']:
        return dict(result,comparison='old_command_unconfirmed')
    delta=[x-y for x,y in zip(early['command_wire'],old['command_wire'])]
    return dict(result,old=event(old,gate,width,relative_to_ms),delta=delta,absolute_delta=list(map(abs,delta)),
                units=['rad/s','rad/s','rad/s','fraction'])


def score(raw,plan,releases):
    rows=raw['requests']
    assert [r['release_ns']//MS for r in rows]==releases[:len(rows)]
    assert all(r['model']==5 and r['tag']==i+1 for i,r in enumerate(rows))
    origin=raw['server_origin_ns']
    track=raw['trace']
    gate=Gate(1,plan['gate_center'],plan['gate_orientation'])
    gate_time=crossing(track,gate,origin)
    width=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
    cut=origin+(ANCHOR+135)*MS
    previous=aligned_state(track,origin+OBSERVE*MS,cut,50*MS)
    anchor_row=next((r for r in rows if r['release_ns']==ANCHOR*MS),None)
    if previous:
        version=anchor_row and anchor_row.get('adoption_upper_ns',float('inf'))<OBSERVE*MS
        previous.update(applied_tag=anchor_row['tag'] if version else None)
    trajectory=[]
    for r in track:
        t=(r['host_ns']-origin)/MS-ANCHOR
        if -300<=t<=950:
            x,y,_=r['position']
            err=y-reference(plan['layout'],x/SPEED)[1]
            trajectory.append([t,float(err),r['velocity'][0]])
    window=[r for r in rows if ANCHOR*MS<=r['release_ns']<(ANCHOR+540)*MS]
    commands=[event(r,gate_time,width) for r in rows if r['release_ns']>=ANCHOR*MS]
    statuses=Counter(r['status'] for r in rows)
    if len(rows)<len(releases):
        statuses['unobserved_after_stop']=len(releases)-len(rows)
    margin=raw['metrics']['gate_body_margin_m']
    window_track=[v for v in trajectory if 0<=v[0]<540]
    limits=((2,20),(-3,3),(-3,3),(-2,2))
    clipped=sum('physical_output' in r and (any(not lo<=x<=hi for x,(lo,hi) in
                zip(r['physical_output'],limits)) or r['command_wire'][3] in (0.,1.)) for r in window)
    return dict(planned=len(releases),inferred=sum('dpu_done_ns' in r for r in rows),
                timely_adopted=statuses['adopted'],statuses=statuses,clock_ok=raw['clock_consistent'],
                rejected_inputs=sum(bool(r.get('rejected_channels')) for r in rows),
                early=early_command(rows,gate_time,width),commands=commands,pre_state=previous,
                dpu_us=sum(r.get('dpu_run_us',0) for r in rows),
                window_dpu_us=sum(r.get('dpu_run_us',0) for r in window),
                window_clipped=clipped,window_allocated=len([t for t in releases if ANCHOR<=t<ANCHOR+540]),
                window_inferred=sum('dpu_done_ns' in r for r in window),
                window_timely_adopted=sum(r['status']=='adopted' for r in window),
                crossing_ms=None if gate_time is None else {k[:-3]+'_ms':x/MS-ANCHOR for k,x in gate_time.items()},
                clearance_cm=None if margin is None else margin*100,contacts=raw['metrics']['contacts'],
                peak_y_cm=max((abs(v[1])*100 for v in window_track),default=None),
                forward_mps=median(v[2] for v in window_track) if window_track else None,
                trajectory=trajectory)


def timely(run):
    return 'failure' not in run and run['clock_ok'] and run['timely_adopted']==run['planned']


def flies(run):
    return (timely(run) and run['clearance_cm'] is not None and run['clearance_cm']>0 and
            not run['contacts'] and run['window_clipped']<2 and 'delta' in run['early'])


def compare(runs):
    blocks=[]
    for i in range(1,4):
        block={'block':i}
        for lane in ('straight','bend'):
            old,new=(runs[f'{i:02}_{lane}_{arm}'] for arm in ('long','short'))
            a,b=(r.get('pre_state') for r in (old,new))
            diffs=difference(a,b) if a and b else None
            pre_ok=bool(diffs is not None and all(d<=limit for d,limit in zip(diffs,STATE_LIMITS))
                        and a['applied_tag'] is not None and a['applied_tag']==b['applied_tag'])
            margins=[r.get('clearance_cm') for r in (old,new)]
            usable=(pre_ok and timely(old) and flies(new) and None not in margins and not old['contacts'])
            block[lane]=dict(pre_state_delta=diffs,pre_state_matches=pre_ok,comparable=usable,
                gain_cm=margins[1]-margins[0] if None not in margins else None,
                extra_window_us=(new['window_dpu_us']-old['window_dpu_us']
                                  if 'window_dpu_us' in old and 'window_dpu_us' in new else None),
                extra_total_us=(new['dpu_us']-old['dpu_us'] if 'dpu_us' in old and 'dpu_us' in new else None),
                short_early_before=(new.get('early',{}).get('gate_relation')=='before'))
        s,b=(block[n]['gain_cm'] for n in ('straight','bend'))
        block['interaction_cm']=b-s if s is not None and b is not None else None
        block['comparable']=all(block[n]['comparable'] for n in ('straight','bend'))
        blocks.append(block)
    valid=[b for b in blocks if b['comparable']]
    median_bend=median(b['bend']['gain_cm'] for b in valid) if valid else None
    interaction=median(b['interaction_cm'] for b in valid) if valid else None
    supportive=sum(b['bend']['gain_cm']>0 and b['interaction_cm']>0 and
                   all(b[n]['short_early_before'] for n in ('straight','bend')) for b in valid)
    repeated={}
    for lane in ('straight','bend'):
        measured=[runs[f'{i:02}_{lane}_long'].get('clearance_cm') for i in range(1,4)]
        repeated[lane]=measured
    return dict(attempts=len(runs),blocks=blocks,comparable_blocks=len(valid),
                median_bend_gain_cm=median_bend,median_interaction_cm=interaction,baseline_clearance_cm=repeated,
                advance=(supportive>=2 and median_bend>NOISE_CM and interaction>NOISE_CM),runs=runs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run','replay'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--binary')
    parser.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    parser.add_argument('--sim-host',default='192.168.77.1')
    parser.add_argument('--port',type=int,default=41593)
    parser.add_argument('--jump',default='vitis-vm')
    parser.add_argument('--board',default='axu3egb')
    args=parser.parse_args()
    if args.mode=='freeze':
        return freeze(args.out)
    root=args.out
    freeze_file=root/'freeze/protocol.json'
    assert digest(freeze_file)==read(root/'freeze/sha256.json')['protocol.json']
    protocol=read(freeze_file)
    if args.mode=='run':
        import airsim
        if not args.binary:
            parser.error('run requires --binary')
        client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
        if not client.ping():
            raise RuntimeError('isolated Blocks unavailable')
        args.width,args.direction=WIDTH,1
        args.output=root/'preflight'
        args.output.mkdir()

        def fly(name,lane,short):
            plan=protocol['routes'][lane]
            prepared=dict(plan,gate=Gate(1,plan['gate_center'],plan['gate_orientation']))
            try:
                trial(args,client,lane,False,'period' if short else 'reference',name,prepared)
            except Exception as exc:
                write_json(args.output/f'{name}.failure.json',dict(failure=repr(exc)))
            result=load_score(args.output,name,plan,protocol['short' if short else 'long'])
            print(name,result.get('statuses',result.get('failure')),result.get('clearance_cm'),flush=True)
            return result

        pre={}
        for lane in ('straight','bend_1500'):
            pre[lane]=fly(lane,lane,True)
        bent='bend_1500'
        turn=pre[bent]
        if (turn.get('contacts') or turn.get('rejected_inputs') or turn.get('window_clipped',0)>=2 or
                timely(turn) and (turn['clearance_cm'] is None or turn['clearance_cm']<=0)):
            bent='bend_2000'
            pre[bent]=fly(bent,bent,True)
        write_json(root/'preflight_summary.json',pre)
        if not flies(pre['straight']) or not flies(pre[bent]):
            print('STOP_AT_PREFLIGHT')
            return
        write_json(root/'selection.json',dict(bend=bent,protocol_sha256=digest(freeze_file),
                                             basis='short-only capability preflight'))
        args.output=root/'formal'
        args.output.mkdir()
        for i,order in enumerate(protocol['order'],1):
            for name in order:
                lane,arm=name.split('_')
                fly(f'{i:02}_{name}',bent if lane=='bend' else lane,arm=='short')
    selected=read(root/'selection.json')
    assert selected['protocol_sha256']==digest(freeze_file)
    runs={}
    for i,order in enumerate(protocol['order'],1):
        for item in order:
            lane,arm=item.split('_')
            name=f'{i:02}_{item}'
            plan=protocol['routes'][selected['bend'] if lane=='bend' else lane]
            runs[name]=load_score(root/'formal',name,plan,protocol[arm])
    result=compare(runs)
    write_json(root/'comparison.json',result)
    print('attempts',len(runs),'comparable blocks',result['comparable_blocks'],'advance',result['advance'])


def load_score(folder,name,plan,releases):
    path=folder/f'{name}.json'
    if path.is_file():
        return score(read(path),plan,releases)
    failure=folder/f'{name}.failure.json'
    return read(failure) if failure.is_file() else dict(failure='missing_trial')


if __name__=='__main__':
    main()
