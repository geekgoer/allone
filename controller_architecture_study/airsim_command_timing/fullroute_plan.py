"""Freeze the three routes and every release before connecting to AirSim."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from environment import Gate
from .run_central_admission import VEHICLES


DURATION_MS = 24000
SPEED = 1.6
BENDS = (((4,7),(15,18)), ((8,11),(17,20)), ((11,14),(20,23)))
COST_US = 100
MAIN_CALLS = 444
WIDE_CALLS = 540
PHASE_MS = (0, 45, 90)
PATH_MS = 16
DEADLINE_MS = 55


def write_json(path, data):
    # Dump directly to disk. The indented encoding may otherwise allocate
    # millions of temporary strings for a large frozen schedule or trace.
    from tempfile import NamedTemporaryFile

    stream=NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                              prefix=f'.{path.name}.',suffix='.writing',delete=False)
    temp=Path(stream.name)
    try:
        with stream:
            json.dump(data,stream,indent=2,allow_nan=False)
            stream.write('\n')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def reference(layout, seconds, derivative=0):
    seconds = np.clip(seconds, 0., layout['duration'])
    segment = next((s for s in layout['segments'] if seconds<s['start_time']+s['duration']),
                   layout['segments'][-1])
    t = seconds-segment['start_time']
    return np.array([np.polynomial.polynomial.polyval(t,np.polynomial.polynomial.polyder(c,derivative))
                     for c in segment['coefficients']])


def route(bends, direction=1):
    segments = []
    start, y = 0, 0.
    for left,right in (*bends,(24,24)):
        segments.append((start,left,[y,0,0,0,0,0]))
        if right==left:
            break
        span = right-left
        step = .68*direction if start==0 else -.68*direction
        segments.append((left,right,[y,0,0,10*step/span**3,-15*step/span**4,6*step/span**5]))
        start, y = right, y+step
    return dict(duration=24,segments=[
        dict(start_time=a,duration=b-a,heading_orientation=[1,0,0,0],
             coefficients=[[SPEED*a,SPEED,0,0,0,0],lateral,[-3,0,0,0,0,0]])
        for a,b,lateral in segments])


def scene(direction=1):
    layouts = [route(bends,direction) for bends in BENDS]
    times = [[2., (a+b)/2, b+.6,(c+d)/2,d+.45,23.7] for ((a,b),(c,d)) in BENDS]
    return dict(layouts=layouts, bends=BENDS, gate_times=times, offsets=[[0,-66+12*i,0] for i in range(3)],
                duration_ms=DURATION_MS, width_m=2.2, height_m=2.6, bar_m=.15,
                body_plus_margin_m=.525, initial_phase_ms=PHASE_MS)


def gates(scene, i):
    layout = scene['layouts'][i]
    for k,t in enumerate(scene['gate_times'][i],1):
        point,vel = reference(layout,t),reference(layout,t,1)
        yaw = np.arctan2(vel[1],vel[0])
        yield Gate(k,point,[np.cos(yaw/2),0,0,np.sin(yaw/2)])


def check_scene(case):
    for layout,bends,times in zip(case['layouts'],case['bends'],case['gate_times']):
        assert tuple(sorted(times))==tuple(times) and all(.0<t<24 for t in times)
        assert np.all(np.diff(times)*SPEED>.34), 'consecutive gates overlap along x'
        for s in layout['segments'][1:]:
            t = s['start_time']
            for derivative in (0,1,2):
                assert np.linalg.norm(reference(layout,t-1e-8,derivative)-reference(layout,t,derivative))<1e-6
        for a,b in bends:
            assert max(abs(reference(layout,t,2)[1]) for t in np.linspace(a,b,121))>.3
    assert sum(a<=17.5<b for bends in case['bends'] for a,b in bends)==2


def calendar(case, periods, hard=None):
    rows=[]
    for i,(period,phase,bends) in enumerate(zip(periods,case['initial_phase_ms'],case['bends'])):
        t = phase
        while t<DURATION_MS:
            segment = 2*sum(t>=b*1000 for _,b in bends)+int(any(a*1000<=t<b*1000 for a,b in bends))
            step = hard if hard and segment%2 else period
            row = dict(vehicle=VEHICLES[i], release_ms=t, period_ms=step, model=5, priority=i, segment=segment)
            rows.append(row)
            t += step
    rows.sort(key=lambda row:(row['release_ms'],row['priority']))
    return rows


def demand(rows):
    releases = np.array([r['release_ms'] for r in rows])
    rolling = int(max(np.searchsorted(releases,releases+1000)-np.arange(len(releases))))
    end = 0
    worst = 0
    for job in rows:
        t = job['release_ms']
        end = max(end,t)+PATH_MS
        worst = max(worst,end-t)
    return dict(calls=len(rows), reservation_us=len(rows)*COST_US,
                max_rolling_1s_us=rolling*COST_US, predicted_worst_path_ms=worst,
                path_reservation_ms=PATH_MS, command_deadline_ms=DEADLINE_MS)


def write_calendar(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def paired_schedule(selection):
    return [(f'pair_{k:02}_{arm}',selection[arm],MAIN_CALLS) for k in range(1,7)
            for arm in (('a','b') if k%2 else ('b','a'))]


def make_plans(case, folder):
    choices = {
        'a135': ([135]*3,None), 'a165': ([165]*3,None), 'a180': ([180]*3,None),
        'a_mix_1': ([150,165,180],None), 'a_mix_2': ([180,150,165],None),
        'a_mix_3': ([165,180,150],None), 'b180_135': ([180]*3,135),
        'b180_150': ([180]*3,150), 'b185_135': ([185]*3,135)}
    index = {}
    for name,(periods,hard) in choices.items():
        rows = calendar(case,periods,hard)
        assert rows==sorted(rows,key=lambda row:(row['release_ms'],row['priority']))
        for i,vehicle in enumerate(VEHICLES):
            own = [r for r in rows if r['vehicle']==vehicle]
            assert all(b['release_ms']-a['release_ms']==a['period_ms'] for a,b in zip(own,own[1:]))
            assert {(r['model'],r['priority']) for r in own}=={(5,i)}
            if not hard:
                assert {r['period_ms'] for r in own}=={periods[i]}
                assert rows==calendar(case,periods,hard=0)  # Disabled B equals A, including ties.
        stats=demand(rows)
        index[name]=dict(periods=periods, hard_ms=hard, **stats,
                         eligible=stats['calls']<=MAIN_CALLS and stats['predicted_worst_path_ms']<=DEADLINE_MS)
        write_calendar(folder/f'{name}.csv', rows)
    write_json(folder/'candidates.json',index)
    return index


def plot_scene(case, folder):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    colors=['#006BA6','#B44900','#008467']
    t=np.linspace(0,24,481)
    map_fig,axis=plt.subplots(figsize=(11,4),layout='constrained')
    time_fig,axes=plt.subplots(2,1,figsize=(11,5),sharex=True,layout='constrained')
    for i,(layout,bends,c) in enumerate(zip(case['layouts'],case['bends'],colors)):
        xy=np.array([reference(layout,x)[:2] for x in t])
        local_y=xy[:,1]+case['offsets'][i][1]
        axis.plot(xy[:,0],local_y,color=c,lw=1.2,label=VEHICLES[i])
        for a,b in bends:
            mask=(t>=a)&(t<=b)
            axis.plot(xy[mask,0],local_y[mask],color=c,lw=3.5)
            axes[0].broken_barh([(a,b-a)],(i-.25,.5),facecolor=c)
        for j,(gt,gate) in enumerate(zip(case['gate_times'][i],gates(case,i)),1):
            x,y=gate.center[:2]+np.array(case['offsets'][i][:2])
            axis.plot(x,y,marker='|',ms=12,mew=2,color='#191919')
            axis.annotate(str(j),(x,y),xytext=(0,5),textcoords='offset points',ha='center',fontsize=8)
            axes[0].annotate(str(j),(gt,i),xytext=(0,8 if j%2 else -14),textcoords='offset points',ha='center',fontsize=8)
        v=np.array([reference(layout,x,1)[:2] for x in t])
        a=np.array([reference(layout,x,2)[:2] for x in t])
        speed=np.linalg.norm(v,axis=1)
        curve=abs(v[:,0]*a[:,1]-v[:,1]*a[:,0])/speed**3
        axes[1].plot(t,curve,color=c,label=f'{VEHICLES[i]} · {speed.min():.2f}–{speed.max():.2f} m/s')
    axis.set(xlabel='世界 x（m）',ylabel='世界 y（m）',title='三机全航程俯视 · 粗线为短弯，数字为门号')
    axis.set_aspect('equal',adjustable='box')
    axis.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.25))
    for ax in axes:
        ax.axvspan(17,18,color='#DCDCDC',zorder=0)
    axes[0].set(yticks=range(3),yticklabels=VEHICLES,ylim=(-.6,2.6),title='三机难段与门位 · 灰区为两机重叠')
    axes[0].invert_yaxis()
    axes[1].set(xlabel='名义航程时间（s）',ylabel='参考曲率（1/m）',xlim=(0,24))
    axes[1].legend(ncol=3,fontsize=8)
    for fig,name in ((map_fig,'route_top'),(time_fig,'route_timeline')):
        fig.savefig(folder/f'{name}.png',dpi=200)
        plt.close(fig)


def freeze(folder):
    folder.mkdir(parents=True)
    case=scene()
    check_scene(case)
    check_scene(scene(-1))
    write_json(folder/'route.json',case)
    plot_scene(case,folder)
    index=make_plans(case,folder)
    paths=[folder/'route.json',folder/'candidates.json',*sorted(folder.glob('*.csv'))]
    write_json(folder/'sha256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    print(json.dumps(index,indent=2))


def freeze_equal_calls(folder, original):
    """Prepare a new A against the exact B from the first whole-route heldout run."""
    source=original/'freeze'
    manifest=json.loads((source/'sha256.json').read_bytes())
    selection_bytes=(original/'heldout/frozen_selection.json').read_bytes()
    selection=json.loads(selection_bytes)
    b_name=selection['b']
    route_bytes=(source/'route.json').read_bytes()
    b_bytes=(original/'heldout/B_releases.csv').read_bytes()
    for name,data in [('route.json',route_bytes),(b_name+'.csv',b_bytes)]:
        if hashlib.sha256(data).hexdigest()!=manifest[name]:
            raise ValueError('historical file differs from its frozen digest: '+name)
    case=json.loads(route_bytes)
    fixed=calendar(case,[172]*3)
    segmented=list(csv.DictReader(b_bytes.decode('utf-8').splitlines()))
    for name in VEHICLES:
        for rows in (fixed,segmented):
            own=[r for r in rows if r['vehicle']==name]
            if len(own)!=140 or any(int(r['model'])!=5 for r in own):
                raise ValueError('expected 140 model-5 calls for '+name)
    folder.mkdir(parents=True)
    (folder/'route.json').write_bytes(route_bytes)
    (folder/(b_name+'.csv')).write_bytes(b_bytes)
    write_calendar(folder/'a172.csv',fixed)
    comparison={k:selection[k] for k in ('net_tolerance_m','rmse_tolerance_m','spent_tolerance_fraction')}
    comparison.update(a='a172',b=b_name,budget_us=MAIN_CALLS*COST_US,calls_per_vehicle=140,
                      original_selection_sha256=hashlib.sha256(selection_bytes).hexdigest())
    write_json(folder/'equal_selection.json',comparison)
    write_json(folder/'matrix.json',paired_schedule(comparison))
    write_json(folder/'sha256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())})
    print('Frozen six A172/B pairs, 140 calls per vehicle and arm:',folder)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--equal-calls-from',type=Path,help='original run containing freeze/ and heldout/')
    args=p.parse_args()
    if args.equal_calls_from:
        freeze_equal_calls(args.output,args.equal_calls_from)
    else:
        freeze(args.output)
