"""Freeze, run and audit the real two-aircraft segment-boundary experiment."""
import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import median

from .fullroute_plan import write_json
from .joint18_catalog import RESULTS
from .run_exit_period import difference
from .run_fullroute import read
from .run_joint_duel import NAMES, outcome, trial
from .run_single_period_contrast import digest, STATE_LIMITS
from .turn_score import spatial_score


OLD=RESULTS/'central_switchback_duel_20261207_001/duel_freeze.json'
BLOCKS=RESULTS/'central_switchback_duel_20261207_001/Blocks_joint18/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll'
MODULE=Path(__file__).parent.relative_to(Path.cwd())
PHASES=(400,800,1200)
MS=1_000_000


def freeze(out, pre=None):
    dest=out/'duel_freeze.json'
    if dest.exists():
        raise FileExistsError(dest)
    old=read(OLD)
    plan={k:old[k] for k in ('route','geometry','release_ms','marker','budget_us')}
    files=[OLD,*[MODULE/n for n in ('joint_duel.hpp','run_joint_duel.py','run_segment_live.py','turn_score.py')]]
    assert plan['release_ms'][plan['marker']]==3760
    plan.update(initial_limits=STATE_LIMITS, firmware_nominal_ms=3., sim_sha=digest(BLOCKS), audit_segment_timing=True)
    if pre is None:
        plan['trials']=[dict(name=f'p{p}_{i}_{arm}',offset_us=p,policy=arm,initial=[[0.,0.]]*2)
                       for p in PHASES for i,arm in enumerate(('whole','split','split','whole'),1)]
        plan['phase']='preflight'
    else:
        report=pre/'preflight_audit.json'
        result=read(report)
        if result['qualified_phase_us'] is None:
            raise ValueError('preflight did not meet both admission criteria')
        files.extend((report,pre/'duel_freeze.json'))
        ini=(((0.,0.),(0.,0.)),((.010,.030),(-.010,-.030)),((-.018,-.025),(.016,.040)),
             ((.015,-.030),(.012,-.020)),((-.026,.020),(.023,-.045)),((.020,.050),(-.018,.027)))
        plan['trials']=[dict(name=f'{i:02d}_{arm}',block=i,offset_us=result['qualified_phase_us'],policy=arm,initial=ini[i-1])
                       for i,seq in enumerate(permutations(('whole','defer','split')),1) for arm in seq]
        plan.update(phase='formal',repeatability_ms=result['selected_resolution_ms'])
    plan['sources']={p.as_posix():digest(p) for p in files}
    plan['arm_sha']=(out/'arm_duel/SHA256SUMS.txt').read_text().split()[0]
    write_json(dest,plan)


def classify(raw):
    q=raw['duel'].get('requests',[])
    if len(q)!=2:
        return 'missing_probe'
    l,s=q
    lo,hi=s.get('visible_before_ns'),s.get('visible_after_ns')
    if lo is None:
        return 'no_short_input'
    if 'dpu_start_ns' not in l:
        return 'no_long_inference'
    if hi<=l['dpu_start_ns']:
        return 'before_long'
    seg=l.get('segments')
    if seg:
        if seg['prefix_kernel_start_ns']<lo<=hi<seg['prefix_kernel_end_ns']:
            return 'in_prefix'
        if seg['prefix_end_ns']<lo<=hi<seg['boundary_decision_ns']:
            return 'boundary_wait'
        if seg['suffix_kernel_start_ns']<lo<=hi<seg['suffix_kernel_end_ns']:
            return 'in_suffix'
    elif l['kernel_start_ns']+1000<lo<=hi<l['kernel_end_ns'] and s.get('dpu_start_ns',-1)>=l['dpu_done_ns']:
        return 'whole_blocked'
    if l['dpu_done_ns']<=lo:
        return 'after_long'
    return 'host_overhead_or_boundary'


def complete(dir, plan):
    if not (dir/'result.json').exists():
        err=dir/'failure.json'
        return dict(error=read(err).get('error') if err.exists() else 'no result')
    raw=read(dir/'result.json')
    info=outcome(dir,plan)
    gold=raw['golden_outputs']
    assert len(gold)==32 and all(max(abs(a-b) for a,b in zip(r['whole'],r['split']))<1.e-5 for r in gold)
    origin=raw['server_origin_ns']
    points=read(dir/'tracks.json')
    info['bends_cm']={v:spatial_score(points[v],origin,plan['route']['layout']).get('equivalent_cm') for v in NAMES}
    info['pause_clock']=read(dir/'paused_clock.json')
    info['actual_arrival']=classify(raw)
    info['clock_offset_ns']=raw['clock_offset_ns']
    info['end_clock_offset_ns']=raw['end_clock_offset_ns']
    def time(x):
        if not x or x['upper_ms'] is None:
            return None
        t=x['row']
        event=x['server']
        return dict(tag=t['tag'],model=t['model'],release_ms=t['release_ns']/MS,ps_ready_ms=t['ready_ns']/MS,
                    sample_ms=(t['sample_server_ns']-origin)/MS,adopt_ms=x['upper_ms'],
                    sample_to_adopt_ms=(event['adopted_ns']-t['sample_server_ns'])/MS,
                    received_to_take_ms=(event['taken_ns']-event['received_ns'])/MS,
                    take_to_adopt_ms=(event['adopted_ns']-event['taken_ns'])/MS,
                    slack_ms=(event['expires_ns']-event['adopted_ns'])/MS,on_time=x['on_time'])
    info['commands']={k:time(r) for k,r in info['adopted_probe'].items()}
    info['costs_ms']={k:[r[k]/MS for r in gold] for k in ('whole_api_ns','prefix_api_ns','suffix_api_ns',
                    'prefix_read_ns','suffix_write_ns')}
    return info


def check_preflight(plan,results):
    s=[]
    for phase in PHASES:
        rows=[results[r['name']] for r in plan['trials'] if r['offset_us']==phase]
        w1,s1,s2,w2=rows
        clean=all('error' not in r and r['clock_consistent'] and r['onboard_ontime']==r['planned'] and
                  not any(r['contacts'].values()) and all(v is not None and v>0 for v in r['margins_cm'].values()) and
                  r['api_ms']*1000<=plan['budget_us'] and all(r['commands'].values()) for r in rows)
        count=Counter(r.get('actual_arrival','missing') for r in rows)
        summary=dict(phase_us=phase,arrival=dict(count),clean=clean,repeatable=False,resolvable=False,qualified=False)
        if clean:
            def samples(r):
                return r['commands']['urgent']['sample_to_adopt_ms']
            ww=abs(samples(w1)-samples(w2))
            whole=median(v for r in (w1,w2) for v in r['costs_ms']['whole_api_ns'])
            first=median(v for r in (s1,s2) for v in r['costs_ms']['prefix_api_ns'])
            remaining=whole-first
            advances=[samples(w)-samples(r) for w,r in ((w1,s1),(w2,s2))]
            # The physical update is quantized. A sub-tick device benefit can still be observed if
            # two flights consistently advance to an earlier tick and W/W noise is below that effect.
            floor=max(plan['firmware_nominal_ms'],ww)
            recurring=count['in_prefix']==2 and count['whole_blocked']>=1 and all(r['duel']['yielded'] for r in (s1,s2))
            resolvable=ww<remaining and (remaining>=floor or min(advances)>.75*floor)
            summary.update(whole_ms=whole,prefix_ms=first,remaining_ms=remaining,ww_spread_ms=ww,
                           resolution_ms=floor,sample_to_use_advances_ms=advances,repeatable=recurring,
                           resolvable=resolvable,qualified=recurring and resolvable)
        s.append(summary)
    passed=next((v for v in s if v['qualified']),None)
    return dict(phases=s,qualified_phase_us=passed['phase_us'] if passed else None,
                selected_resolution_ms=passed['resolution_ms'] if passed else None)


def paired(plan,results):
    result=[]
    for i in range(1,7):
        s=results[f'{i:02d}_split']
        for arm in ('whole','defer'):
            b=results[f'{i:02d}_{arm}']
            row=dict(block=i,against=arm)
            if 'error' in b or 'error' in s:
                result.append(dict(row,errors=[x.get('error') for x in (b,s)]))
                continue
            state=[difference(a,c) if a and c else None for a,c in zip(b['pre_state'],s['pre_state'])]
            timing={}
            for lane in ('donor','urgent'):
                x,y=b['commands'][lane],s['commands'][lane]
                advance=x['adopt_ms']-y['adopt_ms'] if x and y else None
                timing[lane]=dict(adopt_advance_ms=advance,
                                  interval_ms=[advance-b['clock_width_ms'],advance+s['clock_width_ms']]
                                  if advance is not None and b['clock_consistent'] and s['clock_consistent'] else None,
                                  sample_to_adopt_advance_ms=x['sample_to_adopt_ms']-y['sample_to_adopt_ms'] if x and y else None)
            def diffs(k):
                return {v:s[k][v]-b[k][v] if None not in (s[k][v],b[k][v]) else None for v in NAMES}
            result.append(dict(row,pair_state=state,pair_valid=all(d and all(x<=y for x,y in zip(d,plan['initial_limits'])) for d in state),
                               timing=timing,margins_delta_cm=diffs('margins_cm'),bends_delta_cm=diffs('bends_cm'),
                               dpu_delta_ms=s['api_ms']-b['api_ms']))
    return dict(pairs=result)


def audit(folder):
    freeze=folder/'duel_freeze.json'
    plan=read(freeze)
    results={}
    files={}
    for r in plan['trials']:
        path=folder/'duel'/r['name']
        try:
            results[r['name']]=complete(path,plan)
        except (ValueError,AssertionError,KeyError,IndexError,TypeError,OSError) as e:
            results[r['name']]=dict(error=repr(e))
        for f in path.glob('*'):
            if f.is_file():
                files[f.relative_to(folder).as_posix()]=digest(f)
    info=check_preflight(plan,results) if plan['phase']=='preflight' else paired(plan,results)
    return dict(info,planned=len(results),results=results,evidence=files,freeze_sha=digest(freeze))


def run(args):
    out=args.out
    p=read(out/'duel_freeze.json')
    assert all(digest(Path(n))==h for n,h in p['sources'].items())
    assert digest(out/'arm_duel/ps_central_admission')==p['arm_sha']
    assert digest(out/'Blocks_joint18/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll')==p['sim_sha']
    args.joint18=True
    (out/'duel').mkdir(exist_ok=True)
    for r in p['trials']:
        folder=out/'duel'/r['name']
        if folder.exists():
            continue
        print('RUN',r['name'],flush=True)
        try:
            trial(args,folder,p,r)
        except Exception as e:
            folder.mkdir(exist_ok=True)
            write_json(folder/'failure.json',dict(error=repr(e)))
            print(r['name'],repr(e),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','run','audit'))
    p.add_argument('out',type=Path)
    p.add_argument('--preflight',type=Path)
    p.add_argument('--audit-out',type=Path)
    p.add_argument('--binary')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    args=p.parse_args()
    if args.mode=='run':
        run(args)
    elif args.mode=='freeze':
        freeze(args.out,args.preflight)
    else:
        write_json(args.audit_out,audit(args.out))
