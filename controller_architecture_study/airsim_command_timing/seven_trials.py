"""Freeze the seven-model technical, model-isolation, and fleet contrasts."""
import argparse
import csv
from copy import deepcopy
from pathlib import Path
from shutil import copyfile
from statistics import mean

from .block_reallocation import BUDGET_US, assign_shape, content_hash, fleet_case, wind
from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .gate3_timing import freeze as freeze_layout
from .recovery_slack_trials import declared
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_study import table
from .time_joint_trials import cfg, FLOW, NAMES
from .online_admission_trials import baseline


MODELS = (16, 19, 20, 21, 22, 23, 24)
ROOT = Path('controller_architecture_study/results')
OLD = ROOT / 'central_45_time_joint_20261215_001'
HANDOFF = Path('F:/FalconReproduction/airsim_control_models/controller_architecture_study/results/medium6_board_20261216_001/handoff')
MIX = 0


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def prepare(out):
    profile=read(OLD/'runtime/time_joint_profile.json')
    profile.update(seven_models=True, allowed_models=list(MODELS), default_model=16, costs={})
    timing=records(HANDOFF/'timing.csv')
    for model in MODELS:
        match=[r for r in timing if int(r['model_id'])==model]
        api=max(round(float(r['api_us_p99'])) for r in match)
        service=max(round(float(r['service_us_p99'])) for r in match)+80
        if model==16:
            # Retain the busy-fleet allowance for the known baseline.
            service=max(service,2374)
        profile['costs'][str(model)]=dict(api_us=api,service_us=service-80)
    write_json(out/'runtime/seven_profile.json',profile)

    # The primary validation input IDs are shared across all seven models.
    golden=out/'runtime/golden'
    golden.mkdir(exist_ok=True)
    inputs={}
    with (HANDOFF/'board/inputs.txt').open() as stream:
        for line in stream:
            tag, _, raw=line.partition(' ')
            if 76800<=int(tag)<76832:
                inputs[int(tag)]=raw.strip()
    with (HANDOFF/'board/golden.expected').open() as stream:
        expected=[line.split() for line in stream]
    names={int(r['logical_id']):r['model'] for r in records(HANDOFF/'models.csv')}
    for model in MODELS:
        rows=[r for r in expected if int(r[0])==model]
        if len(rows)!=32:
            raise ValueError(f'{model}: wrong count of golden vectors')
        with (golden/(names[model]+'.txt')).open('w',encoding='ascii',newline='\n') as stream:
            for row in rows:
                stream.write(f"{inputs[int(row[1])]} {' '.join(row[6:]+row[2:6])}\n")


def check_goldens(out):
    seen=read(out/'runtime/goldens_board.json')
    if seen['wire_tag_hex']!='6d2e8616f7f8bc1c':
        raise ValueError('unexpected model identity')
    manifest={int(r['logical_id']):r for r in records(HANDOFF/'models.csv')}
    errors={}
    for m in seen['models']:
        ident=m['identity']; i=ident['id']
        expected=manifest[i]
        assert i not in errors and ident['kernel']==expected['kernel']
        assert ident['input_scale']==float(expected['input_scale_actual'])
        assert ident['output_scale']==float(expected['output_scale_actual'])
        assert ident['input_size']==240 and ident['output_size']==4
        assert len(m['rows'])==32 and all(r['status']==0 for r in m['rows'])
        errors[i]=max(abs(a-b) for r in m['rows'] for a,b in zip(r['reference'],r['actual']))
    assert set(errors)==set(MODELS) and max(errors.values())<1e-6
    write_json(out/'runtime/golden_verification.json',errors)


def device_plan(out):
    folder=out/'device'
    folder.mkdir(exist_ok=True)
    copyfile(OLD/'device/raw237.bin',folder/'raw237.bin')
    previous=read(OLD/'device/replay_freeze.json')
    jobs=[]
    for k in range(24):
        for first in MODELS:
            for second in MODELS:
                at=len(jobs)//2*15000
                raw=(k*11+len(jobs)//2)%96
                for model in (first,second):
                    jobs.append(dict(id=len(jobs)+1,input=raw,model=model,release_us=at,ready_us=at))
    write_json(folder/'mixed.json',dict(jobs=jobs,record_output=True))
    write_json(folder/'provenance.json',dict(previous=previous['provenance'],
               vectors_sha256=digest(folder/'raw237.bin')))


def device_audit(out):
    import json
    from collections import defaultdict
    from .time_joint_study import distribution
    path=out/'device'
    specs=read(path/'mixed.json')['jobs']
    with (path/'mixed.jsonl').open(encoding='utf-8-sig') as stream:
        meta,*rows=map(json.loads,stream)
    assert meta['metadata']['wire_tag_hex']=='6d2e8616f7f8bc1c'
    assert len(rows)==len(specs)==2352
    times=defaultdict(list)
    stable={}
    for n,(s,r) in enumerate(zip(specs,rows)):
        assert s['id']==r['id'] and s['model']==r['model']
        model=s['model']
        assert r['status']==0,(s,r)
        key=(model,s['input'])
        assert stable.setdefault(key,r['output'])==r['output']
        times[(model,model if n%2==0 else specs[n-1]['model'])].append(
            (r['api_end_us']-r['api_start_us'],r['end_us']-(rows[n-1]['end_us'] if n%2 else r['begin_us'])))
    write_json(path/'cost_audit.json',dict(identity=meta['metadata'],requests=len(rows),
        distinct_model_inputs=len(stable),transitions=[
        dict(model=m,predecessor=p,api=distribution([a for a,b in samples]),
             service=distribution([b for a,b in samples])) for (m,p),samples in sorted(times.items())]))


def configure(case,jobs,options=(),sigma=False,admission=False,fixture=''):
    c=cfg(case,jobs,options,sigma,admission,fixture)
    c['recovery']['dispatch_guard_us']=350
    return c


def row(source,case,jobs,stage,block,condition,arm,order,signal):
    key=NAMES[condition]
    return dict(source,id=f'{stage}_{block}_{key}_{arm}',block=block,order=order,arm=arm,
                batch=stage,case=case,jobs=jobs,condition=condition,wind=signal,targets=case['vehicles'],
                layout_sha256=content_hash(source['case']))


def model_windows(case,jobs,lanes):
    def lead(i):
        j=jobs[i]
        k=case['vehicles'].index(j['vehicle'])
        return case['gate_times'][k][2]*1000-j['release_ms']
    legal=[i for i,j in enumerate(jobs) if not j.get('optional') and j['recovery_role']=='base'
           and 170<=lead(i)<=790 and j['vehicle'] in lanes]
    # Disjoint endpoint pairs. Address only the next two nearby releases.
    pending=set(legal)
    pairs=[]
    for i in legal:
        if i not in pending:
            continue
        left=jobs[i]
        partners=[k for k in pending if k>i and jobs[k]['vehicle']!=left['vehicle']
                  and jobs[k]['release_ms']-left['release_ms']<=36]
        if partners:
            other=min(partners,key=lambda k:(jobs[k]['release_ms']-left['release_ms'],k))
            pairs.append((i,other))
            pending.difference_update((i,other))
    return pairs


def compare_models(profile,stage):
    old=read(OLD/'technical/gate3_freeze.json')['rows'][0]
    for b in range(1,4 if stage=='allocation' else 5):
        polarity=1 if b%2 else -1
        condition=('calm','calm','wind+','wind-')[b-1]
        source=deepcopy(old)
        case=source['case']
        # The original technical geometry is shared. Use both initial-error signs.
        for lane,off in enumerate(case['initial_offsets']):
            off[0]=polarity*(abs(off[0])+.015*(b+(4 if stage=='confirmation' else 0))*(lane==1))
            off[1]=polarity*abs(off[1])
        base=source['jobs']
        case,base=declared(case,base,'static',service=2374)
        left,right=case['vehicles'][:2]
        pairs=model_windows(case,base,{left,right})
        if not pairs:
            raise ValueError('technical geometry has no two-lane model windows')
        arms=('I','P','R') if stage=='models' else ('P','E')
        if stage=='allocation':
            arms=('L','H')
        arms=arms[b%len(arms):]+arms[:b%len(arms)]
        signal=wind(round(case['gate_times'][1][2]*1000), 0 if condition=='calm' else polarity,0)
        for order,arm in enumerate(arms,1):
            jobs=deepcopy(base)
            actions=[]
            if arm in ('P','R','E'):
                for i,j in pairs:
                    if jobs[i]['vehicle']!=left:
                        i,j=j,i
                    jobs[i]['model'],jobs[j]['model']=((22,19) if arm=='R' else (19,22))
                    if arm=='E':
                        actions.append(dict(receiver=i,donors=[j],model=22,donor_model=19,require_donor=True))
            elif arm in ('L','H'):
                target=right
                for i,j in enumerate(jobs[:-1]):
                    if j['vehicle']!=target or j['recovery_role']!='base':
                        continue
                    gap=case['gate_times'][1][2]*1000-j['release_ms']
                    if 220<=gap<=730:
                        j['model']=22 if arm=='L' else 19
                        mid=next(x for x in jobs if x['vehicle']==target and x['release_ms']==j['release_ms']+90)
                        mid.update(model=19,optional=arm=='L')
            c=configure(case,jobs,actions)
            yield row(source,c,jobs,stage,b,condition,arm,order,signal)


def fixed_choices(case,profile,target,model_filter=None,flight_api=None):
    count=len(case['vehicles'])
    chosen={}
    screening=[]
    for model in (*MODELS,MIX):
        if model_filter is not None and model!=model_filter:
            continue
        # A single fixed mixture is independent of flight outcomes and model availability at runtime.
        assignment=[(19 if k%2 else 22) if model==MIX else model for k in range(count)]
        options=[]
        for p in range(90,196):
            q=dict(case,initial_phase_ms=[p*k//count for k in range(count)])
            approx=sum(((q['duration_ms']-1-offset)//p+1)*profile['costs'][str(m)]['api_us']
                       for offset,m in zip(q['initial_phase_ms'],assignment))
            expected=sum(((q['duration_ms']-1-offset)//p+1)*flight_api[m]
                         for offset,m in zip(q['initial_phase_ms'],assignment)) if flight_api else approx
            options.append((abs(expected-target),p,q,approx,expected))
        for _,p,q,api,predicted in sorted(options,key=lambda opt:opt[0]):
            reason='whole_flight_budget' if api>BUDGET_US else 'further_from_target' if model in chosen else ''
            if not reason:
                jobs=table(q,[(p,m) for m in assignment])
                verdict=check_calendar(jobs,profile,BUDGET_US)
                reason=verdict['reason'] or 'feasible'
                if verdict['feasible']:
                    q,jobs=declared(q,jobs,'observe')
                    chosen[model]=(configure(q,jobs),jobs,predicted)
            screening.append(dict(model=model,period=p,api_us=api,predicted_api_us=predicted,reason=reason))
    return chosen,screening


def dense_reference(out):
    source=out/'development'
    for r in read(source/'gate3_freeze.json')['rows']:
        if not r['arm'].startswith('A') or len(r['jobs'])<8192:
            continue
        path=source/r['id']/'board.log'
        if path.exists() and 'invalid trial command namespace' in path.read_text(encoding='utf-8'):
            yield dict(r,id=r['id'].replace('development_','development_dense_',1),
                       batch='development_dense',first_run_id=r['id'])


def calibrated_fast_reference(out,profile):
    dev=read(out/'analysis/development/time_joint_audit.json')['runs']
    dense=read(out/'analysis/development_dense/time_joint_audit.json')['runs']
    completed=[r for r in dense if r['finished'] and r['timing'] and r['on_time'] and r['arm']=='A19']
    ref={r['block']:r['dpu_us'] for r in dev if r['arm']=='C' and r['finished'] and r['timing']}
    matched=[r for r in completed if r['block'] in ref]
    if not matched or abs(sum(r['dpu_us'] for r in matched)/sum(ref[r['block']] for r in matched)-1)<=.03:
        return [],{}
    api=mean(r['dpu_us']/r['on_time'] for r in matched)
    rows=[]
    for src in read(out/'development_dense/gate3_freeze.json')['rows']:
        if src['block'] not in ref or src['arm']!='A19':
            continue
        offers,screen=fixed_choices(src['case'],profile,ref[src['block']],19,{19:api})
        if 19 in offers:
            case,jobs,_=offers[19]
            rows.append(dict(src,id=src['id'].replace('development_dense_','development_balanced_',1),
                             batch='development_balanced',case=case,jobs=jobs,fixed_screen=screen))
    return rows,{19:api}


def fleet(out,profile,stage):
    old=read(OLD/'formal/gate3_freeze.json')['rows']
    samples=(('1_calm','2_plus','4_minus') if stage=='development'
             else ('1_calm','2_plus','3_minus','4_calm','5_plus','6_minus'))
    fixed=16
    cuts=[]
    flight_api={}
    calibrated_target=None
    if stage=='formal':
        dev=read(out/'analysis/development/time_joint_audit.json')['runs']
        if list(dense_reference(out)):
            supplement=out/'analysis/development_dense/time_joint_audit.json'
            if not supplement.exists():
                raise ValueError('the fast fixed reference needs the wider command namespace before formal freeze')
            dev+=read(supplement)['runs']
            balanced,api=calibrated_fast_reference(out,profile)
            if balanced:
                evidence=out/'analysis/development_balanced/time_joint_audit.json'
                if not evidence.exists():
                    raise ValueError('fixed 19 is outside three percent by flight cost; run development_balanced before formal freeze')
                dev+=read(evidence)['runs']
                old_ids={r['id'].replace('development_balanced_','development_dense_',1) for r in balanced}
                dev=[r for r in dev if r['id'] not in old_ids]
                flight_api=api
                calibrated_target=mean(r['dpu_us'] for r in dev if r['arm']=='C' and r['finished'] and r['timing'])
        trials={}
        for r in dev:
            if r['arm'].startswith('A') and r['finished'] and r['timing']:
                trials.setdefault(r['arm'],[]).append(r)
        if not trials:
            raise ValueError('no fixed configuration finished any development layout')
        max_completed=max(map(len,trials.values()))
        eligible={a:v for a,v in trials.items() if len(v)==max_completed}
        reference={r['block']:r['dpu_us'] for r in dev if r['arm']=='C' and r['finished'] and r['timing']}
        pairs={a:[r for r in v if r['block'] in reference] for a,v in eligible.items()}
        near={a:eligible[a] for a,v in pairs.items() if v and
              abs(sum(r['dpu_us'] for r in v)/sum(reference[r['block']] for r in v)-1)<=.03}
        candidates=near or eligible
        def fixed_quality(name):
            rows=candidates[name]
            bends=[r['bend_cm'] for r in rows if r['bend_cm'] is not None]
            return sum(r['min_cm'] for r in rows), -sum(bends) if len(bends)==len(rows) else float('-inf')

        fixed=int(max(candidates,key=fixed_quality)[1:])
        segment_gate=out/'segmentation/segment_flight_audit.json'
        if segment_gate.exists() and read(segment_gate)['qualified'] and (out/'runtime/whole_board_binary.txt').exists():
            cuts=read(out/'segment_flights/gate3_freeze.json')['qualified_cuts']
    for b,name in enumerate(samples,1):
        source=next(r for r in old if r['id']==f'formal_{name}_C')
        if stage=='formal':
            direction=1 if b in (1,3,4) else -1
            depth=(4.32,4.48,4.38,4.52,4.33,4.45)[b-1]
            case=assign_shape(fleet_case('single',depth,direction,251+b,2),'standard')
            from .block_reallocation import allocation
            full,windows,omitted,_=allocation(case,profile,{},quantity=39)
            keys={(v,t) for (v,k),p in windows.items() if (v,k) in omitted for t in p['slots']}
            source=dict(case=case,jobs=[dict(j,optional=(j['vehicle'],j['release_ms']) in keys) for j in full])
        _,_,case,jobs,options,_=baseline(source,profile)
        target=check_calendar(jobs,profile,BUDGET_US)['reserved_us']
        offers,screen=fixed_choices(case,profile,target)
        if fixed in flight_api:
            offers,calibrated_screen=fixed_choices(case,profile,calibrated_target,fixed,flight_api)
            screen.extend(dict(x,calibration='actual_development_API') for x in calibrated_screen)
        seeded=deepcopy(jobs)
        swaps=[]
        for x,y in model_windows(case,seeded,set(case['vehicles'])):
            # Choose the prior assignment by time to gate, independent of in-flight state.
            # A naturally observed reversal can exchange the same two kernels.
            def lead(k):
                j=seeded[k]
                return case['gate_times'][case['vehicles'].index(j['vehicle'])][2]*1000-j['release_ms']
            cheap,expensive=sorted((x,y),key=lead,reverse=True)
            seeded[cheap]['model'],seeded[expensive]['model']=19,22
            if check_calendar(seeded,profile,BUDGET_US)['feasible']:
                swaps.append(dict(receiver=cheap,donors=[expensive],model=22,donor_model=19,require_donor=True))
            else:
                seeded[cheap]['model']=seeded[expensive]['model']=16
        midpoints=[]
        for option in options:
            receiver=option['receiver']
            j=seeded[receiver]
            lane=case['vehicles'].index(j['vehicle'])
            lead=case['gate_times'][lane][2]*1000-j['release_ms']
            upgraded=[]
            if 170<=lead<=430:
                for donor in option['donors']:
                    trial=list(seeded)
                    trial[receiver]=dict(j,model=22,optional=False)
                    trial[donor]=dict(trial[donor],optional=True)
                    if check_calendar(trial,profile,BUDGET_US)['feasible']:
                        upgraded.append(donor)
            midpoints.append(dict(option,model=22,require_donor=True,donors=upgraded) if upgraded else option)
        conf={'B':(configure(case,jobs),jobs),
              'P':(configure(case,seeded,swaps),seeded),
              'C':(configure(case,seeded,[*midpoints,*swaps],True,True),seeded)}
        if stage=='development':
            conf.update({f'A{k}':v[:2] for k,v in offers.items()
                         if k in (16,19,20,22,0) and abs(v[2]/target-1)<=.03})
            winds=(FLOW[b-1],)
        else:
            conf['A']=offers[fixed][:2]
            winds=FLOW
            if cuts:
                whole=deepcopy(conf['C'][0])
                whole['recovery']['segment_mode']='wait'
                conf['W']=(whole,seeded)
                conf['C'][0]['recovery'].update(segment_mode='yield',segments=cuts,segment_guard_us=350)
        for idx,condition in enumerate(winds):
            if stage=='development':
                arms=list(conf)
                arms=arms[b%len(arms):]+arms[:b%len(arms)]
            else:
                arms=['A','C'] if (b+idx)%2 else ['C','A']
                if idx==(b-1)%3:
                    arms.extend(('B','P') if b%2 else ('P','B'))
                    if cuts:
                        arms.insert(0 if b%2 else len(arms),'W')
            g=round(sorted(case['gate_times'][i][2] for i in range(len(case['vehicles'])))[25 if b%2 else 12]*1000)
            signal=wind(g, {'calm':0,'wind+':1,'wind-':-1}[condition],0 if b%2 else 600)
            for order,arm in enumerate(arms,1):
                c,j=conf[arm]
                r=row(source,c,j,stage,b,condition,arm,order,signal)
                yield dict(r,fixed_screen=screen,selected_fixed_model=fixed)


def freeze(out,stage):
    folder=out/stage
    if (folder/'gate3_freeze.json').exists():
        return
    p=out/'runtime/seven_profile.json'
    profile=read(p)
    if stage=='development_dense':
        rows=list(dense_reference(out))
    elif stage=='development_balanced':
        rows,_=calibrated_fast_reference(out,profile)
    else:
        rows=list(fleet(out,profile,stage) if stage in ('development','formal') else compare_models(profile,stage))
    if not rows:
        raise ValueError(f'no registered plans for {stage}')
    for plan in rows:
        check=check_calendar(plan['jobs'],profile,BUDGET_US)
        if not check['feasible']:
            raise ValueError((plan['id'],check['reason'],check['first_failed']))
    freeze_layout(folder,rows,stage,0,profile_path=p,time_joint=True,
                  binary_sha256=digest(out/'runtime/arm_resources/ps_central_admission'),
                  seven_trials_sha256=digest(Path(__file__)),
                  segmentation_enabled=any(x['case']['recovery'].get('segment_mode')=='yield' for x in rows))
    sim=read(folder/'sim_model16.json')
    for v,offset in zip(rows[0]['case']['vehicles'],rows[0]['case']['offsets']):
        for axis,value in zip('XYZ',offset):
            sim['Vehicles'][v][axis]=value
    write_json(folder/'sim_model16.json',sim)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('prepare','goldens','device-plan','device-audit','models',
                        'allocation','confirmation','development','development_dense','development_balanced','formal'))
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    if args.stage=='prepare':
        prepare(args.out)
    elif args.stage=='goldens':
        check_goldens(args.out)
    elif args.stage=='device-plan':
        device_plan(args.out)
    elif args.stage=='device-audit':
        device_audit(args.out)
    else:
        freeze(args.out,args.stage)
