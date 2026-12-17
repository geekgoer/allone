"""Assemble fixed, same-table planning probes and the width campaign."""
import argparse
from collections import defaultdict
from pathlib import Path

from .base19_trials import (BUDGET_US, MAX_SLOTS, OLD, configure, compact, freeze_campaign, layout,
                            options, signal, tagged, trial, wind)
from .block_reallocation import content_hash
from .fullroute_plan import write_json
from .frozen_schedule import open_schedule
from .hetero_fixed import Fixed, configured, read_errors, screen
from .hetero_history import CURRENT
from .run_fullroute import read
from .run_single_period_contrast import digest


FORMAL_LAYOUTS=((4.31,1,1721,2),(4.31,-1,1722,2),(4.43,-1,1723,1),
                (4.43,1,1724,1),(4.52,1,1725,2),(4.52,-1,1726,2))
DEV_ARMS=('A19','A20','A16','U','Mix','Off','OldPlan','NewPlan','T','TC','C')
STAGES=('technical','development','middle','narrow','wide','middle_ref')


def technical_rows(profile):
    for block,direction in enumerate((1,-1),1):
        case=layout(4.4,direction,1701,2,permute=True)
        for key in ('vehicles','layouts','offsets','bends','gate_times','score_spans_m',
                    'initial_offsets','initial_phase_ms','lane_sources'):
            case[key]=case[key][:3]
        fixed=tuple(Fixed(19,113,n*37) for n in range(3))
        condition='wind+' if direction>0 else 'wind-'
        w=case['width_m']-case['bar_m']
        for order,arm in enumerate(('A','C') if block==1 else ('C','A'),1):
            c,j=variant(case,fixed,profile,arm,w)
            seq=wind(round(1000*case['gate_times'][0][2]),direction,0)
            yield trial(c,j,'technical',block,condition,arm,order,seq,content_hash(case),
                        inner_width_m=w,source_fixed='A19',fixed_configuration=fixed)
    # Deliberately transfer one additional reservation after the donor's
    # worker has already left its preceding update. Keep this out of A/C.
    test=layout(4.4,1,1701,2,permute=True)
    for key in ('vehicles','layouts','offsets','bends','gate_times','score_spans_m',
                'initial_offsets','initial_phase_ms','lane_sources'):
        test[key]=test[key][:3]
    fixed=tuple(Fixed(19,113,n) for n in (18,0,49))
    w=test['width_m']-test['bar_m']
    c,j=variant(test,fixed,profile,'C',w)
    active=[i for i,v in enumerate(j) if v['recovery_role']=='extra' and not v['optional']]
    donor,target=min(((d,k) for d in active for k,v in enumerate(j)
        if v['optional'] and v['priority']!=j[d]['priority'] and 10<=j[d]['release_ms']-v['release_ms']<=36),
        key=lambda q:abs(j[q[0]]['release_ms']-j[q[1]]['release_ms']-18))
    c['recovery'].update(test_action='transfer',time_joint_order=False,local_edf=True,
        reassign=[dict(receiver=target,donors=[donor],upgrade_models=[])],
        edited_api_cap_us=compact(j,profile)['reserved_us'])
    yield trial(c,j,'technical',3,'calm','Fix',1,wind(round(1000*test['gate_times'][0][2]),0,0),content_hash(test),
                inner_width_m=w,source_fixed='A19',fixed_configuration=fixed,fixture_tags=[donor+1,target+1])


def calibration(out,log,port):
    import airsim

    from .collision_study import TECHNICAL_LOG, technical

    client=airsim.MultirotorClient(ip='192.168.77.1',port=port,timeout_value=8)
    geometry=read(out/'offline/width_proposal.json')
    base=layout(4.4,1,1701,2)
    if not technical(client,out/'runtime',base,log,openings=geometry['inner_m'],both_sides=True):
        raise ValueError('Left/right engine callback or centered passage did not pass')
    result=out/'runtime'/TECHNICAL_LOG
    write_json(out/'runtime/width_calibration.json',dict(geometry,frozen=True,
        engine_named_contacts_verified=True,engine_calibration_sha256=digest(result),
        bar_m=base['bar_m'],height_m=base['height_m']))


def add_candidates(case, base, profile, *, nominal=False):
    by=defaultdict(list)
    for j in base:
        by[j['priority']].append(j)
    extras=[]
    for i, lane in by.items():
        gate=round(case['gate_times'][i][2]*1000)
        potential=[]
        for a,b in zip(lane,lane[1:]):
            middle=(a['release_ms']+b['release_ms'])//2
            if gate-820<=middle<=gate-145:
                # An odd base period splits into floor/ceil intervals; the
                # original next publication and its exact period are untouched.
                j=tagged(dict(a,release_ms=middle,period_ms=b['release_ms']-middle),True,False)
                potential.append((abs(middle-(gate-450)),j))
        for _,j in sorted(potential,key=lambda a:a[0])[:2]:
            extras.append(j)
    key=lambda j:(j['release_ms'],j['priority'])
    result=sorted((*base,*extras),key=key)
    if len(result)>MAX_SLOTS:
        raise ValueError('reserved publication namespace exhausted')
    if nominal:
        opened=set()
        for j in sorted(extras,key=lambda x:abs(
                round(case['gate_times'][x['priority']][2]*1000)-x['release_ms']-450)):
            i=j['priority']
            if i%4!=0 or i in opened:
                continue
            j['optional']=False
            quote=compact(result,profile)
            if quote['feasible'] and quote['reserved_us']<=BUDGET_US:
                opened.add(i)
            else:
                j['optional']=True
    return result


def variant(case, assigned, profile, arm, w):
    q, base=configured(case,assigned)
    q.update(gate_widths={v:{'3':w+case['bar_m']} for v in case['vehicles']},
             physical_gate_audit=True)
    planning=arm in ('OldPlan','NewPlan','T','TC','C')
    edit=arm in ('T','TC','C')
    nominal=arm in ('B','T','TC','C')
    jobs=add_candidates(q,base,profile,nominal=nominal) if (planning or arm in ('Off','B')) else base
    c=configure(q,jobs,65,online=False,sigma=arm=='C')
    recovery=c['recovery']
    recovery.update(hetero_grid=True,admission=False,half_width_m=w/2-case['body_plus_margin_m'],
        limited_planning=planning and arm!='OldPlan',online_windows=edit or arm=='NewPlan',
        transfer_shadow=planning and not edit)
    if planning:
        upgrades=() if arm=='T' else (20,22)
        choices=[]
        # Only a neighbor's additional reservation may be relinquished.
        for entry in options(c,jobs,upgrades,True,extra_donors_only=True):
            # Ranking uses upgrades only when they buy more work. Cheaper
            # model alternatives are reserved for relinquishing optional work.
            old=jobs[entry['receiver']]['model']
            entry['upgrade_models']=[m for m in entry['upgrade_models']
                if profile['costs'][str(m)]['api_us']>profile['costs'][str(old)]['api_us']]
            if entry['upgrade_models'] or jobs[entry['receiver']]['optional']:
                choices.append(entry)
        recovery['reassign']=choices
    return c,jobs


def ordered_rows(stage, case, block, profile, fixed_tables, w, gust, *, selected='Mix', formal=False):
    conditions=('calm',gust)
    for i,condition in enumerate(conditions):
        if stage=='middle_ref':
            choices=tuple(a for a in ('Mix','A19','B')
                          if a=='B' or fixed_tables[a]!=fixed_tables[selected])
        elif formal:
            choices=('A','C')
        else:
            choices=DEV_ARMS if condition==gust else ('A19','A20','A16','U','Mix','Off','OldPlan','NewPlan','C')
        if (block+i)%2==0:
            choices=choices[::-1]
        for order,arm in enumerate(choices,1):
            table_name=(selected if arm in ('A','B','C','T','TC') else 'A19'
                        if arm in ('Off','OldPlan','NewPlan') else arm)
            c,j=variant(case,fixed_tables[table_name],profile,arm,w)
            yield trial(c,j,stage,block,condition,arm,order,signal(case,condition,block),content_hash(case),
                        inner_width_m=w,source_fixed=table_name,
                        fixed_configuration=[tuple(f) for f in fixed_tables[table_name]])


def fixed_choice(out):
    results=[]
    folder=out/'development'
    all_fixed=('A19','A20','A16','U','Mix')
    measures=defaultdict(list)
    _,rows=open_schedule(folder/'gate3_freeze.json')
    for row in rows:
        if row['arm'] not in all_fixed:
            continue
        p=folder/row['id']/'measurement.json'
        if p.is_file():
            measures[row['arm']].append(read(p))
        else:
            position=folder/'positions'/f"{row['id']}.json"
            if not position.is_file() or read(position)['state'] not in ('failed','not_admitted','interrupted'):
                raise ValueError(f'Development baseline has no completed first attempt: {p}')
            measures[row['arm']].append(dict(finished=False,timing=False,contact=None))
    for arm in all_fixed:
        first=measures[arm]
        qualified=[r for r in first if r['finished'] and r['contact'] is False and r['timing']]
        cost=sum(r['dpu_us'] for r in qualified)/len(qualified) if qualified else float('inf')
        margins=[r['min_cm'] for r in qualified if r.get('min_cm') is not None]
        bends=[r['bend_cm'] for r in qualified if r.get('bend_cm') is not None]
        result=(-sum(r['finished'] and r['contact'] is False for r in first)/len(first),
                -sum(bool(r['timing']) for r in first)/len(first),abs(cost/11_840_000-1)>.03,
                -sum(margins)/len(margins) if margins else None,
                sum(bends)/len(bends) if bends and len(bends)==len(qualified) else None,
                cost if qualified else None,arm)
        results.append(result)
    rank=lambda r: (*r[:3],*(float('inf') if x is None else x for x in r[3:6]),r[6])
    return min(results,key=rank)[-1],results


def write(out, stage, *, draft=False):
    profile_path=out/'runtime/seven_profile.json'
    if draft and not profile_path.is_file():
        profile_path=OLD/'runtime/seven_profile.json'
    p=read(profile_path)
    width=read(out/'offline/width_proposal.json')
    if not draft:
        evidence=out/'runtime/width_calibration.json'
        if not evidence.is_file():
            raise ValueError('Physical AirSim contact calibration is required before registering trials')
        width=read(evidence)
        if not width.get('engine_named_contacts_verified') or sorted(set(width['inner_m']))!=width['inner_m']:
            raise ValueError('Invalid named-contact calibration or width ordering')
    widths=dict(zip(('narrow','middle','wide'),width['inner_m']))
    selected='Mix'
    comparison=[]
    if stage not in ('technical','development') and not draft:
        selected,comparison=fixed_choice(out)
        pilot=out/'runtime/development_qualified.json'
        if not pilot.is_file() or not read(pilot).get('protected_release_ready'):
            raise ValueError('Both orientations need a successful protected online development pilot')
    evidence_folder=out/'offline'/('development_choices' if stage=='development' else 'holdout_choices')
    evidence_folder.mkdir(parents=True,exist_ok=True)
    rows=list(technical_rows(p)) if stage=='technical' else []
    specs=() if stage=='technical' else ((4.4,1,1701,2),(4.4,-1,1701,2)) if stage=='development' else FORMAL_LAYOUTS
    for i,(depth,direction,seed,cohort) in enumerate(specs,1):
        c=layout(depth,direction,seed,cohort,permute=True)
        f=evidence_folder/f'layout_{i}.json'
        if not f.exists():
            v=screen(c,p,read_errors(),f)
            write_json(f,dict(case_sha256=content_hash(c),profile_sha256=digest(profile_path),**v))
        else:
            v=read(f)
            if v['case_sha256']!=content_hash(c) or v['profile_sha256']!=digest(profile_path):
                raise ValueError('Fixed candidate evidence came from different input')
        tables={name:tuple(Fixed(*x) for x in a) for name,a in v['configured'].items()}
        w=widths['middle' if stage in ('development','middle_ref') else stage]
        rows.extend(ordered_rows(stage,c,i,p,tables,w,'wind+' if direction>0 else 'wind-',
                                 selected=selected,formal=stage!='development'))
    if draft:
        ledger=[]
        for r in rows:
            pre=compact(r['jobs'],p)
            if not pre['feasible']:
                raise ValueError((r['id'],pre))
            ledger.append(dict(id=r['id'],stage=stage,width=r['inner_width_m'],arm=r['arm'],
                source=r['source_fixed'],slots=len(r['jobs']),base=sum(j['recovery_role']=='base' for j in r['jobs']),
                enabled=pre['enabled'],calendar_slack=pre['min_slack_us'],
                api=pre['reserved_us'],preview=True))
        write_json(out/'offline'/f'{stage}_draft.json',ledger)
        return
    freeze_campaign(out/stage,rows,stage,profile_path,out/'runtime/arm_resources/ps_central_admission',
                    hetero_trials_sha256=digest(Path(__file__)),width_calibration=width,selected_static=selected,
                    development_selection=comparison,dispatch_basis='adjacent constrained EDF',draft=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=(*STAGES,'calibrate'))
    p.add_argument('--out',type=Path,default=CURRENT)
    p.add_argument('--draft',action='store_true')
    p.add_argument('--engine-log',type=Path)
    p.add_argument('--port',type=int,default=41593)
    a=p.parse_args()
    if a.stage=='calibrate':
        calibration(a.out,a.engine_log,a.port)
    else:
        write(a.out,a.stage,draft=a.draft)


if __name__=='__main__':
    main()
