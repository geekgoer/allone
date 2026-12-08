"""Join board releases and device work to the independent SimpleFlight journal."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median

from .fullroute_plan import SPEED, VEHICLES, calendar, reference, write_json
from .run_exit_period import difference
from .run_fullroute import read
from .run_joint_policy import score
from .run_single_period_contrast import digest


GROUPS = ('直段', '直段外偏', '入弯', '入弯外偏', '出弯', '出弯外偏')
DEVELOPMENT = tuple(f'{i}_{a}' for i, order in enumerate(('ABC','BCA','CAB'),1) for a in order)


def freeze_reference(out):
    source=out/'joint_policy_freeze.json'
    plan=read(source)
    path=out/'fixed_reference_freeze.json'
    if path.exists():
        raise FileExistsError(path)
    # Find the fastest common fixed period on the 5 ms grid that fits the same
    # budget with model 9. The rule uses no measured flight outcomes.
    for period in range(90,181,5):
        jobs=[dict(row,model=9) for row in calendar(plan['case'],[period]*3)]
        reserved=len(jobs)*plan['costs']['9']['api_us']
        if reserved<=plan['budget_us']:
            write_json(path,dict(source_sha256=digest(source),period_ms=period,reserved_us=reserved,
                                jobs=jobs,slots=['ref_1_A','ref_2_A']))
            return
    raise ValueError('no feasible fixed-period reference')


def freeze_recovery(out, first):
    freeze=first/'joint_policy_freeze.json'
    audit=first/'joint_acceptance_audit.json'
    plan=read(freeze)
    trials=read(audit)['trials']
    if any(t not in trials for t in DEVELOPMENT):
        raise ValueError('first-attempt outcomes must be recorded before recovery')
    slots=[t for t in DEVELOPMENT if any(not trials.get(t[0]+'_'+arm,{}).get('flight_complete')
                                        for arm in ('A','B','C'))]
    if not slots:
        raise ValueError('every first-attempt block is already complete')
    plan['comparison_slots']=slots
    plan['sources'].update({freeze.as_posix():digest(freeze),audit.as_posix():digest(audit)})
    plan['recovery_of']=first.as_posix()
    out.mkdir(parents=True,exist_ok=True)
    path=out/'joint_policy_freeze.json'
    if path.exists():
        raise FileExistsError(path)
    write_json(path,plan)


def freeze_holdout(out, development, recovery=None):
    plan_path=development/'joint_policy_freeze.json'
    audit_path=development/'joint_acceptance_audit.json'
    original=read(plan_path)
    trials=read(audit_path)['trials']
    if any(t not in trials for t in DEVELOPMENT):
        raise ValueError('finish the frozen development sequence before freezing the route replication')
    sources={plan_path.as_posix():digest(plan_path),audit_path.as_posix():digest(audit_path)}
    if recovery:
        recovered=recovery/'joint_acceptance_audit.json'
        records=read(recovered)['trials']
        sources[recovered.as_posix()]=digest(recovered)
        for block in ('1','2','3'):
            keys=[block+'_'+a for a in 'ABC']
            if all(records.get(t,{}).get('flight_complete') for t in keys):
                trials.update({t:records[t] for t in keys})
    if not all(trials[k].get('flight_complete') for k in DEVELOPMENT if k.endswith('_C')):
        raise ValueError('development C must demonstrate route completion before replication')
    # Keep all six bends primary. Record the two lap-position strata before
    # seeing the new route so the stronger half is not picked after trial.
    stage_focus={}
    for bend in (0,1):
        values=[trials[f'{i}_A']['per_plane'][v]['bends_cm'][bend]-trials[f'{i}_C']['per_plane'][v]['bends_cm'][bend]
                for i in (1,2,3) for v in VEHICLES
                if trials[f'{i}_A'].get('flight_complete') and trials[f'{i}_C'].get('flight_complete')]
        stage_focus[str(bend+1)]=dict(development_C_vs_A_cm=mean(values) if values else None,n=len(values))
    case=original['case']
    knots=(((4.6,7.6),(15.2,18.2)),((7.9,10.9),(16.1,19.1)),((10.4,13.4),(18.6,21.6)))
    amplitudes=((-1.08,.92),(.88,-1.12),(-.96,1.04))
    source=case['layouts'][0]['segments']
    up,down=(source[i]['coefficients'][1] for i in (1,2))
    for i,bends in enumerate(knots):
        sections=[]
        end=0.
        for (a,b),scale in zip(bends,amplitudes[i]):
            sections.extend(((end,a,[0.]*6),(a,a+1.5,[scale*v for v in up]),(a+1.5,b,[scale*v for v in down])))
            end=b
        sections.append((end,24.,[0.]*6))
        case['layouts'][i]['segments']=[dict(start_time=a,duration=b-a,heading_orientation=[1,0,0,0],
            coefficients=[[SPEED*a,SPEED,0,0,0,0],side,[-3,0,0,0,0,0]]) for a,b,side in sections]
        case['gate_times'][i]=[2.,bends[0][0]+2.07,bends[1][0]+2.07,23.7]
    case['bends']=knots
    base=[dict(j,model=9) for j in calendar(case,[180]*3)]
    scheduled=[dict(j) for j in base]
    for i,bends in enumerate(knots):
        for a,_ in bends:
            for j in [j for j in scheduled if j['vehicle']==VEHICLES[i] and j['release_ms']>=(a+1.5-.18)*1000][:2]:
                j['model']=5
    grid=sorted(base+[dict(j,release_ms=j['release_ms']+90,optional=True) for j in base
                      if j['release_ms']+180<case['duration_ms']],key=lambda j:(j['release_ms'],j['priority']))
    original.update(arms=dict(A=base,B=scheduled,C=grid),heldout_geometry=dict(bends=knots,amplitudes=amplitudes),
                    rule_freeze='development price, original phase policy and common budget unchanged',
                    analysis=dict(primary='all six bends and all twelve gates',bend_order=stage_focus))
    original['sources'].update(sources)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'joint_policy_freeze.json'
    if path.exists():
        raise FileExistsError(path)
    write_json(path,original)


def inspect(folder):
    cfg=read(folder/'config.json') if (folder/'config.json').is_file() else {}
    base=sum(not j.get('optional') for j in cfg.get('jobs',[]))
    if not (folder/'result.json').is_file():
        reason=read(folder/'failure.json').get('error') if (folder/'failure.json').is_file() else 'no first-attempt result'
        return dict(error=reason,baseline_obligations=base)
    case=cfg['case']
    board=read(folder/'result.json')
    measured=score(folder)
    journal=read(folder/'adoption_audit.json')
    origin=board['server_origin_ns']
    rows=board['requests']
    assert board['dpu']['wire_tag_hex']=='9253dd1fc87f8d7f' and {m['id'] for m in board['dpu']['models']}==set(range(1,19))
    assert measured['dpu_us']==sum(r.get('dpu_run_us',0) for r in rows)
    assert len({r['tag'] for r in rows})==len(rows)
    marks={(name,ev['id']):ev for name,a in journal.items() for ev in a.get('events',[])
           if a.get('enabled') and a.get('vehicle')==name}

    def acceptance(r):
        event=marks.get((r['vehicle'],r['tag']),{})
        if not event.get('adopted_ns') or r.get('cutoff_ns') is None:
            return None
        if (event['previous']==r['sample_adopted_id'] and event['accepted'] and
                event['expires_ns']==origin+r['cutoff_ns'] and
                event['received_ns']<=event['taken_ns']<=event['adopted_ns']<=event['expires_ns']):
            return (event['adopted_ns']-origin)/1e6
        return None

    def growth(r):
        x,y,_=r['position']
        vx,vy,_=r['velocity']
        layout=case['layouts'][r['worker']]
        t=max(0.,x/SPEED)
        error=y-reference(layout,t)[1]
        slope=vy-reference(layout,t,1)[1]*vx/SPEED
        return float(abs(slope)) if error*slope>=0 else 0.

    adopted={r['tag']:t for r in rows if (t:=acceptance(r)) is not None}
    executed=sorted((r for r in rows if 'dpu_start_ns' in r),key=lambda r:r['dpu_start_ns'])
    assert len(adopted)==measured['on_time']
    assert all(a['dpu_done_ns']<=b['dpu_start_ns'] for a,b in zip(executed,executed[1:]))
    indexed={r['tag']:r for r in rows}
    actions=[]
    for r in rows:
        d=r.get('joint_decision',{})
        if d.get('status')!='installed' or d['calls']!=2:
            continue
        tags=(r['tag'],d['mid_tag'],d['end_tag'])
        if not all(tag in adopted for tag in tags):
            continue
        a,b,c=(indexed[tag] for tag in tags)
        assert b['release_ms']-a['release_ms']==c['release_ms']-b['release_ms']==90
        assert b['inferred_model']==c['inferred_model']==d['model']
        actions.append(dict(aircraft=a['vehicle'], group=GROUPS[d['group']], growth_mps=d['growth_mps'],
                            model=d['model'], tags=tags,releases_ms=[x['release_ms'] for x in (a,b,c)],
                            adopted_ms=[adopted[tag] for tag in tags],decision_us=d['decision_us']))

    contests=[]
    for i,chosen in enumerate(executed):
        if chosen.get('ready_count',0)<2:
            continue
        rival=indexed[chosen['edf_first_tag']]
        if rival is chosen or rival['tag'] not in adopted or chosen['tag'] not in adopted:
            continue
        if not ('visible_ns' in rival and 'dpu_start_ns' in rival and
                rival['visible_ns']<=chosen['dispatch_ns']<=chosen['dpu_start_ns']<rival['dpu_start_ns']):
            continue
        candidates=[r for r in executed[i:] if r['visible_ns']<=chosen['dispatch_ns']]
        # The dispatch timestamp is just after releasing the queue lock. Only
        # name a complete ready set if its reconstructed size agrees with the board.
        full=len(candidates)==chosen['ready_count']
        def item(r):
            return dict(aircraft=r['vehicle'],tag=r['tag'],model=r['inferred_model'],
                        visible_ms=r['visible_ns']/1e6,device_ms=r['dpu_start_ns']/1e6,
                        adopted_ms=adopted[r['tag']],deadline_ms=r['cutoff_ns']/1e6,growth_mps=growth(r))
        contests.append(dict(ready_count=chosen['ready_count'],complete_ready_set=full,
                             first=item(chosen),edf_first=item(rival)))

    timing=Counter(r['status'] for r in rows)
    per_plane={}
    initial={}
    for name,q in measured['quality'].items():
        gate=q['gates']
        bends=[v.get('equivalent_cm') for v in q['bends']]
        margins=gate['margin_by_gate_m']
        obligations=[r for r in rows if r['vehicle']==name and r['status']!='unused_opportunity']
        first=obligations[0]
        if first.get('sample_adopted_id')==0:
            initial[name]={key:first[key] for key in ('position','velocity','quaternion')}
        per_plane[name]=dict(bends_cm=bends,mean_bends_cm=mean(bends) if None not in bends else None,
                             gate_margins_cm=[100*x if x is not None else None for x in margins],
                             worst_margin_cm=100*min(margins) if None not in margins and margins else None,
                             gates_clear=gate['body_clear_crossings'],gates=gate['gates'],contacts=gate['contacts'],
                             on_time=sum(r['tag'] in adopted for r in obligations),planned=len(obligations),
                             actual_dpu_us=sum(r.get('dpu_run_us',0) for r in obligations))
    turns=[q['mean_bends_cm'] for q in per_plane.values()]
    good=all(q['gates_clear']==q['gates'] and not q['contacts'] for q in per_plane.values())
    decision_times=sorted(r['joint_decision']['decision_us'] for r in rows if 'joint_decision' in r)
    actions_by_bend={}
    for i,name in enumerate(VEHICLES):
        for j,(start,end) in enumerate(case['bends'][i]):
            relevant=[a for a in actions if a['aircraft']==name and start*1000<=a['releases_ms'][1]<(end+.45)*1000]
            actions_by_bend[f'{name}_{j+1}']=dict(accelerations=len(relevant),
                models=dict(Counter(a['model'] for a in relevant)))
    decision_status_by_elapsed=Counter((r['release_ms']//6000,r['joint_decision']['status'])
                                       for r in rows if 'joint_decision' in r)
    info={k:v for k,v in measured.items() if k not in ('quality','shorter_intervals')}
    return dict(info,per_plane=per_plane,team_bend_cm=mean(turns) if None not in turns else None,
                worst_aircraft_bend_cm=max(turns) if None not in turns else None,
                flight_complete=good,budget_met=measured['dpu_us']<=cfg['budget_us'],
                baseline_obligations=base,initial=initial,timing=dict(timing),
                decision_us=dict(n=len(decision_times),max=max(decision_times,default=None),
                                 p50=median(decision_times) if decision_times else None),
                acceleration_examples=actions,actions_by_bend=actions_by_bend,dispatch_examples=contests,
                quarter_decisions={str(i):{k:n for (quarter,k),n in sorted(decision_status_by_elapsed.items()) if quarter==i}
                                   for i in range(4)})


def batch(out, slots, name, verify_values=False):
    trials={}
    for slot in slots:
        folder=out/slot
        if folder.exists():
            try:
                trials[slot]=inspect(folder)
            except (ValueError,KeyError,AssertionError,OSError) as e:
                trials[slot]=dict(error=f'evidence failed validation: {e!r}')
    comparisons=[]
    for block in range(1,4):
        for base in ('A','B'):
            x,y=(trials.get(f'{block}_{arm}',{}) for arm in (base,'C'))
            if not x or not y:
                continue
            row=dict(block=block,against=base,complete=False)
            if all(r.get('flight_complete') and r.get('team_bend_cm') is not None for r in (x,y)):
                row.update(complete=True,all_timely=all(r['planned']==r['on_time'] and r['clock_consistent'] for r in (x,y)),
                           gain_cm=x['team_bend_cm']-y['team_bend_cm'],extra_dpu_us=y['dpu_us']-x['dpu_us'],
                           per_plane={v:dict(gain_cm=x['per_plane'][v]['mean_bends_cm']-y['per_plane'][v]['mean_bends_cm'],
                               initial_difference=difference(x['initial'][v],y['initial'][v])
                                  if v in x['initial'] and v in y['initial'] else None,
                               bends_gain_cm=[a-b for a,b in zip(x['per_plane'][v]['bends_cm'],y['per_plane'][v]['bends_cm'])],
                               gates_delta_cm=[b-a for a,b in zip(x['per_plane'][v]['gate_margins_cm'],
                                                                 y['per_plane'][v]['gate_margins_cm'])],
                               margin_delta_cm=y['per_plane'][v]['worst_margin_cm']-x['per_plane'][v]['worst_margin_cm'])
                               for v in VEHICLES})
            comparisons.append(row)
    destination=out/f'{name}_audit.json'
    if verify_values:
        saved=read(destination)
        keys=('team_bend_cm','on_time','planned','dpu_us','per_plane','error')
        assert saved['trials'].keys()==trials.keys()
        assert all(r.get(k)==saved['trials'][slot].get(k) for slot,r in trials.items() for k in keys)
        print(len(trials),'trial outcomes independently reproduced')
        return trials
    write_json(destination,dict(frozen_slots=list(slots),trials=trials,comparisons=comparisons))
    files=[p for slot in slots for p in (out/slot).glob('*') if p.is_file()]
    files.extend(p for p in out.iterdir() if p.is_file() and p.suffix in ('.json','.log','.txt'))
    write_json(out/'evidence_sha256.json',{p.relative_to(out).as_posix():digest(p) for p in files
                                          if p.name!='evidence_sha256.json'})
    return trials


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--recompute',action='store_true')
    p.add_argument('--freeze-holdout-from',type=Path)
    p.add_argument('--freeze-recovery-from',type=Path)
    p.add_argument('--with-recovery',type=Path)
    p.add_argument('--freeze-reference',action='store_true')
    p.add_argument('--holdout',action='store_true')
    args=p.parse_args()
    if args.freeze_holdout_from:
        freeze_holdout(args.out,args.freeze_holdout_from,args.with_recovery)
    elif args.freeze_recovery_from:
        freeze_recovery(args.out,args.freeze_recovery_from)
    elif args.freeze_reference:
        freeze_reference(args.out)
    elif args.verify:
        files=read(args.out/'evidence_sha256.json')
        assert all(digest(args.out/name)==expected for name,expected in files.items())
        print(len(files),'evidence files verified')
    else:
        plan=read(args.out/'joint_policy_freeze.json')
        slots=(tuple(plan['comparison_slots']) if 'comparison_slots' in plan else
               DEVELOPMENT if args.holdout else ('smoke_C',*DEVELOPMENT))
        fixed_path=args.out/'fixed_reference_freeze.json'
        if fixed_path.is_file():
            slots=tuple(read(fixed_path)['slots'])
        batch(args.out,slots,'joint_acceptance',verify_values=args.recompute)
