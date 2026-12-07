"""Freeze, run or rescore the dedicated second-batch three-aircraft mechanism routes."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np

from .fullroute_plan import SPEED, VEHICLES, reference, write_json
from .joint18_catalog import RESULTS, SCENE
from .run_fullroute import fly, jobs, read, track_metrics
from .run_single_period_contrast import digest
from .turn_score import spatial_score

BUDGET=44400
COST_SOURCE=RESULTS/'central_joint18_offline_20261207_001/model_catalog.json'
HISTORY=RESULTS/'central_joint18_offline_20261207_001/joint_replay.json'
FIXED=SCENE.with_name('a180.csv')


def diagnose(out):
    """Historical events are reported at the time available to PS, never filled from tracks."""
    rows=[]
    from .replay_fullroute_actions import controller_view
    scene=read(SCENE)
    opportunities=[]
    for flight in read(HISTORY)['fullroute']:
        path=Path(flight['path'])/'result.json'
        raw=read(path)
        trace=controller_view(raw['requests'])
        seen={}
        trigger_epochs={}
        for stamp,kind,owner,row in trace:
            last=seen.setdefault(owner,dict(ack=0,sent=0))
            if kind==0:
                last['ack']=row['tag']
            elif kind==4:
                last['sent']=row['tag']
            elif kind==1:
                i=VEHICLES.index(owner)
                progress=max(0.,row['position'][0]/SPEED)
                ref=reference(scene['layouts'][i],progress)
                lateral_v=row['velocity'][1]-reference(scene['layouts'][i],progress,1)[1]*row['velocity'][0]/SPEED
                e=row['position'][1]-ref[1]
                preview=abs(e+.12*lateral_v) if e*lateral_v>0 else 0.
                for turn,(begin,end) in enumerate(scene['bends'][i],1):
                    if not begin-.42<=progress<(begin+end)/2:
                        continue
                    slot=trigger_epochs.setdefault((owner,turn),dict(source=path.as_posix(),vehicle=owner,
                        turn=turn,nominal_entry=begin,risk=None,nominal=None,combined=None))
                    if preview>=.08 and slot['risk'] is None:
                        slot['risk']=stamp
                    if progress<begin+.44 and slot['nominal'] is None:
                        slot['nominal']=stamp
                    if slot['nominal'] is not None and last['ack']==last['sent']==row['sample_adopted_id']!=0 and slot['combined'] is None:
                        slot['combined']=stamp
        opportunities.extend(trigger_epochs.values())
        for event in flight['opportunities']:
            target=event['target']
            hits=[c for c in event['candidates'] if c['decision']=='physical_effect_unverified']
            if not hits:
                continue
            current,=[r for r in raw['requests'] if r['vehicle']==target and
                      r.get('ready_ns',0)//1000==event['at_us']]
            at=current['ready_ns']
            prior=current['sample_adopted_id']
            issued=current['tag']
            ack=current.get('receipt_ns')
            later=[s for s,k,n,v in trace if k==1 and n==target and s>at and v['sample_adopted_id']==issued]
            for c in hits:
                futures=[r['job']['release'] for r in c['bookings'].values()]
                cfg=read(path.with_name('config.json'))
                original=[cfg['jobs'][int(k)]['release_ms']*1000 for k in c['bookings']]
                stop=min(futures+original)*1000-1_000_000
                matched=next((s for s in later if ack is not None and s>=ack and s<stop),None)
                rows.append(dict(source=path.as_posix(),target=target,action=c['action'],prior=prior,expected=issued,
                    ready_ns=at,sent_ns=current.get('command_send_ns'),adopt_upper_ns=current.get('adoption_upper_ns'),
                    rpc_return_ns=current.get('command_rpc_return_ns'),ack_ns=ack,commit_limit_ns=stop,
                    earliest_recorded_matching_ns=later[0] if later else None,
                    old_same_version='stale_at_3ms',
                    ack_only='ack_visible' if ack is not None and ack<=at+3_000_000 else 'ack_pending',
                    event_recheck='matching_sample_reached' if matched is not None else 'no_observed_sample_before_limit'))
    write_json(out/'historical_versions.json',dict(events=rows,trigger_windows=opportunities,
               original_replay_sha256=digest(HISTORY),
               counts={k:dict(Counter(r[k] for r in rows)) for k in ('old_same_version','ack_only','event_recheck')}))


def freeze(out):
    catalog=read(COST_SOURCE)['models']
    phase=read(out/'phase_summary.json')
    assert phase['golden_pass']==18*32 and sum(r['successes'] for r in phase['models'].values())==18*846
    costs={i:dict(api_us=max(m['board_run_api_us']['max'],phase['models'][i]['costs']['run_api_wall_us']['max']),
                  service_us=max(m['board_service_us']['max'],phase['models'][i]['costs']['board_service_us']['max']))
           for i,m in catalog.items()}
    case=read(SCENE)
    base=jobs(FIXED)
    a9=[dict(r,model=9) for r in base]
    # The route-designed B acts across the first half of each bend and restores its starting model.
    b=[dict(r,model=9 if any(
        a-.20<=r['release_ms']/1000<(a+b)/2
        for a,b in case['bends'][VEHICLES.index(r['vehicle'])]) else 5) for r in base]
    windows=[dict(vehicle=name,from_s=a-.42,until_s=a+.44,model=9,step_ms=15,
                  cooldown_ms=1200,threshold_m=.08,prefer='T+c',qualified={})
             for name,bends in zip(VEHICLES,case['bends']) for a,_ in bends]
    arms={'fixed5':dict(jobs=base,mode='fixed',windows=[]),
          'fixed9':dict(jobs=a9,mode='fixed',windows=[]),
          'routeB':dict(jobs=b,mode='fixed',windows=[]),
          'mechanism':dict(jobs=base,mode='mechanism',windows=windows),
          'shadow':dict(jobs=base,mode='shadow',windows=windows)}
    costs_by_arm={name:sum(costs[str(j['model'])]['api_us'] for j in arm['jobs']) for name,arm in arms.items()}
    order=['fixed5','mechanism','fixed9','routeB','shadow','mechanism','fixed5','routeB','fixed9','mechanism']
    protocol=dict(case=case,costs=costs,arms=arms,budget_us=BUDGET,estimated_api_us=costs_by_arm,
                  order=[dict(id=f'{n:02d}_{a}',arm=a) for n,a in enumerate(order,1)],
                  sources={p.as_posix():digest(p) for p in (SCENE,FIXED,COST_SOURCE,out/'phase_summary.json')},
                  label='development_and_mechanism_only', formal_qualified_actions=[])
    path=out/'mechanism_freeze.json'
    if path.exists():
        raise FileExistsError(path)
    write_json(path,protocol)
    diagnose(out)


def fixed_grid(out):
    """Cost-feasibility screen for the fixed baseline. Do not rank closed-loop flight by proxy."""
    plan=read(out/'mechanism_freeze.json')
    board=read(out/'phase_summary.json')
    cheapest=min(r['api_us'] for r in plan['costs'].values())
    phases=[min(r['release_ms'] for r in plan['arms']['fixed5']['jobs'] if r['vehicle']==v) for v in VEHICLES]
    durations=(150,165,180,200,215,230)
    possible=[]
    for phase in phases:
        options=[]
        for T,m in product(durations,range(1,19)):
            releases=list(range(phase,24000,T))
            cost=plan['costs'][str(m)]
            total=len(releases)*cost['api_us']
            if total+2*len(range(0,23911,230))*cheapest<=BUDGET:
                options.append((T,m,releases,total,cost['service_us']))
        possible.append(options)
    totals=Counter()
    configurations=[]
    for entries in product(*possible):
        cost=sum(e[3] for e in entries)
        if cost>BUDGET:
            continue
        totals['budget_eligible']+=1
        queue=sorted((r,plane,e[4]) for plane,e in enumerate(entries) for r in e[2])
        t=0
        prev={}
        for release,plane,service in queue:
            start=max(t,release*1000)
            t=start+13000+service
            if t>release*1000+55000 or t-start>36000 or (plane in prev and t-prev[plane]>250000):
                break
            prev[plane]=start
        else:
            totals['calendar_eligible']+=1
            layouts=[dict(vehicle=v,period_ms=e[0],model=e[1],phase_ms=phases[i]) for i,(v,e) in enumerate(zip(VEHICLES,entries))]
            proxy=sum(board['models'][str(e[1])]['groups']['development']['entry/outward']['int8_mse']
                      for e in entries)/3
            configurations.append(dict(settings=layouts,api_bound_us=cost,entry_outward_proxy=proxy))
    model_counts=Counter()
    for c in configurations:
        model_counts.update({r['model'] for r in c['settings']})
    write_json(out/'fixed_grid.json',dict(phases_ms=phases,periods_ms=durations,counts=dict(totals),
        model_counts=dict(model_counts),feasible=configurations))


def summarize(folder):
    cfg=read(folder/'config.json')
    if not (folder/'result.json').exists():
        return dict(error=read(folder/'failure.json')['error'],flight_result='unknown',planned=len(cfg['jobs']))
    raw=read(folder/'result.json')
    tracks=read(folder/'tracks.json')
    audits=read(folder/'adoption_audit.json')
    case=cfg['case']
    rows=raw['requests']
    origin=raw['server_origin_ns']
    ps_to_server_upper=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
    metrics={}
    for i,v in enumerate(VEHICLES):
        trace=tracks.get(v,[])
        result=track_metrics(trace,case,i,origin)
        result['bend_scores']=[spatial_score(trace,origin,case['layouts'][i],a*SPEED) for a,_ in case['bends'][i]]
        scores=[x['equivalent_cm'] for x in result['bend_scores'] if 'equivalent_cm' in x]
        result['mean_turn_cm']=sum(scores)/2 if len(scores)==2 else None
        metrics[v]=result
    turns=[r['mean_turn_cm'] for r in metrics.values()]
    adoptions={}
    journals={v:{e['id']:e for e in value.get('events',[])}
              for v,value in audits.items() if value.get('vehicle')==v and value.get('enabled')}
    for row in rows:
        mark=journals.get(row['vehicle'],{}).get(row['tag'],{})
        t=mark.get('adopted_ns')
        joined=bool(t and mark.get('accepted') and mark['received_ns']<=mark['taken_ns']<=t and
                    mark['previous']==row.get('sample_adopted_id') and
                    mark['expires_ns']==origin+row.get('cutoff_ns',0))
        delta=t-origin if joined else None
        adoptions[row['stable_job_id']]=dict(tag=row['tag'],vehicle=row['vehicle'],model=row.get('inferred_model'),
            release_ms=row['release_ms'],onboard_adopt_server_ns=t, onboard_receive_server_ns=mark.get('received_ns'),
            adoption_upper_ns=delta,board_confirmed_ns=row.get('receipt_ns'),
            on_time=delta<=row['cutoff_ns'] if delta is not None and 'cutoff_ns' in row else None,
            journal_joined=joined)
    expected={i+1:{k:r[k] for k in ('vehicle','release_ms','priority','model')} for i,r in enumerate(cfg['jobs'])}
    installed=[]
    covered=set()
    verified=[]
    model_costs=cfg['joint18']['costs']
    agenda={}
    cursor=0
    for i,job in expected.items():
        r=job['release_ms']*1000
        cursor=max(r,cursor)
        model=job['model']
        service=model_costs[str(model)]['service_us']
        agenda[i]=dict(vehicle=job['vehicle'],release_us=r,start_us=cursor,due_us=r+55000,model=model,service_us=service)
        cursor+=13000+service

    def whole_check(changes):
        gap={}
        head=0
        for r in sorted(changes.values(),key=lambda j:j['start_us']):
            start=r['start_us']
            finish=start+13000+r['service_us']
            previous=gap.get(r['vehicle'])
            if (start<head or start<r['release_us'] or finish>r['due_us'] or finish-start>36000 or
                    (previous is not None and (finish-previous['start_us']>250000 or
                                                r['release_us']<=previous['release_us']))):
                return False
            head=finish
            gap[r['vehicle']]=r
        return True

    assert whole_check(agenda)
    for decision in raw['joint18_decisions']:
        after=None
        for c in decision['candidates']:
            patch={}
            for j in c['patch']:
                old=agenda[j['id']]
                prefs=old['service_us'] if old['model']==j['model'] else model_costs[str(j['model'])]['service_us']+80
                patch[j['id']]=dict(j,service_us=prefs)
            if patch:
                changed={**agenda,**patch}
                local=c['decision']!='deadline_or_hold'
                full=whole_check(changed)
                verified.append(dict(at_ns=decision['prepared_ns'],action=c['action'],local=local,full=full,
                                     affected=len(c['affected'])))
            if c['decision']=='installed':
                assert patch and full
                after=changed
                for j in c['patch']:
                    expected[j['id']]=dict(vehicle=j['vehicle'],release_ms=j['release_us']//1000,
                                           priority=j['priority'],model=j['model'])
                    covered.add(j['id'])
                installed.append(c)
        if after is not None:
            agenda=after
    stable_outside=[i for i in expected if i not in covered]
    assert all(all(r[k]==v for k,v in expected[r['stable_job_id']].items()) for r in rows)
    affected=[adoptions[i] for i in sorted(covered) if i in adoptions]
    holds=[]
    for v in VEHICLES:
        times=sorted(r['onboard_adopt_server_ns'] for r in adoptions.values() if
                     r['vehicle']==v and r['journal_joined'])
        holds.extend((b-a)/1e6 for a,b in zip(times,times[1:]))
    return dict(planned=len(expected),observed=len(rows),dpu_us=raw['dpu_us'],budget_us=cfg['budget_us'],
        actual_ontime=sum(r['on_time'] is True for r in adoptions.values()),clock_width_ns=ps_to_server_upper,
        ps_ontime=sum(r['status']=='adopted' for r in rows),phase_scores=metrics,
        team_turn_cm=sum(turns)/3 if None not in turns else None,
        min_gate_margin_cm=min((100*r['min_margin_m'] for r in metrics.values() if r['min_margin_m'] is not None),default=None),
        all_crossed=all(r['body_clear_crossings']==r['gates'] for r in metrics.values()),
        contacts=[c for r in metrics.values() for c in r['contacts']],
        command_status=dict(Counter(r['status'] for r in rows)), installed=len(installed),
        triggers=len(raw['joint18_decisions']),candidate_status=dict(Counter(c['decision'] for d in raw['joint18_decisions']
                                                                       for c in d['candidates'])),
        decisions=raw['joint18_decisions'], independently_verified=verified,
        edited_commands=affected,max_hold_ms=max(holds,default=None),
        unaffected_ontime=sum(adoptions[i]['on_time'] is True for i in stable_outside if i in adoptions),
        unaffected_expected=len(stable_outside),all_adoptions=adoptions)


def rescore(out):
    observed={}
    for arm in read(out/'mechanism_freeze.json')['order']:
        folder=out/'flights'/arm['id']
        if (folder/'result.json').exists() or (folder/'failure.json').exists():
            observed[arm['id']]=summarize(folder)
    elapsed=[(d['finished_ns']-d['prepared_ns'])/1000 for r in observed.values() for d in r.get('decisions',[])]
    work=[d['prepare_work_ns']/1000 for r in observed.values() for d in r.get('decisions',[])]
    def timing(xs):
        return dict(n=len(xs),p50=median(xs),p99=float(np.percentile(xs,99)),max=max(xs)) if xs else None
    write_json(out/'mechanism_summary.json',dict(observed=observed,overview=dict(trials=len(observed),
        planned=len(read(out/'mechanism_freeze.json')['order']),elapsed_us=timing(elapsed),prepare_us=timing(work))))


def run(out, args):
    import airsim
    protocol=read(out/'mechanism_freeze.json')
    for p, sha in protocol['sources'].items():
        if digest(Path(p))!=sha:
            raise RuntimeError('frozen source changed: '+p)
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    if not client.ping():
        raise RuntimeError('isolated AirSim unavailable')
    args.joint18=True
    (out/'flights').mkdir(exist_ok=True)
    for trial in protocol['order']:
        folder=out/'flights'/trial['id']
        if folder.exists():
            if not (folder/'result.json').exists() and not (folder/'failure.json').exists():
                write_json(folder/'failure.json',dict(error='interrupted first attempt'))
            if (folder/'config.json').exists():
                continue
            raise RuntimeError('partially prepared flight directory needs review: '+str(folder))
        arm=deepcopy(protocol['arms'][trial['arm']])
        queue=arm.pop('jobs')
        try:
            fly(args,client,folder,protocol['case'],queue,protocol['budget_us'],
                joint18=dict(costs=protocol['costs'],**arm))
        except Exception as exc:
            write_json(folder/'failure.json',dict(error=repr(exc)))
        rescore(out)
        r=read(out/'mechanism_summary.json')['observed'][trial['id']]
        print(trial['id'], {k:r.get(k) for k in ('error','installed','actual_ontime','planned','team_turn_cm','min_gate_margin_cm','dpu_us')},
              flush=True)
        if r.get('error') and not r.get('observed'):
            break  # resume after restoring a failed environment; retain this attempt


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','diagnose','grid','run','rescore'))
    p.add_argument('out',type=Path)
    p.add_argument('--binary')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    args=p.parse_args()
    if args.mode=='run':
        if not args.binary or args.port==41451:
            p.error('use the dedicated board binary and Blocks instance')
        run(args.out,args)
    else:
        dict(freeze=freeze,diagnose=diagnose,grid=fixed_grid,rescore=rescore)[args.mode](args.out)
