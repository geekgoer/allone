"""Freeze, execute and independently score the December resource studies."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import median

from .fullroute_plan import SPEED, VEHICLES, calendar, write_json
from .joint18_catalog import RESULTS
from .run_exit_period import aligned_state, difference
from .run_fullroute import fly, read, track_metrics
from .run_joint18_stage import summarize as score_install
from .run_single_period_contrast import STATE_LIMITS, digest
from .turn_score import spatial_score


TRANSFER = RESULTS/'central_switchback_duel_20261207_001/transfer_freeze.json'


def freeze(out, phase):
    path=out/f'{phase}_freeze.json'
    if path.exists():
        raise FileExistsError(path)
    source=read(TRANSFER)
    case=deepcopy(source['case'])
    plan=dict(phase=phase,case=case,costs=source['costs'],sources={TRANSFER.as_posix():digest(TRANSFER)},order=[])
    if phase=='recheck':
        plan.update(budget_us=source['budget_us'],windows=source['windows'])
        for block,method in enumerate((('immediate','delayed'),('delayed','immediate')),1):
            plan['order'].extend(dict(id=f'{block:02d}_{m}',jobs=source['arms']['C'],method=m) for m in method)
        plan['order'].extend(dict(id=f'{block:02d}_install',jobs=source['arms']['C'],method='install') for block in (3,4))
    elif phase=='pipeline':
        plan['budget_us']=55000
        phases={'staggered':(0,45,90),'partial':(0,0,45),'synchronous':(0,0,0)}
        for block,order in enumerate((tuple(phases),tuple(reversed(phases))),1):
            for name in order:
                case['initial_phase_ms']=phases[name]
                jobs=calendar(case,[180]*3)
                for j in jobs:
                    if j['vehicle']=='Drone1' and any(lo<=j['release_ms']<lo+900 for lo in (4000,15000)):
                        j['model']=11
                plan['order'].append(dict(id=f'{block:02d}_{name}',jobs=jobs,method=name))
        plan['nominal_phases_ms']=phases
    else:
        plan['budget_us']=190000
        layout=case['layouts'][0]
        up,down=(s['coefficients'][1] for s in layout['segments'][1:3])
        bends=((3.6,6.6),(8.,11.),(12.5,15.5),(17.,20.))
        scales=(.55,1.,-.55,-1.)
        sections=[]
        start=0.
        for (a,b),scale in zip(bends,scales):
            sections.extend(((start,a,[0.]*6),(a,a+1.5,[v*scale for v in up]),(a+1.5,b,[v*scale for v in down])))
            start=b
        sections.append((start,24.,[0.]*6))
        layout['segments']=[dict(start_time=a,duration=b-a,heading_orientation=[1,0,0,0],
                                 coefficients=[[SPEED*a,SPEED,0,0,0,0],side,[-3,0,0,0,0,0]])
                            for a,b,side in sections]
        windows=[('straight',.35),('mild',3.6),('hard',8.),('mild',12.5),('hard',17.),('straight',20.5)]
        plan['score_windows']=[dict(kind=kind,start_s=t,gate=i) for i,(kind,t) in enumerate(windows)]
        case.update(layouts=[layout],bends=[bends],offsets=case['offsets'][:1],initial_phase_ms=[0],
                    gate_times=[[2.6,5.67,10.07,14.57,19.07,23.25]])
        for block,order in enumerate(((0,1,3,2),(2,3,1,0),(1,0,2,3)),1):
            for i in order:
                model,period=((9,180),(9,100),(15,180),(15,100))[i]
                jobs=[dict(row,model=model) for row in calendar(case,[period])]
                plan['order'].append(dict(id=f'{block:02d}_m{model}_t{period}',jobs=jobs,model=model,period=period,
                                          method='fixed'))
    assert all(sum(plan['costs'][str(j['model'])]['api_us'] for j in s['jobs'])<=plan['budget_us'] for s in plan['order'])
    write_json(path,plan)


def overlap(begin,end,left,right):
    return max(0,min(end,right)-max(begin,left))


def pipeline_score(folder,plan):
    raw=read(folder/'result.json')
    cfg=read(folder/'config.json')
    case=cfg['case']
    rows=raw['requests']
    assert len(rows)==len(cfg['jobs']) and all(
        r['tag']==i and all(r[k]==v for k,v in planned.items())
        for i,(r,planned) in enumerate(zip(rows,cfg['jobs']),1))
    assert all(r.get('inferred_model',r['model'])==r['model'] for r in rows)
    audit=read(folder/'adoption_audit.json')
    tracks=read(folder/'tracks.json')
    origin=raw['server_origin_ns']
    journals={plane:{e['id']:e for e in log.get('events',[]) if log.get('enabled') and log.get('vehicle')==plane}
              for plane,log in audit.items()}
    device=sorted((r['dpu_start_ns'],r['dpu_done_ns'],r['vehicle']) for r in rows if 'dpu_done_ns' in r)
    assert all(a[1]<=b[0] for a,b in zip(device,device[1:]))
    def distribution(values):
        seq=sorted(values)
        return dict(n=len(seq),p50=median(seq) if seq else None,p99=seq[(99*len(seq)+99)//100-1] if seq else None,
                    max=seq[-1] if seq else None)
    events=[]
    for row in rows:
        log=journals.get(row['vehicle'],{}).get(row['tag'],{})
        t=log.get('adopted_ns')
        cutoff=row.get('cutoff_ns')
        matched=bool(t and cutoff is not None and log.get('accepted') and log['received_ns']<=log['taken_ns']<=t
                     and log['previous']==row.get('sample_adopted_id') and log['expires_ns']==origin+cutoff)
        def busy(start,end):
            return sum(overlap(row[start],row[end],a,b) for a,b,v in device if v!=row['vehicle']) if end in row and start in row else 0
        events.append(dict(tag=row['tag'],vehicle=row['vehicle'],model=row.get('inferred_model'),
            release_ms=row['release_ms'],adopted_ms=(t-origin)/1e6 if matched else None,
            slack_ms=(cutoff-(t-origin))/1e6 if matched else None,
            ready_busy_us=busy('visible_ns','dpu_start_ns')/1000,
            input_busy_us=busy('input_begin_ns','input_end_ns')/1000,
            send_busy_us=busy('command_send_ns','command_rpc_return_ns')/1000,
            ack_busy_us=busy('command_rpc_return_ns','receipt_end_ns')/1000,
            input_ms=(row['input_end_ns']-row['input_begin_ns'])/1e6 if 'input_end_ns' in row else None,
            confirmation_ms=(row['receipt_ns']-row['command_rpc_return_ns'])/1e6 if 'receipt_ns' in row else None,
            receipt_before_cutoff=bool(cutoff is not None and 'receipt_ns' in row and row['receipt_ns']<=cutoff),
            dpu_us=row.get('dpu_run_us',0),status=row['status']))
    metrics={v:track_metrics(tracks.get(v,[]),case,i,origin) for i,v in enumerate(VEHICLES[:len(case['layouts'])])}
    window_scores=[]
    for window in plan.get('score_windows',[]):
        score=spatial_score(tracks['Drone1'],origin,case['layouts'][0],SPEED*window['start_s'])
        score.update(window,margin_m=metrics['Drone1']['margin_by_gate_m'][window['gate']])
        active=[e for e in events if window['start_s']*1000<=e['release_ms']<(window['start_s']+3)*1000]
        adopted=[e['adopted_ms'] for e in active if e['adopted_ms'] is not None]
        score.update(dpu_us=sum(e['dpu_us'] for e in active),calls=len(active),
                     adoption_gap_ms=distribution([b-a for a,b in zip(adopted,adopted[1:])]))
        window_scores.append(score)
    gaps=[e['slack_ms'] for e in events if e['slack_ms'] is not None]
    response_us=sum((r['visible_ns']-r['release_ns'])/1000 for r in rows if 'visible_ns' in r)+sum(
        (r['dpu_start_ns']-r['visible_ns'])/1000 for r in rows if 'dpu_start_ns' in r)
    return dict(planned=len(rows),actual_ontime=sum(t>=0 for t in gaps),ps_ontime=sum(e['status']=='adopted' for e in events),
        clock=raw['clock_consistent'],clock_width_ms=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])/1e6,
        receipt_before_cutoff=sum(e['receipt_before_cutoff'] for e in events),
        dpu_us=raw['dpu_us'],min_slack_ms=min(gaps,default=None),metrics=metrics,segments=window_scores,events=events,
        busy={key:distribution([e[key] for e in events if e[key]>0])
              for key in ('ready_busy_us','input_busy_us','send_busy_us','ack_busy_us')},
        input_ms=distribution([e['input_ms'] for e in events if e['input_ms'] is not None]),
        confirmation_ms=distribution([e['confirmation_ms'] for e in events if e['confirmation_ms'] is not None]),
        ready_busy_fraction=sum(e['ready_busy_us'] for e in events)/response_us if response_us else None,
        status=dict(Counter(e['status'] for e in events)),initial=aligned_state(tracks['Drone1'],origin-20_000_000,origin,50_000_000))


def recheck_score(folder):
    raw=read(folder/'result.json')
    expected=read(folder/'config.json')['joint18']['windows']
    rows=raw['joint18_decisions']
    def candidates(w):
        release=min(j['release_ms'] for j in raw['requests'] if j['vehicle']==w['vehicle']
                    and j['release_ms']>=(w['switchback']['reversal_s']-.18)*1000)
        return [r for r in rows if any(c['patch'] and c['patch'][0]['vehicle']==w['vehicle'] and
                                      c['patch'][0]['release_us']==release*1000 for c in r['candidates'])]
    targeted=[dict(aircraft=w['vehicle'],window=w['action_id'],decisions=candidates(w)) for w in expected]
    qualifier=Counter(r['qualification'] for r in rows)
    matched=('ready','demand_vanished')
    return dict(score_install(folder),targeted=targeted,matched=sum(r['qualification'] in matched for r in rows),
                after_wait=sum(not r['first_matched'] and r['qualification'] in matched for r in rows),
                qualifier=dict(qualifier),extra_reads=sum(r['extra_rpcs'] for r in rows),
                read_results=dict(Counter(a['outcome'] for r in rows for a in r['read_attempts'])))


def rescore(out,phase,reuse=False):
    plan=read(out/f'{phase}_freeze.json')
    summary=out/f'{phase}_summary.json'
    previous=read(summary)['records'] if reuse and summary.is_file() else {}
    records={}
    for slot in plan['order']:
        folder=out/phase/slot['id']
        if slot['id'] in previous:
            records[slot['id']]=previous[slot['id']]
        elif (folder/'result.json').exists():
            records[slot['id']]=(recheck_score(folder) if phase=='recheck' else pipeline_score(folder,plan))
        elif (folder/'failure.json').exists():
            records[slot['id']]=read(folder/'failure.json')
    contrasts=[]
    if phase=='segments':
        tests=(((9,180),(9,100)),((15,180),(15,100)),((9,180),(15,180)),((9,100),(15,100)),((9,180),(15,100)))
        for block in (1,2,3):
            for before,after in tests:
                key=lambda arm:f'{block:02d}_m{arm[0]}_t{arm[1]}'
                x,y=(records.get(key(arm),{}) for arm in (before,after))
                if not all(r.get('segments') for r in (x,y)):
                    continue
                state=difference(x['initial'],y['initial']) if x['initial'] and y['initial'] else None
                paired=bool(state and all(d<=cap for d,cap in zip(state,STATE_LIMITS)) and all(
                    r['clock'] and r['actual_ontime']==r['planned'] and not r['metrics']['Drone1']['contacts'] for r in (x,y)))
                for a,b in zip(x['segments'],y['segments']):
                    if not all('equivalent_cm' in r and r['margin_m'] is not None for r in (a,b)):
                        continue
                    gain=a['equivalent_cm']-b['equivalent_cm']
                    margin=(b['margin_m']-a['margin_m'])*100
                    contrasts.append(dict(block=block,before=before,after=after,kind=a['kind'],start_s=a['start_s'],
                        state=state,paired=paired,gain_cm=gain,margin_delta_cm=margin,after_margin_cm=b['margin_m']*100,
                        extra_us=b['dpu_us']-a['dpu_us'],qualified=bool(paired and gain>=1 and margin>=-1.30 and b['margin_m']>0)))
    write_json(summary,dict(planned=len(plan['order']),records=records,contrasts=contrasts))
    return records


def run(out,phase,args):
    import airsim

    plan=read(out/f'{phase}_freeze.json')
    assert all(digest(Path(p))==h for p,h in plan['sources'].items())
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    assert client.ping()
    args.joint18=True
    (out/phase).mkdir(exist_ok=True)
    for slot in plan['order']:
        folder=out/phase/slot['id']
        method=slot['method']
        if folder.exists():
            if not any((folder/x).exists() for x in ('result.json','failure.json')):
                write_json(folder/'failure.json',dict(error='interrupted first attempt'))
            continue
        if method=='install':
            completed=rescore(out,phase)
            shadow=[r for name,r in completed.items() if name.endswith('_delayed')]
            if len(shadow)!=2 or not all(r.get('actual_ontime')==r.get('planned')==401 for r in shadow) or not any(
                    r.get('after_wait',0)>0 for r in shadow):
                continue
        cfg=dict(mode='online' if method=='install' else 'shadow' if phase=='recheck' else 'fixed',
                 windows=plan.get('windows',[]),costs=plan['costs'],delayed_recheck=method!='immediate')
        print('RUN',phase,slot['id'],flush=True)
        try:
            fly(args,client,folder,plan['case'],slot['jobs'],plan['budget_us'],joint18=cfg,
                vehicles=VEHICLES[:len(plan['case']['layouts'])],mode='ROUTE' if phase=='recheck' else 'PIPE')
        except Exception as error:
            write_json(folder/'failure.json',dict(error=repr(error)))
        r=rescore(out,phase,reuse=True)[slot['id']]
        print({k:r.get(k) for k in ('error','actual_ontime','ps_ontime','after_wait','installed','dpu_us','busy')},flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('recheck','pipeline','segments','freeze','rescore'))
    p.add_argument('out',type=Path)
    p.add_argument('--phase',choices=('recheck','pipeline','segments'))
    p.add_argument('--binary')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    a=p.parse_args()
    if a.action in ('freeze','rescore'):
        if not a.phase:
            p.error('--phase is required')
        (freeze if a.action=='freeze' else rescore)(a.out,a.phase)
    else:
        run(a.out,a.action,a)
