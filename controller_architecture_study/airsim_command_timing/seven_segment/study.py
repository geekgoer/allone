"""Generate bit-exact probe inputs and summarize real segment records."""
import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from ..block_reallocation import BUDGET_US, wind
from ..fleet24 import check_calendar
from ..fullroute_plan import write_json
from ..gate3_timing import freeze as freeze_layout
from ..recovery_slack_trials import declared
from ..run_fullroute import read
from ..run_single_period_contrast import digest
from ..seven_trials import HANDOFF, OLD, compare_models, configure, row
from ..speed_ac_study import table
from .seven_segment_replay import real_overlap, unpack


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    segment=out/'segmentation'
    segment.mkdir(exist_ok=True)
    with (HANDOFF/'board/inputs.txt').open() as source, (
            segment/'validation.raw').open('w',encoding='ascii',newline='\n') as valid, (
            segment/'golden.raw').open('w',encoding='ascii',newline='\n') as known:
        for r in source:
            tag=int(r.partition(' ')[0])
            if 76800<=tag<86400:
                valid.write(r)
            if 76800<=tag<76832:
                known.write(r)
    with (HANDOFF/'raw/medium6_20261216_001_verified/requests.csv').open(newline='') as source:
        with (segment/'validation.expected').open('w',encoding='ascii',newline='\n') as target:
            for r in csv.DictReader(source):
                if r['phase']=='validation' and r['model_id'] in ('16','22') and r['status']=='0':
                    target.write(' '.join(r[k] for k in ('model_id','row_id','q0','q1','q2','q3','u0','u1','u2','u3'))+'\n')
    (segment/'golden.expected').write_bytes((HANDOFF/'board/golden.expected').read_bytes())
    with (out/'device/raw237.bin').open('rb') as source:
        n=np.fromfile(source,dtype='<u4',count=1).item()
        raw=np.fromfile(source,dtype='<f4').reshape(n,237)
    with (segment/'development.raw').open('w',encoding='ascii',newline='\n') as target:
        for i,row in enumerate(raw):
            target.write(str(i)+' '+' '.join(format(x,'.9g') for x in row)+'\n')


def audit(out):
    by=defaultdict(list)
    for path in (out/'segmentation').glob('probe_*.csv'):
        with path.open(newline='') as stream:
            for r in csv.DictReader(stream):
                by[path.stem,r['model'],r['cut'],r['method']].append(r)
    result=[]
    for (p,m,c,method),rows in sorted(by.items()):
        count=sum(r['status']=='0' and r['match_whole']=='1' and r['match_frozen']=='1'
                  and r['peer_match']=='1' for r in rows)
        times={}
        for part in ('front','tail','peer'):
            for interval,(a,b) in {'service':('begin','end'),'api':('api_begin','api_end'),
                                  'read':('api_end','get_end'),'write':('set_begin','api_begin')}.items():
                x=[(int(r[f'{part}_{b}_ns'])-int(r[f'{part}_{a}_ns']))/1000 for r in rows
                   if int(r[f'{part}_{b}_ns'])]
                if x:
                    times[f'{part}_{interval}_us']=dict(zip(('p50','p95','p99','max'),np.percentile(x,[50,95,99,100])))
        result.append(dict(source=p,model=int(m),cut=int(c),method=method,
                           count=len(rows),matching=count,timing=times))
    with (out/'segmentation/probe_summary.json').open('w',encoding='utf8') as target:
        json.dump(result,target,indent=2)


def replay_inputs(out):
    dst=out/'segmentation'
    items=[]
    for key in ('dev_1_calm_C','dev_2_plus_C','dev_3_minus_C'):
        folder=OLD/'development'/key
        result=read(folder/'result.json')
        cfg=read(folder/'config.json')
        rows=result['requests']
        jobs=unpack(result,cfg)
        arrivals=[{k:r[k] for k in ('tag','vehicle','status','visible_ns','ready_ns')}
                  for r in rows if 'visible_ns' in r]
        matches=[]
        for arrival,i,_ in real_overlap(jobs,arrivals):
            if i+1>=len(jobs):
                continue
            first,second=jobs[i:i+2]
            if second.tag!=arrival['tag'] or first.model!=16 or second.model!=16:
                continue
            left,right=rows[first.tag-1],rows[second.tag-1]
            assert left['tag']==first.tag and right['tag']==second.tag
            if 'raw237' not in left or 'raw237' not in right:
                continue
            due=min(55000,(first.due-first.start)//1000)
            next_due=min(55000,(second.due-first.start)//1000)
            offset=(second.q-first.start)//1000
            if 0<=offset<=2500 and due>=3800 and next_due>=2500:
                matches.append(dict(trial=key,head=first.tag,peer=second.tag,offset_us=offset,
                                    head_due_us=due,peer_due_us=next_due,
                                    head_raw=left['raw237'],peer_raw=right['raw237']))
        matches.sort(key=lambda r:r['offset_us'])
        items.extend(matches[i] for i in np.linspace(0,len(matches)-1,min(16,len(matches)),dtype=int))
    if not items:
        raise ValueError('No log-derived RAW237 arrivals fit the pair replay')
    items.insert(0,dict(items[len(items)//2],trial='deadline_fixture',
                       offset_us=1200,head_due_us=4200,peer_due_us=3100))
    with (dst/'pairs.raw').open('w',encoding='ascii',newline='\n') as source, (
            dst/'pairs.schedule').open('w',encoding='ascii',newline='\n') as schedule:
        for i,entry in enumerate(items):
            for j,key in enumerate(('head_raw','peer_raw')):
                source.write(f"{2*i+j} "+' '.join(format(x,'.9g') for x in entry.pop(key))+'\n')
            schedule.write(f"{i} {2*i} {2*i+1} {entry['offset_us']} {entry['head_due_us']} {entry['peer_due_us']}\n")
    write_json(dst/'pair_provenance.json',items)


def prepare_boundary_replay(out):
    source=out/'segmentation'
    dest=source/'boundary_replay'
    if dest.exists():
        return
    dest.mkdir()
    provenance=read(source/'pair_provenance.json')[0]
    assert provenance['trial']=='deadline_fixture'
    with (source/'pairs.raw').open('rb') as original:
        (dest/'pairs.raw').write_bytes(original.readline()+original.readline())
    # Fixed sensitivity of the original hand example. Keep its short deadline.
    rows=[dict(provenance,head_due_us=t) for t in (3900,4200,4450,4700,6000)]
    (dest/'pairs.schedule').write_bytes(''.join(
        f"{i} 0 1 {r['offset_us']} {r['head_due_us']} {r['peer_due_us']}\n" for i,r in enumerate(rows)).encode('ascii'))
    write_json(dest/'pair_provenance.json',rows)


def pair_audit(out,boundary=False):
    segment=out/'segmentation'
    if boundary:segment=segment/'boundary_replay'
    provenance=read(segment/'pair_provenance.json')
    trials=defaultdict(dict)
    with (segment/'device_pairs.csv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            r={k:int(v) for k,v in row.items()}
            p=provenance[r['pair']]
            assert r['method'] in range(4) and r['method'] not in trials[r['pair']]
            assert (r['ready_us'],r['head_due_us'],r['peer_due_us'])==(
                p['offset_us'],p['head_due_us'],p['peer_due_us'])
            assert r['matching'] and r['front_end_us']>=r['front_start_us']
            assert r['ready_us']<=r['peer_start_us']<=r['peer_end_us']
            assert bool(r['peer_on_time'])==(r['peer_end_us']<r['peer_due_us'])
            assert bool(r['head_on_time'])==(r['head_end_us']<r['head_due_us'])
            trials[r['pair']][r['method']]=r
    assert set(trials)==set(range(len(provenance)))
    assert all(len(arms)==4 for arms in trials.values())
    names=('whole','wait','split','yield')
    by_method=defaultdict(Counter)
    facts=[]
    for pair,arms in sorted(trials.items()):
        p=provenance[pair]
        fixture=p['trial']=='deadline_fixture'
        for method,r in arms.items():
            if not fixture:
                c=by_method[names[method]]
                c.update(pairs=1,yields=r['yielded'],head_late=1-r['head_on_time'],
                         peer_late=1-r['peer_on_time'])
            facts.append(dict(r,**p,fixture=fixture,arm=names[method]))
    held_out=[arms for pair,arms in trials.items() if provenance[pair]['trial']!='deadline_fixture']
    changes=[min(v[0]['peer_end_us'],v[1]['peer_end_us'])-v[3]['peer_end_us'] for v in held_out]
    write_json(segment/'pair_audit.json',dict(methods=by_method,rows=facts,
        historical_300us_faster_than_best_whole=sum(g>=300 for g in changes),
        historical_max_gain_us=max(changes,default=None)))


def select_cuts(out):
    grouped=defaultdict(dict)
    for r in read(out/'segmentation/probe_summary.json'):
        grouped[r['model'],r['cut']][r['source'],r['method']]=r
    result=[]
    for model in (22,16):
        options=[]
        for (m,c),k in grouped.items():
            if m!=model:
                continue
            expected=[('probe_golden',method,32)
                      for method in ('whole','split','insert19','insert_same','two_slots_A','two_slots_B')]
            expected.extend([('probe_validation','split',9600),('probe_validation','whole',9600),
                             ('probe_development','split',96),('probe_development','insert19',96)])
            if not all((s,t) in k and k[s,t]['count']==k[s,t]['matching']==n for s,t,n in expected):
                continue
            d=k['probe_development','split']['timing']
            j=k['probe_development','insert19']['timing']
            budget=lambda name,data:int(np.ceil(data[name]['p99']))+80
            front=budget('front_service_us',d)
            tail=budget('tail_service_us',d)
            resumed=max(tail,budget('tail_service_us',j))
            api=budget('front_api_us',d)+max(budget('tail_api_us',d),budget('tail_api_us',j))
            opt=dict(model=m,cut=c,front_us=front,tail_us=tail,resumed_us=resumed,api_us=api)
            if front+resumed<6000 and api<=front+resumed:
                options.append(opt)
        if options:
            result.append(min(options,key=lambda t:t['front_us']+t['resumed_us']))
    return result


def flight(out):
    import copy
    options=select_cuts(out)
    if not options:
        raise ValueError('no cut passed whole, validation, and both interference checks')
    long=next((x for x in options if x['model']==22),options[0])['model']
    p=out/'runtime/seven_profile.json'
    profile=read(p)
    stage=out/'segment_flights'
    if (stage/'gate3_freeze.json').exists():
        return
    old=read(OLD/'technical/gate3_freeze.json')['rows'][0]
    rows=[]
    for b,gap in enumerate((0,1,2),1):
        case=copy.deepcopy(old['case'])
        case['initial_phase_ms']=[0,gap,65]
        jobs=table(case,[(180,long),(180,19),(180,16)])
        case,jobs=declared(case,jobs,'static',service=2374)
        if not check_calendar(jobs,profile,BUDGET_US)['feasible']:
            raise ValueError(f'segment technical layout {b} is not schedulable')
        arms=('whole','wait','split','yield')
        arms=arms[b:]+arms[:b]
        for i,arm in enumerate(arms,1):
            c=configure(case,jobs)
            c['recovery'].update(segment_mode=arm,segments=options,segment_guard_us=350)
            rows.append(row(old,c,jobs,'segment_flights',b,'calm',arm,i,wind(9000,0,0)))
    forced=next(r for r in compare_models(profile,'confirmation') if r['arm']=='E')
    forced['case']['recovery']['test_action']='transfer'
    forced['case']['recovery']['reassign']=forced['case']['recovery']['reassign'][:1]
    forced.update(id='segment_flights_model_fixture',batch='segment_flights',arm='model_fixture',block=4,order=1)
    rows.append(forced)
    freeze_layout(stage,rows,'segment_flights',0,profile_path=p,time_joint=True,
                  seven_trials_sha256=digest(Path(__file__)),segmentation_enabled=True,
                  qualified_cuts=options,
                  binary_sha256=digest(stage/'runtime/arm_resources/ps_central_admission'))
    settings=read(stage/'sim_model16.json')
    for v,offset in zip(rows[0]['case']['vehicles'],rows[0]['case']['offsets']):
        for axis,value in zip('XYZ',offset):
            settings['Vehicles'][v][axis]=value
    write_json(stage/'sim_model16.json',settings)


def flight_audit(out):
    stage=out/'segment_flights'
    plans=read(stage/'gate3_freeze.json')['rows']
    rows=[]
    adopters={}
    for plan in plans:
        key=plan['id']
        folder=stage/key
        measure=read(folder/'measurement.json') if (folder/'measurement.json').exists() else {}
        if not all((folder/name).exists() for name in ('result.json','adoption_audit.json')):
            rows.append(dict(id=key,block=plan['block'],arm=plan['arm'],complete=False,split=0,yields=[]))
            continue
        raw=read(folder/'result.json')
        matches=read(folder/'adoption_audit.json')
        books={e['id']:e for v in matches.values() for e in v['events'] if e['adopted_ns']}
        origin=raw['server_origin_ns']
        requests=raw['requests']
        events={j['tag']:dict(
            vehicle=j['vehicle'],ready_ns=j.get('ready_ns'),visible_ns=j.get('visible_ns'),
            api_start_ns=j.get('dpu_api_start_ns'),api_end_ns=j.get('dpu_api_end_ns'),
            release_ns=j['release_ns'],cutoff_ns=j.get('cutoff_ns'),status=j['status'],
            adopted_ns=books[j['tag']]['adopted_ns']-origin if j['tag'] in books else None)
            for j in requests}
        adopters[plan['block'],plan['arm']]=events
        segment=[j for j in requests if 'segment_cut' in j]
        checks=Counter()
        for j in segment:
            q=j.get('segment_yield_check')
            if q:
                checks['checked']+=1
                checks['new_during_prefix']+=q['new_during_prefix']
                checks['both_orders_fit']+=q['continue_fits'] and q['insert_fits']
                checks['insertion_only_fits']+=q['insert_fits'] and not q['continue_fits']
        yielded=[dict(head=j['tag'],peer=j['segment_peer'],method=plan['arm'],
                       segments=j['dpu_segments'],check=j['segment_yield_check'],
                       head_event=events[j['tag']],peer_event=events[j['segment_peer']])
                 for j in segment if j.get('segment_peer')]
        model_fixture=[dict(tag=j['tag'],model=j.get('inferred_model'),decision=j['time_joint_model'],
                            event=events[j['tag']]) for j in requests if 'time_joint_model' in j]
        rows.append(dict(id=key,block=plan['block'],arm=plan['arm'],complete=bool(
            measure.get('finished') and measure.get('timing') and not measure.get('contact')),
            split=len(segment),split_adopted=sum(j['status']=='adopted' for j in segment),
            failures=sum(j['segment_code']!=0 for j in segment),checks=checks,yields=yielded,
            model_edits=model_fixture,dpu_us=measure.get('dpu_us'),min_cm=measure.get('min_cm'),
            bend_cm=measure.get('bend_cm')))
    natural=0
    for r in rows:
        for e in r['yields']:
            when=e['peer_event']['adopted_ns']
            reference={policy:adopters.get((r['block'],policy),{}).get(e['peer'],{}).get('adopted_ns')
                       for policy in ('whole','wait','split')}
            for method,other in reference.items():
                if when is not None and other is not None:
                    e[f'peer_adoption_gain_vs_{method}_us']=(other-when)/1000
            e['both_adopted']=(e['head_event']['status']==e['peer_event']['status']=='adopted')
            visible=e['peer_event']['visible_ns']
            front=e['segments'][0]
            e['in_api']=visible is not None and front['api_start_ns']<visible<=front['api_end_ns']
            natural+=e['both_adopted'] and e['in_api']
    active=[r for r in rows if r['arm'] in ('split','yield')]
    good=len(active)==6 and all(r['complete'] and not r['failures'] for r in active) and natural>=2
    result=dict(rows=rows,natural_both_adopted=natural,qualified=good)
    write_json(out/'segmentation/segment_flight_audit.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('prepare','audit','flight','flight-audit','replay-inputs','pair-audit',
                                     'prepare-boundary','boundary-audit'))
    p.add_argument('out',type=Path)
    a=p.parse_args()
    {'prepare':prepare,'audit':audit,'flight':flight,'flight-audit':flight_audit,
     'replay-inputs':replay_inputs,'pair-audit':pair_audit,'prepare-boundary':prepare_boundary_replay,
     'boundary-audit':lambda out:pair_audit(out,True)}[a.action](a.out)
