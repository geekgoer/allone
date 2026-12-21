"""Freeze genuine input arrivals for isolated true-board replay."""
import argparse
import csv
import json
from collections import Counter,defaultdict
from itertools import cycle, permutations
from pathlib import Path
from statistics import median

import numpy as np

from .constrained_flight import OUT
from .pilot_runtime import read,sha,write
from ..airsim_command_timing.gate_risk_audit import emit


def inputs(out):
    for mark in sorted((out/'develop_fixed/positions').glob('*_H.json')):
        folder=out/'develop_fixed'/mark.stem
        if not (folder/'result.json').exists():continue
        d=read(folder/'result.json')
        j=next((j for j in d['requests'] if j['release_ms']==11050),None)
        m=next((j for j in d['requests'] if j['release_ms']==11103),None)
        if j and m and m.get('raw237') and m.get('sample_adopted_id')==j['tag'] and m.get(
                'sample_server_ns',0)>j.get('adopt_server_ns',10**20) and m.get('receipt_ns') is not None:
            return m['raw237'],dict(trial=mark.stem,tag=m['tag'],sample_ns=m['sample_server_ns'],
                previous=j['tag'],previous_adopt_ns=j['adopt_server_ns'],status=m['status'],
                source=str(folder/'result.json'),sha256=sha(folder/'result.json'))
    raise ValueError('No verified live H midpoint input. Keep K/M device test independent.')


def assemble(out,replay=None,folder=None,diagnostic=False):
    src=(replay or out/'replay')/'device_candidates.json'
    candidates=read(src)
    folder=folder or out/'replay/device'
    folder.mkdir()
    rows=[]
    vectors=[]
    ids={}
    evidence=[]
    middle,origin=inputs(out)
    def add(key,raw):
        if key not in ids:
            ids[key]=len(vectors)
            vectors.append(raw)
        return ids[key]
    pools=([
        *sorted((q for q in candidates if q.get('robust')),key=lambda q:(q['source'],q['trial'],q['tag']))[:6],
        *sorted((q for q in candidates if q.get('resource_fork') and not q.get('robust')),
                key=lambda q:(q['source'],q['trial'],q['tag']))[:3],
    ])
    # Keep the nearest all-feasible 48 / 60 controls regardless of positives.
    for size in ('48','60'):
        z=[q for q in candidates if q.get('boundary_control') and q['source'].startswith(size)]
        if z:pools.append(min(z,key=lambda q:(abs(q['H_slack_us']),q['source'],q['trial'],q['tag'])))
    if diagnostic:
        z=[q for q in candidates if q.get('diagnostic_reject')]
        pools=sorted(z,key=lambda q:(abs(q['H_issue'][2]),q['trial'],q['tag']))[:3]
    used=set()
    for item in pools:
        key=(item['trial'],item['vehicle'],item['gate'])
        if key in used:continue
        used.add(key)
        p=Path(item['device_source'])/'result.json'
        source=read(p)
        t=item['release_us']; goal=item['tag']
        by={j['tag']:j for j in source['requests']}
        # Include the actual busy period before the decision and the tail.
        # This mode knows the recorded arrival times, not an online prediction.
        before=t-145_000
        after=t+315_000
        want={n for a in item['tables'].values() for j in a if (n:=j['tag'])>0 and j['base']}
        ready=[j for j in source['requests'] if before<=j['release_ns']//1000<=after]
        visible=[j for j in ready if 'raw237' in j and 'visible_ns' in j and 'cutoff_ns' in j
                 and j.get('input_end_ns',0)]
        if not visible or not by[goal].get('raw237'):continue
        absent=[j['tag'] for j in ready if j['tag'] in want and j not in visible]
        order=iter(cycle(permutations(('K','M','H'))))
        name=f"{item['trial']}_{goal}"
        arms={}
        for a in ('K','M','H'):
            jobs=[]
            for j in visible:
                tag=j['tag']
                r=j['release_ms']*1000
                if j['vehicle']==item['vehicle'] and r==t+53000 and j['study_role']=='inserted':
                    continue
                deadline=j['cutoff_ns']//1000
                if tag==goal:
                    deadline=min(deadline,t+53000 if a=='H' else t+106000)
                jobs.append(dict(tag=tag,model=(26 if a=='M' else 25) if tag==goal else j['model'],
                    ready_us=j['visible_ns']//1000-before,due_us=deadline-before-6000,
                    index=add((item['trial'],tag),j['raw237'])))
            if a=='H':
                proposed=next((j for j in item['tables']['H'] if j['tag']==-goal),None)
                assert proposed
                jobs.append(dict(tag=-goal,model=25,ready_us=proposed['ready']-before,
                    due_us=proposed['due']-before-6000,index=add(('midpoint',origin['tag']),middle)))
            arms[a]=jobs
        for i in range(5):
            for a in next(order):rows.append(dict(key=name,action=a,repeat=i,jobs=arms[a]))
        evidence.append(dict(key=name,history_trial=item['trial'],history_target=goal,history_vehicle=item['vehicle'],
            source=item['source'],analysis_was_robust=bool(item.get('robust')),boundary_control=bool(item.get('boundary_control')),
            diagnostic_reject=bool(item.get('diagnostic_reject')),original_reject=item.get('H_issue'),
            actual_visible_background=len(visible)-1,history_table_entries=len(ready),protected_missing_inputs=absent,
            first_relative_us=before,original_sha256=sha(p),file=str(p),body_uses_new_midpoint=origin,
            original_axis='PS relative microseconds',head_us=145000,tail_us=315000,
            future_peer_adoption='unobserved in device replay'))
    if not rows:raise RuntimeError('No replay input window available')
    write(folder/'board_work.json',dict(inputs=vectors,cases=rows))
    write(folder/'freeze.json',dict(cases=evidence,source_sha256=sha(src),board_work_sha256=sha(folder/'board_work.json')))
    print('device cases',len(evidence),'runs',len(rows),'distinct RAW237',len(vectors),flush=True)


def audit(out,dest=None,folder=None):
    folder=folder or out/'replay/device'
    dest=dest or folder
    dest.mkdir(exist_ok=True,parents=True)
    f=read(folder/'freeze.json')
    assert f['board_work_sha256']==sha(folder/'board_work.json')
    expected=read(folder/'board_work.json')['cases']
    cases={x['key']:x for x in f['cases']}
    by=defaultdict(list)
    rows=[]
    transitions=defaultdict(list)
    with (folder/'raw.jsonl').open(encoding='utf-8') as src:
        identity=json.loads(next(src))
        assert identity['cases']==len(expected)
        assert identity['identity']['wire_tag_hex']=='c94debe234b53a47'
        for line,e in zip(src,expected,strict=True):
            r=json.loads(line)
            assert all(r[k]==e[k] for k in ('key','action','repeat'))
            j={v['tag']:v for v in e['jobs']}
            assert len(j)==len(r['requests'])
            c=cases[r['key']]
            g=c['history_target']
            pressure=sorted(r['requests'],key=lambda q:q['start_us'])
            for previous,current in zip(pressure,pressure[1:]):
                if current['ready_us']<=previous['end_us']:
                    transitions[previous['model'],current['model']].append((current['api_us'],
                        current['service_us'],current['start_us']-previous['end_us']))
            delays=[b['start_us']-a['end_us'] for a,b in zip(pressure,pressure[1:]) if b['ready_us']<=a['end_us']]
            result=[]
            for q in pressure:
                expected_row=j[q['tag']]
                assert all(q[k]==expected_row[k] for k in ('tag','model','due_us','ready_us'))
                rr=dict(q,key=r['key'],action=r['action'],rep=r['repeat'],target=q['tag'] in (g,-g),
                    visible_lateness_us=max(0,q['start_us']-q['ready_us']),device_on_time=q['status']==0 and q['device_slack_us']>=0)
                result.append(rr)
                rows.append(rr)
            bad=[q['tag'] for q in result if not q['device_on_time']]
            by[r['key']].append(dict(key=r['key'],action=r['action'],rep=r['repeat'],n=len(result),
                rejected=sum(q['status']!=0 for q in result),misses=bad,
                target_end=[(q['tag'],q['end_us'],q['device_slack_us']) for q in result if q['target']],
                verified_all_observed_inputs_full=not c['protected_missing_inputs'],
                busy_median_us=median(delays) if delays else None,api_us=sum(q['api_us'] for q in result),
                device_slack_us=min(q['device_slack_us'] for q in result)))
    trials=[x for z in by.values() for x in z]
    emit(dest/'device_trials.csv',trials)
    emit(dest/'device_requests.csv',rows)
    score=[]
    for key,z in by.items():
        by_arm={a:[r for r in z if r['action']==a] for a in ('K','M','H')}
        ok={a:sum(not r['misses'] for r in items) for a,items in by_arm.items()}
        failed=Counter(tag for r in by_arm['H'] for tag in set(r['misses']))
        repeat_fork=ok['K']>=4 and ok['M']>=4 and max(failed.values(),default=0)>=4
        score.append(dict(key=key,device_pass=ok,repeated_failed_tags=failed,
            device_robust=repeat_fork and all(r['verified_all_observed_inputs_full'] for r in z),
            target_cost_us={a:median(sum(q['api_us'] for q in rows if q['key']==key and
                q['action']==a and q['rep']==r['rep'] and q['target']) for r in g) for a,g in by_arm.items()},
            excluded_source_inputs=cases[key]['protected_missing_inputs']))
    write(dest/'device_summary.json',score)
    emit(dest/'switch_costs.csv',[dict(previous=a,model=b,n=len(values),
        api_us=np.percentile(np.asarray(values)[:,0],[50,95,99,100]).tolist(),
        service_us=np.percentile(np.asarray(values)[:,1],[50,95,99,100]).tolist(),
        busy_gap_us=np.percentile(np.asarray(values)[:,2],[50,95,99,100]).tolist())
        for (a,b),values in sorted(transitions.items())])
    print('device',[(r['key'],r['device_pass'],r['device_robust']) for r in score],flush=True)


def calibrate_costs(out,folder):
    """A busy-device calibration, separate from historical deadline experiments."""
    middle,source=inputs(out)
    prior=read(Path(source['source']))['requests']
    first=next(q['raw237'] for q in prior if q['tag']==source['previous'])
    folder.mkdir()
    patterns={'K':(25,25,25),'M':(25,26,25),'H':(19,25,26)}
    rows=[]
    for i,order in enumerate(cycle(permutations(patterns))):
        if i>=8:break
        for a in order:
            jobs=[dict(tag=j+1,model=model,ready_us=0,due_us=1000000+j,index=j%2)
                  for j,model in enumerate(patterns[a]*6)]
            rows.append(dict(key='busy_switch_cost',action=a,repeat=i,jobs=jobs))
    write(folder/'board_work.json',dict(inputs=[first,middle],cases=rows))
    write(folder/'freeze.json',dict(cases=[dict(key='busy_switch_cost',history_target=2,
        protected_missing_inputs=[],source=source,purpose='saturated mix, no flight or deadline inference')],
        board_work_sha256=sha(folder/'board_work.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','audit','freeze_cost'))
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--dest',type=Path)
    p.add_argument('--replay',type=Path)
    p.add_argument('--folder',type=Path)
    p.add_argument('--diagnostic',action='store_true')
    a=p.parse_args()
    if a.mode=='freeze':assemble(a.out,a.replay,a.folder,a.diagnostic)
    elif a.mode=='freeze_cost':calibrate_costs(a.out,a.folder or a.out/'replay_costs')
    else:audit(a.out,a.dest,a.folder)
