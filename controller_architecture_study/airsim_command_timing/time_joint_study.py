"""Real-input cost calibration and fixed-order time-transfer counterfactuals."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .gate_risk_replay import ENGINE
from .online_admission_trials import SERVICE
from .run_fullroute import read
from .run_single_period_contrast import digest


MODELS=(3,16,7,17,2,6)
OLD=Path('controller_architecture_study/results/central_45_online_admission_20261215_001')


def forward(jobs,services,edit=None,remove=None):
    """Reference whole-calendar scan. All timestamps and costs are microseconds."""
    finish=0
    out={}
    for item in jobs:
        key=item['vehicle'],item['release_ms']
        if item.get('optional') or key==remove:
            continue
        r=item['release_ms']*1000
        start=max(finish,r+24000)
        model=edit[1] if edit and edit[0]==key else item['model']
        finish=start+services[model]
        out[key]=(start,finish,r+30000-finish)
    return out


def examples(out,costs):
    old=read(OLD/'formal/gate3_freeze.json')['rows']
    table=[r for r in old if r['arm']=='C' and r['condition']=='calm']
    historical=read(OLD/'formal/profile/profile.json')['costs']
    demo={i:SERVICE+historical[str(i)]['api_us']-historical['16']['api_us'] for i in MODELS}
    target='Drone25',9276
    donors=(None,('Drone41',9250),('Drone45',9266),('Drone2',9274),('Drone1',9450))
    rows=[]
    for p in table:
        for name,pacing in [('historical',demo),('measured',costs)]:
            if pacing is None:continue
            original=forward(p['jobs'],pacing)
            direct=forward(p['jobs'],pacing,(target,7))
            for d in donors:
                result=forward(p['jobs'],pacing,(target,7),d)
                rows.append(dict(layout=p['block'],profile=name,donor=d,original_slack_us=original[target][2],
                    direct_slack_us=direct[target][2],target_slack_us=result[target][2],
                    transferred_us=direct[target][1]-result[target][1],
                    first_nonpositive=next((k for k,v in result.items() if v[2]<=0),None)))
    x=[r for r in rows if r['layout']==1 and r['profile']=='historical']
    assert [r['target_slack_us'] for r in x]==[-338,-338,410,1906,-338]
    assert all(r['original_slack_us']==1382 for r in x)
    emit(out/'audit/time_transfer.csv',rows)


def old_order(out):
    counts=Counter()
    for f in (OLD/'formal').glob('formal_*_calm_C/result.json'):
        jobs=read(f)['requests']
        for j in jobs:
            s=j.get('dispatch_snapshot',{})
            seen={x['tag']:x for x in s.get('jobs',[])}
            if len(seen)<2:continue
            counts['contended']+=1
            peer=next((r['tag'] for r in jobs[j['tag']:] if r['status'] not in (
                'unused_opportunity','recovery_withdrawn','recovery_transferred')),None)
            if peer not in seen or j['tag'] not in seen:continue
            counts['adjacent']+=1
            end=s['time_ps_ns']+2*SERVICE*1000+6_000_000
            counts['both_fit']+=end<min(seen[tag]['cutoff_ps_ns'] for tag in (j['tag'],peer))
    assert counts=={'contended':1093,'adjacent':1079,'both_fit':1079}
    write_json(out/'audit/old_sigma_options.json',dict(counts,service_us=SERVICE,delivery_us=6000))


def freeze_replay(out):
    folder=out/'device'
    folder.mkdir(exist_ok=True)
    if (folder/'replay_freeze.json').exists():return
    raw=[]
    provenance=[]
    for run in ('dev_1_C','dev_2_C','dev_3_C'):
        source=OLD/'development'/run/'result.json'
        jobs=read(source)['requests']
        sample=[j for j in jobs if j['status']=='adopted' and 'raw237' in j and 8600<=j['release_ms']<=10500]
        for j in sample[::max(1,len(sample)//32)][:32]:
            raw.append(j['raw237'])
            provenance.append(dict(source=run,tag=j['tag'],vehicle=j['vehicle'],release_ms=j['release_ms'],sha256=digest(source)))
    a=np.asarray(raw,dtype='<f4')
    assert a.shape==(96,237) and np.isfinite(a).all()
    with (folder/'raw237.bin').open('wb') as f:
        np.asarray([len(raw)],dtype='<u4').tofile(f)
        a.tofile(f)
    # Each pair is repeated across all input pools. Keep all requests ready
    # within the pair but space pairs so a prior pair cannot expire a slow model.
    jobs=[]
    for k in range(24):
        for i in MODELS:
            for j in MODELS:
                at=(len(jobs)//2)*36000
                v=(k*11+len(jobs)//2)%len(raw)
                for m in (i,j):
                    jobs.append(dict(id=len(jobs)+1,input=v,model=m,ready_us=at,release_us=at))
    name='mixed_buffered1'
    write_json(folder/f'{name}.json',dict(jobs=jobs))
    copyfile(ENGINE,folder/'capacity_replay')
    (folder/'SHA256SUMS.txt').write_bytes((digest(folder/'capacity_replay')+'  capacity_replay\n').encode('ascii'))
    write_json(folder/'replay_freeze.json',dict(private_staging=True,
        provenance=provenance,vectors_sha256=digest(folder/'raw237.bin'),scenarios={name:dict(requests=len(jobs))}))


def distribution(a):
    return dict(n=len(a),p50=float(np.percentile(a,50)),p95=float(np.percentile(a,95)),
                p99=float(np.percentile(a,99)),maximum=max(a))


def calibrate(out):
    path=out/'device'
    name='mixed_buffered1'
    specs=read(path/f'{name}.json')['jobs']
    lines=[json.loads(s) for s in (path/f'{name}.jsonl').read_text(encoding='utf8').splitlines()]
    found=lines[1:]
    if len(specs)!=len(found) or any(z['id']!=j['id'] or z.get('status')!=0 for j,z in zip(specs,found)):
        raise ValueError('incomplete or rejected six-model replay')
    api=defaultdict(list); services=defaultdict(list); transitions=defaultdict(list)
    for n,(j,row) in enumerate(zip(specs,found)):
        m=j['model']
        api[m].append(row['api_end_us']-row['api_start_us'])
        services[m].append(row['end_us']-row['begin_us'])
        if n%2:
            t=found[n-1]
            pair=specs[n-1]['model'],m
            transitions[pair].append(dict(previous_to_begin_us=row['begin_us']-t['end_us'],
                                          current_all_us=row['end_us']-t['end_us']))
    stats=[]
    for (a,b),notes in transitions.items():
        stats.append(dict(predecessor=a,model=b,**distribution([x['current_all_us'] for x in notes]),
                          gap=distribution([x['previous_to_begin_us'] for x in notes])))
    p=read(OLD/'formal/profile/profile.json')
    measurement={}
    for m in MODELS:
        service=round(max(np.percentile(services[m],95),max(x['p95'] for x in stats if x['model']==m)))
        if m==16:service=max(SERVICE,service)
        cost=round(np.percentile(api[m],95))
        p['costs'][str(m)].update(api_us=cost,service_us=service-80)
        measurement[str(m)]=dict(api=distribution(api[m]),service=distribution(services[m]),
            reserved_api_us=cost,reserved_service_us=service,api_over=sum(x>cost for x in api[m]))
    profile=out/'runtime/time_joint_profile.json'
    write_json(profile,p)
    write_json(path/'cost_summary.json',dict(models=measurement,transitions=stats,runner=lines[0],
               input_range='96 historical RAW237 samples, three flights',rejected=0))
    emit(path/'transitions.csv',stats)
    examples(out,{int(m):v['reserved_service_us'] for m,v in measurement.items()})
    old_order(out)


def prepare_proof(out,full=False):
    proof=out/('runner_proof_full' if full else 'runner_proof')
    seven=(out/'runtime/seven_profile.json').exists()
    if seven:
        proof.mkdir(exist_ok=True)
        name='capacity_replay'
        if not (proof/name).exists():
            copyfile(out/'runtime'/name,proof/name)
        (proof/'SHA256SUMS.txt').write_bytes((digest(proof/name)+'  '+name+'\n').encode('ascii'))
    elif full:
        proof.mkdir(exist_ok=True)
        for name in ('capacity_replay','SHA256SUMS.txt'):
            if not (proof/name).exists():copyfile(out/'runner_proof'/name,proof/name)
    if (proof/'replay_freeze.json').exists():return
    vectors,flights=[],[]
    stages=('segment_flights','confirmation','development','formal') if seven else ('technical','development','formal')
    if seven and (out/'plans/grid_replay.json').exists():
        stages=(*stages,'quality','guarded','calibrate','equal','segment_design/development','segment_design/formal')
    for name in stages:
        for src in sorted((out/name).glob('*/result.json')):
            raw=read(src)
            edits=[j for j in raw['requests'] if j.get('time_joint_model') and j['status']=='adopted'
                   and j['inferred_model']!=j['time_joint_model']['before']]
            for j in edits if full else edits[:3]:
                vectors.append(j['raw237'])
                flights.append(dict(stage=name,run=src.parent.name,tag=j['tag'],version=raw['trial_id'],
                    model=j['inferred_model'],original=j['time_joint_model']['before'],output=j['dnn_output'],
                    **({'segment_cut':j.get('segment_cut')} if seven else {})))
    if not vectors:raise ValueError('No adopted flight edits to independently re-run')
    with (proof/'raw237.bin').open('wb') as f:
        np.asarray([len(vectors)],dtype='<u4').tofile(f)
        np.asarray(vectors,dtype='<f4').tofile(f)
    jobs=[]
    for n,item in enumerate(flights):
        for m in (item['model'],item['original']):
            t=len(jobs)*18000
            jobs.append(dict(id=len(jobs)+1,model=m,input=n,release_us=t,ready_us=t))
    write_json(proof/'identity_buffered1.json',dict(jobs=jobs,record_output=True))
    write_json(proof/'replay_freeze.json',dict(private_staging=True,flights=flights,
                                             scenarios={'identity_buffered1':dict(requests=len(jobs))}))


def audit_proof(out,full=False):
    proof=out/('runner_proof_full' if full else 'runner_proof')
    expected=read(proof/'replay_freeze.json')['flights']
    result=[json.loads(x) for x in (proof/'identity_buffered1.jsonl').read_text(encoding='utf8').splitlines()]
    rows=result[1:]
    if len(rows)!=2*len(expected):raise ValueError('Incomplete device identity proof')
    kernels={m['id']:m['kernel'] for m in result[0]['metadata']['models']}
    saved=[]
    for n,e in enumerate(expected):
        same,other=rows[2*n:2*n+2]
        if same['model']!=e['model'] or other['model']!=e['original'] or same['status'] or other['status']:
            raise ValueError('Wrong model or failed proof request')
        delta=lambda a,b:max(abs(x-y) for x,y in zip(a,b))
        equal=delta(e['output'],same['output'])
        different=delta(e['output'],other['output'])
        saved.append(dict(e,selected_kernel=kernels[e['model']],other_kernel=kernels[e['original']],
            selected_max_abs=equal,alternative_max_abs=different,actual_model_matches=equal<=1e-6,
            discriminates=equal<=1e-6 and different>1e-6))
    emit(proof/'identity_result.csv',saved)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('offline','calibrate','prepare-proof','audit-proof'))
    p.add_argument('out',type=Path)
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    if a.action=='offline':
        (a.out/'audit').mkdir(parents=True,exist_ok=True)
        (a.out/'runtime').mkdir(exist_ok=True)
        examples(a.out,None)
        old_order(a.out)
        freeze_replay(a.out)
    elif a.action=='calibrate':
        calibrate(a.out)
    elif a.action=='prepare-proof':
        prepare_proof(a.out,a.full)
    else:
        audit_proof(a.out,a.full)
