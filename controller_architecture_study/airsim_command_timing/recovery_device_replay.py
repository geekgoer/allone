"""Real-input whole-route device replay and independent ready-queue simulation."""
from argparse import ArgumentParser
from collections import Counter
from heapq import heappop, heappush
from pathlib import Path
from shutil import copyfile

import numpy as np

from .fullroute_plan import write_json
from .gate_risk_replay import ENGINE, summarize
from .recovery_slack_audit import role
from .recovery_slack_trials import OLD
from .run_fullroute import read
from .run_single_period_contrast import digest


def study(queue,policy,handoff=0):
    order=[]
    stats=Counter()
    lost=[]
    time=0
    todo=[]
    waiting=sorted(queue,key=lambda j:(j['ready_us'],j['id']))
    i=0
    fixed=sorted(queue,key=lambda j:j['id'])
    by_id={j['id']:j for j in queue}
    budget=6_000  # Report alongside the live 5 ms path, as a sensitivity case.
    for step in range(len(queue)):
        if policy=='fixed':
            j=fixed[step]
            time=max(time,j['ready_us'])
        else:
            if not todo and i<len(waiting):
                time=max(time,waiting[i]['ready_us'])
            while i<len(waiting) and waiting[i]['ready_us']<=time:
                x=waiting[i]
                key=(x['cutoff_us'],x['ready_us'],x['id'])
                if policy=='base':
                    key=(x['role']=='extra',*key)
                if policy=='slack':
                    key=(x['recovery_us'],*key)
                heappush(todo,(key,x['id']));i+=1
            _,tag=heappop(todo)
            j=by_id[tag]
        if time+j['service_us']+budget>=j['cutoff_us']:
            stats['would_deny']+=1
            lost.append(j['id'])
            continue
        stats['completed']+=1
        time+=j['service_us']+handoff
        order.append(j['id'])
    return dict(stats=stats,lost=lost,last_finish_us=time,first_miss=lost[0] if lost else None,
                selected_order=order)


def freeze(source,root):
    manifest=read(source/'gate3_freeze.json')
    observed=[]
    for r in manifest['rows']:
        p=source/r['id']
        if (p/'result.json').exists() and (p/'measurement.json').exists():
            m=read(p/'measurement.json')
            observed.append((r,p,m))
    observed.sort(key=lambda x:x[0]['arm']!='Bq')
    first=[(r,p,m) for r,p,m in observed if m.get('denied',{}).get('late_before_dpu')]
    other=[(r,p,m) for r,p,m in observed if m.get('timing') and not m.get('contact')]
    if len(first)<2:
        for row in read(OLD/'formal/gate3_freeze.json')['rows']:
            path=OLD/'formal'/row['id']
            measurement=read(path/'measurement.json')
            if measurement.get('denied',{}).get('late_before_dpu'):
                first.append((row,path,measurement))
            if len(first)==2:break
    chosen=first[:2]+other[:max(2,4-len(first[:2]))]
    if len(chosen)<4:
        eligible={x[1] for x in chosen}
        for r in manifest['rows']:
            folder=source/r['id']
            if folder not in eligible and (folder/'result.json').exists() and (folder/'measurement.json').exists():
                m=read(folder/'measurement.json')
                if m.get('timing'):
                    chosen.append((r,folder,m))
                    eligible.add(folder)
                if len(chosen)==4:break
    index=[]
    for k,(row,folder,measurement) in enumerate(chosen,1):
        path=root/f'pool{k}'
        path.mkdir(parents=True,exist_ok=True)
        if (path/'replay_freeze.json').exists():
            index.append(read(path/'replay_freeze.json')['source'])
            continue
        b=read(folder/'result.json')
        requests=b['requests']
        observations={j['tag']:j for j in requests}
        next_base={}
        successor={}
        for j in reversed(requests):
            v=j['vehicle']
            successor[j['tag']]=next_base.get(v)
            if role(row['case'],j)[0]!='extra' and not j.get('optional'):
                next_base[v]=j['release_ms']
        pool=[]
        specs=[]
        absent=Counter()
        for j in requests:
            if j['status'] in ('unused_opportunity','recovery_withdrawn'):
                continue
            if not all(x in j for x in ('raw237','ready_ns','cutoff_ns','visible_ns')):
                absent[j['status']]+=1
                continue
            identity=j['tag']
            s=successor[identity]
            previous=observations.get(j.get('sample_adopted_id'),{}).get('adopt_server_ns')
            gap=(previous-b['server_origin_ns'])//1000+250000-s*1000-55000 if previous and s is not None else -1e10
            specs.append(dict(id=identity,model=16,input=len(pool),release_us=j['release_ns']//1000,
                ready_us=j['visible_ns']//1000,cutoff_us=j['cutoff_ns']//1000,role=role(row['case'],j)[0],
                recovery_us=gap,vehicle=j['vehicle'],
                service_us=(j['dpu_done_ns']-j['dpu_start_ns'])//1000 if 'dpu_done_ns' in j else 2129))
            pool.append(j['raw237'])
        if len(pool)>10000 or not pool:
            raise ValueError('raw pool exceeds replay reader contract')
        with (path/'raw237.bin').open('wb') as out:
            np.asarray([len(pool)],dtype='<u4').tofile(out)
            np.asarray(pool,dtype='<f4').tofile(out)
        copyfile(ENGINE,path/'capacity_replay')
        h=digest(path/'capacity_replay')
        (path/'SHA256SUMS.txt').write_text(h+'  capacity_replay\n',encoding='ascii',newline='\n')
        scenarios={}
        software={}
        for name in ('fixed','edf','base','slack'):
            for gap in (0,120):
                sim=study(specs,name,gap)
                software[f'{name}/{gap}']=sim
            if name=='fixed':
                file=path/f'{name}_buffered1.json'
                write_json(file,dict(jobs=specs))
                scenarios[file.stem]=dict(requests=len(specs),sha256=digest(file))
        identity=dict(path=str(folder),stage=folder.parent.name,id=row['id'],from_current_development=folder.parent==source,
                      sha256=digest(folder/'result.json'),
                      offered=sum(j['status']!='unused_opportunity' for j in requests),missing=absent,
                      historical_denied=measurement.get('denied',{}))
        write_json(path/'replay_freeze.json',dict(source=identity,private_staging=True,engine_sha256=h,
            vectors_sha256=digest(path/'raw237.bin'),planned_switch=None,scenarios=scenarios))
        write_json(path/'constant_trace_sensitivity.json',software)
        index.append(identity)
    write_json(root/'replay_sources.json',index)


def audit(root):
    report=[]
    for path in sorted(root.glob('pool*')):
        summarize(path)
        s=read(path/'replay_summary.json')
        report.append(dict(source=read(path/'replay_freeze.json')['source'],board=s['outcomes']))
    write_json(root/'replay_summary.json',report)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('freeze','audit'))
    p.add_argument('root',type=Path)
    p.add_argument('--source',type=Path)
    a=p.parse_args()
    freeze(a.source,a.root) if a.mode=='freeze' else audit(a.root)
