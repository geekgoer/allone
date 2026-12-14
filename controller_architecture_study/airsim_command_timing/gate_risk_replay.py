"""Compare real ready queues without treating device completion as flight adoption."""
from argparse import ArgumentParser
from collections import Counter
from heapq import heappop, heappush
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from .fullroute_plan import write_json
from .run_fullroute import read
from .run_single_period_contrast import digest


ENGINE=Path('controller_architecture_study/results/central_45_route_gust_20261214_001/device/capacity_replay')


def edf_snapshot_order(rows):
    ready=sorted(rows,key=lambda r:(r['ready_us'],r['id']))
    todo=[]; out=[]; at=0; i=0
    while i<len(ready) or todo:
        if not todo:
            at=max(at,ready[i]['ready_us'])
        while i<len(ready) and ready[i]['ready_us']<=at:
            r=ready[i]; heappush(todo,(r['cutoff_us'],r['ready_us'],r['id'],r)); i+=1
        _,_,_,r=heappop(todo)
        out.append(r)
        at+=r['actual_service_us']
    return out


def configure(out,folder):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'replay_freeze.json').exists():
        return
    raw=read(folder/'result.json')
    cfg=read(folder/'config.json')
    rows=[j for j in raw['requests'] if 'raw237' in j and 'ready_ns' in j and 'dpu_start_ns' in j]
    if not rows or len(rows)>10000:
        raise ValueError('missing real 237D trace or out of range')
    def depart(j):return (j['release_ns']//1000,j['priority'])
    # Give both policies identical live samples and actual input-ready times.
    # The replay has no flight-state dynamics and does not issue commands.
    ts={r['tag']:i for i,r in enumerate(rows)}
    jobs={j['tag']:dict(id=j['tag'],release_us=j['release_ns']//1000,ready_us=j['ready_ns']//1000,
            cutoff_us=j['cutoff_ns']//1000,model=j['inferred_model'],input=ts[j['tag']],vehicle=j['vehicle'],
            priority=j['priority'],actual_service_us=j['ps_dpu_service_us'],
            actual_adopt_ns=j.get('adopt_server_ns')) for j in rows}
    ordered=[jobs[j['tag']] for j in sorted(rows,key=depart)]
    with (out/'raw237.bin').open('wb') as f:
        np.array([len(rows)],dtype='<u4').tofile(f)
        np.asarray([j['raw237'] for j in rows],dtype='<f4').tofile(f)
    write_json(out/'frozen_buffered1.json',dict(jobs=ordered))
    edf=edf_snapshot_order(ordered)
    write_json(out/'edf_buffered2.json',dict(jobs=edf))
    swapped=[]; expect_delay=6000
    time=0
    r0=None
    i=0
    while i<len(ordered):
        left=ordered[i]
        right=ordered[i+1] if i+1<len(ordered) else None
        at=max(time,left['ready_us']); a=left['actual_service_us']
        if (right and right['vehicle']!=left['vehicle'] and right['ready_us']<=at and a>=3000):
            b=right['actual_service_us']
            d0,d1=left['cutoff_us'],right['cutoff_us']
            if at+a+b+expect_delay>=d1>at+b+expect_delay and at+a+b+expect_delay<d0:
                r0=dict(left=left['id'],right=right['id'],at_us=at,adoption_advance_us=a)
                swapped=ordered[:i]+[right,left]+ordered[i+2:]
                break
        time=at+a
        i+=1
    (out/'SHA256SUMS.txt').write_text(digest(ENGINE)+'  capacity_replay\n',encoding='ascii',newline='\n')
    copyfile(ENGINE,out/'capacity_replay')
    scenarios={'frozen_buffered1':dict(order='release table',requests=len(rows)),
               'edf_buffered2':dict(order='frozen observed-ready EDF replay',requests=len(rows),
                   differing_positions=sum(a['id']!=b['id'] for a,b in zip(ordered,edf)))}
    if swapped:
        write_json(out/'swapped_buffered3.json',dict(jobs=swapped))
        scenarios['swapped_buffered3']=dict(order='one guarded adjacent exchange',requests=len(rows))
    write_json(out/'replay_freeze.json',dict(private_staging=True,source=str(folder),engine_sha256=digest(ENGINE),
        source_sha256=digest(folder/'result.json'),config_sha256=digest(folder/'config.json'),
        vectors_sha256=digest(out/'raw237.bin'),planned_switch=r0,
        scenarios={k:dict(v,sha256=digest(out/(k+'.json'))) for k,v in scenarios.items()},
        board_cost_us=cfg['joint18']['costs']))


def summarize(out):
    f=read(out/'replay_freeze.json')
    if digest(out/'raw237.bin')!=f['vectors_sha256']:
        raise ValueError('archived replay inputs changed')
    summary={}
    for name,info in f['scenarios'].items():
        path=out/(name+'.json')
        if digest(path)!=info['sha256']:
            raise ValueError('frozen ready queue changed')
        j=read(path)['jobs']
        log=out/(name+'.jsonl')
        if not log.exists():continue
        raw=[r for line in log.read_text().splitlines() if 'id' in (r:=json.loads(line))]
        if [r['id'] for r in raw]!=[q['id'] for q in j]:
            raise ValueError('unexpected execution sequence')
        q=[r['begin_us']-spec['ready_us'] for r,spec in zip(raw,j)]
        slack=[spec['cutoff_us']-6000-r['end_us'] for r,spec in zip(raw,j)]
        summary[name]=dict(requests=len(j),results=Counter(r['outcome'] for r in raw),
            api_us=sum(r.get('api_end_us',0)-r.get('api_start_us',0) for r in raw),
            wait_p95_us=float(np.quantile(q,.95)),max_wait_us=max(q),
            missed_device_plus_delivery=sum(x<=0 for x in slack),
            release_to_completion_us_max=max(r['end_us']-s['release_us'] for r,s in zip(raw,j)),
            real_flight_adoption=False)
    write_json(out/'replay_summary.json',dict(outcomes=summary,swap=f['planned_switch'],
        delivery_reserve_us=6000,semantics='True serial DPU execution, actual recorded sample-ready trace, no adoption'))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--source',type=Path)
    a=p.parse_args()
    configure(a.out,a.source) if a.source else summarize(a.out)
