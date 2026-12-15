"""Real-DPU replay of frozen Gate 3 schedules and two recorded RAW237 pools."""
from argparse import ArgumentParser
from bisect import bisect_left
from pathlib import Path
from shutil import copyfile

import numpy as np

from .block_reallocation import PREVIOUS, assign_shape, fleet_case, grid, logical_table, locked_jobs, windows
from .fullroute_plan import write_json
from .gate_risk_replay import ENGINE, summarize
from .run_fullroute import read
from .run_single_period_contrast import digest


def configure(root):
    combined=root/'capacity'/'device_replay'
    screen=read(root/'capacity/capacity_screen.json')
    natural=screen['naturally_limited']
    target=natural[0] if natural else dict(shape='single',cohorts=2,phase='standard')
    spec=(('old',dict(shape=target['shape'],cohorts=3,phase='standard')),
          ('full',target),('protected',target))
    sources=[PREVIOUS/'formal'/s for s in ('1_gust_B','3_calm_B')]
    for pool,source in enumerate(sources,1):
        out=combined/f'pool{pool}'
        out.mkdir(parents=True,exist_ok=True)
        if (out/'replay_freeze.json').exists():
            continue
        inputs=[]; scenarios={}
        p=read(source/'result.json')
        lanes={}
        for j in p['requests']:
            if 'raw237' in j and 'ready_ns' in j and 'cutoff_ns' in j:
                copy=dict(j,idx=len(inputs))
                inputs.append(j['raw237'])
                lanes.setdefault(j['vehicle'],[]).append(copy)
        if not 0<len(inputs)<=10000:
            raise ValueError('raw input pool must fit the existing binary header contract')
        for name,variant in spec:
            c=assign_shape(fleet_case(variant['shape'],4.39,1,151,variant['cohorts']),variant['phase'])
            plan=logical_table(c)
            if name=='protected':
                plan=locked_jobs(plan,windows(c,plan))
            jobs=[]
            for j in plan:
                if j.get('optional'):
                    continue
                t=j['release_ms']
                source_lane=lanes[j['vehicle']]
                n=bisect_left(source_lane,t,key=lambda a:a['release_ms'])
                near=min(source_lane[max(0,n-1):n+1],key=lambda a:abs(a['release_ms']-t))
                release=t*1000
                ready=release+(near['ready_ns']-near['release_ns'])//1000
                deadline=release+(near['cutoff_ns']-near['release_ns'])//1000
                jobs.append(dict(id=len(jobs)+1,model=16,input=near['idx'],release_us=release,
                    ready_us=ready,cutoff_us=deadline,vehicle=j['vehicle'],source_tag=near['tag'],
                    source_release_ms=near['release_ms'],source_lane_gust=pool==1))
            key=f'{name}_{pool}_buffered{pool}'
            file=out/(key+'.json')
            write_json(file,dict(jobs=jobs))
            scenarios[key]=dict(requests=len(jobs),sha256=digest(file),**variant)
        provenance=[dict(path=str(source),result_sha256=digest(source/'result.json'))]
        with (out/'raw237.bin').open('wb') as f:
            np.asarray([len(inputs)],dtype='<u4').tofile(f)
            np.asarray(inputs,dtype='<f4').tofile(f)
        copyfile(ENGINE,out/'capacity_replay')
        h=digest(out/'capacity_replay')
        (out/'SHA256SUMS.txt').write_text(h+'  capacity_replay\n',encoding='ascii',newline='\n')
        write_json(out/'replay_freeze.json',dict(private_staging=True,engine_sha256=h,sources=provenance,
            scenarios=scenarios,vectors_sha256=digest(out/'raw237.bin'),planned_switch=None,
            semantics='Recorded model-16 features and measured per-input offsets; nearest same-aircraft data remapped to candidate release. No new simulated states.'))


def audit(combined,output=None):
    outcomes={}
    expected=set()
    for pool in (1,2):
        folder=combined/f'pool{pool}'
        expected.update(read(folder/'replay_freeze.json')['scenarios'])
        summarize(folder)
        outcomes.update(read(folder/'replay_summary.json')['outcomes'])
    write_json(output or combined/'replay_summary.json',dict(outcomes=outcomes,delivery_reserve_us=6000,
        missing=sorted(expected-outcomes.keys()),
        semantics='Two independent recorded input pools replayed on serial DPU without new flight adoption'))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=('freeze','audit'))
    p.add_argument('folder',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.action=='freeze':
        configure(a.folder)
    else:
        audit(a.folder,a.output)
