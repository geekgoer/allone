"""Freeze model-16 full-route capacity loads and audit buffered board replays."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile
from statistics import median

import numpy as np

from .capacity_study import union
from .fullroute_plan import write_json
from .run_fullroute import read
from .run_single_period_contrast import digest


HORIZON=22_140_000
COARSE=(24,32,40,48)
SOURCES=(
    ('central_24_admission_20261211_001/link/base_24',
     'central_large_pool_equal_cost_20261211_001/fleet12_technical_supplement/formal_12_06_A'),
    ('central_24_admission_20261211_001/link_verified/online_24',
     'central_large_pool_equal_cost_20261211_001/fleet12_technical_supplement/formal_12_04_A'),
)


def load_source(root,index):
    vectors=[]; lanes=[]; provenance=[]
    for direction,s in enumerate(SOURCES[index]):
        path=root/s/'result.json'
        result=read(path); cfg=read(path.with_name('config.json'))
        request=result['requests']; origin=result['server_origin_ns']
        provenance.append(dict(path=str(path),sha256=digest(path),case_sha256=digest(path.with_name('config.json')),
                               duration_ms=cfg['case']['duration_ms'],direction='mirror' if direction else 'original'))
        for v,bends in zip(cfg['case']['vehicles'][:12],cfg['case']['bends'][:12]):
            rows=[r for r in request if r['vehicle']==v and r['status']=='adopted' and len(r.get('raw237',()))==237]
            if not rows or rows[-1]['release_ms']<21800 or rows[0]['release_ms']>=180:
                raise ValueError(f'{s} lacks a full usable lane for {v}')
            anchor=(rows[0]['sample_server_ns']-origin)//1000
            lane=[]
            for r in rows:
                sampled=(r['sample_server_ns']-origin)//1000
                if lane and sampled-anchor<=lane[-1]['time_us']:raise ValueError('non-increasing source samples')
                lane.append(dict(time_us=sampled-anchor,input=len(vectors),source_tag=r['tag'],
                                 source_vehicle=v,source_direction=direction,source_sample_us=sampled,
                                 sample_after_release_us=max(0,sampled-r['release_ns']//1000),
                                 input_delay_us=(r['ready_ns']-r['release_ns'])//1000,
                                 bend=any(a<=r['position'][0]/5<b for a,b in bends)))
                vectors.append(r['raw237'])
            lanes.append((list(x['time_us'] for x in lane),lane))
    return vectors,lanes,provenance


def freeze(out,root,sizes,indices,stage):
    # Freeze separate directories for each board launch, including every source hash.
    for index in indices:
        path=out/f'device_{stage}_{index+1}'
        if (path/'replay_freeze.json').exists():continue
        path.mkdir(parents=True,exist_ok=True)
        raw,lanes,source=load_source(root,index)
        with (path/'raw237.bin').open('wb') as f:
            np.array([len(raw)],dtype='<u4').tofile(f)
            np.asarray(raw,dtype='<f4').tofile(f)
        cases={}
        for n in sizes:
            for p,phase in ((180,180),(90,90),(90,180)):
                jobs=[]
                for i in range(n):
                    # Interleave original and mirrored source lanes, rotate the lane
                    # assignment with the second independent source set.
                    times,lane=lanes[(i%2)*12+(i//2+index*3)%12]
                    offset=1000*(phase*i//n)
                    for t in range(offset,HORIZON,p*1000):
                        source_t=t-offset
                        r=lane[bisect_right(times,source_t)-1]
                        jobs.append(dict(r,model=16,vehicle=i+1,priority=i,release_us=t,
                                         ready_us=t+r['input_delay_us'],state_age_us=source_t-r['time_us']))
                jobs.sort(key=lambda j:(j['release_us'],j['priority']))
                for i,j in enumerate(jobs,1):j['id']=i
                name=f'n{n}_t{p}_phase{phase}_buffered1'
                file=path/(name+'.json')
                write_json(file,dict(jobs=jobs,edf=False))
                cases[name]=dict(n=n,period_ms=p,phase_ms=phase,sha256=digest(file),count=len(jobs))
        options=dict(private_staging=True)
        previous=out/'device_coarse_1/board_path.txt'
        if stage!='coarse' and previous.is_file():
            options['reuse_board_binary']=previous.read_text(encoding='ascii').strip()
        write_json(path/'replay_freeze.json',dict(scenarios=cases,sources=source,source_vectors=len(raw),
                   vectors_sha256=digest(path/'raw237.bin'),horizon_us=HORIZON,**options))


def audit(out):
    summary={}
    for folder in sorted(out.glob('device_*')):
        manifest=folder/'replay_freeze.json'
        if not manifest.exists():continue
        design=read(manifest)
        if digest(folder/'raw237.bin')!=design['vectors_sha256']:raise ValueError('modified RAW237')
        report={}
        for k,x in design['scenarios'].items():
            q=folder/(k+'.json')
            if digest(q)!=x['sha256']:raise ValueError('modified request sequence '+k)
            f=q.with_suffix('.jsonl')
            if not f.exists():continue
            with f.open(encoding='utf-8') as stream:
                raw=[json.loads(line) for line in stream]
            if not raw[0].get('buffered'):raise ValueError('device output not buffered')
            rows=raw[1:]; jobs=read(q)['jobs']
            if [r['id'] for r in rows]!=[r['id'] for r in jobs]:raise ValueError('fixed dispatch order changed '+k)
            calls=[(r['api_start_us'],r['api_end_us']) for r in rows if 'api_start_us' in r]
            samples=[a for a,b in calls]
            waits=[]; blocked=0; hold={}; misses=Counter(); bins=Counter(); api=[]
            first=None; idle_wake=0; busy_gaps=[]
            for i,(j,r) in enumerate(zip(jobs,rows)):
                release=j['release_us']; ready=j['ready_us']
                begin=r['begin_us']; end=r['end_us']; vehicle=j['vehicle']
                ready_index=bisect_right(samples,ready)-1
                busy=ready_index>=0 and ready<calls[ready_index][1] and begin>ready
                blocked+=busy
                waits.append(begin-ready)
                if i:
                    previous=rows[i-1]['end_us']
                    idle_wake=max(idle_wake,begin-max(previous,ready))
                    if ready<=previous and rows[i-1]['outcome']=='completed':busy_gaps.append(begin-previous)
                command_due=min(release+55_000,release+j['sample_after_release_us']+36_000,
                                hold.get(vehicle,10**12)+250_000)
                complete=r['outcome']=='completed'
                failure=not complete or end>release+55_000
                if failure:
                    bins[release//1_000_000]+=1
                    misses['busy_at_ready']+=busy
                    if first is None:first=dict(j,actual=r)
                misses['device']+=failure
                misses['reserved_6ms']+=not complete or end+6000>release+55_000
                misses['fresh_and_hold_proxy']+=not complete or end+6000>command_due
                if complete and end+6000<=command_due:hold[vehicle]=end+6000
                if complete:api.append(r['api_end_us']-r['api_start_us'])
            witness=None; short=None
            if api:
                best=0.; ready_jobs=sorted(jobs,key=lambda j:j['ready_us'])
                rt=[j['ready_us'] for j in ready_jobs]
                unit=min(api)
                for width in (1_000_000,6_000_000,12_000_000,20_000_000):
                    for start in range(0,HORIZON-width,200_000):
                        end=start+width
                        inside=sum(j['release_us']+55_000<=end for j in
                                   ready_jobs[bisect_right(rt,start-1):bisect_right(rt,end)])
                        needed=inside*unit
                        row=dict(start_us=start,end_us=end,requests=inside,required_us=needed,service_us=unit)
                        if width==1_000_000 and (short is None or needed>short['required_us']):short=row
                        if needed/width>best:best=needed/width;witness=row
            report[k]=dict(**x,misses=misses,misses_by_second=bins,first_failed=first,blocked=blocked,
                           api_busy=union(calls,0,HORIZON)/HORIZON,api_median_us=median(api) if api else None,
                           wait_p95_us=float(np.percentile(waits,95)),state_age_p95_us=float(np.percentile([j['state_age_us'] for j in jobs],95)),
                           state_age_max_us=max(j['state_age_us'] for j in jobs),max_unexplained_idle_us=idle_wake,
                           outcomes=Counter(r['outcome'] for r in rows),witness_1s=short,witness=witness,
                           busy_gap_median_us=median(busy_gaps) if busy_gaps else None,tail_end_us=rows[-1]['end_us'])
        summary[folder.name]=report
    write_json(out/'capacity_audit.json',summary)
    return summary


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','audit'));p.add_argument('out',type=Path)
    p.add_argument('--sizes',type=int,nargs='+',default=COARSE)
    p.add_argument('--source',type=int,nargs='+',choices=(1,2),default=(1,))
    p.add_argument('--stage',default='coarse')
    a=p.parse_args()
    if a.action=='freeze':freeze(a.out,a.out.parent,a.sizes,[i-1 for i in a.source],a.stage)
    else:audit(a.out)


if __name__=='__main__':main()
