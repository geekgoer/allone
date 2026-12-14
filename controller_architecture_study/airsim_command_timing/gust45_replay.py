"""Prepare causal RAW237 device replays for a route-only and earlier release."""
from argparse import ArgumentParser
from bisect import bisect_right
from pathlib import Path
from shutil import copyfile

import numpy as np

from .elastic45_replay import audit_device
from .fullroute_plan import write_json
from .gust45 import PREVIOUS, route_jobs
from .run_fullroute import read
from .run_single_period_contrast import digest


def sweep(active,releases,i,service,busy_offset=0):
    """Independently advance through the first changed busy period."""
    t=0
    for k,(fixed,r) in enumerate(zip(active,releases)):
        if k==i:t=max(t,r+busy_offset)
        if fixed or k==i:
            t=max(t,r+24000)+service
            if t>=r+30000:return k,t
    return None


def prepare(out,source):
    root=out/'device'
    if (root/'replay_freeze.json').exists():return
    cfg=read(source/'config.json'); raw=read(source/'result.json');case=cfg['case']
    p=read(out/'profile/profile.json')['costs']['16'];service=p['service_us']+80
    grid=route_jobs(case)
    active=[not j.get('optional') for j in grid]
    releases=[j['release_ms']*1000 for j in grid]
    vectors=[];lanes={v:[] for v in case['vehicles']}
    for j in raw['requests']:
        if 'ready_ns' in j and len(j.get('raw237',[]))==237:
            lanes[j['vehicle']].append(dict(t=j['release_ms'],tag=j['tag'],source=len(vectors)))
            vectors.append(j['raw237'])
    choices=[i for i,j in enumerate(grid) if j.get('rate_role')=='candidate']
    candidates={i:sweep(active,releases,i,service) for i in choices}
    added=next(i for i in choices if candidates[i] is None)
    failed=next((i for i in choices if candidates[i] is not None and candidates[i][0]>i and active[candidates[i][0]]),None)
    border=0
    if failed is None:
        for delay in range(24100,28001,100):
            chosen=next(((i,result) for i in choices if (result:=sweep(active,releases,i,service,delay)) is not None and
                         result[0]>i and active[result[0]] and grid[result[0]]['vehicle']!=grid[i]['vehicle']),None)
            if chosen:
                failed,result=chosen
                candidates[failed]=result
                border=delay
                break
    if failed is None:raise ValueError('no first neighbor deadline in the bounded stress fixture')
    root.mkdir(exist_ok=True)
    records={}
    for experiment,i,include,delay in (('early_baseline_buffered1',added,False,0),('early_add_buffered1',added,True,0),
                                       ('blocked_baseline_buffered1',failed,False,0),('blocked_add_buffered1',failed,True,border)):
        lo=releases[i]-180000;hi=releases[i]+180000
        js=[]
        for k,j in enumerate(grid):
            r=releases[k]
            if not lo<=r<hi or not (active[k] or (k==i and include)):continue
            lane=lanes[j['vehicle']]
            h=bisect_right([x['t'] for x in lane],j['release_ms'])-1
            if h<0:raise ValueError('no causal historic input')
            x=lane[h]
            js.append(dict(id=k+1,input=x['source'],model=16,priority=j['priority'],vehicle=j['vehicle'],
                           source_tag=x['tag'],source_release_ms=x['t'],state_age_ms=j['release_ms']-x['t'],
                           release_us=r-lo,ready_us=r-lo+max(24000,delay if k==i else 0)))
        target=root/(experiment+'.json');write_json(target,dict(edf=False,jobs=js))
        records[experiment]=dict(sha256=digest(target),candidate=grid[i],included=include,synthetic_ready_delay_us=delay,
                                 expected_first_failure_tag=candidates[i][0]+1 if include and candidates[i] else None)
    with (root/'raw237.bin').open('wb') as f:
        np.array([len(vectors)],dtype='<u4').tofile(f)
        np.array(vectors,dtype='<f4').tofile(f)
    for file in ('capacity_replay','SHA256SUMS.txt'):copyfile(PREVIOUS/'device'/file,root/file)
    write_json(root/'replay_freeze.json',dict(private_staging=True,scenarios=records,source=str(source),
               source_sha256=digest(source/'result.json'),vectors_sha256=digest(root/'raw237.bin'),
               timing_scope='historical input values, controlled ready time, no flight or command adoption'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--source',type=Path)
    p.add_argument('--audit',action='store_true')
    a=p.parse_args()
    if a.audit:audit_device(a.output)
    else:prepare(a.output,a.source or a.output/'technical_0_1_1')
