"""Recompute old quotas and check elastic admission on causal historical observations."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from .elastic45 import BUDGET, EXTRAS, WIDTHS, bend_jobs
from .fleet24 import check_calendar
from .fullroute_plan import reference, write_json
from .model16_flights import bucket
from .run_fullroute import read
from .run_single_period_contrast import digest


def peak(times):
    fixed=Counter(t//180 for t in times)
    times=sorted(times)
    best=max(((bisect_right(times,t+179,i)-i,t) for i,t in enumerate(times)),default=(0,0))
    return dict(fixed=max(fixed.values(),default=0),rolling=best[0],rolling_start_ms=best[1])


def score(position, velocity, sample_ns, release_ms, layout, api_us, price):
    h=((release_ms+90)*1e6-sample_ns)/1e9
    x0=reference(layout,0)[0]
    x,y=position[:2]
    vx,vy=velocity[:2]
    ey=y-reference(layout,(x-x0)/5)[1]
    future=y+vy*h-reference(layout,(x+vx*h-x0)/5)[1]
    growth=max(0,abs(future)-abs(ey))
    return float(.75*(growth/.08)**2-price*api_us/100)


class Calendar:
    def __init__(self,jobs,core_only,service):
        self.active=[not j.get('optional') for j in jobs]
        self.release=[j['release_ms']*1000 for j in jobs]
        self.service=service
        self.count=sum(self.active)-5535
        self.ends=[]
        for i,p in enumerate(self.active):
            end=self.ends[-1] if self.ends else 0
            self.ends.append(max(end,self.release[i]+24000)+service if p else end)
        assert core_only==self.count
        assert all(e<r+30000 for e,r,p in zip(self.ends,self.release,self.active) if p)

    def admit(self,i,cursor,busy):
        if cursor>i:return 'decision_expired',0
        if self.count>=EXTRAS:return 'whole_budget',0
        if i-cursor>=128:return 'scan_limit',0
        r=self.release
        fast=[]; full_ok=True; outcome='installed'
        t=busy
        for k in range(cursor,len(r)):
            active=k==i or self.active[k]
            if active:
                t=max(t,r[k]+24000)+self.service
                if t>=r[k]+30000:
                    full_ok=False
                    if outcome=='installed' and k<cursor+128 and not (fast and k-1>=i and fast[-1]<=self.ends[k-1]):
                        outcome='calendar_rejected'
                    break
            if k<cursor+128 and outcome=='installed' and not (fast and k-1>=i and fast[-1]<=self.ends[k-1]):
                fast.append(t)
        rejoined=bool(fast and (cursor+len(fast)==len(r) or
                            cursor+len(fast)-1>=i and fast[-1]<=self.ends[cursor+len(fast)-1]))
        if outcome=='installed' and not rejoined:outcome='scan_limit'
        if outcome=='installed':
            if not full_ok:raise ValueError('bounded calendar falsely admitted')
            self.ends[cursor:cursor+len(fast)]=fast
            self.active[i]=True; self.count+=1
        if outcome=='calendar_rejected' and full_ok:raise ValueError('full calendar missed a violation')
        return outcome,len(fast)


def replay_case(raw,case,width,profile):
    old=raw['requests']; grid=bend_jobs(case,width,'C1')
    pairs={(r['vehicle'],r['release_ms']):r for r in old}
    layouts=dict(zip(case['vehicles'],case['layouts']))
    c=profile['costs']['16'];core=sum(r.get('rate_role')=='protected' for r in grid)
    cal=Calendar(grid,core,c['service_us']+80)
    groups={}; decisions=[]
    for i,r in enumerate(grid):
        if r.get('rate_role'):groups.setdefault(bucket(r['release_ms']),[]).append(i)
    source_mode='PS input observation plus matching receipt marker; exact old receipt kinematics were not logged'
    clock_uncertainty=raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0]
    for ids in groups.values():
        freeze=(grid[ids[0]]['release_ms']-55)*1_000_000
        ranked=[]
        for i in ids:
            r=grid[i]
            if r.get('rate_role')!='candidate':continue
            prev=pairs[r['vehicle'],r['release_ms']-90]
            source=pairs[r['vehicle'],r['release_ms']]
            p=source.get('rate_proposal')
            x=dict(tag=i+1,vehicle=r['vehicle'],release_ms=r['release_ms'],freeze_ns=freeze)
            decisions.append(x)
            if (not p or p['anchor']!=prev['tag'] or prev['status']!='adopted' or
                    p['visible_ns']>freeze or freeze-p['sample_ns']>36e6 or 'position' not in prev):
                x['outcome']='state_missing_or_stale';continue
            state=prev['sample_server_ns']-raw['server_origin_ns']-clock_uncertainty
            v=score(prev['position'],prev['velocity'],state,r['release_ms'],layouts[r['vehicle']],
                    c['api_us'],profile['price_per_100us'])
            x.update(gain=v,visible_ns=p['visible_ns'],position=prev['position'],velocity=prev['velocity'],
                     anchor=prev['tag'],proxy_stamp_ns=state)
            if v<=0:x['outcome']='no_request';continue
            ranked.append((-v,i,x))
        now=freeze//1000
        cursor=bisect_right(cal.ends,max(0,now))
        # If the previously reserved next task is already running, protect its completion.
        if cursor<len(grid) and cal.active[cursor] and cal.ends[cursor]-cal.service<now:
            cursor+=1
        busy=max(now,cal.ends[cursor-1] if cursor else 0)
        for _,i,x in sorted(ranked):
            x['outcome'],x['checked']=cal.admit(i,cursor,busy)
    added=[x for x in decisions if x['outcome']=='installed']
    stats=Counter(x['outcome'] for x in decisions)
    return dict(source_mode=source_mode,width_ms=width,core=core,added=len(added),
                eligible_aircraft=sorted({x['vehicle'] for x in decisions}),
                actual_request_aircraft=sorted({x['vehicle'] for x in decisions if x.get('gain',0)>0}),
                prior_decision_stats=stats,peak=peak([j['release_ms'] for j,a in zip(grid,cal.active) if
                    a and j.get('rate_role')]),decisions=decisions)


def old_run(out,prior):
    f=read(out/'development.json'); profile=read(out/'profile/profile.json')
    p=prior/'flight_boundary_r4'; formal=read(p/'formal.json')
    all_runs={}; current=[]
    for row in (r for r in formal['rows'] if r['key']=='C'):
        source=p/row['id']/'result.json'
        raw=read(source); rows=raw['requests']; c=row['case']
        q={bucket(j['release_ms']):j['rate_group']['budget'] for j in rows if 'rate_group' in j}
        candidates=[j for j in rows if j.get('optional')]
        no={a for a in c['vehicles'] if not any(q.get(bucket(j['release_ms']),0) for j in candidates if j['vehicle']==a)}
        positive=[j for j in candidates if j.get('rate_proposal',{}).get('gain',0)>0 and
                  j['rate_selection'] in ('installed','quota')]
        lost=[j for j in positive if j['rate_selection']=='quota']
        n=Counter(j['release_ms']//180 for j in positive)
        statuses=Counter(j['rate_selection'] for j in candidates)
        grid=[dict(j,optional=j.get('optional',False) and j['rate_selection'] not in ('installed','quota'))
              if j in positive else dict(j,optional=j.get('optional',False) and j['rate_selection']!='installed')
              for j in rows]
        cal=check_calendar(grid,profile,BUDGET)
        all_runs[row['id']]=dict(sha256=digest(source),no_quota=sorted(no),positive_lost=len(lost),
            origin_slots=123,without_positive=123-len(n),more_than_seven=sum(v>7 for v in n.values()),
            peak_positive=max(n.values(),default=0),statuses=statuses,adopted=sum(
                    j['status']=='adopted' for j in candidates),
            negative_adopted=sum(j['status']=='adopted' and j.get('rate_proposal',{}).get('gain',0)<0 for j in candidates),
            old_addback={k:v for k,v in cal.items() if k!='rows'})
        widths={}
        for w in WIDTHS:
            g=bend_jobs(c,w,'B');plan=check_calendar(g,profile,BUDGET)
            phases=dict(zip(c['vehicles'],c['initial_phase_ms']))
            mids=[j['release_ms'] for j in g if (j['release_ms']-phases[j['vehicle']])%180==90]
            widths[w]=dict(extra=len(mids),peaks=peak(mids),short_slack=sum(j['slack_us']<=0 for j in plan['rows']),
                           **{k:v for k,v in plan.items() if k!='rows'})
        current.append(dict(source=row['id'],widths=widths,
               forecast=[replay_case(raw,c,w,profile) for w in WIDTHS]))
    write_json(out/'offline_replay.json',dict(old=all_runs,plans=current,development_admission=f['admission']))


def device_plan(out,prior):
    dest=out/'device'
    if (dest/'replay_freeze.json').exists():return
    f=read(out/'development.json')
    row=max((r for r in f['rows'] if r['arm']=='B'),
            key=lambda r:len(bend_jobs(r['case'],r['width_ms'],'B')))
    case=row['case']; jobs=bend_jobs(case,row['width_ms'],'B')
    src=Path(f['prior'])/('dev_+1_C' if row['block']==1 else 'dev_-1_C')/'result.json'
    raw=read(src)['requests']; vectors=[]
    lanes={v:[] for v in case['vehicles']}
    for j in raw:
        if len(j.get('raw237',[]))==237:
            lanes[j['vehicle']].append((j['release_ms'],j,len(vectors)))
            vectors.append(j['raw237'])
    packed=[]
    for j in jobs:
        v=j['vehicle']; t=j['release_ms']
        lane=lanes[v]; index=bisect_right([a for a,_,_ in lane],t)-1
        if index<0:raise ValueError('no causal initial input vector')
        when,old,vector=lane[index]
        release=t*1000
        ready=release+(old['ready_ns']-old['release_ns'])//1000
        packed.append(dict(id=len(packed)+1,input=vector,model=16,priority=j['priority'],release_us=release,
                           ready_us=ready,source_tag=old['tag'],vehicle=v,source_release_ms=when,state_age_ms=t-when))
    phases=dict(zip(case['vehicles'],case['initial_phase_ms']))
    highs=peak([j['release_ms'] for j in jobs if (j['release_ms']-phases[j['vehicle']])%180==90])
    center=highs['rolling_start_ms']*1000
    start=max(0,center-240000)
    busy=[dict(j,release_us=j['release_us']-start,ready_us=j['ready_us']-start)
          for j in packed if start<=j['release_us']<center+420000]
    dest.mkdir(exist_ok=True)
    with (dest/'raw237.bin').open('wb') as s:
        np.array([len(vectors)],dtype='<u4').tofile(s)
        np.array(vectors,dtype='<f4').tofile(s)
    scenarios={}
    for name,jobs in (('whole_buffered1',packed),('peak_buffered1',busy)):
        file=dest/(name+'.json');write_json(file,dict(jobs=jobs,edf=False))
        scenarios[name]=dict(sha256=digest(file))
    for n in ('capacity_replay','SHA256SUMS.txt'):
        copyfile(prior/'device_coarse_1'/n,dest/n)
    write_json(dest/'replay_freeze.json',dict(scenarios=scenarios,private_staging=True,development=row['id'],
        source=str(src),source_hash=digest(src),vectors_sha256=digest(dest/'raw237.bin'),largest_midpoint_window=highs,
        peak_from_ms=start/1000))


def audit_device(out):
    root=out/'device'
    result={}
    p=read(root/'replay_freeze.json')
    if digest(root/'raw237.bin')!=p['vectors_sha256']:raise ValueError('raw board vectors changed')
    for n,spec in p['scenarios'].items():
        r=root/(n+'.json')
        if digest(r)!=spec['sha256']:raise ValueError('board replay changed')
        with (root/(n+'.jsonl')).open(encoding='utf-8') as f:
            metadata=json.loads(next(f))
            rows=[json.loads(l) for l in f]
        jobs=read(r)['jobs']
        if not metadata['buffered'] or [a['id'] for a in rows]!=[a['id'] for a in jobs]:
            raise ValueError('device replay order differs')
        first=[dict(job=j,observed=a) for j,a in zip(jobs,rows) if a['outcome']!='completed' or a['end_us']+6000>j['release_us']+36000]
        result[n]=dict(requests=len(rows),wait_p95_us=float(np.percentile(
            [a['begin_us']-j['ready_us'] for a,j in zip(rows,jobs)],95)),
            outcomes=Counter(r['outcome'] for r in rows),failed_proxy=len(first),first_proxy=first[:1],
            max_state_age_ms=max(j['state_age_ms'] for j in jobs),
            api_us=sum(a.get('api_end_us',0)-a.get('api_start_us',0) for a in rows))
    write_json(root/'audit.json',result)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('history','device','device-audit'))
    p.add_argument('output',type=Path)
    p.add_argument('prior',type=Path)
    a=p.parse_args()
    if a.action=='device-audit':audit_device(a.output)
    else:(old_run if a.action=='history' else device_plan)(a.output,a.prior)
