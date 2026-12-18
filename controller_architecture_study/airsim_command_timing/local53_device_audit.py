"""Audit serial device completions and per-stream gaps without assuming flight behavior."""
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
import argparse
import json

import numpy as np

from .gate_rescue19_capacity import integrate, load
from .gate_risk_audit import emit
from .fullroute_plan import write_json
from .local53_device_plan import HORIZON, PREVIOUS, difficulty
from .run_fullroute import read
from .run_single_period_contrast import digest

END=HORIZON*1000
CATEGORIES=('on_time','completed_late','expired_before_service','other')
WINDOWS=(45_000,100_000,180_000)


def classify(output,due):
    if output and output['outcome']=='completed': return 'on_time' if output['end_us']<=due else 'completed_late'
    if output and output['outcome']=='expired_before_service': return 'expired_before_service'
    return 'other'


def gaps(rows,start,end,results=None):
    """Returns are clipped to the observed interval, with both edges counted."""
    selected=[r for r in rows if start<=r['release_us']<end]
    counts=Counter(r['status'] for r in selected)
    finish=[r['end_us'] for r in rows if r['status']=='on_time'] if results is None else results
    inner=sorted(t for t in finish if start<=t<end)
    edges=[start,*inner,end]
    lengths=np.diff(edges)
    worst=int(np.argmax(lengths))
    run=maximum=0; first=None
    for i,r in enumerate(selected):
        if r['status']=='on_time':
            run=0
        else:
            run+=1; maximum=max(run,maximum)
            if run==2 and first is None:first=selected[i-1]['release_us']
    return dict(planned=len(selected),**{k:counts[k] for k in CATEGORIES},
                no_result=not inner,result_events=len(inner),longest_miss_run=maximum,
                first_consecutive_release_us=first,longest_valid_result_gap_us=max(np.diff(inner),default=0),
                longest_no_result_us=int(lengths[worst]),gap_from_us=edges[worst],gap_to_us=edges[worst+1],
                first_result_us=inner[0] if inner else None,last_result_us=inner[-1] if inner else None)


def scope_ranges(i,n,labels):
    a,b,gate=difficulty(i,n,(ceil(n/9) if labels=='stagger' else 1))
    a*=1000; b*=1000; gate=round(gate*1000)
    return (('difficulty',a,b),('gate1000',gate-1_000_000,gate),('gate360',gate-360_000,gate),
            ('straight_before',0,a),('straight_after',b,END))


def peaks(rows,successful):
    rel=np.sort([j['release_us'] for j in rows])
    calls=np.array(sorted((max(0,j['api_start_us']),min(END,j['api_end_us']))
                         for j in successful if 0<j['api_end_us'] and j['api_start_us']<END),dtype=np.int64)
    if len(calls):
        assert np.all(calls[:,1]>calls[:,0]) and np.all(calls[1:,0]>=calls[:-1,1])
        total_busy=int(np.sum(calls[:,1]-calls[:,0]))
        longest_idle=int(max(calls[0,0],END-calls[-1,1],max(calls[1:,0]-calls[:-1,1],default=0)))
    else:
        total_busy=0; longest_idle=END
    data=[]
    for w in WINDOWS:
        ends=np.searchsorted(rel,rel+w)
        count=ends-np.searchsorted(rel,rel)
        at=int(np.argmax(count))
        peak_arrivals=[j for j in rows if int(rel[at])<=j['release_us']<int(rel[at])+w and j['begin_us'] is not None]
        waits=[j['begin_us']-j['ready_us'] for j in peak_arrivals]
        api_peak=0
        if len(calls):
            starts=np.minimum(END-w,np.maximum(0,np.r_[calls[:,0],calls[:,1]-w]))
            api_peak=int(np.max(integrate(calls[:,0],calls[:,1],starts+w)-integrate(calls[:,0],calls[:,1],starts)))
        data.append(dict(window_us=w,max_released=int(count[at]),most_requests_from_us=int(rel[at]),
                         estimated_service_us=int(count[at]*1271),peak_true_api_busy_us=api_peak,
                         peak_true_api_busy_pct=100*api_peak/w,
                         peak_arrivals_wait_p95_us=float(np.percentile(waits,95)) if waits else None,
                         peak_arrivals_wait_max_us=max(waits,default=None)))
    return total_busy,longest_idle,data


def demand_witness(rows):
    """A request counts only when both its readiness and deadline fit in the interval."""
    jobs=sorted(rows,key=lambda j:j['release_us'])
    release=np.array([j['release_us'] for j in jobs])
    ready=np.array([j['ready_us'] for j in jobs])
    due=np.array([j['device_due_us'] for j in jobs])
    longest_ready=int(max(ready-release))
    best=None
    for w in (*WINDOWS,1_000_000):
        grid=np.arange(0,END-w+1,1000)
        r0=np.searchsorted(release,grid)
        r1=np.searchsorted(due,grid+w,'right')
        lower=np.searchsorted(release,grid-longest_ready,'left')
        # Later releases have ready >= start by construction.
        partial=np.array([np.count_nonzero(ready[k:i]>=s) for s,k,i in zip(grid,lower,r0)])
        count=r1-r0+partial
        k=int(np.argmax(count))
        deficit=int(count[k]*1271-w)
        if best is None or deficit>best[0]:
            best=(deficit,int(grid[k]),int(w),int(count[k]))
    deficit,start,width,count=best; end=start+width
    selected=[j for j in jobs if j['ready_us']>=start and j['device_due_us']<=end]
    assert len(selected)==count
    return dict(start_us=start,end_us=end,planned=count,estimated_service_us=1271*count,estimated_deficit_us=deficit,
                earliest_ready_us=min((j['ready_us'] for j in selected),default=None),
                latest_due_us=max((j['device_due_us'] for j in selected),default=None)),selected


def load_outputs(path):
    with path.open(encoding='utf-8-sig') as f:
        first=f.readline()
        if not first:return {},{},'empty'
        try: header=json.loads(first)
        except json.JSONDecodeError: return {},{},'bad_header'
        result={}
        for line in f:
            try:
                r=json.loads(line)
                if r['id'] in result:return header,result,'duplicate_id'
                result[r['id']]=r
            except (json.JSONDecodeError,KeyError,TypeError):
                return header,result,'malformed_output'
    return header,result,''


def original_outputs(out):
    outputs={}
    info=load(out/'analysis/input_provenance.csv')
    for source in (1,2):
        trace=read(PREVIOUS/f'slot_{source:02d}'/f'rescue_{source:02d}/result.json')
        source_rows={j['tag']:j['dnn_output'] for j in trace['requests']}
        outputs.update({int(r['index']):source_rows[int(r['tag'])] for r in info if int(r['source'])==source})
    return outputs


def inspect_scenario(path,info,jobs,expected,identity):
    exists=path.is_file()
    header,output,issue=load_outputs(path) if exists else ({},{},'not_run')
    identity_match=bool(header.get('buffered') and any(m==identity for m in header.get('metadata',{}).get('models',[])))
    outputs_valid=identity_match and not issue
    if output.keys()-{j['id'] for j in jobs}:
        issue='unknown_ids'; outputs_valid=False
    rows=[]; errors=[]; stages=Counter()
    for j in jobs:
        r=output.get(j['id']) if outputs_valid else None
        invalid=r and r['outcome']=='completed' and (r.get('model')!=19 or len(r.get('output',()))!=4)
        if r and not invalid and r['outcome']=='completed':
            actual=np.array(r['output']); target=np.array(expected[j['input']])
            error=float(np.max(np.abs(actual-target)))
            errors.append(error)
            invalid=not np.isfinite(actual).all() or error>1e-6
        if r and r['outcome']=='completed' and not invalid:
            invalid=not j['ready_us']<=r['begin_us']<=r['api_start_us']<=r['api_end_us']<=r['end_us']
        status=classify(r if not invalid else None,j['device_due_us'])
        stages['missing' if r is None else 'invalid' if invalid else r['outcome']]+=1
        rows.append(dict(j,status=status,begin_us=r.get('begin_us') if r else None,
                         end_us=r.get('end_us') if r else None,api_start_us=r.get('api_start_us') if r else None,
                         api_end_us=r.get('api_end_us') if r else None,service_us=r.get('service_us') if r else None,
                         received_log=bool(r),raw_outcome=r.get('outcome') if r else None))
    n=info['n']; selector=Counter(r['status'] for r in rows)
    successful=[r for r in rows if r['status'] in ('on_time','completed_late')]
    queue=np.array([r['begin_us']-r['ready_us'] for r in successful])
    summary=dict(info,state='complete' if exists and outputs_valid and len(output)==len(jobs) else 'incomplete' if exists else 'not_run',
                 header_ok=identity_match,log_issue=issue,logged=len(output),missing=stages['missing'],
                 invalid_output=stages['invalid'],input_or_inference_rejected=stages['input_or_inference_rejected'],
                 **{k:selector[k] for k in CATEGORIES},output_error_max=max(errors,default=None),
                 original=str(path),sha256=digest(path) if exists else None)
    summary['used_api_us']=sum(r['api_end_us']-r['api_start_us'] for r in successful)
    summary['used_service_us']=sum(r['service_us'] for r in successful)
    summary['service_p50_us']=float(np.median([r['service_us'] for r in successful])) if successful else None
    summary['service_p99_us']=float(np.percentile([r['service_us'] for r in successful],99)) if successful else None
    for q in (50,95,99,100):
        summary[f'queue_p{q}_us']=float(np.percentile(queue,q)) if len(queue) else None
    summary['requested_service_est_us']=1271*len(jobs)
    summary['old_api_cap_ok']=1253*len(jobs)<=12969670
    windows=[]; streams=[]; witness=[]; interval=[]
    if not (exists and outputs_valid): return summary,rows,windows,streams,witness,interval
    groups=defaultdict(list)
    for r in rows: groups[r['vehicle']].append(r)
    for i,stream in groups.items():
        stream.sort(key=lambda r:r['release_us'])
        results=[r['end_us'] for r in stream if r['status']=='on_time']
        windows_by_label=[('common',(('whole',0,END),)),
                          ('stagger',scope_ranges(i,n,'stagger')),('overlap',scope_ranges(i,n,'overlap'))]
        for label,bounds in windows_by_label:
            for scope,a,b in bounds:
                streams.append(dict(scenario=info['scenario'],n=n,source=info['source'],arm=info['arm'],stream=i,
                                    labels=label,scope=scope,from_us=a,to_us=b,**gaps(stream,a,b,results)))
    summary['busy_in_horizon_us'],summary['max_api_idle_us'],peak_rows=peaks(rows,successful)
    summary['busy_pct']=100*summary['busy_in_horizon_us']/END
    summary['on_time_pct']=100*selector['on_time']/len(rows)
    summary['extra_planned']=sum(r['extra'] for r in rows)
    summary['extra_missed']=sum(r['extra'] and r['status']!='on_time' for r in rows)
    summary['base_missed']=sum(not r['extra'] and r['status']!='on_time' for r in rows)
    ordered=sorted((r for r in rows if r['received_log']),key=lambda r:r['begin_us'])
    if ordered:
        ready_tail=np.minimum.accumulate([r['ready_us'] for r in reversed(ordered)])[::-1]
        holes=[max(0,b['begin_us']-max(a['end_us'],int(ready))) for a,b,ready in zip(ordered,ordered[1:],ready_tail[1:])]
        summary['max_unaccounted_while_ready_us']=max(holes,default=0)
    for win in peak_rows: windows.append(dict(scenario=info['scenario'],kind='sliding',**win))
    for i in range(ceil(END/1e6)):
        slab=[r for r in rows if r['release_us']//1_000_000==i]
        misses=sum(r['status']!='on_time' for r in slab)
        interval.append(dict(scenario=info['scenario'],second=i,planned=len(slab),missed=misses,
                             miss_fraction=misses/len(slab) if slab else 0))
    troubled=[r['second'] for r in interval if r['miss_fraction']>.05 and r['second']<22]
    summary['sustained_overload']=len(troubled)>=2 and max(troubled)-min(troubled)>=2
    for label in ('stagger','overlap'):
        x=[r for r in streams if r['labels']==label and r['scope']=='difficulty']
        summary[f'{label}_difficulty_streams_missed']=sum(r['planned']>r['on_time'] for r in x)
        summary[f'{label}_difficulty_no_result']=sum(r['no_result'] for r in x)
        summary[f'{label}_difficulty_max_run']=max(r['longest_miss_run'] for r in x)
        summary[f'{label}_difficulty_max_silence_ms']=max(r['longest_no_result_us'] for r in x)/1000
    if info['arm'] in ('f53','f60','overlap','stagger'):
        w,used=demand_witness(rows)
        windows.append(dict(scenario=info['scenario'],kind='contained_demand',**w))
        if w['estimated_deficit_us']>0:
            witness.extend(dict(scenario=info['scenario'],id=j['id'],vehicle=j['vehicle'],release_us=j['release_us'],
                                ready_us=j['ready_us'],deadline_us=j['device_due_us'],status=j['status']) for j in used)
    return summary,rows,windows,streams,witness,interval


def audit(out):
    out=out.resolve(); d=out/'analysis'
    expected=original_outputs(out); manifest=load(d/'device_freeze.csv')
    totals=[]; peaks_rows=[]; per_stream=[]; witnesses=[]; seconds=[]; samples=[]; hashes=[]
    for part in ('device_main','device_boundary'):
        base=out/part; plan=read(base/'replay_freeze.json')
        assert digest(base/'raw237.bin')==plan['vectors_sha256']
        assert digest(base/'capacity_replay')==plan['binary_sha256']
        for source in plan['sources']:
            assert digest(Path(source['path']))==source['sha256']
        for name,spec in plan['scenarios'].items():
            raw=base/(name+'.json'); log=base/(name+'.jsonl')
            assert digest(raw)==spec['sha256']
            jobs=read(raw)['jobs']
            assert len(jobs)==spec['planned'] and len({j['id'] for j in jobs})==len(jobs)
            info=dict(scenario=name,stage=part,n=spec['n'],source=spec['source'],arm=spec['arm'],
                      planned=len(jobs),peak_active=spec['peak_active'],request_sha256=spec['sha256'])
            summary,rows,windows,streams,witness,interval=inspect_scenario(log,info,jobs,expected,plan['identity'])
            stderr=base/(name+'.stderr')
            hashes.extend(dict(scenario=name,file=str(p.relative_to(out)),exists=p.is_file(),
                               sha256=known if known else digest(p) if p.is_file() else None)
                          for p,known in ((raw,spec['sha256']),(log,summary['sha256']),(stderr,None)))
            totals.append(summary); peaks_rows.extend(windows); per_stream.extend(streams); witnesses.extend(witness); seconds.extend(interval)
            if spec['n']==60 and spec['source']==1:
                for item in rows:
                    samples.append(dict(scenario=name,**{key:item[key] for key in (
                        'id','vehicle','release_us','device_due_us','begin_us','end_us','status','received_log')}))
    assert [r['scenario'] for r in totals]==[r['scenario'] for r in manifest]
    for name,rows in (('capacity',totals),('critical_windows',peaks_rows),('per_stream_gaps',per_stream),
                      ('witness_jobs',witnesses),('overload_seconds',seconds),('sixty_source_one',samples),
                      ('device_raw_hashes',hashes)):
        emit(d/(name+'.csv'),rows)
    counts=Counter(r['state'] for r in totals)
    checks={}
    for n in (45,48,60):
        arms={arm:[r for r in totals if r['n']==n and r['arm']==arm] for arm in ('f106','stagger','f53','f60')}
        full_complete=lambda a: len(arms[a])==2 and all(r['state']=='complete' for r in arms[a])
        v={}
        for a in arms:
            v[a]=dict(complete=full_complete(a),
                      all_on_time=full_complete(a) and all(r['on_time']==r['planned'] for r in arms[a]),
                      sustained_overload=full_complete(a) and all(r.get('sustained_overload') for r in arms[a]))
        checks[str(n)]=v
    write_json(d/'device_checks.json',dict(states=dict(counts),planned=sum(r['planned'] for r in totals),per_size=checks))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path)
    audit(p.parse_args().out)
