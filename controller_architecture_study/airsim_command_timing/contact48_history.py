"""Recheck older collision and pressure evidence without spending new flights."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

from .contact48_dispatch import reserved
from .contact48_plan import OUT, fleet
from .gate_risk_audit import emit
from .local53_device_audit import classify


def table(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def run(out,dest=None):
    out=out.resolve()
    dest=dest or out/'audit_old'
    dest.mkdir(parents=True,exist_ok=True)
    old=fleet.ROOT
    raw_index=[]
    old_subset=out.parent/'central_constrained_switch_20261221_001/replay_revised/opportunities.csv'
    indexed={}
    for x in table(old_subset):
        if x['note']=='evaluated' and x['source'].startswith('48'):
            indexed.setdefault((x['source'],x['trial']),[]).append(x)
    mids=[]
    for (source,name),window in indexed.items():
        fleet_stage='formal' if source.endswith('正式') else 'development'
        p=old/'fleet48'/fleet_stage/name
        r=fleet.read(p/'result.json')
        c=fleet.read(p/'config.json')['jobs']
        by={(j['vehicle'],j['release_ms']):j for j in r['requests'] if j['study_role']=='inserted'}
        for q in window:
            j=by.get((q['vehicle'],int(q['release_us'])//1000+53))
            if j:
                known=reserved(c[j['tag']-1],j,int(q['at_us'])*1000)
                mids.append(dict(source=source,trial=name,tag=q['tag'],vehicle=q['vehicle'],at_us=q['at_us'],
                    midpoint=j['tag'],edge=c[j['tag']-1].get('feedback_edge'),committed=known,
                    adopted_in_time=j.get('adopt_server_ns') is not None and
                        j.get('adoption_upper_ns',10**30)<=j['cutoff_ns'],
                    commit_ns=j.get('fleet48_feedback',{}).get('commit_ns'),received_ns=j.get('receipt_ns')))
    emit(dest/'old_midpoint_commitments.csv',mids)
    for q in table(old/'analysis/formal/formal_trials.csv'):
        p=old/'fleet48/formal'/q['id']
        for n in ('config','result','adoption_wire','contact','tracks','wind','gates','start_clock'):
            file=p/(n+'.json')
            raw_index.append(dict(path=str(file),sha256=fleet.digest(file),bytes=file.stat().st_size))
    base=out.parent/'central_local53_overload_20261218_001'
    capacity=table(base/'analysis/capacity.csv')
    pressure=[]
    for p in sorted((base/'device_boundary').glob('n48_f60_buffered*.jsonl')):
        with p.open(encoding='utf-8') as f:
            head=json.loads(next(f)); items=[json.loads(l) for l in f]
        if all(x.get('model')==19 for x in items if 'model' in x):
            by_id={j['id']:j for j in items}
            frozen=fleet.read(p.with_suffix('.json'))['jobs']
            counts=Counter(classify(by_id.get(j['id']),j['device_due_us']) for j in frozen)
            times=[q['service_us'] for q in items if q.get('service_us',0)>0]
            med=median(times)
            pressure.append(dict(path=str(p),sha256=fleet.digest(p),records=len(items),raw_meta=head,
                status_count=dict(sorted(counts.items())),
                median_service_us=med,load_48_f60=48*med/60000,load_48_f53=48*med/53000))
    # 60-lane context only: retain timing witnesses without re-flying or
    # counting them in the new 48-lane denominator.
    raw60=out.parent/'central_60_continuity_20261219_001/formal'
    stress={}
    for p in [raw60/'slot_02/formal_02_LD/result.json',raw60/'slot_06/formal_06_LO/result.json',
              raw60/'slot_11/formal_11_LP/result.json']:
        if not p.exists():continue
        r=fleet.read(p)
        qs=r['requests']; ds=sorted((j for j in qs if 'dpu_start_ns' in j),key=lambda j:j['dpu_start_ns'])
        def brief(j):
            return {k:j.get(k) for k in ('vehicle','tag','release_ns','visible_ns','dpu_start_ns','dpu_done_ns',
                                       'cutoff_ns','status','adopt_server_ns','receipt_ns','ready_count','edf_first_tag')}
        first_late=next((j for j in qs if j['status'] not in ('adopted','fleet48_not_committed')),None)
        first_crowded=next((j for j in ds if j.get('ready_count',0)>=3),None)
        most_idle=max((dict(previous=a['tag'],current=brief(b),
            idle_ns=b['dpu_start_ns']-max(a['dpu_done_ns'],b.get('visible_ns',b['dpu_start_ns'])))
            for a,b in zip(ds,ds[1:])),key=lambda x:x['idle_ns'],default=None)
        stress[p.parent.name]=dict(path=str(p),sha256=fleet.digest(p),first_late=brief(first_late) if first_late else None,
            first_crowded=brief(first_crowded) if first_crowded else None,largest_selected_ready_idle=most_idle)
    emit(dest/'original_flight_hashes.csv',raw_index)
    emit(dest/'capacity_48_60.csv',[x for x in capacity if x.get('n') in ('48','60')])
    fleet.write_json(dest/'capacity_and_midpoints.json',dict(
        older_screened=sum(len(v) for v in indexed.values()),midpoints_found=len(mids),
        already_committed=sum(x['committed'] for x in mids),adopted_in_time=sum(x['adopted_in_time'] for x in mids),
        committed_adopted_in_time=sum(x['committed'] and x['adopted_in_time'] for x in mids),
        boundary_examples=[x for x in mids if x['trial']=='formal_24_C' and x['tag']=='2763'],
        capacity=pressure,stress=stress))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    run(a.out,a.dest)
