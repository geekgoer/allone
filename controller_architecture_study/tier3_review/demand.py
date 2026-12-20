"""Exploratory cost estimates with the original arrival trace, no closed-loop claims."""
import csv
import heapq
from collections import Counter, defaultdict
from pathlib import Path
import sys

from .prepare import FLEET, read
from .audit import table


def replay(jobs,additional,assign):
    # Costs are original wall time in the PS worker plus the measured model change.
    # Fixed historical ingress and egress, no drops. Only the single device is simulated.
    heap=[]
    busy=last=idx=0
    slack=[]
    while idx<len(jobs) or heap:
        if not heap:
            last=max(last,jobs[idx]['visible_ns'])
        while idx<len(jobs) and jobs[idx]['visible_ns']<=last:
            j=jobs[idx]
            heapq.heappush(heap,(j['cutoff_ns'],j['tag'],j))
            idx+=1
        due,tag,j=heapq.heappop(heap)
        cost=j['dpu_done_ns']-j['dpu_start_ns']+additional[assign[tag]]
        downstream=j['adoption_upper_ns']-j['dpu_done_ns']
        assert cost>0 and downstream>=0
        busy+=cost
        last+=cost
        slack.append(due-last-downstream)
    return busy/1.e9,min(slack)/1.e6


def equal_counts(scores):
    # Compare the same #26/#30 counts per aircraft and run. The random
    # counterfactual is its exact expectation under uniform assignment.
    aircraft=defaultdict(list)
    for (trial,_),r in scores.items():
        aircraft[trial,r['vehicle']].append(r)
    trials=defaultdict(list)
    for (trial,_),group in aircraft.items():
        fraction=sum(r['group']=='H1' for r in group)/len(group)
        for r in group:
            m,l=float(r['mse_26']),float(r['mse_30'])
            outward=r['group']=='H1'
            trials[trial].append((outward,l if outward else m,m+fraction*(l-m),m-l))
    trials['pooled']=[item for group in trials.values() for item in group]
    rows=[]
    for name,values in trials.items():
        n=len(values)
        n30=sum(x[0] for x in values)
        state=sum(x[1] for x in values)/n
        uniform=sum(x[2] for x in values)/n
        rows.append(dict(trial=name,n26=n-n30,n30=n30,state_mse=state,uniform_expected_mse=uniform,
                         reduction_pct=100*(1-state/uniform),
                         gain_H1=sum(x[3] for x in values if x[0])/n30,
                         gain_other=sum(x[3] for x in values if not x[0])/(n-n30)))
    return rows


def check(out):
    with (out/'timing.csv').open() as f:
        timing={int(r['id']):round(float(r['mixed_p50_us'])*1000) for r in csv.DictReader(f)}
    additional={i:t-timing[19] for i,t in timing.items()}
    with (out/'flight_scores.csv').open() as f:
        scores={(r['trial'],int(r['tag'])):r for r in csv.DictReader(f) if r['trial'].startswith('fleet_')}
    table(out/'equal_counts.csv',equal_counts(scores))
    results=[]
    for source in sorted({r['source'] for r in read(out/'flight_inputs.json') if r['kind']=='fleet'}):
        p=FLEET/source
        data=read(p/'result.json')
        jobs=sorted(data['requests'],key=lambda j:j['visible_ns'])
        assert all(j['inferred_model']==19 and j['status']=='adopted' for j in jobs)
        gate={tag:r for (name,tag),r in scores.items() if name==p.name}
        # Selection depends on windows and historical state only, never teacher errors.
        for policy,base,other,slip in [('all19',19,19,19),('all25',25,25,25),('all26',26,26,26),
                                        ('all30',30,30,30),('only_H1_30',25,25,30),('gate26',25,26,26),
                                        ('gate26_H1_30',25,26,30),('gate30',25,30,30)]:
            assign={j['tag']:base for j in jobs}
            for tag,r in gate.items():
                assign[tag]=slip if r['group']=='H1' else other
            mix=Counter(assign.values())
            gate_error=sum(float(row['mse_'+str(assign[tag])]) for tag,row in gate.items())/len(gate)
            busy,margin=replay(jobs,additional,assign)
            results.append(dict(trial=p.name,policy=policy,requests=len(jobs),gate_rows=len(gate),
                         n25=mix[25],n26=mix[26],n30=mix[30],gate_mse=gate_error,
                         estimated_busy_s=busy,estimated_extra_ms=sum(mix[i]*additional[i] for i in mix)/1.e6,
                         estimated_min_slack_ms=margin))
        del data,jobs
    table(out/'demand.csv',results)


if __name__=='__main__':
    check(Path(sys.argv[1]))
