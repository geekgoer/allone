"""Bounded per-aircraft fixed search for the seven-model AirSim campaign."""
import argparse
import csv
import itertools
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter
from typing import NamedTuple

import numpy as np

from .base19_trials import BUDGET_US, FIXED, compact, layout, tagged
from .fullroute_plan import reference, write_json
from .gate_risk_audit import emit
from .hetero_history import CURRENT, PREVIOUS
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_study import table


class Fixed(NamedTuple):
    model: int
    period: int
    phase: int


def configured(case, assignment):
    q=dict(case,initial_phase_ms=[f.phase for f in assignment])
    return q,[tagged(j) for j in table(q,[(f.period,f.model) for f in assignment])]


class Search:
    def __init__(self, case, profile, errors, budget=BUDGET_US):
        self.case=case
        self.costs={str(m):profile['costs'][str(m)] for m in profile['allowed_models']}
        self.errors=errors
        self.budget=budget
        self.n=len(case['vehicles'])
        self.horizon=case['duration_ms']
        self.arrivals={}
        self.cache={}
        self.journal=[]
        self.curve={}
        self.risk=[]
        for lane,windows in zip(case['layouts'],case['bends']):
            times=[x for a,b in windows for x in np.linspace(a,b,9)]
            turn=max((abs(reference(lane,t,2)[1]) for t in times),default=0.)
            self.risk.append((np.clip(turn/3.,.4,2.),sum(b-a for a,b in windows)/(self.horizon/1000)))
        self.target=sum(len(self.releases(f))*self.costs['19']['api_us'] for f in self.uniform(19,113))

    def uniform(self, model, period):
        return tuple(Fixed(model,period,i*period//self.n) for i in range(self.n))

    def releases(self, f):
        key=f.period,f.phase
        if key not in self.arrivals:
            self.arrivals[key]=np.arange(f.phase,self.horizon,f.period,dtype=np.int64)
        return self.arrivals[key]

    def evaluate(self, assignment, stage, move):
        if assignment in self.cache:
            return self.cache[assignment]
        costs=self.costs
        api=sum(len(self.releases(f))*costs[str(f.model)]['api_us'] for f in assignment)
        service=[costs[str(f.model)]['service_us']+80 for f in assignment]
        reason='over_api' if api>self.budget else 'hold' if any(f.period+55>250 for f in assignment) else ''
        slack=None
        if not reason:
            release=np.concatenate([self.releases(f) for f in assignment])
            duration=np.repeat(service,[len(self.releases(f)) for f in assignment])
            # Stable sort retains the aircraft order for coincident releases.
            order=np.argsort(release,kind='stable')
            release=release[order]*1000
            duration=duration[order]
            total=np.cumsum(duration)
            finish=total+np.maximum.accumulate(release+24000-total+duration)
            slack=int(np.min(release+30000-finish))
            if slack<=0:
                reason='ordered_deadline'
        near=abs(api/self.target-1)<=.03
        proxy=[]
        if not reason:
            for (curvature,turn), f in zip(self.risk,assignment):
                ordinary,outward=self.errors[f.model]
                # Dimensionless ranking of development candidates. No collision
                # or closed-loop benefit is inferred from this proxy.
                value=(.25*(1-turn)*ordinary/self.errors[19][0]
                       +turn*curvature*outward/self.errors[19][1]
                       +curvature*(f.period/113)**2)
                proxy.append(value)
            tail=sorted(proxy,reverse=True)[:max(1,self.n//5)]
            score=(not near,float(np.mean(tail)),float(np.mean(proxy)),abs(api-self.target),-slack)
            self.curve[stage]=min(score,self.curve.get(stage,score))
        else:
            score=(2,float('inf'),float('inf'),abs(api-self.target),0)
        self.cache[assignment]=score
        self.journal.append(dict(stage=stage,move=move,api_us=api,slack_us=slack,
            near_target=near,reason=reason or 'feasible',proxy_tail=score[1] if proxy else None,
            proxy_mean=score[2] if proxy else None,configuration=[tuple(f) for f in assignment]))
        return score

    @staticmethod
    def replace(a,i,j):
        return a[:i]+(j,)+a[i+1:]

    def seeds(self):
        a=self.uniform(19,113)
        order=sorted(range(self.n), key=lambda i:self.risk[i],reverse=True)
        rng=Random(1705)
        random_order=list(order)
        rng.shuffle(random_order)
        yield 'uniform',a
        for name,hi,lo,indices in (
                ('course_period',(19,108),(19,121),order),
                ('recovery_mix',(20,141),(19,116),order),
                ('random_mix',(16,172),(19,112),random_order)):
            b=a
            for rank,i in enumerate(indices):
                m,t=hi if rank<len(indices)//2 else lo
                candidate=self.replace(b,i,Fixed(m,t,min(b[i].phase,t-1)))
                cost=self.evaluate(candidate,'seed:'+name,f'plane:{i}')
                if not cost[0]:
                    b=candidate
            yield name,b

    def improve(self, a, stage, rounds, allowed=None):
        num=len(a)
        for step in range(rounds):
            for i in sorted(range(num),key=lambda x:self.risk[x],reverse=not step%2):
                f=a[i]
                proposals=set(allowed[i]) if allowed else {
                    Fixed(f.model,f.period-3,min(f.phase,f.period-4)),
                    Fixed(f.model,f.period+3,f.phase),
                    Fixed(f.model,f.period,max(0,f.phase-2)),
                    Fixed(f.model,f.period,min(f.period-1,f.phase+2))}
                if allowed is None:
                    for m,c in sorted(self.costs.items()):
                        m=int(m)
                        cost=c['api_us']/self.costs[str(f.model)]['api_us']
                        t=round(f.period*cost)
                        if m!=f.model and 100<=t<=195:
                            proposals.add(Fixed(m,t,min(f.phase,t-1)))
                for b in sorted(proposals):
                    if not 100<=b.period<=195:
                        continue
                    other=self.replace(a,i,b)
                    if self.evaluate(other,stage,f'round {step+1}: plane {i}')<self.evaluate(a,stage,'origin'):
                        a=other
            if allowed is not None:
                continue
            rank=sorted(range(num),key=lambda i:self.risk[i])
            for i,j in zip(rank[:num//2],reversed(rank)):
                x,y=a[i],a[j]
                s=self.replace(self.replace(a,i,Fixed(y.model,y.period,min(x.phase,y.period-1))),
                               j,Fixed(x.model,x.period,min(y.phase,x.period-1)))
                if self.evaluate(s,stage,f'round {step+1}: exchange {i}/{j}')<self.evaluate(a,stage,'origin'):
                    a=s
        return a


def read_errors():
    path=PREVIOUS.parent/'central_45_seven_segment_20261216_001/offline/state_error.csv'
    with path.open(encoding='utf-8-sig',newline='') as source:
        rows={(s['group'],int(s['model'])):float(s['mean']) for s in csv.DictReader(source)
              if s['environment']=='all' and s['scale']=='1.0' and s['group'] in ('tracking','multi_out')}
    return {m:(rows['tracking',m],rows['multi_out',m]) for group,m in rows if group=='tracking'}


def screen(case,profile,errors,log):
    test=Search(case,profile,errors)
    base=test.uniform(19,113)
    baselines={a:test.uniform(m,p) for a,(m,p) in FIXED.items()}
    for a,v in baselines.items():
        test.evaluate(v,a,'fixed reference')
    starts=list(test.seeds())
    winners=[(name,test.improve(a,name,2)) for name,a in starts]
    extended=[(name,test.improve(a,name+'-extended',2)) for name,a in winners]
    candidates={**baselines}
    for label,entries in (('search',winners),('extended',extended)):
        feasible=[a for _,a in entries if not test.cache[a][0]]
        if feasible:
            candidates[label]=min(feasible,key=test.cache.get)
    mixed=[a for _,a in (*winners,*extended) if len({(x.model,x.period) for x in a})>1 and not test.cache[a][0]]
    if mixed:
        candidates['Mix']=min(mixed,key=test.cache.get)
    for name,a in candidates.items():
        status=compact(configured(case,a)[1],profile)
        actual=test.cache[a]
        assert status['reserved_us']==next(r['api_us'] for r in test.journal if r['configuration']==list(a))
        assert status['feasible']==(actual[0]!=2),(name,status,actual)
        if status['feasible']:
            assert status['min_slack_us']==-actual[-1],(name,status,actual)
    # Reuse source evidence and the declared search objective for exact small checks.
    small=dict(case,duration_ms=1600, vehicles=case['vehicles'][:5],
               layouts=case['layouts'][:5],bends=case['bends'][:5],gate_times=case['gate_times'][:5])
    oracle=Search(small,profile,errors)
    nominal=oracle.uniform(19,113)
    reduced=[(f,Fixed(19,119,f.phase),Fixed(20,150,f.phase),Fixed(16,177,f.phase)) for f in nominal]
    exact=min((oracle.evaluate(a,'exhaustive','product'),a) for a in itertools.product(*reduced))
    approx=oracle.improve(nominal,'five_aircraft_search',2,reduced)
    same=oracle.cache[approx][0]==exact[0][0]
    assert oracle.cache[approx]>=exact[0]
    emit(log.with_name(log.stem+'_candidates.csv'),test.journal)
    return dict(target_quote_us=test.target, configured={k:list(v) for k,v in candidates.items()},
                scores={k:test.cache[v] for k,v in candidates.items()}, searched=len(test.cache),
                status_counts=dict(Counter(r['reason'] for r in test.journal)),
                best_by_stage=test.curve,start_count=len(starts),ranked_against_uniform=test.cache[base],
                small_oracle=dict(n=5,count=len(oracle.cache),same_budget_band=same,
                                  exact=exact[0],heuristic=oracle.cache[approx],
                                  exact_assignment=exact[1],heuristic_assignment=approx,
                                  proxy_tail_gap=oracle.cache[approx][1]-exact[0][1]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=CURRENT/'offline')
    args=p.parse_args()
    dst=args.output
    dst.mkdir(parents=True,exist_ok=True)
    profile=PREVIOUS/'runtime/seven_profile.json'
    quote=read(profile)
    errors=read_errors()
    assert set(quote['allowed_models'])==set(errors)
    results=[]
    for i,direction in enumerate((1,-1),1):
        started=perf_counter()
        c=layout(4.40,direction,1701,2,permute=True)
        f=dst/f'fixed_search_{i}.json'
        v=screen(c,quote,errors,f)
        write_json(f,dict(case=c,profile_sha256=digest(profile),elapsed_s=perf_counter()-started,**v))
        results.append((f.name,v['searched'],v['status_counts'],v['small_oracle']['proxy_tail_gap']))
    print(results)


if __name__=='__main__':
    main()
