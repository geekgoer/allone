"""Summarize every registered pairing with explicit missing and failure counts."""
import argparse
import ast
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from .complement_plan import OUT
from .pilot_runtime import read, write
from ..airsim_command_timing.gate_risk_audit import emit


def load(path):
    if not path.is_file(): return []
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def yes(x):
    return x=='True'


def describe(values):
    z=[float(v) for v in values if v not in (None,'')]
    return dict(n=len(z),mean=mean(z) if z else None,median=median(z) if z else None,
                positive=sum(x>0 for x in z),negative=sum(x<0 for x in z),
                min=min(z,default=None),max=max(z,default=None))


def pair_summary(rows):
    z=[r for r in rows if yes(r['usable'])]
    strict=[r for r in z if yes(r['rt_qualified'])]
    near=[r for r in strict if yes(r['matched_cost'])]
    both_checks=[r for r in near if yes(r['initial_valid_sample_qualified'])]
    return dict(attempted=len(rows),qualified=len(strict),near=len(near),
        both_clear=sum(yes(r['clean_first']) and yes(r['clean_second']) for r in rows),
        both_contact=sum(yes(r['bar_first']) and yes(r['bar_second']) for r in rows),
        first_only_contact=sum(yes(r['bar_first']) and yes(r['clean_second']) for r in rows),
        second_only_contact=sum(yes(r['clean_first']) and yes(r['bar_second']) for r in rows),
        unknown=sum(not yes(r['known']) for r in rows),
        **{k:{label:describe(r[k] for r in g) for label,g in
              (('all',z),('qualified',strict),('near',near),('near_and_first_sample',both_checks))}
           for k in ('gate2_cm','gate3_cm','min_cm','target_cm','bend_cm','pct_api','window_api_us')})


def summarize(out,audit,dest):
    dest.mkdir(parents=True,exist_ok=True)
    totals={}
    for stage in ('tech','screen','holdout','timing','rttech','dev','formal'):
        rows=load(audit/f'{stage}_trials.csv')
        if not rows:continue
        chosen=defaultdict(list)
        for r in rows: chosen[r['series']].append(r)
        plans=out/'freeze'/f'{stage}.json'
        size=len(read(plans)) if plans.is_file() else None
        totals[stage]={series:dict(planned=size,registered=len(z),known=sum(yes(x.get('known')) for x in z),
            complete=sum(yes(x.get('coverage_to_end')) for x in z),clean=sum(yes(x.get('clean')) for x in z),
            named_contacts=sum(yes(x.get('bar_contact')) for x in z),timing_ids=sum(int(x.get('ontime') or 0) for x in z),
            expected_ids=sum(int(x.get('counts') or 0) for x in z),unknown=sum(not yes(x.get('known')) for x in z))
            for series,z in chosen.items()}
    report={}
    for stage in ('screen','holdout','timing','formal'):
        pairs=load(audit/f'{stage}_paired.csv')
        if not pairs:continue
        compare=defaultdict(list)
        noise=[r for r in pairs if yes(r['repeat']) and yes(r['usable'])]
        def threshold(k):
            delta=[abs(float(r[k])) for r in noise if r[k]]
            return max(.5,float(np.percentile(delta,90))) if delta else None
        report[stage+'_noise']=dict(pairs=len(noise),position=describe(r['pos'] for r in noise),gate_cm=threshold('gate3_cm'),
                                    min_cm=threshold('min_cm'),bend_cm=threshold('bend_cm'))
        comparators=(('28','30'),('25','26'),('26','28'),('26','30')) if stage in ('screen','holdout') else (
            (('keep','extra'),('keep','mid'),('keep','large'),('large','extra'),('extra','mid')) if stage=='timing' else
            tuple((a,'route') for a in ('reverse','fixed19','fixed25','fixed26','fixed27','fixed28','fixed30','fixed_budget','uniform','period'))+
            (('period','joint'),('matched_period','joint')))
        for r in pairs:
            if stage=='formal' and r['series']!='formal':
                continue
            if yes(r['first_repeat']) or yes(r['second_repeat']):
                continue
            first=ast.literal_eval(r['first_aliases'])
            second=ast.literal_eval(r['second_aliases'])
            for a,b in comparators:
                val=dict(r,first=a,second=b)
                if b in first and a in second:
                    val=dict(r,first=a,second=b)
                    for k in ('min_cm','target_cm','gate2_cm','gate3_cm','bend_cm','window_api_us'):
                        if val[k]:val[k]=-float(val[k])
                    if val['pct_api']:
                        ratio=1+float(val['pct_api'])/100
                        val['pct_api']=100*(1/ratio-1) if ratio else None
                        val['matched_cost']=str(val['pct_api'] is not None and abs(val['pct_api'])<=3)
                    for k in ('id','clean','bar','gap'):
                        first,second=(f'{k}_first',f'{k}_second') if k!='id' else ('first_id','second_id')
                        val[first],val[second]=val[second],val[first]
                elif a not in first or b not in second:
                    continue
                prefix=f'{a}_to_{b}'
                compare[prefix+'/overall'].append(val)
                compare[prefix+f'/direction{val["direction"]}/lead{val["lead"]}'].append(val)
                compare[prefix+f'/wind{val["wind"]}'].append(val)
        report[stage]={k:pair_summary(z) for k,z in sorted(compare.items())}
        emit(dest/f'{stage}_compared.csv',[dict(r,group=k) for k,z in sorted(compare.items()) for r in z])
    vals=[r for r in load(audit/'formal_trials.csv') if r['series']=='formal']
    per=defaultdict(list)
    for r in vals:
        for arm in ast.literal_eval(r['aliases']):per[arm].append(r)
    arms=[]
    for arm,z in sorted(per.items()):
        arms.append(dict(arm=arm,start=len(z),clean=sum(yes(r.get('clean')) for r in z),
            contact=sum(yes(r.get('bar_contact')) for r in z),unknown=sum(not yes(r.get('known')) for r in z),
            cost=describe(r.get('api_us') for r in z if yes(r.get('coverage_to_end'))),
            target=describe(r.get('target_cm') for r in z if yes(r.get('clean'))),
            all_gates=describe(r.get('min_cm') for r in z if yes(r.get('clean'))),
            bend=describe(r.get('bend_cm') for r in z if yes(r.get('clean')))))
    write(dest/'summary.json',dict(totals=totals,pairs=report,formal=arms))
    print('full statistics',dest/'summary.json',totals,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--audit',type=Path)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    summarize(a.out,a.audit or a.out/'analysis/flights',a.dest or a.out/'analysis')
