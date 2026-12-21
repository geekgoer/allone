"""Paired statistics from the explicit trial and qualification ledger."""
import argparse
import csv
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean,median

import numpy as np

from .constrained_flight import OUT
from .pilot_runtime import read,write


def load(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def stats(z):
    v=[float(x) for x in z if x not in (None,'')]
    return dict(n=len(v),mean=mean(v) if v else None,median=median(v) if v else None,
        min=min(v,default=None),max=max(v,default=None),positive=sum(x>0 for x in v),negative=sum(x<0 for x in v))


def run(out,folder,dest):
    dest.mkdir(exist_ok=True,parents=True)
    a=load(folder/'flight_trials.csv')
    p=load(folder/'flight_pairs.csv')
    trial=defaultdict(list)
    for q in a:trial[q['series']].append(q)
    inventory={s:dict(planned=len(z),known=sum(q.get('known')=='True' for q in z),clean=sum(q.get('clean')=='True' for q in z),
        contact=sum(q.get('bar_contact')=='True' for q in z),timing=sum(int(q.get('ontime') or 0) for q in z),
        requests=sum(int(q.get('counts') or 0) for q in z),
        all_successor=sum(q.get('next2')=='True' for q in z),
        midpoint_verified=sum(q.get('first_extra_uses_new_state')=='True' for q in z if q['arm']=='H'),
        expected_midpoint=sum(q['arm']=='H' for q in z),
        state=Counter(q.get('record','') for q in z)) for s,z in trial.items()}
    pairs=defaultdict(list)
    for q in p:
        if q.get('known')!='True':
            continue
        pairs[q['stage'],q['first']+'_'+q['second']].append(q)
    views={}
    for (stage,arm),z in pairs.items():
        view={'all':z,'qualified':[q for q in z if q.get('wind_aligned')=='True'],
              'lat1cm':[q for q in z if q.get('lateral_1cm')=='True']}
        views[stage+'/'+arm]=dict(count=len(z),contact_change=dict(
            both_contact=sum(q['bar_first']==q['bar_second']=='True' for q in z),
            only_first=sum(q['bar_first']=='True' and q['bar_second']=='False' for q in z),
            only_second=sum(q['bar_second']=='True' and q['bar_first']=='False' for q in z),
            both_clean=sum(q['clean_first']==q['clean_second']=='True' for q in z)),
            measures={name:{k:stats(q.get(k) for q in group) for k in
                ('gate3_cm','min_cm','bend_cm','next_gate_diff_cm','window_api_us','pct_api','lat','pos')}
                for name,group in view.items()})
    refs=[]
    for q in trial.get('reference_fixed',[]):
        refs.append({k:q.get(k) for k in ('trial','block','arm','record','known','clean','bar_contact',
            'api_us','min_cm','gate3_cm','bend_cm','counts','ontime')})
    write(dest/'flight_summary.json',dict(inventory=inventory,pairs=views,reference=refs))
    print('single-aircraft outcomes',inventory,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--audit',type=Path)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    run(a.out,a.audit or a.out/'analysis',a.dest or a.out/'analysis')
