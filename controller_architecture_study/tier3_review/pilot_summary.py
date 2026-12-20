"""Summarize crossover effects at the level of the independent initial-state block."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .pilot_runtime import OUT
from ..airsim_command_timing.gate_risk_audit import emit


def load(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def numbers(rows,field):return [float(r[field]) for r in rows if r.get(field)]


def summarize(source):
    for stage in ('technical','model','timing'):
        f=source/f'{stage}_pairs.csv' if stage!='technical' else source/'technical/technical_pairs.csv'
        if not f.is_file():continue
        rows=load(f); g=defaultdict(list); result=[]
        for r in rows:g[r['block'],r['reference'],r['candidate']].append(r)
        for (block,a,b),z in g.items():
            known=[r for r in z if r['known']=='True']; paired=[r for r in known if r.get('strict')=='True'];
            adopt=[r for r in paired if r.get('actions_and_successors_valid')=='True']
            continuous=[r for r in known if r['reference_clean']==r['candidate_clean']=='True']
            contact=lambda lane:sum(r[f'{lane}_contact']=='True' for r in known)
            row=dict(block=block,reference=a,candidate=b,planned=len(z),known=len(known),qualified=len(paired),
                     valid_actions=len(adopt),clean_pair=len(continuous),a_contact=contact('reference'),b_contact=contact('candidate'),
                     A_only_contact=sum(r['reference_contact']=='True' and r['candidate_clean']=='True' for r in known),
                     B_only_contact=sum(r['candidate_contact']=='True' and r['reference_clean']=='True' for r in known))
            for subset,rs in [('all',known),('both_clean',continuous),('qualified',adopt)]:
                for key in ('delta_third_cm','delta_bend_cm','delta_window_api_us','delta_window_service_us'):
                    v=numbers(rs,key); row[f'{subset}_{key}']=mean(v) if v else None; row[f'{subset}_{key}_n']=len(v)
            result.append(row)
        emit(source/f'{stage}_blocks.csv',result)
        if stage=='timing':
            directory={(int(r['block']),r['vehicle'],r['reference'],r['candidate']):r for r in rows if r['known']=='True'}
            differences=[]
            for (block,v,a,b),x in directory.items():
                y=directory.get((block+2,v,a,b)) if block<=2 else None
                if not y:continue
                z=dict(weather=x['wind'],vehicle=v,reference=a,candidate=b,early_block=block,late_block=block+2,
                       strict_both=x['strict']==y['strict']=='True',
                       early_candidate_contact=x['candidate_contact'],late_candidate_contact=y['candidate_contact'],
                       early_reference_contact=x['reference_contact'],late_reference_contact=y['reference_contact'])
                for key in ('delta_third_cm','delta_bend_cm','delta_window_api_us'):
                    z[key]=float(y[key])-float(x[key]) if x[key] and y[key] else None
                differences.append(z)
            emit(source/'timing_difference_of_differences.csv',differences)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',type=Path,default=OUT/'analysis')
    summarize(p.parse_args().source)
