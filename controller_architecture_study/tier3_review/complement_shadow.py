"""Causal, uncommitted state decisions over frozen, observed inputs."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from .complement_audit import retained
from .complement_plan import OUT, PREVIOUS, VEHICLE
from .pilot_runtime import read, write
from ..airsim_command_timing.fullroute_plan import reference
from ..airsim_command_timing.gate_risk_audit import emit


def choose(scores,valid,lead_ms,version_ok=True):
    """Hold always participates; other actions require an observed gain."""
    values={'keep':0.}
    if not version_ok or not 40<=lead_ms<=850:
        return 'keep',values
    values.update({k:v for k,v in scores.items() if k in valid and k!='keep' and v is not None})
    return max(values,key=lambda k:(values[k],k=='keep')),values


def candidates(lead,costs,base_period):
    """Single-device forecast with 24 ms input and 6 ms downstream slack."""
    options={'keep':(25,), 'mid':(26,), 'large':(30,), 'extra':(25,25)}
    available={}
    for action,models in options.items():
        starts=(0,53) if action=='extra' else (0,)
        finishes=[t+24+(costs[str(m)]['service_us']+80)/1000+6 for t,m in zip(starts,models)]
        good=all(f<=s+36 for f,s in zip(finishes,starts)) and finishes[-1]+12<=lead
        completion=finishes[-1]
        next2=True
        for successor in (base_period,2*base_period):
            completion=max(successor+24,completion)+(costs['25']['service_us']+80)/1000+6
            next2=next2 and completion<=successor+36
        available[action]=dict(fits=good and next2,next2=next2,latest_ms=max(finishes),
                               cost_us=sum(costs[str(m)]['api_us'] for m in models))
    return available


def run(out,flight_audit,dest):
    import csv
    dest.mkdir(parents=True,exist_ok=True)
    p=flight_audit/'timing_paired.csv'
    pairs=[]
    if p.is_file():
        with p.open(encoding='utf-8-sig') as f:pairs=list(csv.DictReader(f))
    z=defaultdict(list)
    for r in pairs:
        if r['rt_qualified']!='True' or r['usable']!='True' or not r.get('gate3_cm'):continue
        a,b=r['first'],r['second']
        if 'keep' not in (a,b):continue
        action=b if a=='keep' else a
        z[(int(r['direction']),int(r['lead']),action)].append(
            float(r['gate3_cm'])*(1 if a=='keep' else -1))
    measured=[dict(direction=d,lead=l,action=a,n=len(v),median_cm=median(v),values=v)
              for (d,l,a),v in sorted(z.items())]
    # Each timing direction/lead cell is one development history. Without
    # independent repeats no state-specific gains are carried to control.
    valid_gain={k:median(v) for k,v in z.items() if len(v)>=3 and median(v)>.5 and
                sum(x>0 for x in v)>=2}
    choices=[]
    costs=read(PREVIOUS/'v2/runtime/profile.json')['costs']
    for path,row,_,series in retained(out,'dev'):
        if not (path/'result.json').is_file():continue
        c=row['case']; layout=c['layouts'][0]
        d=read(path/'result.json')
        for j in d['requests']:
            if j.get('position') is None or j.get('velocity') is None or not j.get('sample_server_ns'):
                continue
            if j.get('sample_adopted_id') is None:continue
            x,y,_=j['position']; vx,vy,_=j['velocity']
            nearest=min(range(1,3),key=lambda k:abs(reference(layout,c['gate_times'][0][k])[0]-x))
            gate_x=reference(layout,c['gate_times'][0][nearest])[0]
            ref=reference(layout,x/5); vel=reference(layout,x/5,1)
            lead=(gate_x-x)*1000/max(2.,vx)
            if not 40<=lead<=850: continue
            e=y-ref[1]; v=vy-vel[1]*vx/5
            age=(j['ready_ns']-(j['sample_server_ns']-d['server_origin_ns']))/1e6 if 'ready_ns' in j else None
            valid=age is not None and 0<=age<24 and j['sample_adopted_id']!=0
            direction=c['direction']*(1 if nearest==1 else -1)
            table={a:valid_gain.get((direction,355 if lead>=249 else 143,a)) for a in ('mid','large','extra')}
            forecast=candidates(lead,costs,j['period_ms'])
            allowed=[a for a,v in forecast.items() if v['fits']]
            action,values=choose(table,allowed,lead,valid)
            route=30 if direction==1 else 28
            choices.append(dict(trial=row['id'],series=series,tag=j['tag'],sample=j['sample_server_ns'],
                gate=nearest+1,planned_model=j['model'],route_model=route,lead_ms=lead,e_m=e,v_mps=v,
                outward=e*v>0,valid_sample=valid,forecast=forecast,predicted_gains=values,action=action,
                only_period=choose({k:v for k,v in table.items() if k=='extra'},allowed,lead,valid)[0],
                installed=False,reason='retained baseline' if action=='keep' else 'shadow only'))
    emit(dest/'decisions.csv',choices)
    write(dest/'evidence.json',dict(measured=measured,eligible=len(valid_gain),checked=len(choices),
        installed=0,different_from_hold=sum(x['action']!='keep' for x in choices)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--audit',type=Path)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    run(a.out,a.audit or a.out/'analysis/flights',a.dest or a.out/'analysis/shadow')
