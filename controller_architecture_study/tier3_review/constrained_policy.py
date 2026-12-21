"""Freeze a small, auditable action table and exercise it without installation."""
import argparse
import csv
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from .constrained_flight import OUT
from .pilot_runtime import read,sha,write
from ..airsim_command_timing.gate_risk_audit import emit


def decision(obs,qualifications,*,upgrade,state=True):
    """Only snapshot fields. The driver must revalidate versions before commit."""
    if not obs['version_ok'] or obs.get('started') or not obs.get('hold_ok'):
        return 'K','stale_started_or_baseline'
    if not obs['want_H']:
        return 'K','common_period_rule_keeps'
    if obs['H']:
        return 'H','common_period_rule_adds'
    if not upgrade or not obs.get('resource_only') or not obs.get('M') or not obs.get('M_next2'):
        return 'K','resource_or_successor_reject'
    label=obs['state_class'] if state else 'all'
    row=qualifications.get(label,{})
    if not row.get('eligible') or not (obs['eta_ms']>=obs['m_adopt_bound_ms']+12):
        return 'K','no_control_evidence_or_late'
    return 'M','admissible_upgrade_after_resource_conflict'


def commit(snapshot,current,action,reserved):
    """Revalidate ownership and reservation revision before installing an edit."""
    if action=='K':
        return False,'keep'
    for k in ('version','calendar_revision','entry'):
        if snapshot[k]!=current[k]:
            return False,'version_changed'
    if current['started'] or current['expired']:
        return False,'started_or_late'
    token=current['entry']
    if token in reserved:
        return False,'already_reserved'
    reserved.add(token)
    return True,'installed'


def calibrate(pairs):
    controls=[abs(float(x['gate3_cm'])) for x in pairs if x['first']=='K' and x['second']=='repeat' and x.get('gate3_cm')]
    bend=[abs(float(x['bend_cm'])) for x in pairs if x['first']=='K' and x['second']=='repeat' and x.get('bend_cm')]
    down=[abs(float(x['next_gate_diff_cm'])) for x in pairs if x['first']=='K' and x['second']=='repeat' and x.get('next_gate_diff_cm')]
    floor=max(.5,median(controls)) if controls else None
    p90=float(np.percentile(controls,90)) if controls else None
    bend_p90=float(np.percentile(bend,90)) if bend else None
    down_p90=float(np.percentile(down,90)) if down else None
    wins={}
    for action in ('M','H'):
        rows=[x for x in pairs if x['first']=='K' and x['second']==action and x.get('wind_aligned')=='True']
        for state in ('all','shrinking','other'):
            group=[x for x in rows if state=='all' or x.get('class_')==state]
            delta=[float(x['gate3_cm']) for x in group if x.get('gate3_cm')]
            follow=[float(x['next_gate_diff_cm']) for x in group if x.get('next_gate_diff_cm')]
            trace=[float(x['bend_cm']) for x in group if x.get('bend_cm')]
            harms=sum(x['bar_second']=='True' and x['bar_first']!='True' for x in group)
            saves=sum(x['bar_second']=='False' and x['bar_first']=='True' and x['clean_second']=='True' for x in group)
            protected=all(x['end2_a']=='True' and x['end2_b']=='True'
                and (x.get('base_a_on_time')!='True' or x.get('base_b_on_time')=='True') for x in group)
            stronger=sum(d>0 for d in delta)+saves
            eligible=bool(len({x['block'] for x in group})>=3 and stronger*3>=2*len(group) and not harms and protected
                and (saves or (delta and floor is not None and median(delta)>floor))
                and (not trace or bend_p90 is not None and median(trace)<=bend_p90)
                and (not follow or down_p90 is not None and median(follow)>=-down_p90))
            wins[action,state]=dict(eligible=eligible,blocks=[int(x['block']) for x in group],
                n=len(group),delta_cm=delta,positive=stronger,saves=saves,new_contact=harms,
                successor_ok=protected,delta_bend_cm=trace,delta_next_gate_cm=follow,
                extra_api_us=[float(x['window_api_us']) for x in group if x.get('window_api_us')])
    return dict(noise=dict(n=len(controls),median_cm=median(controls) if controls else None,
        p90_cm=p90,bend_p90_cm=bend_p90,next_gate_p90_cm=down_p90,rule_floor_cm=floor),
        effects={a:{s:wins[a,s] for s in ('all','shrinking','other')} for a in ('M','H')})


def freeze(out,analysis):
    path=analysis/'flight_pairs.csv'
    with path.open(encoding='utf-8-sig') as f:rows=[x for x in csv.DictReader(f) if x['stage']=='develop_fixed']
    report=calibrate(rows)
    p=out/'freeze/policy.json'
    assert not p.exists(),'Frozen policy must survive the holdout'
    report.update(development_pairs_sha256=sha(path),phase='before opening new holdout',
        fit=None if not rows else 'only eligible development blocks at same 11050 request',
        constants=dict(state_v_mps=.05,period_wanted_eta_ms=[95,315],motion_response_ms=12))
    write(p,report)
    p.with_suffix('.sha256').write_text(sha(p)+'\n',encoding='ascii')
    print('policy freeze',report['noise'],{a:{k:v['eligible'] for k,v in z.items()} for a,z in report['effects'].items()})


def truth(value):
    return value=='True'


def shadow(out,analysis,dest,replay=None):
    f=out/'freeze/policy.json'
    assert sha(f)==f.with_suffix('.sha256').read_text().strip()
    report=read(f)
    action_report=report['effects']['M']
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    with ((replay or out/'replay_revised')/'opportunities.csv').open(encoding='utf-8-sig') as f:
        for x in csv.DictReader(f):
            if x['note']!='evaluated':continue
            price=float(x['M_slack_us']) if x['M_slack_us'] else None
            observed=dict(eta_ms=float(x['eta_ms']),state_class=x['state_class'],want_H=95<=float(x['eta_ms'])<=315,
                hold_ok=truth(x.get('K_protected',x['K'])),M=truth(x['M']),H=truth(x['H']),resource_only=truth(x['resource_fork']),
                M_next2=truth(x['M']),m_adopt_bound_ms=max(0,36-(price or 0)/1000),
                version_ok=bool(x['previous']),started=int(x['at_us'])>=int(x['dispatch_us']))
            one=decision(observed,action_report,upgrade=False)
            two=decision(observed,action_report,upgrade=True,state=False)
            three=decision(observed,action_report,upgrade=True)
            rows.append(dict(trial=x['trial'],vehicle=x['vehicle'],tag=x['tag'],wire_id=x['wire_id'],
                at_us=x['at_us'],previous=x['previous'],hold_slack=x['K_slack_us'],add_slack=x['H_slack_us'],
                model_slack=x['M_slack_us'],forecast_issue=x['H_issue'],observed=observed,period=one[0],
                fallback_model=two[0],state_model=three[0],reason=three[1],installed=False))
    emit(dest/'policy_decisions.csv',rows)
    holdout=[]
    with (analysis/'flight_pairs.csv').open(encoding='utf-8-sig') as f:
        for q in csv.DictReader(f):
            if q['stage']=='holdout_fixed' and q['first']=='K' and q['second'] in ('M','H') and q.get('known')=='True':
                label=q.get('class_') or 'other'
                supported=report['effects'][q['second']][label]['eligible']
                holdout.append(dict(block=q['block'],state=label,action=q['second'],would_nominate=supported,
                    actual_gate_diff_cm=q['gate3_cm'],actual_bend_diff_cm=q['bend_cm'],installed=False))
    emit(dest/'holdout_policy.csv',holdout)
    write(dest/'policy_summary.json',dict(checked=len(rows),site_actions={k:dict(Counter(r[k] for r in rows))
        for k in ('period','fallback_model','state_model')},heldout=len(holdout),
        differences=sum(r['fallback_model']!=r['state_model'] for r in rows),installed=0))
    # A canceled conditional experiment has no measured flight outcome.
    source=replay or out/'replay_revised'
    robust=sum(r['robust'] for r in read(source/'resources.json'))
    eligible=any(q['eligible'] for q in action_report.values())
    if not robust:
        reason='no protected resource fork in historical replay'
        emit(dest/'combined_pairs.csv',[dict(group=group,record='not_started_conditional',
            robust_resource_windows=robust,model_control_qualified=eligible,reason=reason)
            for group in ('period_only_vs_joint','direct_K_vs_M','fixed_reference_with_background')])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','shadow'))
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--audit',type=Path)
    p.add_argument('--dest',type=Path)
    p.add_argument('--replay',type=Path)
    a=p.parse_args()
    analysis=a.audit or a.out/'analysis'
    if a.mode=='freeze':freeze(a.out,analysis)
    else:shadow(a.out,analysis,a.dest or a.out/'policy',a.replay)
