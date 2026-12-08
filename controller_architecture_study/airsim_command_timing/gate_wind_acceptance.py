"""Recompute gate-wind pairs directly from trajectories, board records and adoption journals."""
import argparse
from pathlib import Path

from .fullroute_plan import VEHICLES, reference, write_json
from .gate_wind_study import MS, load_trial, result
from .run_exit_period import aligned_state, difference
from .run_fullroute import read
from .run_single_period_contrast import digest
from .strong_route_audit import state_at


def delta(after, before):
    return None if after is None or before is None else after-before


def record(folder, plan):
    try:
        metrics=result(folder,plan)
    except (ValueError, KeyError, AssertionError, OSError, TypeError, StopIteration) as exc:
        return dict(error=repr(exc))
    if 'error' in metrics:
        return metrics
    raw,tracks,adopted=load_trial(folder)
    wind=read(folder/'wind.json')
    origin=raw['server_origin_ns']
    probe=plan['patch']['probe_ms']
    metrics['prefix']=sorted([r['vehicle'],r['release_ms'],r['model'],adopted.get(r['tag'])] for r in raw['requests']
                             if r['status']!='unused_opportunity' and r['release_ms']<=probe)
    v=plan['patch']['vehicle']; layout=plan['case']['layouts'][VEHICLES.index(v)]
    def sample(ms):
        s=state_at(tracks[v],origin+round(ms*MS))
        if s is None:
            return [ms,None,None]
        x=s['position'][0]
        ey=s['position'][1]-reference(layout,max(0.,x/1.6))[1]
        return [ms,100*float(ey),s['velocity'][1]]
    # Use a 25 ms grid and retain gaps larger than the trajectory sampling bound.
    metrics['series']=[sample(t) for t in range(probe-1000,probe+1501,25)]
    motion={}
    for step in wind['rpc']:
        if 'target_ms' not in step:
            continue
        t=step['returned_ns']
        s=aligned_state(tracks[v],t,t+50*MS,50*MS)
        motion[str(step['target_ms'])]=[step['wind'],(step['started_ns']-origin)/MS,(t-origin)/MS,
                                      s.get('sim_ns') if s else None]
    metrics['wind_steps']=motion
    metrics['has_contact']=any(q['contacts'] for q in metrics['physical'].values())
    metrics['all_gates']=all(q['plane_crossings']==q['gates'] for q in metrics['physical'].values())
    metrics['all_positive_margin']=all(q['body_clear_crossings']==q['gates'] for q in metrics['physical'].values())
    metrics['budget_ok']=metrics['dpu_us']<=plan['budget_us']
    metrics['gate_decision_ms']=metrics['decision'].get('decision_ns',0)/MS or None
    metrics['decision_lead_ms']=delta(metrics['gate_ms'],metrics['gate_decision_ms'])
    metrics['different_command_lead_ms']=delta(metrics['gate_ms'],(metrics['first_changed'] or {}).get('adopted_ms'))
    return metrics


def earliest_shift(cur, ref, limit, minimum, field, side=1, start=0):
    previous=None
    for a,b in zip(cur,ref):
        t=a[0]
        value=delta(a[field],b[field])
        if start<=t<=limit and value is not None and side*value>=minimum:
            if previous is not None and t==previous+25:
                return previous
            previous=t
        else:
            previous=None
    return None


def physical_wind(r, zero, plan):
    if ('error' in r or 'error' in zero or r['decision_sample_ms'] is None or
            zero['decision_sample_ms'] is None or r['first_wind_return_ms'] is None):
        return None
    side=plan['patch']['side']
    state,base=r['decision'],zero['decision']
    outward=side*100*(state['ey_m']-base['ey_m'])
    growth=side*(state['slope_mps']-base['slope_mps'])
    onset=earliest_shift(r['series'],zero['series'],r['decision_sample_ms'],plan['gates']['onset_min_cm'],1,side,
                         start=r['first_wind_return_ms'])
    return dict(ey_delta_out_cm=outward,growth_delta_out_mps=growth,onset_ms=onset,
                detected=onset is not None and (outward>=plan['gates']['onset_min_cm'] or growth>=.15))


def pair(block, condition, rows, plan):
    key=f'{block:02d}_{condition}'
    b,p=[rows[f'{key}_{a}'] for a in ('B','P')]
    out=dict(block=block,condition=condition,baseline=f'{key}_B',patch=f'{key}_P',eligible=False)
    if 'error' in b or 'error' in p:
        return dict(out,reasons=[f'{a} {r["error"]}' for a,r in zip(('B','P'),(b,p)) if 'error' in r])
    d=plan['gates']
    signals={a:physical_wind(r,rows[f'{block:02d}_zero_{a}'],plan) for a,r in zip(('B','P'),(b,p))} if condition=='gust' else {}
    states={v:difference(b['prewind'][v],p['prewind'][v]) if b['prewind'][v] and p['prewind'][v] else None for v in VEHICLES}
    common=len(b['prefix'])==len(p['prefix']) and all(x[:3]==y[:3] for x,y in zip(b['prefix'],p['prefix']))
    step_ok=b['wind_steps'].keys()==p['wind_steps'].keys() and all(
        st[0]==p['wind_steps'][t][0] for t,st in b['wind_steps'].items())
    wind_lag=max((abs(st[2]-p['wind_steps'][t][2]) for t,st in b['wind_steps'].items()),default=None) if step_ok else None
    reasons=[]
    if not all(s is not None and all(x<=lim for x,lim in zip(s,d['state_limits'])) for s in states.values()):
        reasons.append('initial physical state')
    if not common:
        reasons.append('different command prefix')
    if wind_lag is None or wind_lag>d['wind_pair_ms'] or not (b['wind_valid'] and p['wind_valid']):
        reasons.append('wind timing')
    if not all(q['clock_consistent'] and q['actual_ontime']==q['planned'] for q in (b,p)):
        reasons.append('adoption or clock')
    if any(q['bend_cm'] is None or not q['all_gates'] or q['has_contact'] or not q['budget_ok'] for q in (b,p)):
        reasons.append('crossing, contact, scoring or budget')
    benefit=delta(p['target_margin_cm'],b['target_margin_cm'])
    tracking=delta(p['bend_cm'],b['bend_cm'])
    allies={v:delta(p['allies'][v],b['allies'][v]) for v in b['allies']}
    used=p['first_changed']
    changed_response_ms=None
    if used and used['adopted_ms'] and p['gate_ms']:
        after=used['adopted_ms']
        # Descriptive separation of lateral velocity, not a causal response bound.
        a=[r for r in p['series'] if r[0]>=after]
        z=[r for r in b['series'] if r[0]>=after]
        changes=[earliest_shift(a,z,p['gate_ms'],.05,2,s) for s in (-1,1)]
        changed_response_ms=min((r for r in changes if r is not None),default=None)
    detected=condition=='gust' and all(s and s['detected'] for s in signals.values())
    earns=not reasons and detected and used and p['different_command_lead_ms'] is not None and p['different_command_lead_ms']>0 and (
        benefit>=d['min_benefit_cm'] and tracking<=d['max_tracking_loss_cm'] and
        all(x>=-d['max_ally_loss_cm'] for x in allies.values()))
    return dict(out,eligible=not reasons,reasons=reasons,prewind_difference=states,wind_pair_lag_ms=wind_lag,
                physical_wind=signals,baseline_decision=b['decision']['status'],patch_decision=p['decision']['status'],
                first_changed=used,changed_response_ms=changed_response_ms,target_delta_cm=benefit,
                signed_y_delta_cm=delta(p['gate_y_cm'],b['gate_y_cm']),bend_delta_cm=tracking,
                ally_margin_delta_cm=allies,team_margin_delta_cm=delta(p['team_margin_cm'],b['team_margin_cm']),
                dpu_delta_us=p['dpu_us']-b['dpu_us'],window_dpu_delta_us=p['window_dpu_us']-b['window_dpu_us'],
                baseline_ontime=b['actual_ontime'],patch_ontime=p['actual_ontime'],passes_effect=bool(earns))


def audit(folder, out):
    plan=read(folder/'wind_freeze.json')
    rows={k:record(folder/k,plan) for k in plan['samples']}
    pairs=[pair(i,c,rows,plan) for i in range(1,4) for c in ('zero','gust')]
    for zero,gust in zip(pairs[::2],pairs[1::2]):
        gust['minus_no_wind_delta_cm']=delta(gust.get('target_delta_cm'),zero.get('target_delta_cm'))
    files=[folder/key/name for key in plan['samples'] for name in ('config.json','result.json','wind.json',
           'adoption_audit.json','tracks.json','failure.json','summary.json')]
    write_json(out,dict(freeze_sha=digest(folder/'wind_freeze.json'),attempted=sum((folder/k).is_dir() for k in rows),
                       planned=len(rows),complete=sum('error' not in r for r in rows.values()),trials=rows,pairs=pairs,
                       passed_gust_pairs=sum(p.get('passes_effect',False) for p in pairs),
                       evidence={p.as_posix():digest(p) for p in files if p.is_file()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    audit(args.folder,args.out)
