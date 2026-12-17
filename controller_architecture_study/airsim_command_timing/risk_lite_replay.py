"""Historical exposure and fixed-input DPU diagnostics, without a flight rerun."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from .fullroute_plan import reference, write_json
from .base19_trials import BUDGET_US
from .gate_risk import features, gate_frame
from .gate_risk_audit import emit
from .risk_lite_trials import PREVIOUS
from .run_fullroute import read
from .run_single_period_contrast import digest


def gate3_contact(path):
    return {e['vehicle'] for e in read(path/'measurement.json').get('bar_events',[])
            if e['object_name'].startswith(f"FullRoute_{e['vehicle']}_3_")}


def risk_rows(case, raw, extras):
    per_plane=defaultdict(list)
    for r in raw['requests']:
        if r.get('recovery_role')=='base' and r.get('position') is not None and 'ready_ns' in r:
            per_plane[r['vehicle']].append(r)
    origin=raw['server_origin_ns']
    candidate_windows={}
    scheduled={}
    for i,v in enumerate(case['vehicles']):
        lane=per_plane[v]
        lead=round(case['gate_times'][i][2]*1000)
        times=sorted(((a['release_ms']+b['release_ms'])//2 for a,b in zip(lane,lane[1:])
                      if lead-820<=(a['release_ms']+b['release_ms'])//2<=lead-145),
                     key=lambda t:abs(t-(lead-450)))[:extras]
        scheduled[v]=sorted(times)
        for t in times:
            candidate_windows[t//20]=min(t,candidate_windows.get(t//20,t))
    for i,v in enumerate(case['vehicles']):
        frame=gate_frame(case,i,3)
        lane=sorted(per_plane[v],key=lambda r:r['ready_ns'])
        seen=[r['ready_ns'] for r in lane]
        # All peers see the window's first decision time. A later observation
        # of a candidate cannot improve its rank retrospectively.
        for t in scheduled[v]:
            begin=(candidate_windows[t//20]-19)*1_000_000
            k=bisect_right(seen,begin)-1
            if k<0:
                yield dict(vehicle=v,release_ms=t,visible_ns=None,check_ns=begin,stamp_ns=None,margin_m=None,
                           outward_mps=None,lead_s=None,response=False,version_match=False)
                continue
            job=lane[k]
            stamp=job['sample_server_ns']-origin
            f=features(case['layouts'][i],frame,job['position'],job['velocity'],(t+55-stamp/1e6)/1000)
            ey,vy,lead_s=f['ey_m'],f['vy_mps'],f['lead_s']
            h=min(max(f['tau_s'],0),.25)
            margin=f['half_width_m']-case['body_plus_margin_m']-max(abs(ey),abs(ey+h*vy))
            # ready_ns establishes visibility, but after receipt this input can
            # be from the preceding command. Such records only support coarse ranking.
            match=job.get('receipt_ns',begin+1)>begin
            yield dict(vehicle=v,release_ms=t,visible_ns=seen[k],check_ns=begin,stamp_ns=stamp,margin_m=margin,
                       outward_mps=abs(vy) if ey*vy>0 else 0.,lead_s=lead_s,
                       response=0<=begin-stamp<=67_000_000 and .10<=lead_s<=.65 and ey*vy>0,
                       version_match=match)


def exposure(rows, contacts):
    # One slot per 20 ms band, one evaluation per aircraft. Keep this offline
    # budget identical across policies and separate from the board's real limits.
    result=[]
    for name in ('first_ready','coalesced_fifo','coalesced_risk'):
        accepted=[]
        windows=set()
        owners=set()
        key=(lambda r:(r['release_ms']//20,r['margin_m']//.015,-r['outward_mps'],r['release_ms'])) if name=='coalesced_risk' else (
             lambda r:r['release_ms'])
        people=[r for r in rows if r['response']] if name=='coalesced_risk' else [r for r in rows if r['visible_ns'] is not None]
        for r in sorted(people,key=key):
            window=r['release_ms']//20
            if window in windows or (name!='first_ready' and r['vehicle'] in owners):
                continue
            accepted.append(r)
            windows.add(window)
            owners.add(r['vehicle'])
        result.append(dict(policy=name,checks=len(accepted),aircraft=len(owners),
            responsive=sum(r['response'] for r in accepted),matches=sum(r['version_match'] for r in accepted),
            future_rod_covered=len(owners&contacts),future_rod_aircraft=len(contacts),
            same_quota=len({r['release_ms']//20 for r in rows}),state_usable=sum(r['visible_ns'] is not None for r in rows)))
    return result


def witness(path,case,raw):
    rows=[r for r in raw['requests'] if 'dpu_done_ns' in r and r['ready_ns']<=10_460_000_000 and
          r['dpu_done_ns']>=9_870_000_000]
    base=[r for r in rows if r['recovery_role']=='base']
    out=[]
    def weight(r):
        j=r['priority']; geom=case['layouts'][j]
        vx=reference(geom,0,1)[0]
        p=max(0.,(r['position'][0]-reference(geom,0)[0])/vx)
        lead=case['gate_times'][j][2]-p
        if not 0<=lead<=.75:
            return 1.
        e=r['position'][1]-reference(geom,p)[1]
        slope=r['velocity'][1]-reference(geom,p,1)[1]*r['velocity'][0]/vx
        gap=case['recovery']['half_width_m']-abs(e+min(.15,lead)*slope)
        return 1+min(1.,max(0.,(.50-gap)/.50))

    def service(r):
        return r['dpu_done_ns']-r['dpu_start_ns']

    def feasible(a,b,begin,end,guard=0):
        ea=begin+service(a)
        eb=ea+service(b)
        return (ea+6_000_000+guard<a['cutoff_ns'] and eb+6_000_000+guard<b['cutoff_ns']
                and eb+guard<=end)

    for menu in (base,rows):
        for ordering in ('local_edf','risk_order'):
            todo=sorted(menu,key=lambda r:r['tag'])
            projected={}
            cursor=0
            for r in todo:
                cursor=max(cursor,r['release_ms']*1_000_000+24_000_000)+r['ps_dpu_service_us']*1000
                projected[r['tag']]=cursor
            now=min(r['ready_ns'] for r in todo)
            yielded=set()
            while todo:
                head=todo[0]
                now=max(now,head['ready_ns'])
                r=head
                if len(todo)>1 and todo[1]['ready_ns']<=now and head['tag'] not in yielded:
                    peer=todo[1]
                    end=projected[peer['tag']]
                    edf=min((v for v in todo if v['ready_ns']<=now),key=lambda v:(v['cutoff_ns'],v['ready_ns'],v['tag']))
                    gain=(weight(peer)*head['ps_dpu_service_us']-weight(head)*peer['ps_dpu_service_us']) if ordering=='risk_order' else 0.
                    useful=edf is peer if ordering=='local_edf' else gain>300.
                    if feasible(peer,head,now,end,350_000) and (useful or not feasible(head,peer,now,end)):
                        yielded.add(head['tag'])
                        r=peer
                stop=now+service(r)
                if r['vehicle']=='Drone32':
                    out.append(dict(trial=path.name,ordering=ordering,extra=menu is rows,tag=r['tag'],
                        release_ms=r['release_ms'],wait_ms=(now-r['ready_ns'])/1e6,
                        finish_ms=stop/1e6,actual_wait_ms=(r['dpu_start_ns']-r['ready_ns'])/1e6))
                todo.remove(r)
                now=stop
    return out


def run(out):
    dest=out/'offline'
    dest.mkdir(parents=True,exist_ok=True)
    checks=[]; forecasts=[]; old=[]; witness_rows=[]; inputs=[]
    paths=[p for stage in ('development','middle','narrow','wide') for p in sorted((PREVIOUS/stage).glob(f'{stage}_*'))
           if (p/'result.json').is_file() and (p/'contact.json').is_file() and (p/'measurement.json').is_file()
           and (p.name.endswith('_C') and stage!='development' or p.name.endswith('_A') and stage=='middle'
                or stage=='development' and p.name.endswith('_U'))]
    for p in paths:
        raw_path=p/'result.json'
        cfg=read(p/'config.json')
        raw=read(raw_path)
        inputs.append(dict(trial=p.name,result_sha256=digest(raw_path),config_sha256=digest(p/'config.json'),
                           contact_sha256=digest(p/'contact.json'),measurement_sha256=digest(p/'measurement.json')))
        if p.name.endswith('_C'):
            if not read(p/'measurement.json').get('finished') and not raw.get('clock_consistent'):
                continue
            nominal={j['vehicle'] for j in cfg['jobs'] if j.get('recovery_role')=='extra' and not j['optional']}
            extra=[j for j in raw['requests'] if j['recovery_role']=='extra']
            optional=[j for j in extra if cfg['jobs'][j['tag']-1]['optional']]
            contacts=gate3_contact(p)
            adopted=Counter(j['vehicle'] for j in extra if j['status'] in ('adopted','adopted_late'))
            old.append(dict(trial=p.name,extra_adopted=sum(adopted.values()),in_nominal=sum(adopted[k] for k in nominal),
                nominal_aircraft=len(nominal),candidate=sum('plan_start' in j for j in optional),
                limited=sum(j.get('plan_start',{}).get('status')=='planning_window' for j in optional),
                evaluated=sum('admission_transfer' in j for j in optional),
                installed=sum(j.get('admission_transfer',{}).get('installed',False) for j in optional),
                collided_aircraft=len(contacts),
                collided_limited=sum(j.get('plan_start',{}).get('status')=='planning_window' and j['vehicle'] in contacts for j in optional),
                adopted_by_aircraft=','.join(f'{v}={n}' for v,n in sorted(adopted.items()))))
            if p.name=='middle_5_calm_C':
                witness_rows=witness(p,cfg['case'],raw)
        else:
            candidates=list(risk_rows(cfg['case'],raw,2))
            contacts=gate3_contact(p)
            checks.extend(dict(trial=p.name,**m) for m in exposure(candidates,contacts))
            forecasts.extend(dict(trial=p.name,**row,future_rod=row['vehicle'] in contacts) for row in candidates)
        del raw
    for name,rows in (('source_hashes',inputs),('older_extra_counts',old),('ranking',checks),
                      ('as_seen_candidates',forecasts),('drone32_counterfactual_queue',witness_rows)):
        emit(dest/(name+'.csv'),rows)
    write_json(dest/'history_summary.json',dict(old_c_flights=len(old),
        totals={k:sum(r[k] for r in old) for k in ('extra_adopted','in_nominal','candidate','limited','evaluated','installed')},
        historical_ranking_runs=len(checks)//3,
        ranking_measures_same_window_quota=True,boards_and_physics_recomputed=False))


def budget_fault(out):
    trials=[]; decisions=[]
    for p in sorted((out/'formal').glob('formal_*_C')):
        if not (p/'result.json').is_file():
            continue
        jobs=read(p/'result.json')['requests']
        cfg=read(p/'config.json')
        predicted=cfg['joint18']['costs']['19']['api_us']
        base=sum(predicted for j in cfg['jobs'] if j['recovery_role']=='base')
        old=cfg['case']['recovery']['edited_api_cap_us']
        runs=sorted((j['dpu_done_ns'],j['dpu_run_us']-predicted) for j in jobs if 'dpu_done_ns' in j)
        when=[t for t,_ in runs]
        cost=[base]
        for _,extra in runs:
            cost.append(cost[-1]+extra)
        original=Counter()
        for j in jobs:
            d=j.get('admission_transfer')
            if not d or not j.get('risk_lite'):
                continue
            for attempt in d['donors']:
                why=attempt['reason']
                original[why]+=1
                if why!='api_budget':
                    continue
                # DPU completion precedes the ledger write, so this is a
                # sampled reconstruction, not an exact lock-time trace.
                at=d['lock_acquired_ns']
                delta=attempt['delta_api_us']
                live=cost[bisect_right(when,at)]
                decisions.append(dict(trial=p.name,vehicle=j['vehicle'],tag=j['tag'],live_us=live,
                    candidate_us=delta,old_cap_us=old,global_cap_us=BUDGET_US,
                    old_reject=live+delta>old,global_reject=live+delta>BUDGET_US))
        trials.append(dict(trial=p.name,calls=sum(original.values()),reject_api=original['api_budget'],
            reject_rolling=original['rolling_service'],installed=original['installed'],reserved_base_us=base,
            final_actual_api_us=cost[-1],old_cap_us=old))
        del jobs
    emit(out/'offline/old_budget_fault.csv',decisions)
    emit(out/'offline/old_budget_trials.csv',trials)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--budget-fault',action='store_true')
    args=p.parse_args()
    (budget_fault if args.budget_fault else run)(args.out)
