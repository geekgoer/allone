"""Recompute flight, command adoption and admission from saved logs, without a board."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import repeat
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from .elastic45_report import device_pressure, genuine_crossings
from .fleet24_report import flight
from .fullroute_plan import write_json
from .gate_risk import clearance, features, gate_frame, offset
from .gate_risk_formal import BUDGET_US
from .gust45 import compared_wind, wind_measure
from .gust45_audit import journal, start_comparison, startup_record, wind_layers
from .run_fullroute import read


def stable_key(j):
    return j['vehicle'],j['release_ms'],j.get('priority')


def audited_edits(row, received, costs):
    plan=row['jobs']
    if [stable_key(j) for j in received]!=[stable_key(j) for j in plan]:
        raise ValueError('changed frozen releases '+row['id'])
    is_live=[not j.get('optional') for j in plan]
    models=[j['model'] for j in plan]
    ledger=sum(costs[str(m)]['api_us'] for m,on in zip(models,is_live) if on)
    versions=[]
    for j in received:
        if 'risk_decision' in j:
            versions.append((j,j['risk_decision']))
    versions.sort(key=lambda r:r[1].get('commit_ns',r[1].get('decision_ns',0)))
    edits=[]
    for j,d in versions:
        if d['status']!='installed':
            continue
        a=d['selected_action']; m=d['selected_model']; check=d['local_check']
        changed=[d['mid_tag']-1] if a in (1,4,5) else []
        changed.extend([j['tag']-1,d['second_tag']-1] if a in (2,3,4,5) else [])
        if not changed or m not in (16,3,7):
            raise ValueError('unrecognized online action')
        if (d['sample_latest_ns']>d['freeze_ns'] or d['visible_ns']>d['freeze_ns'] or
                d['commit_ns']-d['sample_ns']>36e6 or d['commit_ns']+1e6>=j['release_ns'] or
                j['release_ns']+55e6>d['adopted_ns']+250e6 or check['scan']>128):
            raise ValueError('online edit violated its clock bounds')
        for i in changed:
            if is_live[i]:
                ledger-=costs[str(models[i])]['api_us']
            if received[i].get('dispatch_ns',1e30)<=d['commit_ns']:
                raise ValueError('changed a dispatch already issued')
            is_live[i]=True; models[i]=m
            ledger+=costs[str(m)]['api_us']
        if ledger!=d['cost_after_us'] or ledger>BUDGET_US:
            raise ValueError('API ledger disagrees')
        busy=check['begin_us']
        first=check['cursor']-1
        for i in range(first,len(plan)):
            if not is_live[i] or received[i].get('dispatch_ns',1e30)<=check['at_ns']:
                continue
            release=plan[i]['release_ms']*1000
            busy=max(busy,release+24000)+costs[str(models[i])]['service_us']+80
            if busy>=release+30000:
                raise ValueError(f'independent full calendar disagrees at request {i+1} in {row["id"]}')
        influence=sorted({plan[i]['vehicle'] for i in range(first,first+check['scan'])})
        edits.append(dict(action=a,model=m,anchor=j['tag'],changed=[i+1 for i in changed],influence=influence,
                          scan=check['scan'],decision_ns=d['decision_ns'],commit_ns=d['commit_ns'],
                          budget_us=ledger,full_calendar_passed=True))
    for i,j in enumerate(received):
        if j['model']!=models[i] or (j['status']=='unused_opportunity')==is_live[i]:
            raise ValueError('final reservation differs from reproduced commits')
        if 'inferred_model' in j and j['inferred_model']!=models[i]:
            raise ValueError('inference did not use the installed model')
    model_edits=sum(plan[i]['model']!=models[i] for i in range(len(plan)))
    new_calls=sum(j.get('optional',False) and on for j,on in zip(plan,is_live))
    return dict(edits=edits,model_edits=model_edits,new_calls=new_calls)


def inspect(out,row,profile):
    id=row['id']; path=out/id; c=row['case']
    result=dict(id=id,arm=row['arm'],block=row.get('block'),condition=row.get('condition'),
                label=row.get('label'),finished=False,timing=False,contact=None)
    marker=out/'positions'/f'{id}.json'
    if marker.is_file():
        result.update(position_state=read(marker)['state'])
    else:
        result['position_state']='pending'
    required=('result.json','config.json','tracks.json','gates.json','adoption_audit.json','contact.json','contact.log')
    missing=[f for f in required if not (path/f).is_file()]
    if missing:
        reject=row.get('admission',{}).get('reason')
        return dict(result,reason=read(path/'failure.json')['error'] if (path/'failure.json').is_file()
                    else reject or 'missing recorded files: '+', '.join(missing))
    saved=read(path/'config.json')
    raw=read(path/'result.json')
    if raw['trial_id']!=read(marker)['nonce'] or saved['jobs']!=row['jobs'] or saved['case']!=c:
        raise ValueError('frozen trial or run nonce differs '+id)
    jobs=raw['requests']; origin=raw['server_origin_ns']; adoption=journal(path)
    timing=flight(path,c,dict(row,key=row['arm'],budget_us=saved['budget_us']),profile)
    audit=audited_edits(row,jobs,profile['costs'])
    start=startup_record(path,raw,read(path/'start_clock.json'),c['vehicles']) if (path/'start_clock.json').is_file() else {}
    from .speed_ac_audit import initial
    starts=initial(path)
    w=wind_measure(path,row) if row.get('wind') is not None else dict(valid=False)
    gates=timing.get('gate_points',[])
    points=[dict(g,cross_ms=timing['flow']['gate_windows'][g['vehicle']][str(g['gate'])]['crossing_ms'])
            for g in gates]
    targets=set(row.get('targets',()))
    target_gate=row.get('target_gate')
    onset=w['steps'][1] if w.get('valid') and len(w['steps'])>=2 else None
    target=[g for g in points if g['vehicle'] in targets and g['gate']==target_gate and
            g['cross_ms'] is not None and onset and g['cross_ms']>=onset['return_ms']]
    by_gate={(g['vehicle'],g['gate']):g for g in points}
    let={}
    for edit in audit['edits']:
        for tag in edit['changed']:
            let[tag]=edit['anchor']
    decisions={}
    counts=Counter()
    switches=[]
    alternative_count=Counter()
    overlap=Counter()
    frames={}
    for j in jobs:
        d=j.get('risk_decision')
        if d is None:
            continue
        v=j['vehicle'];tag=j['tag']
        key=(j['worker'],d.get('gate'))
        model=c.get('gate_risk',{})
        check=None
        if 'sample_ns' in d:
            if key not in frames:
                frames[key]=gate_frame(c,*key)
            fx=features(c['layouts'][j['worker']],frames[key],d['position'],d['velocity'])
            method=model['method']
            coeff=model.get('coefficients',{})
            if fx['tau_s']>0 and fx['tau_s']<=1.8:
                pred=clearance(fx|{'body_m':c['body_plus_margin_m']},*offset(fx,method,coeff))[0]-model['pad_m']
                if abs(pred-d['margin_m'])>1e-6:
                    raise ValueError('runtime forecast differs from replay')
                check=dict(passed=True,margin_m=pred)
            anchor=jobs[d['state_tag']-1]
            anchor_event=adoption[v].get(d['state_tag'])
            if (anchor['vehicle']!=v or not anchor_event or
                    not d['adopted_ns']<=d['sample_ns']<=d['sample_latest_ns']<=d['freeze_ns'] or
                    d['sample_latest_ns']>d['decision_ns'] or d['visible_ns']>d['freeze_ns'] or
                    anchor_event['adopted_ns']-origin>d['sample_latest_ns']):
                raise ValueError('forecast used a state without a matching prior command')
            for option in d.get('alternatives',()):
                alternative_count[option['action']]+=1
            if 0.<d['tau_s']<=1.8 and d['lead_s']>=.20:
                actions=model.get('effects',{}).get(row['jobs'][tag-1]['risk_window']['key'],())
                supported=any(e['tau_min']<=fx['tau_s']<=e['tau_max'] and
                              abs(fx['ey_m'])<=e['max_abs_ey'] and abs(fx['vy_mps'])<=e['max_abs_vy']
                              for e in actions)
                low=d['margin_m']<=d['threshold_m']
                overlap['seen']+=1
                overlap['low']+=low
                overlap['supported']+=supported
                overlap['both']+=low and supported
                if actions:
                    overlap['validated_layout']+=1
                    overlap['layout_low']+=low
        candidate=dict(decision=d,vehicle=v,tag=tag,forecast_check=check,adoptions=[])
        decisions[tag]=candidate
        counts[d['status']]+=1
    for j in jobs:
        if (swap:=j.get('risk_dispatch')) is not None:
            switches.append(dict(tag=j['tag'],vehicle=j['vehicle'],**swap))
        if j['tag'] not in let:
            continue
        candidate=decisions[let[j['tag']]]
        d=candidate['decision']
        ev=adoption.get(j['vehicle'],{}).get(j['tag'])
        used=(ev['adopted_ns']-origin)/1e6 if ev else None
        cross=by_gate.get((j['vehicle'],d['gate']),{}).get('cross_ms')
        layering=wind_layers(d,d['freeze_ns'],used,onset,raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])
        candidate['adoptions'].append(dict(tag=j['tag'],model=j.get('inferred_model'),
            release_ms=j['release_ms'],ready_ns=j.get('ready_ns'),start_ns=j.get('dpu_start_ns'),
            end_ns=j.get('dpu_done_ns'),dpu_us=j.get('dpu_run_us'),adoption_ms=used,
            received_ns=ev['received_ns']-origin if ev else None,receipt_ns=j.get('receipt_ns'),
            status=j['status'],before_gate=used is not None and cross is not None and used<cross,
            gate_ms=cross,postwind_state=layering['postwind_state'],
            target=j['vehicle'] in targets and d['gate']==target_gate))
    calls=[j for j in jobs if 'dpu_run_us' in j]
    prefix=[]
    if onset:
        for j in calls:
            e=adoption.get(j['vehicle'],{}).get(j['tag'])
            if e and (e['adopted_ns']-origin)/1e6<onset['call_ms']:
                prefix.append([j['vehicle'],j['release_ms'],j['inferred_model'],(e['adopted_ns']-origin)/1e6])
    adopted=[x for a in decisions.values() for x in a['adoptions'] if x['status']=='adopted' and x['adoption_ms'] is not None]
    span=[j['risk_batch_us'] for j in jobs if 'risk_batch_us' in j]
    tail=lambda f,n:mean(sorted(f)[:n]) if len(f)>=n else None
    return dict(result,planned=sum(j['status']!='unused_opportunity' for j in jobs),
        actual_gates=genuine_crossings(timing,c['body_plus_margin_m']) if 'flow' in timing else 0,
        complete_journal=True,clock=bool(raw['clock_consistent']),startup=start,start_states=starts,wind=w,
        finished=bool(timing.get('flight_complete',timing.get('finished'))),
        timing=bool(timing.get('timing')),api_over_budget=raw['dpu_us']>saved['budget_us'],
        contact=timing.get('contact'),named_contacts=timing.get('bar_events',[]),
        passed=len(points),min_cm=timing.get('min_cm'),bend_cm=timing.get('bend_cm'),
        turns=timing.get('turns',[]),
        bottom5_cm=tail([g['cm'] for g in points],9) if len(points)==180 else None,
        dpu_us=raw['dpu_us'],on_time=sum(j['status']=='adopted' and
                    j['tag'] in adoption.get(j['vehicle'],{}) and j['adoption_upper_ns']<=j['cutoff_ns'] for j in jobs),
        gate_points=points,targets=sorted(targets),
        target_min_cm=min((g['cm'] for g in target),default=None) if len(target)==15 else None,
        target_mean_cm=mean(g['cm'] for g in target) if len(target)==15 else None,
        models=Counter(j['inferred_model'] for j in calls),decisions=list(decisions.values()),
        before_wind_plan=prefix,
        alternatives=alternative_count,risk_overlap=overlap,
        decision_hist=counts,decision_us=np.percentile(span,[50,95,99,100]).tolist() if span else None,
        actual_adopted_edits=len(adopted),postwind_target=sum(x['postwind_state'] and x['target'] and x['before_gate']
                                                             for x in adopted),switches=switches,**audit,
        contended=timing['flow']['contended'],queue95_ms=timing['flow']['wait_p95_ms'])


def paired_rows(rows):
    pairs=[]
    peers=[]
    for i in range(1,7):
        for cond in ('calm','gust'):
            for a,b in (('A','B'),('B','C3'),('A','C3'),('Aeq','C3')):
                names=[f'{("equal" if m=="Aeq" else "formal")}_{i}_{cond}_{m}' for m in (a,b)]
                if not all(n in rows for n in names):
                    continue
                p,q=(rows[n] for n in names)
                wgap=compared_wind(p.get('wind',{}),q.get('wind',{}))
                valid=bool(p['finished'] and q['finished'] and p['clock'] and q['clock'] and
                           wgap is not None and wgap<=20)
                s=start_comparison(p['start_states'],q['start_states']) if valid else {}
                d={m:q[m]-p[m] if valid and p.get(m) is not None and q.get(m) is not None else None
                   for m in ('min_cm','bend_cm','bottom5_cm','target_min_cm','target_mean_cm','dpu_us')}
                def turns(r):
                    return {(x['vehicle'],x['bend']):x['equivalent_cm'] for x in r.get('turns',())
                            if 'equivalent_cm' in x}
                first,second=map(turns,(p,q)) if valid else ({},{})
                shared=sorted(first.keys() & second.keys())
                target_valid=valid and p['target_min_cm'] is not None and q['target_min_cm'] is not None
                before_wind_edit=valid and any(x['adoption_ms']<q['wind']['steps'][1]['call_ms']
                    for event in q['decisions'] for x in event['adoptions'] if x['adoption_ms'] is not None)
                before_wind_plan_diff=None
                if valid and (a,b)==('B','C3'):
                    t=min(r['wind']['steps'][1]['call_ms'] for r in (p,q))-40
                    baseline,online=({tuple(j[:3]) for j in r['before_wind_plan'] if j[3]<t} for r in (p,q))
                    before_wind_plan_diff=len(baseline^online)
                pairs.append(dict(block=i,condition=cond,comparison=f'{b}-{a}',baseline=names[0],trial=names[1],
                    valid=valid,strict=bool(valid and s.get('missing')==0 and s.get('over')==0),
                    startup_dx_cm=s.get('max_dx_cm'),wind_return_gap_ms=wgap,target_valid=target_valid,
                    online_edit_adopted_before_wind=before_wind_edit,before_wind_plan_diff=before_wind_plan_diff,**d,
                    common_bend_count=len(shared),
                    common_bend_delta_cm=mean(second[k]-first[k] for k in shared) if shared else None,
                    dpu_relative=d['dpu_us']/p['dpu_us'] if d['dpu_us'] is not None else None))
                if not valid:
                    continue
                margins=lambda r:{(g['vehicle'],g['gate']):g['cm'] for g in r['gate_points']}
                u,v=margins(p),margins(q)
                for key in sorted(u.keys() & v.keys()):
                    peers.append(dict(baseline=names[0],trial=names[1],vehicle=key[0],gate=key[1],
                                      margin_baseline_cm=u[key],margin_online_cm=v[key],delta_cm=v[key]-u[key]))
                if (a,b)==('B','C3'):
                    target=set(q.get('targets',()))
                    bound=min(((v[k]-u[k],k) for k in u.keys() & v.keys() if k[0] not in target),default=None)
                    pairs[-1]['worst_peer_delta_cm']=bound[0] if bound else None
                    pairs[-1]['worst_peer_vehicle']=bound[1][0] if bound else None
                    pairs[-1]['worst_peer_gate']=bound[1][1] if bound else None
    return pairs,peers


def group_metrics(data,pairs,interaction):
    groups={}
    for r in data.values():
        groups.setdefault(f"{r['condition']}/{r['arm']}",[]).append(r)
    status={}
    for g,rs in groups.items():
        tally=lambda k:sum(r.get(k,0) or 0 for r in rs)
        changes=Counter()
        overlap=Counter()
        for r in rs:
            changes.update(r.get('decision_hist',{}))
            overlap.update(r.get('risk_overlap',{}))
        hold=[r.get('planned',0)==r.get('on_time',-1) for r in rs if r.get('planned')]
        status[g]=dict(slots=len(rs),first_run_status=Counter(r['position_state'] for r in rs),
            finished=tally('finished'),named_contact=sum(r.get('contact') is True for r in rs),
            contact_unknown=sum(r.get('contact') is None for r in rs),passed=tally('actual_gates'),
            planned=tally('planned'),on_time=tally('on_time'),timing_all=sum(hold),
            adoptions=tally('actual_adopted_edits'),wind_target=tally('postwind_target'),
            decisions=changes,risk_overlap=overlap,api_over_budget=tally('api_over_budget'),
            all_timing=tally('timing'),calendar_installs=sum(len(r.get('edits',[])) for r in rs),
            swaps=sum(s['status']=='swap' for r in rs for s in r.get('switches',[])),
            contested=tally('contended'),new_calls=tally('new_calls'),model_edits=tally('model_edits'))
    def stats(seq):
        if not seq:return dict(n=0)
        return dict(n=len(seq),mean=mean(seq),median=median(seq),range=[min(seq),max(seq)],
                    positive=sum(x>0 for x in seq),negative=sum(x<0 for x in seq))
    comparisons={}
    for cond in ('calm','gust'):
        for comp in ('B-A','C3-B','C3-A','C3-Aeq'):
            rows=[r for r in pairs if r['condition']==cond and r['comparison']==comp and r['valid']]
            comparisons[f'{cond}/{comp}']={}
            for set_ in ('main','strict'):
                group=[r for r in rows if set_=='main' or r['strict']]
                comparisons[f'{cond}/{comp}'][set_]={m:stats([r[m] for r in group if r[m] is not None])
                    for m in ('min_cm','bend_cm','bottom5_cm','target_min_cm','target_mean_cm','dpu_us','dpu_relative')}
    return dict(denominators=status,comparisons=comparisons,
                gust_interaction=stats([d for d in interaction.values() if d is not None]))


def emit(path,rows,fields=None):
    if not rows:
        path.write_text('' if fields is None else ','.join(fields)+'\n',encoding='utf-8')
        return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fields or list(dict.fromkeys(k for x in rows for k in x)),extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def development_tails(out):
    data={}
    for f in sorted(out.glob('static_*/result.json')):
        raw=read(f); logs=raw['requests']
        models={}
        for model in (16,3,7):
            values=[j['dpu_run_us'] for j in logs if j.get('inferred_model')==model and j.get('dpu_run_us',0)>0]
            if values:
                median,p95,p99=np.quantile(values,[.5,.95,.99]).tolist()
                models[model]=dict(n=len(values),mean=mean(values),median=median,p95=p95,p99=p99,max=max(values))
        first=next((j for j in logs if j['status']!='adopted'),None)
        data[f.parent.name]=dict(models=models,actual_api_us=raw['dpu_us'],
            outcomes=Counter(j['status'] for j in logs),
            first_failed={k:first.get(k) for k in ('tag','vehicle','model','release_ms','status','cutoff_ns')} if first else None)
    write_json(out/'development_model_cost_tails.json',data)


def audit(out,workers=1):
    if (out/'actions/action_effects.json').is_file():
        emit(out/'action_effects.csv',read(out/'actions/action_effects.json'))
    if not (out/'freeze.json').exists():
        return
    development_tails(out)
    f=read(out/'freeze.json')
    profile=read(out/'profile/profile.json')
    rows=[r for r in f['rows']+f['equal'] if r['arm']!='Aeq' or (out/'positions'/f"{r['id']}.json").exists()]
    if workers>1:
        with ProcessPoolExecutor(workers) as pool:
            data={r['id']:r for r in pool.map(inspect,repeat(out),rows,repeat(profile))}
    else:
        data={r['id']:inspect(out,r,profile) for r in rows}
    pairs,peers=paired_rows(data)
    pairmap={(r['block'],r['condition']):r for r in pairs if r['comparison']=='C3-B'}
    d={}
    for i in range(1,7):
        a=pairmap.get((i,'calm'),{}).get('target_min_cm')
        b=pairmap.get((i,'gust'),{}).get('target_min_cm')
        d[i]=b-a if a is not None and b is not None else None
    write_json(out/'audit.json',dict(runs=data,pairs=pairs,interaction_cm=d))
    write_json(out/'summary.json',group_metrics(data,pairs,d))
    emit(out/'per_run.csv',list(data.values()),['id','block','condition','arm','label','position_state',
        'finished','contact','timing','actual_gates','planned','on_time','min_cm','bottom5_cm','bend_cm',
        'target_min_cm','dpu_us','models','queue95_ms','contended','actual_adopted_edits','postwind_target','reason'])
    emit(out/'per_gate.csv',[dict(run=r['id'],**g) for r in data.values() for g in r.get('gate_points',[])])
    emit(out/'paired.csv',pairs)
    emit(out/'peer_margins.csv',peers)
    emit(out/'calendar_audit.csv',[dict(run=r['id'],**e) for r in data.values() for e in r.get('edits',[])],
         ['run','anchor','action','model','changed','scan','influence','budget_us','commit_ns','full_calendar_passed'])
    with (out/'actions.jsonl').open('w',encoding='utf-8') as stream:
        for r in data.values():
            for group in r.get('decisions',[]):
                stream.write(json.dumps(dict(run=r['id'],**group),ensure_ascii=False)+'\n')
    device_pressure(out,prefixes=('formal_','equal_','check_'))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,choices=range(1,5),default=3)
    args=p.parse_args()
    audit(args.out,args.workers)
