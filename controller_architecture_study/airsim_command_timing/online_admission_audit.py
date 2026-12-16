"""Recompute trial identity, costs and the donor-to-receiver control chain."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .admission_trial_identity import command_base, reconcile
from .block_reallocation_audit import verify_scores
from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .online_admission_trials import PRIOR, SERVICE
from .recovery_slack_audit import audit
from .run_fullroute import read


HOLD_NS=250_000_000


def status(book, issues, case, origin):
    result={}
    for name in case['vehicles']:
        receipts=book.get(name,{}).get('events',[])
        times=sorted(j['adopted_ns']-origin for j in receipts if j['adopted_ns'])
        reasons=Counter(e['reason'] for e in issues if e['vehicle']==name)
        gap=any(b-a>HOLD_NS for a,b in zip(times,times[1:]))
        if times:
            gap=gap or case['route_finish_ms']*1_000_000-times[-1]>HOLD_NS
        result[name]=dict(adopted=len(times),gap=gap,unestablished=not times,
                          first_ns=times[0] if times else None,last_ns=times[-1] if times else None,
                          anomalies=dict(reasons))
    return result


def historical(out):
    source=PRIOR/'formal'
    rows=read(source/'gate3_freeze.json')['rows']
    lines=[]; issues=[]; examples=[]
    for row in rows:
        if row['arm']!='Bq':continue
        name=row['id']
        folder=source/name
        if not (folder/'result.json').is_file():
            lines.append(dict(run=name,unknown=True))
            continue
        board,book,start=(read(folder/f'{k}.json') for k in ('result','adoption_audit','start_clock'))
        good,bad=reconcile(board,book,start['trial_id'],start['release_origin_ns'])
        origin=board['server_origin_ns']
        per=status(good,bad,row['case'],origin)
        lines.append(dict(run=name,any_gap=any(v['gap'] for v in per.values()),
            gap_aircraft=[k for k,v in per.items() if v['gap']],
            unestablished=[k for k,v in per.items() if v['unestablished']],
            wrong_event_count=len([v for v in bad if v.get('wire_id')]),
            contact=read(folder/'measurement.json').get('contact')))
        for q in bad:
            issues.append(dict(run=name,**q))
        if name in ('formal_6_minus_Bq','formal_6_plus_Bq'):
            possible=[q for q in bad if q.get('wire_id')]
            examples.append(dict(run=name,clock_width_ns=board['clock_offset_ns'][1]-board['clock_offset_ns'][0],
                nonce=board['trial_id'],foreign_by_owner=dict(Counter(x['vehicle'] for x in possible)),
                predecessor=rows[rows.index(row)-1]['id'],
                first=min(possible,key=lambda j:j['adoption_ns']) if possible else None,
                has_reported_remote_pid='FALCON_BOARD_PID=' in (folder/'board.log').read_text(encoding='utf8'),
                affected_ps_input=dict(Counter(j['status'] for j in board['requests'] if j['vehicle'] in
                    {v for v in per if per[v]['unestablished']}))))
    emit(out/'audit/old_adoption_issues.csv',issues)
    write_json(out/'audit/old_adoption_join.json',dict(runs=lines,specific=examples))


def matrix(out):
    """Separate release shape, sustained service and hypothetical extra instrument cost."""
    prior=PRIOR/'formal'
    first=read(prior/'gate3_freeze.json')['rows']
    second=read(PRIOR.parent/'central_45_block_reallocation_20261214_001/formal/gate3_freeze.json')['rows']
    phases=[a for a in second if a['condition']=='calm' and a['arm'] in ('B','Bq')]
    if not phases:
        phases=[a for a in second if a['condition']=='calm' and any('预排' in a.get(k,'') for k in ('arm','name'))]
    if not phases:
        phases=[a for a in second if a['condition']=='calm' and a['arm'] not in ('Aeq','C5')][:6]
    prior_base=[a for a in first if a['condition']=='calm' and a['arm']=='Bq']
    if not prior_base or not phases:
        raise ValueError('missing earlier released tables')
    rows=[]
    for cohort,source in [('old',phases),('new',prior_base)]:
        for row in source:
            releases=[j['release_ms']*1000 for j in row['jobs'] if not j.get('optional')]
            for pace in (2129,SERVICE):
                for probe in (0,120):
                    ready=[r+24000 for r in releases]
                    done=0; miss=[]; max_wait=0; waits=[]
                    for tag,(release,arrival) in enumerate(zip(releases,ready),1):
                        start=max(done,arrival)
                        waits.append(start-arrival)
                        max_wait=max(max_wait,start-arrival)
                        if start+pace+5000>=release+36000:
                            miss.append(tag)
                            continue
                        done=start+pace+probe
                    waits.sort()
                    rows.append(dict(source=cohort,run=row['id'],jobs=len(releases),service_us=pace,
                        extra_probe_us=probe,wait_p95_us=waits[(len(waits)-1)*95//100],
                        maximum_wait_us=max_wait,misses=len(miss),first_miss=miss[0] if miss else None))
    emit(out/'audit/fixed_order_sensitivity.csv',rows)


def full_suffix(requests, receiver, applied, peak):
    """Independent full-tail check at the logged decision under its service assumptions."""
    x=receiver['admission_transfer']
    donor=receiver['transfer_from']
    candidate=next(g for g in x['donors'] if g['tag']==donor)
    t=x['lock_acquired_ns']
    first=candidate['range_first_tag']
    finish=candidate['begin_us']
    active=set(applied)
    active.remove(donor)
    active.add(receiver['tag'])
    bad=None
    for job in requests[first-1:]:
        tag=job['tag']
        if tag not in active or job.get('dispatch_ns',t+1)<t:
            continue
        if job.get('status')=='missing_or_late_sample' and job.get('input_end_ns',t+1)<t:
            continue
        release=job['release_ns']//1000
        due=release+30000
        ready=release+24000
        if job.get('visible_ns',t+1)<=t:
            ready=max(ready,job['ready_ns']//1000)
            due=min(due,job['cutoff_ns']//1000-6000)
        service=candidate['service_us'] if tag<=candidate['range_end_tag'] else peak
        finish=max(finish,ready)+service
        if finish>=due:
            bad=tag
            break
    return dict(fits=bad is None,first_failed=bad,inspected=len(requests)-first+1)


def evaluate(folder,out,verify=False):
    detail=out/folder.name
    detail.mkdir(parents=True,exist_ok=True)
    audit(folder,detail)
    result=read(detail/'audit.json')
    scored=result['runs']
    frozen=read(folder/'gate3_freeze.json')
    by_id={x['id']:x for x in frozen['rows']}
    actions=[]; runs=[]; identity=[]; chain=[]
    for run in scored:
        trial=folder/run['id']
        row=by_id[run['id']]
        info=dict(id=run['id'],arm=run['arm'],block=run['block'],condition=run['condition'],
            finished=run.get('finished'),timing=run.get('timing'),contact=run.get('contact'),
            min_cm=run.get('min_cm'),bend_cm=run.get('bend_cm'),dpu_us=run.get('dpu_us'),
            wait95_ms=run.get('wait95_ms'),peak_api_180_pct=run.get('peak_api_180_pct'),
            adoption=run.get('adoption'),max_inter_adoption_ms=run.get('max_inter_adoption_ms'),
            dpu_service_us=run.get('busy_20_us'),queue=run.get('queue'),
            initial_offered=run.get('offered'),effective_planned=run.get('planned'),on_time=run.get('on_time'),
            withdrawals=run.get('withdrawals'),mandatory=run.get('mandatory'),
            mandatory_on_time=run.get('mandatory_on_time'))
        runs.append(info)
        if not all((trial/f'{k}.json').exists() for k in ('result','adoption_wire','start_clock','adoption_audit')):
            info.update(unknown=True, failure=read(trial/'failure.json').get('error')
                        if (trial/'failure.json').exists() else 'missing_complete_trace')
            continue
        board,wire,start,cfg=(read(trial/f'{k}.json') for k in ('result','adoption_wire','start_clock','config'))
        marker=read(folder/'positions'/f'{run["id"]}.json')
        if not marker['nonce']==start['trial_id']==cfg['trial_id'] or (
                cfg['trial_command_base']!=command_base(marker['nonce'],cfg.get('trial_command_span',8192))):
            raise ValueError('trial namespace differs from first-run marker')
        good,bad=reconcile(board,wire,marker['nonce'],start['release_origin_ns'],cfg['trial_command_base'])
        if read(trial/'adoption_audit.json')!=good:
            raise ValueError('saved journal does not equal independent trial join')
        origin=board['server_origin_ns']
        per=status(good,bad,row['case'],origin)
        episodes={v:x for v,x in per.items() if x['gap'] or x['unestablished'] or x['anomalies']}
        joined={j['id']:j for a in good.values() for j in a['events']}
        info.update(unknown=False,disputed=len(bad),aircraft_gaps=sum(x['gap'] for x in episodes.values()),
                    unestablished=sum(x['unestablished'] for x in episodes.values()),installed=0,
                    received=0,donor_resumed=0,transfer_opportunities=0)
        identity.extend(dict(run=run['id'],**q) for q in bad)
        chain.extend(dict(run=run['id'],vehicle=v,**r) for v,r in episodes.items())
        req=board['requests']
        enabled={j['tag'] for j in req if not j.get('optional')}
        edited=[(j['admission_transfer']['lock_acquired_ns'],j) for j in req if 'transfer_from' in j]
        edited.extend((j['recovery_admission']['at_ns'],j) for j in req if j['status']=='recovery_withdrawn')
        rechecked={}
        for _,j in sorted(edited,key=lambda r:r[0]):
            if 'transfer_from' in j:
                rechecked[j['tag']]=full_suffix(req,j,enabled,cfg['case']['recovery']['reserve_service_us'])
                enabled.remove(j['transfer_from'])
                enabled.add(j['tag'])
            else:
                enabled.remove(j['tag'])
        next_by_lane={(a['vehicle'],a['release_ms']):a['tag'] for a in req}
        for receiver in (j for j in req if 'admission_transfer' in j):
            x=receiver['admission_transfer']
            for observation in (x['receiver'],*x['donors']):
                if not observation['valid']:
                    continue
                visible=observation['visible_ns']
                old=req[observation['version']-1]
                if (visible>x['freeze_ns'] or
                    not observation['stamp_earliest_ns']<=observation['stamp_latest_ns']<=visible or
                    x['lock_acquired_ns']-observation['stamp_earliest_ns']>36_000_000 or
                    old['vehicle']!=req[observation['tag']-1]['vehicle'] or
                    old.get('receipt_ns',visible+1)>observation['observation_start_ns']):
                    raise ValueError('online decision used an unconfirmed or future observation')
            info['transfer_opportunities']+=1
            summary=dict(run=run['id'],block=run['block'],condition=run['condition'],
                         vehicle=receiver['vehicle'],tag=receiver['tag'],
                         release_ms=receiver['release_ms'],**x)
            actions.append(summary)
            if not x['installed']:continue
            donor=req[receiver['transfer_from']-1]
            target_tag=receiver['tag']
            donor_tag=donor['tag']
            next_tag=next_by_lane[donor['vehicle'],donor['transfer_successor_ms']]
            next_job=req[next_tag-1]
            if donor['transfer_to']!=target_tag or donor.get('command_send_ns') or (
                    next_job['recovery_role']=='extra' or
                    x['freeze_ns']>=min(donor['release_ns'],receiver['release_ns'])):
                raise ValueError('invalid transfer journal')
            info['installed']+=1
            info['received']+=target_tag in joined and receiver['status']=='adopted'
            info['donor_resumed']+=next_tag in joined and next_job['status']=='adopted'
            summary.update(donor=donor['vehicle'],donor_tag=donor_tag,donor_release_ms=donor['release_ms'],
                target_adopt_ns=joined[target_tag]['adopted_ns']-origin if target_tag in joined else None,
                donor_successor=next_tag,donor_successor_adopt_ns=joined[next_tag]['adopted_ns']-origin
                if next_tag in joined else None,donor_hold_earliest_ns=donor['transfer_held_early_ns']+HOLD_NS,
                nudge_api_us=receiver.get('dpu_run_us'),target_status=receiver['status'],
                donor_successor_status=next_job['status'],
                donor_previous_tag=next(a['version'] for a in x['donors'] if a['tag']==donor_tag),
                full_tail_check=rechecked[receiver['tag']])
    emit(detail/'online_runs.csv',runs)
    emit(detail/'online_actions.csv',actions)
    emit(detail/'same_table_decision_changes.csv',decision_changes(actions))
    emit(detail/'identity_anomalies.csv',identity)
    emit(detail/'continuity_by_aircraft.csv',chain)
    paired=pair_results(folder,result['pairs'],runs,actions)
    emit(detail/'online_pairs.csv',paired)
    write_json(detail/'online_audit.json',dict(runs=runs,actions=actions,identity_issues=identity,
                                               pairs=paired,contrasts=aggregate(paired)))
    if verify:
        verify_scores(folder,detail)


def decision_changes(actions):
    by_key=defaultdict(list)
    for action in actions:
        by_key[action['block'],action['vehicle'],action['release_ms']].append(action)
    result=[]
    for (block,vehicle,release),joined in by_key.items():
        for a in joined:
            if not a['installed'] or a['fixture']:
                continue
            for b in joined:
                if a['condition']==b['condition'] or b['installed'] or not b['receiver']['valid']:
                    continue
                peer=next((d for d in b['donors'] if d['tag']==a['donor_tag'] and d['valid']),None)
                if peer is None:
                    continue
                actual=next(q for q in a['donors'] if q['tag']==a['donor_tag'])
                result.append(dict(block=block,vehicle=vehicle,release_ms=release,
                    installed_run=a['run'],held_run=b['run'],donor=a['donor'],
                    target_m_when_installed=a['receiver']['margin_m'],target_m_when_held=b['receiver']['margin_m'],
                    donor_m_when_installed=actual['margin_m'],donor_m_when_held=peer['margin_m'],
                    target_rate_when_installed=a['receiver']['error_rate_mps'],
                    target_rate_when_held=b['receiver']['error_rate_mps'],
                    donor_rate_when_installed=actual['error_rate_mps'],donor_rate_when_held=peer['error_rate_mps'],
                    held_reason=peer['reason'],target_adopt_ns=a['target_adopt_ns'],
                    donor_successor_adopt_ns=a['donor_successor_adopt_ns']))
    return result


def pair_results(folder,pairs,runs,actions):
    order={(r['block'],r['condition'],r['arm']):r for r in runs}
    by_run={r['id']:[] for r in runs}
    for a in actions:
        if a['installed']:
            by_run[a['run']].append(a['donor'])
    margins={}
    for r in runs:
        p=folder/r['id']/'measurement.json'
        margins[r['id']]={(q['vehicle'],q['gate']):q['cm']
                          for q in read(p).get('gate_points',[])} if p.exists() else {}
    output=[]
    for p in pairs:
        block,cond=p['block'],p['condition']
        a=order[block,cond,p['reference']]
        b=order[block,cond,p['arm']]
        aa,bb=margins[a['id']],margins[b['id']]
        comparable=p['finished_pair'] and p['wind_ok'] and not (a.get('disputed') or b.get('disputed'))
        changed=[(bb[k]-aa[k],k[0]) for k in bb.keys()&aa.keys()
                 if k[1]==3 and k[0] in by_run[b['id']]] if comparable else []
        worst,vehicle=min(changed,default=(None,None))
        output.append(dict(p,reference_id=a['id'],action_id=b['id'],comparable=comparable,
            cm_gain=p['min_cm_delta'] if comparable else None,
            bend_improvement_cm=-p['common_bend_cm'] if comparable and p['common_bend_cm'] is not None else None,
            dpu_percent=100*p['dpu_us_delta']/p['dpu_us_before'] if comparable and p['dpu_us_before'] else None,
            worst_gate3_donor_cm=worst,worst_gate3_donor=vehicle,
            b_transfer_count=b.get('installed'),b_withdrawn=b.get('withdrawals')))
    return output


def aggregate(pairs):
    ret={}
    for a,b in sorted({(p['reference'],p['arm']) for p in pairs}):
        group=[p for p in pairs if p['reference']==a and p['arm']==b]
        qualify=[p for p in group if p['comparable']]
        stats=dict(total=len(group),comparable=len(qualify),strict=sum(p['strict'] for p in qualify))
        for name, rows in (('complete',qualify),('strict_only',[p for p in qualify if p['strict']])):
            objects={}
            for key in ('cm_gain','bend_improvement_cm','dpu_percent','bottom5_cm_delta'):
                seen=[p for p in rows if p[key] is not None]
                blocks=defaultdict(list)
                for p in seen:blocks[p['block']].append(p[key])
                means={k:mean(v) for k,v in blocks.items()}
                leave={k:mean(v for j,v in means.items() if j!=k) for k in means if len(means)>1}
                winds={}
                for weather in ('calm','wind+','wind-'):
                    arrow=[p[key] for p in seen if p['condition']==weather]
                    winds[weather]=dict(n=len(arrow),mean=mean(arrow) if arrow else None,
                                        positive=sum(v>0 for v in arrow),negative=sum(v<0 for v in arrow))
                objects[key]=dict(n=len(seen),positive=sum(p[key]>0 for p in seen),
                                  negative=sum(p[key]<0 for p in seen),
                                  layout_mean=mean(means.values()) if means else None,
                                  layouts=means,leaving_one_out=leave,weather=winds)
            stats[name]=objects
        ret[f'{b}-{a}']=stats
    return ret


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=('history','technical','development','formal','verify'))
    p.add_argument('root',type=Path)
    a=p.parse_args()
    if a.action in ('history','verify'):
        historical(a.root)
        matrix(a.root)
    if a.action=='verify':
        for stage in ('technical','development','formal'):
            evaluate(a.root/stage,a.root/'recompute',True)
    elif a.action!='history':
        evaluate(a.root/a.action,a.root/'analysis')
