"""Audit actual command adoption, alternative dispatch and matched aircraft effects."""
import argparse
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from statistics import median

from .dispatch_duel import MS, config
from .fullroute_plan import VEHICLES, gates, write_json
from .joint_policy_acceptance import inspect
from .route_gust_audit import FILES, wind_evidence
from .run_exit_period import next_gate_time
from .run_fullroute import read
from .run_single_period_contrast import digest


GROUPS=('straight/other','straight/outward','entry/other','entry/outward','exit/other','exit/outward')


def replay_choice(plan,decision,inputs):
    mse=plan['phase_mse'][GROUPS[decision['group']]]
    growth=decision['growth_mps']
    scores=[]
    for key,info in plan['costs'].items():
        service=info['service_us']+80
        for n in (1,2):
            cost=n*info['api_us']
            if (cost>inputs['room_us'] or service>inputs['end_service_us'] or
                    (n==2 and service>inputs['mid_service_us'])):
                continue
            drift=growth*(.180/n)/.08
            fit=mse[key]/mse['5']+drift*drift+plan['price_per_100us']*cost/100.
            scores.append((fit,cost,n,int(key)))
    return min(scores)[2:] if scores else (0,0)


def selector(jobs, now, precision):
    ordered=sorted(jobs,key=lambda j:(j['cutoff_ps_ns']//precision,j['ready_ps_ns']//precision,j['owner']))
    first=ordered[0]['tag']
    best=float('inf')
    allowed=set()
    for perm in permutations(ordered):
        remaining=0
        loss=0.
        for j in perm:
            remaining+=j['service_us']
            if now//precision+(remaining+6000)*1000//precision>=j['cutoff_ps_ns']//precision:
                break
            loss+=j['weight']*remaining
        else:
            allowed.add(perm[0]['tag'])
            if loss<best:
                first=perm[0]['tag']
                best=loss
    return first,allowed


def audit_events(raw,journal):
    origin=raw['server_origin_ns']
    index={(v,e['id']):e for v,j in journal.items() if j.get('enabled') and j.get('vehicle')==v for e in j['events']}
    result={}
    for r in raw['requests']:
        e=index.get((r['vehicle'],r['tag']),{})
        if (e.get('accepted') and e.get('adopted_ns') and 'cutoff_ns' in r and
                e['expires_ns']==origin+r['cutoff_ns'] and e['previous']==r['sample_adopted_id'] and
                e['received_ns']<=e['taken_ns']<=e['adopted_ns']):
            result[r['tag']]=e
    return result


def time_row(r,event,origin):
    out={k:r.get(k) for k in ('tag','vehicle','release_ms','inferred_model','status')}
    for k in ('ready_ns','dpu_start_ns','dpu_done_ns','command_send_ns','receipt_ns','cutoff_ns','command_rpc_return_ns'):
        out[k[:-3]+'_ms']=r[k]/MS if k in r else None
    out['sample_ms']=(r['sample_server_ns']-origin)/MS if 'sample_server_ns' in r else None
    for key in ('received','taken','adopted'):
        out[key+'_ms']=(event[key+'_ns']-origin)/MS if event else None
    out['on_time']=bool(event and event['adopted_ns']<=event['expires_ns'])
    return out


def key(r):
    return f"{r['vehicle']}@{r['release_ms']}"


def check_trials(folder,plan,spec):
    path=folder/'result.json'
    if not path.is_file():
        err=folder/'failure.json'
        return dict(error=read(err)['error'] if err.exists() else 'raw board result missing')
    try:
        score=inspect(folder)
        mode=spec['dispatch']
        cfg=read(folder/'config.json')
        assert cfg['joint18']==config(plan,mode) and cfg['jobs']==plan['arms']['C'] and cfg['budget_us']==plan['budget_us']
        assert cfg['case']=={**plan['case'],'initial_offsets':spec['initial']}
        raw=read(path)
        assert raw['joint_dispatch']==mode and raw['ready_policy']=='joint18_v1'
        events=audit_events(raw,read(folder/'adoption_audit.json'))
        tracks=read(folder/'tracks.json')
        origin=raw['server_origin_ns']
        assert sum(e['adopted_ns']<=e['expires_ns'] for e in events.values())==score['on_time']
        wind=wind_evidence(read(folder/'wind.json'),tracks,origin,spec,plan['checks']['step_error_ms'])
        rows={r['tag']:r for r in raw['requests']}
        timestamps={key(r):time_row(r,events.get(tag),origin) for tag,r in rows.items() if r['status']!='unused_opportunity'}
        counters=Counter()
        exposure=defaultdict(list)
        contests=[]
        for tag,r in rows.items():
            snap=r.get('dispatch_snapshot')
            if not snap:
                assert r.get('ready_count',0)<2
                continue
            jobs=snap['jobs']
            assert len(jobs)==r['ready_count']
            assert all(x['ready_ps_ns']<=snap['time_ps_ns'] for x in jobs)
            edf=min(jobs,key=lambda j:(j['cutoff_ps_ns'],j['ready_ps_ns'],j['tag']))['tag']
            sigma,allowed=selector(jobs,snap['time_ps_ns'],1000)
            precise,_=selector(jobs,snap['time_ps_ns'],1)
            unweighted,_=selector([dict(x,weight=1.) for x in jobs],snap['time_ps_ns'],1000)
            assert r['edf_first_tag']==edf and tag==(edf if mode=='edf' else sigma)
            counters['contested']+=1
            different=edf!=sigma
            kind=('rounding_or_tie' if precise==edf or not allowed else
                  'service_alone' if unweighted==sigma else 'weighted') if different else 'same'
            counters[kind]+=1
            counters['different']+=different
            counters['guard_excluded_some_firsts']+=bool(allowed and len(allowed)<len(jobs))
            counters['no_feasible_order']+=not allowed
            # Only call a reordering a delay to the EDF first when the actual sigma run made it wait.
            if different:
                counters['real_reversal']+=mode=='sigma'
            entry=dict(first=key(r),edf=key(rows[edf]),sigma=key(rows[sigma]),cause=kind,
                       complete_set=sorted(key(rows[e['tag']]) for e in jobs),time_ps_ns=snap['time_ps_ns'],
                       candidates=[dict(e,**time_row(rows[e['tag']],events.get(e['tag']),origin)) for e in jobs])
            contests.append(entry)
            for e in jobs:
                exposure[key(rows[e['tag']])].append(len(contests)-1)
        critical={key(k):dict(timestamps[key(k)],gate=k['gate'],contest_entries=exposure[key(k)]) for k in plan['keys']
                  if key(k) in timestamps}
        assert len(critical)==len(plan['keys'])
        timing=sorted(r['dispatch_choice_ns'] for r in rows.values() if 'dispatch_choice_ns' in r and r.get('ready_count',0)>1)
        phase={}
        for i,v in enumerate(VEHICLES):
            for j,g in enumerate(gates(plan['case'],i),1):
                m=score['per_plane'][v]['gate_margins_cm'][j-1]
                if m is not None:
                    phase[v,j]=[m,next_gate_time(tracks[v],g,origin),v,j]
        tight=min(phase.values()) if len(phase)==12 else None
        choices=[r['joint_decision'] for r in rows.values() if 'joint_decision' in r]
        counts=dict(Counter(f"{d['calls']}/{d['model']}" for d in choices))
        replayed=0
        for r in rows.values():
            if 'joint_decision' in r:
                d=r['joint_decision']
                assert replay_choice(plan,d,r['joint_inputs'])==(d['calls'],d['model'])
                replayed+=1
        return dict(score,mode=mode,wind=wind,critical=critical,contests=contests,counts=dict(counters),
                    all_commands=timestamps,clock_width_ms=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])/MS,
                    minimum_gate=tight,choices=counts,replayed_choices=replayed,dispatch_overhead_ns=dict(n=len(timing),
                    p50=median(timing) if timing else None,p99=timing[int(.99*(len(timing)-1))] if timing else None,
                    max=max(timing,default=None)))
    except (AssertionError,ValueError,KeyError,IndexError,TypeError,OSError) as exc:
        import traceback
        return dict(error=repr(exc),origin=traceback.format_exc().splitlines()[-3:])


def adoption_gain(e,s,edf,sigma):
    if e['adopted_ms'] is None or s['adopted_ms'] is None:
        return None,None
    gain=(e['adopted_ms']-e['release_ms'])-(s['adopted_ms']-s['release_ms'])
    interval=[gain-edf['clock_width_ms'],gain+sigma['clock_width_ms']] if edf['clock_consistent'] and sigma['clock_consistent'] else None
    return gain,interval


def stages(e,s):
    parts=(('release_input','release_ms','ready_ms'),('device_wait','ready_ms','dpu_start_ms'),
           ('dpu','dpu_start_ms','dpu_done_ms'),('board_after_dpu','dpu_done_ms','command_send_ms'),
           ('to_receiver','command_send_ms','received_ms'),('receiver_queue','received_ms','taken_ms'),
           ('take_to_adoption','taken_ms','adopted_ms'))
    return {name:(e[hi]-e[lo])-(s[hi]-s[lo]) if None not in (e[lo],e[hi],s[lo],s[hi]) else None
            for name,lo,hi in parts}


def effects(e,s):
    if not all(s.get(f) is not None and e.get(f) is not None for f in ('ready_ms','dpu_start_ms')):
        return None
    a,b=e['adopted_ms'],s['adopted_ms']
    def change(first,last):
        return (s[last]-s[first])-(e[last]-e[first]) if None not in (s[first],s[last],e[first],e[last]) else None
    return dict(wait_extra_ms=change('ready_ms','dpu_start_ms'),ready_to_adopt_extra_ms=change('ready_ms','adopted_ms'),
                sample_to_adopt_extra_ms=change('sample_ms','adopted_ms'),
                edf_slack_ms=e['cutoff_ms']-a if a is not None else None,
                sigma_slack_ms=s['cutoff_ms']-b if b is not None else None)


def pair(trials,block,wind,plan):
    prefix=f'{block:02d}_{wind}_'
    edf,sigma=(trials[prefix+k] for k in ('edf','sigma'))
    out=dict(block=block,condition=wind)
    if 'error' in edf or 'error' in sigma:
        return dict(out,errors=[r.get('error') for r in (edf,sigma)])
    ew,sw=edf['wind'],sigma['wind']
    wgap=max((abs(a['return_ms']-b['return_ms']) for a,b in zip(ew['steps'],sw['steps'])),default=None)
    matched=ew['valid'] and sw['valid'] and wgap is not None and wgap<=plan['checks']['pair_error_ms']
    keys=[]
    for k in edf['critical']:
        e,s=edf['critical'][k],sigma['critical'][k]
        gain,interval=adoption_gain(e,s,edf,sigma)
        keys.append(dict(key=k,gain_ms=gain,interval_ms=interval,
                         direction='missing' if gain is None else 'earlier' if interval and interval[0]>0 else
                         'later' if interval and interval[1]<0 else 'unresolved',edf=e,sigma=s))
    companions=[]
    context=[]
    # Attribute queue reordering only when both flights exposed the exact same ready set with the same models.
    old=defaultdict(list)
    for e in edf['contests']:
        old[tuple(e['complete_set'])].append(e)
    for s in sigma['contests']:
        if s['sigma']==s['edf']:
            continue
        for e in old[tuple(s['complete_set'])]:
            a={key(v):v for v in e['candidates']}
            b={key(v):v for v in s['candidates']}
            if e['first']!=s['edf'] or any(a[t]['inferred_model']!=b[t]['inferred_model'] for t in a):
                continue
            fav,other=s['sigma'],s['edf']
            lift=effects(a[fav],b[fav]); cost=effects(a[other],b[other])
            if lift is None or cost is None:
                continue
            companions.append(cost)
            gain,interval=adoption_gain(a[fav],b[fav],edf,sigma)
            context.append(dict(favored=fav,peer=other,cause=s['cause'],set=s['complete_set'],
                                edf={t:a[t] for t in (fav,other)},sigma={t:b[t] for t in (fav,other)},
                                winner_gain_ms=gain,interval_ms=interval,favored_effects=lift,peer_effects=cost,
                                favored_stages=stages(a[fav],b[fav]),peer_stages=stages(a[other],b[other])))
            break
    gains=[k['gain_ms'] for k in keys if k['gain_ms'] is not None]
    med=median(gains) if gains else None
    ewgt=edf['clock_width_ms']; swgt=sigma['clock_width_ms']
    margin=sigma['minimum_gate'][0]-edf['minimum_gate'][0] if sigma['minimum_gate'] and edf['minimum_gate'] else None
    bend=sigma['team_bend_cm']-edf['team_bend_cm'] if None not in (sigma['team_bend_cm'],edf['team_bend_cm']) else None
    return dict(out,wind_ok=matched,wind_gap_ms=wgap,keys=keys,numerical=len(gains),median_gain_ms=med,
                median_interval_ms=[med-ewgt,med+swgt] if med is not None and edf['clock_consistent'] and sigma['clock_consistent'] else None,
                directions=dict(Counter(k['direction'] for k in keys)),
                contested_keys=sum(bool(k['edf']['contest_entries'] or k['sigma']['contest_entries']) for k in keys),
                flight=dict(margin_delta_cm=margin,bend_delta_cm=bend,dpu_delta_us=sigma['dpu_us']-edf['dpu_us']),
                mechanisms=context,peer_wait_median_ms=median(c['wait_extra_ms'] for c in companions) if companions else None)


def run(folder,output):
    manifest=folder/'dispatch_freeze.json'
    plan=read(manifest)
    trials={n:check_trials(folder/n,plan,spec) for n,spec in plan['trials'].items()}
    evidence={p.relative_to(folder).as_posix():digest(p) for n in trials for fn in FILES
              if (p:=folder/n/fn).is_file()}
    info=dict(planned=len(trials),attempted=sum((folder/n).is_dir() for n in trials),trials=trials,evidence=evidence,
              freeze_sha=digest(manifest))
    if plan['phase']=='preflight':
        info['passed']=all('error' not in r and r['flight_complete'] and r['on_time']==r['planned'] and r['clock_consistent'] and
                           r['wind']['valid'] and r['budget_met'] and r['added_updates']>0 and len(r['models'])>1 and
                           r['counts'].get('different',0)>0 for r in trials.values())
    else:
        info['pairs']=[pair(trials,i,w,plan) for i in range(1,7) for w in ('zero','gust')]
    write_json(output,info)
    if plan['phase']=='preflight' and not info['passed']:
        raise SystemExit('technical preflight requires review')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    run(a.folder,a.output)
