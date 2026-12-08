"""Recalculate whole-route gust tests from original board, wind and AirSim logs."""
import argparse
from math import hypot
from pathlib import Path
from statistics import mean, median

from .fullroute_plan import SPEED, VEHICLES, gates, reference, write_json
from .gate_wind_study import load_trial
from .joint_policy_acceptance import inspect
from .route_gust import settings
from .run_exit_period import aligned_state, difference, next_gate_time
from .run_fullroute import read
from .run_single_period_contrast import digest


MS = 1_000_000
FILES = ('config.json','result.json','wind.json','adoption_audit.json','tracks.json','gates.json',
         'joint_score.json','failure.json','board.stdout','board.log')


def wind_evidence(wind, tracks, origin, spec, limit):
    rows = [r for r in wind['rpc'] if 'target_ms' in r]
    cleanup = [r for r in wind['rpc'] if r.get('cleanup')]
    steps = []
    for r in rows:
        when = r['returned_ns']
        state = aligned_state(tracks['Drone2'],when,when+50*MS,60*MS)
        steps.append(dict(target_ms=r['target_ms'],call_ms=(r['started_ns']-origin)/MS,
                          return_ms=(when-origin)/MS,vector=r['wind'],sim_ns=state['sim_ns'] if state else None))
    expected = spec['wind']
    aligned = [[r['target_ms'],r['vector']] for r in steps] == expected == wind['schedule']
    lag = max((abs(r['return_ms']-r['target_ms']) for r in steps),default=None)
    cleared = (aligned and len(cleanup)==1 and list(cleanup[0]['wind'])==[0.,0.,0.]
               and not hypot(*steps[-1]['vector'][:2]) and cleanup[0]['returned_ns']>=rows[-1]['returned_ns'])
    valid = (not wind['error'] and wind['origin_ns']==origin and cleared and lag is not None and lag<=limit
             and all(r['call_ms']<=r['return_ms'] for r in steps))
    return dict(valid=valid,max_error_ms=lag,steps=steps,cleanup_zero=cleared,
                cleanup_ms=(cleanup[0]['returned_ns']-origin)/MS if cleanup else None)


def probe(tracks, origin, case, steps, wave):
    ux,uy,_ = wave[4][1]
    ux,uy = ux/4.,uy/4.
    stamps = [steps[1]['return_ms']-200, steps[1]['return_ms'], steps[4]['return_ms']+300,
              steps[-1]['return_ms']+300]
    states = {}
    for i,v in enumerate(VEHICLES):
        def observe(t):
            host = origin+round(t*MS)
            s = aligned_state(tracks[v],host,host+60*MS,70*MS)
            if s is None:
                return None
            x,y,_ = s['position']
            route_t = max(0.,x/SPEED)
            layout = case['layouts'][i]
            s.update(ms=t, progress_s=route_t, y_err_cm=100*(y-float(reference(layout,route_t)[1])),
                     lateral_speed_mps=s['velocity'][1], side_pos_m=ux*x+uy*y,
                     side_speed_mps=ux*s['velocity'][0]+uy*s['velocity'][1],
                     bend=next((k for k,(a,b) in enumerate(case['bends'][i],1) if a<=route_t<=b),None))
            return s
        states[v] = dict(zip(('before','onset','gust','after'),map(observe,stamps)))
    return states


def trial(folder, plan, spec):
    try:
        score = inspect(folder)
        if 'error' in score:
            return score
        cfg = read(folder/'config.json')
        arm = spec['arm']
        expected_case = {**plan['case'],'initial_offsets':spec['initial']}
        assert cfg['case'] == expected_case and cfg['layouts'] == plan['case']['layouts']
        assert cfg['jobs'] == plan['arms'][arm] and cfg['joint18'] == settings(plan,arm)
        assert cfg['budget_us'] == plan['budget_us'] and cfg['report_origin'] is True
        raw,tracks,adopted = load_trial(folder)
        origin = raw['server_origin_ns']
        assert len(adopted)==score['on_time']
        w = wind_evidence(read(folder/'wind.json'),tracks,origin,spec,plan['checks']['step_error_ms'])
        wind_state = probe(tracks,origin,plan['case'],w['steps'],plan['wave']) if w['valid'] else {}
        all_gates = []
        for i,v in enumerate(VEHICLES):
            for k,(gate,margin) in enumerate(zip(gates(plan['case'],i),score['per_plane'][v]['gate_margins_cm']),1):
                time = next_gate_time(tracks[v],gate,origin)
                all_gates.append(dict(aircraft=v,gate=k,margin_cm=margin,ms=time))
        crossed = [g for g in all_gates if g['margin_cm'] is not None]
        target = next(g for g in all_gates if g['aircraft']=='Drone2' and g['gate']==3)
        tight = min(crossed,key=lambda g:g['margin_cm']) if len(crossed)==len(all_gates) else None
        def first_gates(step):
            return {v:next((g for g in crossed if g['aircraft']==v and g['ms'] is not None and
                            g['ms']>=w['steps'][step]['return_ms']),None) for v in VEHICLES} if w['valid'] else {}
        return dict(score,arm=arm,direction=spec['direction'],wind=w,wind_state=wind_state,gates=all_gates,
                    tightest=tight,target=target,first_gate_after_onset=first_gates(1),first_gate_after_clear=first_gates(-1),
                    crossings=len(crossed),budget_pct=100*score['dpu_us']/plan['budget_us'])
    except (AssertionError,ValueError,KeyError,IndexError,TypeError,OSError,StopIteration) as err:
        return dict(error=repr(err) or str(err))


def technical(trials, manifest):
    pos,neg = [trials[f'smoke_{s}_C'] for s in ('pos','neg')]
    passed = all('error' not in r and r['wind']['valid'] and r['flight_complete'] and
                 r['clock_consistent'] and r['on_time']==r['planned'] and r['budget_met'] for r in trials.values())
    projection = {}
    if passed:
        for v in VEHICLES:
            p,n = pos['wind_state'][v],neg['wind_state'][v]
            passed &= all(q is not None for q in (*p.values(),*n.values()))
            if p['before'] and n['before'] and p['gust'] and n['gust']:
                projection[v] = 100*((p['gust']['side_pos_m']-p['before']['side_pos_m'])-
                                     (n['gust']['side_pos_m']-n['before']['side_pos_m']))
        passed &= len(projection)==3 and sum(x>.5 for x in projection.values())>=2
        passed &= all(r['added_updates']>0 and r['contested']>0 for r in (pos,neg))
    return dict(passed=bool(passed),gust_pos_minus_neg_projection_cm=projection,trials=trials,evidence=manifest)


def subtract(a,b):
    return None if a is None or b is None else a-b


def compare(block, condition, results, plan):
    name = f'{block:02d}_{condition}_'
    a,c = [results[name+k] for k in ('A','C')]
    pair = dict(block=block,condition=condition,A=name+'A',C=name+'C',technical_ok=False)
    if 'error' in a or 'error' in c:
        return dict(pair,errors={k:r['error'] for k,r in zip(('A','C'),(a,c)) if 'error' in r})
    aw,cw = a['wind'],c['wind']
    alike = len(aw['steps'])==len(cw['steps']) and all(
        (p['target_ms'],p['vector'])==(q['target_ms'],q['vector']) for p,q in zip(aw['steps'],cw['steps']))
    wind_gap = max((abs(p['return_ms']-q['return_ms']) for p,q in zip(aw['steps'],cw['steps'])),default=None) if alike else None
    technical_ok = aw['valid'] and cw['valid'] and wind_gap is not None and wind_gap<=plan['checks']['pair_error_ms']
    def clearance(r):
        return r['tightest']['margin_cm'] if r['tightest'] else None
    initial = {v:difference(a['initial'][v],c['initial'][v]) if v in a['initial'] and v in c['initial'] else None
               for v in VEHICLES}
    def local_deltas(key):
        return {v:subtract(c[key][v]['margin_cm'],a[key][v]['margin_cm']) if a[key].get(v) and c[key].get(v) and
                a[key][v]['gate']==c[key][v]['gate'] else None for v in VEHICLES}
    return dict(pair,technical_ok=technical_ok,wind_gap_ms=wind_gap,initial_difference=initial,
                margin_delta_cm=subtract(clearance(c),clearance(a)),bend_delta_cm=subtract(c['team_bend_cm'],a['team_bend_cm']),
                dpu_delta_us=c['dpu_us']-a['dpu_us'],dpu_delta_pct=100*(c['dpu_us']-a['dpu_us'])/a['dpu_us'] if a['dpu_us'] else None,
                target_delta_cm=subtract(c['target']['margin_cm'],a['target']['margin_cm']),
                after_onset_delta_cm=local_deltas('first_gate_after_onset'),after_clear_delta_cm=local_deltas('first_gate_after_clear'))


def example(folder, plan, trials):
    # Use the first gust trial with a Drone2 update change and logged EDF reversal before gate 3.
    fallback = None
    for name,spec in plan['trials'].items():
        if spec['arm']!='C' or spec['condition']!='gust' or 'error' in trials[name]:
            continue
        t = trials[name]
        if not t['wind']['valid'] or t['target']['ms'] is None:
            continue
        start = t['wind']['steps'][1]['return_ms']
        stop = t['target']['ms']
        raw,tracks,adopted = load_trial(folder/name)
        index = {r['tag']:r for r in raw['requests']}
        origin = raw['server_origin_ns']
        timeline = []
        for r in raw['requests']:
            d = r.get('joint_decision',{})
            if r['vehicle']!='Drone2' or d.get('status')!='installed':
                continue
            sample = (d['sample_server_ns']-origin)/MS
            tags = ([d['mid_tag']] if d['calls']==2 else [])+[d['end_tag']]
            if start<=sample and all(tag in adopted and adopted[tag]<=stop for tag in tags):
                timeline.append(dict(source=r['tag'],group=d['group'],growth_mps=d['growth_mps'],sample_ms=sample,
                                     receipt_ms=r['receipt_ns']/MS,decision_us=d['decision_us'],updates=d['calls'],
                                     commands=[dict(tag=k,adopted_ms=adopted[k],model=index[k]['inferred_model']) for k in tags]))
        if not timeline:
            continue
        dispatch = [r for r in t['dispatch_examples'] if r['complete_ready_set'] and
                    start<=r['first']['device_ms']<=stop and
                    'Drone2' in (r['first']['aircraft'],r['edf_first']['aircraft'])]
        timeline.sort(key=lambda r:(r['updates']!=2,r['sample_ms']))
        action = timeline[0]
        chosen_dispatch = min(dispatch,key=lambda r:abs(r['first']['device_ms']-action['commands'][0]['adopted_ms']),default=None)
        base = name[:-1]+'A'
        paths = {}
        for key in (base,name):
            if 'error' in trials[key]:
                continue
            r,ts,_ = (raw,tracks,adopted) if key==name else load_trial(folder/key)
            series = []
            for s in ts['Drone2']:
                ms = (s['host_ns']-r['server_origin_ns'])/MS
                if 17650<=ms<=stop+200:
                    x,y,_ = s['position']
                    series.append([ms,100*(y-float(reference(plan['case']['layouts'][1],max(0.,x/SPEED))[1])),s['velocity'][1]])
            paths[key[-1]] = series
        item = dict(trial=name,target=t['target'],wind=t['wind'],action=action,dispatch=chosen_dispatch,tracking=paths,
                    baseline_target=trials[base].get('target'))
        if chosen_dispatch:
            return item
        if fallback is None:
            fallback = item
    return fallback


def summarize(pairs):
    result = {}
    for kind in ('zero','gust','gust_minus_zero'):
        subset = [r for r in pairs if r['condition']==kind]
        result[kind] = {}
        for field,sign in (('margin_delta_cm',1),('bend_delta_cm',-1),('dpu_delta_us',-1),('target_delta_cm',1)):
            data = [r[field] for r in subset if r.get(field) is not None]
            result[kind][field] = dict(n=len(data),mean=mean(data) if data else None,median=median(data) if data else None,
                                      favorable=sum(sign*x>0 for x in data))
    return result


def audit(folder, output):
    source = folder/'route_gust_freeze.json'
    plan = read(source)
    results = {k:trial(folder/k,plan,spec) for k,spec in plan['trials'].items()}
    manifest = {p.relative_to(folder).as_posix():digest(p) for k in plan['trials'] for name in FILES
                if (p:=folder/k/name).is_file()}
    if plan['phase']=='preflight':
        verdict = technical(results,manifest)
    else:
        pairs = [compare(i,k,results,plan) for i in range(1,7) for k in ('zero','gust')]
        keys = ('margin_delta_cm','bend_delta_cm','dpu_delta_us','target_delta_cm')
        extra = [dict(block=z['block'],condition='gust_minus_zero',technical_ok=z['technical_ok'] and g['technical_ok'],
                      **{k:subtract(g.get(k),z.get(k)) for k in keys}) for z,g in zip(pairs[::2],pairs[1::2])]
        all_pairs = pairs+extra
        verdict = dict(planned=len(results),attempted=sum((folder/k).is_dir() for k in results),trials=results,
                       pairs=all_pairs,summary=summarize(all_pairs),technical_summary=summarize([r for r in all_pairs if r['technical_ok']]),
                       timeline=example(folder,plan,results),evidence=manifest)
    write_json(output,dict(verdict,freeze_sha=digest(source)))
    if plan['phase']=='preflight' and not verdict['passed']:
        raise SystemExit('read the technical audit before running formal trials')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    audit(args.folder,args.output)
