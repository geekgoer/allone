"""Gate 3 equal-count timing trials and frozen fleet schedules."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean, median

from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .gate_risk import gate_frame
from .gate_risk_trials import BUDGET_US, case, fly_row, prepare, route_table
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_study import table


ROOT=Path('controller_architecture_study/results')
OLD=ROOT/'central_gate_risk_v1_20261214_001'
ARMS=('B0','E-','E+','L-','L+','K3','K7')
MOVES={'E-':(1,-1),'E+':(1,1),'L-':(3,-1),'L+':(3,1),'M4-':(4,-1)}
PHASES=(('single',4.28),('reverse',4.44))


def ordered(jobs):
    return sorted(jobs,key=lambda j:(j['release_ms'],j['priority']))


def logical_table(c):
    return [dict(j,logical_job_id=f"{j['vehicle']}:{j['release_ms']}",
                 original_release_ms=j['release_ms']) for j in route_table(c)]


def midpoints(c,jobs,owner):
    plane=c['vehicles'].index(owner)
    g=round(c['gate_times'][plane][2]*1000)
    second=round(c['gate_times'][plane][1]*1000)
    times={j['release_ms']:j for j in jobs if j['vehicle']==owner}
    found=[t for t,j in sorted(times.items()) if g-720<=t<g and j['period_ms']==90 and
           t-90 in times and t+90 in times and
           times[t-90]['period_ms']==times[t+90]['period_ms']==180]
    if len(found)!=4:
        raise ValueError(f'{owner}: expected four true Gate 3 midpoints, found {found}')
    return [dict(number=i+1,t=t,left=t-90,right=t+90,freeze=t-145,gate3=g,gate2=second,
                 gate2_cover=second-720<=t<second) for i,t in enumerate(found)]


def roster(c,jobs,indices):
    lane=[c['vehicles'][i] for i in indices]
    names=[f'Drone{i+1}' for i in range(len(indices))]
    renames=dict(zip(lane,names))
    small=deepcopy(c)
    for key in ('layouts','offsets','bends','gate_times','score_spans_m','initial_phase_ms','initial_offsets'):
        small[key]=[c[key][i] for i in indices]
    small['vehicles']=names
    for key in ('geometry','gates'):
        small.pop(key,None)
    from .large_pool_flight import geometry
    geometry(small)
    mapped=[dict(j,vehicle=renames[j['vehicle']],priority=lane.index(j['vehicle'])) for j in jobs
            if j['vehicle'] in renames]
    return small,ordered(mapped),renames


def wind(g,direction,phase=0):
    t=g-1800+phase
    return [[t+delta,[0.,direction*level,0.]] for delta,level in
            ((-250,0),(0,1),(50,2),(100,3),(150,4),(1000,0))]


def active_signature(jobs):
    return {j['logical_job_id']:(j['vehicle'],j['model'],j['release_ms']) for j in jobs if not j.get('optional')}


def attach(c,jobs,windows,step,mode='observe',effects=None,error_method='progress'):
    output=[dict(j) for j in jobs]
    before=active_signature(output)
    for owner,w in windows:
        anchor=next(j for j in output if (j['vehicle'],j['release_ms'])==(owner,w['left']))
        old=next(j for j in output if (j['vehicle'],j['original_release_ms'])==(owner,w['t']))
        positions=[old['release_ms']]
        key=f"{w['shape']}/M{w['number']}"
        if mode in ('shadow','online') and key in (effects or {}):
            if old['model']!=16:
                raise ValueError('online equal-cost timing requires model 16')
            for t in (w['t']-step,w['t'],w['t']+step):
                if t in positions:
                    continue
                output.append(dict(old,release_ms=t,optional=True))
                positions.append(t)
        g=gate_frame(c,c['vehicles'].index(owner),3)
        center,normal,_,width,height=g
        anchor['risk_window']=dict(gate=3,center=center.tolist(),nx=normal[0],ny=normal[1],
            half_width=width,half_height=height,body=c['body_plus_margin_m'],
            key=key,nominal_ms=w['t'],nominal_gate_ms=w['gate3'],
            owner=owner,timing_release_slots=sorted(positions),active_release=old['release_ms'],right=w['right'])
    output=ordered(output)
    positions={(j['vehicle'],j['release_ms']):i for i,j in enumerate(output)}
    for j in output:
        if 'risk_window' not in j:
            continue
        w=j['risk_window']
        owner=w.pop('owner')
        w['timing_slots']=[positions[owner,t] for t in w.pop('timing_release_slots')]
        w['mid']=positions[owner,w.pop('active_release')]
        w['second']=positions[owner,w.pop('right')]
    if active_signature(output)!=before or len(before)!=sum(not j.get('optional') for j in output):
        raise ValueError('inactive positions changed the baseline')
    return dict(c,gate_risk=dict(enable=True,timing_mode=mode,error_method=error_method,
                               effects=effects or {},dispatch=False)),output


def conditional_row(c,baseline,target,arm,step,shape):
    windows=[dict(x,shape=shape) for x in midpoints(c,baseline,target)]
    n,sign=MOVES.get(arm,(3,0))
    win=windows[n-1]
    identity=next(j['logical_job_id'] for j in baseline if j['vehicle']==target and j['release_ms']==win['t'])
    jobs=[dict(j,release_ms=j['release_ms']+step*sign,
               model=int(arm[1]) if arm in ('K3','K7') else j['model'])
          if j['logical_job_id']==identity else j for j in baseline]
    before,after=map(active_signature,(baseline,jobs))
    if len(before)!=len(baseline) or before.keys()!=after.keys() or (
            {k for k in before if before[k]!=after[k]}!={identity} if arm not in ('B0','repeat') else before!=after):
        raise ValueError('development arms must differ in exactly one declared logical update')
    # All arms observe the same four windows. No online changes are allowed in these trials.
    case_and_jobs=attach(c,jobs,[(target,win) for win in windows],step)
    return case_and_jobs,identity,win


def development_rows(step,replication=None,technical=False):
    rows=[]
    if replication is None:
        defs=[(shape,level,d,101+i,i%3,w)
              for i,((shape,level),d,w) in enumerate(product(PHASES,(1,-1),(0,1)))]
    else:
        defs=[(shape,level+delta,d,123+i,i%3,u) for i,((shape,level),delta,d,u) in enumerate((
            (PHASES[0],-.13,-1,0),(PHASES[0],.12,1,1),
            (PHASES[1],-.13,1,0),(PHASES[1],.12,-1,1)))]
    for i,(shape,level,d,seed,local,gust) in enumerate(defs,1):
        full=case(45,(shape,level,d,seed))
        origin=(2,19,36,7,24,41,12,29)[i-1]
        indices=[(origin+15*k)%45 for k in range(3)]
        small,base,aliases=roster(full,logical_table(full),indices)
        target=f'Drone{local+1}'
        if technical:
            if i!=1:
                break
            arms=('B0','E-','force_early','force_late','force_reject')
        elif replication is not None:
            arms=replication[shape]
            arms=arms[(i-1)%4:]+arms[:(i-1)%4]
        else:
            arms=ARMS[(i-1)%7:]+ARMS[:(i-1)%7]
            if d==1:
                arms+=('repeat',)
        for order,arm in enumerate(arms,1):
            if arm.startswith('force_'):
                n=1
                w=dict(midpoints(small,base,target)[n-1],shape=shape)
                effect=dict(prior_ms=0,shift_ms=step if arm=='force_late' else -step,
                            min_error_ms=-1e4,max_error_ms=1e4,gain_cm=2.)
                c,jobs=attach(small,base,[(target,w)],step,'shadow' if arm=='force_reject' else 'online',
                              {f'{shape}/M1':[effect]})
                logical=next(x['logical_job_id'] for x in base if x['vehicle']==target and x['release_ms']==w['t'])
            else:
                (c,jobs),logical,w=conditional_row(small,base,target,arm,step,shape)
            dir_=d if gust else 0
            wind_phase=(120 if i%2==0 else -120) if replication is not None else 0
            rows.append(dict(id=f'dev_{i}_{arm}',block=i,order=order,arm=arm,shape=shape,
                direction=d,condition='gust' if gust else 'calm',case=c,jobs=jobs,target=target,gate=3,
                gate_ms=w['gate3'],window=w,logical_job_id=logical,roster=aliases,
                wind=wind(w['gate3'],dir_,wind_phase),wind_direction=dir_))
    return rows


def read_rows(folder):
    return read(folder/'gate3_freeze.json')['rows']


def freeze(folder,rows,stage,step,profile_path=None,**details):
    path=folder/'gate3_freeze.json'
    if path.exists():
        return
    prepare(folder,len(rows[0]['case']['vehicles']))
    copyfile(profile_path or OLD/'profile/profile.json',folder/'profile/profile.json')
    profile=read(folder/'profile/profile.json')
    for r in rows:
        c=r['case']
        budget=c['api_budget_us'] if c.get('fleet60_study') or c.get('fleet48_mode') else BUDGET_US
        checked=check_calendar(r['jobs'],profile,budget)
        r['admission']={k:v for k,v in checked.items() if k!='rows'}
    sources=('gate3_timing.py','gate3_timing_audit.py','resource_pipeline.hpp','run_joint_policy.py')
    identity={name:digest(Path(__file__).with_name(name)) for name in sources}
    write_json(path,dict(stage=stage,step_ms=step,rows=rows,source_sha256=identity,
                        profile_sha256=digest(folder/'profile/profile.json'),**details))


def campaign(out,args,client,profile):
    from .frozen_schedule import open_schedule, windows_memory

    frozen,rows=open_schedule(out/'gate3_freeze.json')
    if frozen['profile_sha256']!=digest(out/'profile/profile.json'):
        raise ValueError('frozen timing profile changed')
    limit=getattr(args,'max_new_trials',0)
    memory_floor=getattr(args,'memory_floor_gib',0)
    commit_floor=getattr(args,'commit_floor_gib',0) or memory_floor
    attempted=0
    first=[]
    def record_memory(row,phase):
        physical,commit=windows_memory()
        status=dict(trial=row['id'],phase=phase,physical_gib=physical/2**30,commit_gib=commit/2**30,
                    physical_floor_gib=memory_floor,commit_floor_gib=commit_floor)
        with (out/'runtime/memory.jsonl').open('a',encoding='utf-8') as journal:
            journal.write(json.dumps(status)+'\n')
        return status

    for k,row in enumerate(rows,1):
        pending=not ((out/'positions'/f"{row['id']}.json").exists() or (out/row['id']).exists())
        if pending and limit and attempted>=limit:
            return
        if pending and (memory_floor or commit_floor):
            available=record_memory(row,'before')
            if available['physical_gib']<memory_floor or available['commit_gib']<commit_floor:
                raise MemoryError(f'Below {memory_floor} GiB RAM or {commit_floor} GiB commit before '
                                  f'{row["id"]}; the trial was not started')
        fly_row(out,args,client,profile,row)
        attempted+=int(pending)
        if pending and (memory_floor or commit_floor):
            record_memory(row,'after')
        if frozen.get('block_reallocation') and k<=18:
            first.append(row)
        if k==18 and frozen.get('block_reallocation') and frozen['stage']=='formal' and frozen.get('strategy') in ('halves','quota','save_static'):
            from .block_reallocation import actual_tables_differ
            if not actual_tables_differ(out,first):
                write_json(out/'formal_positional_stop.json',dict(after=18,reason='no different adopted midpoint allocation'))
                break
    if limit:
        write_json(out/'runtime/ordered_batch_complete.json',dict(schedule_sha256=digest(out/'gate3_freeze.json')))


def verify_technical(out):
    raw=out/'technical'
    report={}
    for row in read_rows(raw):
        p=raw/row['id']
        events=read(p/'adoption_audit.json')
        logs=read(p/'result.json')['requests']
        board=[j for j in logs if j.get('logical_job_id')==row['logical_job_id'] and j['status']!='unused_opportunity']
        d=[j['risk_decision'] for j in logs if 'risk_decision' in j]
        statuses=Counter(j['status'] for j in d)
        choice=board[0]
        actual=next(x for x in events[row['target']]['events'] if x['id']==choice['tag'])
        assert len(board)==1 and actual['accepted'] and actual['adopted_ns'] and choice['status']=='adopted',row['id']
        assert read(p/'measurement.json')['timing'],row['id']
        arm=row['arm']
        offset=choice['release_ms']-choice['original_release_ms']
        assert (offset<0 if arm in ('E-','force_early') else offset>0 if arm=='force_late' else offset==0),row['id']
        check='timing_installed' if arm in ('force_early','force_late') else 'timing_shadow' if arm=='force_reject' else 'timing_observed'
        assert statuses[check] and not statuses['missing_or_stale'],(row['id'],statuses)
        report[arm]=dict(logical=row['logical_job_id'],tag=choice['tag'],offset_ms=offset,
                         model=choice['inferred_model'],adoption_ns=actual['adopted_ns'],decisions=statuses)
    write_json(out/'technical_acceptance.json',report)


def protected_pair(r):
    changes=[r[k] for k in ('delta_gate2_cm','delta_gate4_cm','delta_fleet_cm','worst_peer_cm')]
    return (r['qualified'] and r['action_contact'] is False and r['delta_gate3_cm'] is not None
            and r['action_lead_ms'] is not None and r['action_lead_ms']>0.
            and all(x is not None and x>=-1.3 for x in changes))


def candidates(rows,shape,kind):
    grouped={}
    for r in rows:
        if r['shape']==shape and r['arm'] in kind:
            grouped.setdefault(r['arm'],[]).append(r)
    def quality(rs):
        good=[r for r in rs if protected_pair(r)]
        return (len(good)==len(rs),len(good),
                median([r['delta_gate3_cm'] for r in good]) if good else -100.,
                -max((abs(r['delta_release_ms'] or 0) for r in good),default=0))
    return sorted(grouped,key=lambda k:(quality(grouped[k]),k),reverse=True)


def freeze_replication(out):
    src=out/'analysis/development/action_summary.json'
    effects=read(src)['effects']
    selected={}
    for shape,_ in PHASES:
        best=candidates(effects,shape,{a for a in MOVES if a!='M4-'})[0]
        opposite=best[0]+('+' if best[1]=='-' else '-')
        model=candidates(effects,shape,{'K3','K7'})[0]
        selected[shape]=('B0',best,opposite,model)
    freeze(out/'replication',development_rows(30,selected),'replication',30,
           development_sha256=digest(src),screening_nominees=selected)


def paired_diagnosis(source,deadzone):
    """An exploratory replay of frozen physical pairs, split by whole condition block."""
    blocks={}
    for batch,r in source:
        if r['arm'] in MOVES and r['complete'] and r['confirmed'] and r['delta_gate3_cm'] is not None:
            blocks.setdefault((batch,r['block'],r['midpoint']),{})[r['arm'][-1]]=r
    comparisons=[]
    for (batch,block,n),r in blocks.items():
        if not {'-','+'}<=r.keys():
            continue
        minus,plus=r['-'],r['+']
        if any(minus[k] is None for k in ('base_progress_error_ms','base_ey_m','base_vy_mps')):
            continue
        delta=plus['delta_gate3_cm']-minus['delta_gate3_cm']
        earlier=minus['base_progress_error_ms']<=-deadzone
        later=minus['base_progress_error_ms']>=deadzone
        phase='-' if earlier else '+' if later else None
        moving_out=minus['base_ey_m']*minus['base_vy_mps']>0.
        control='-' if moving_out and phase else phase
        comparisons.append(dict(batch=batch,block=block,midpoint=n,earlier=minus['delta_gate3_cm'],
            later=plus['delta_gate3_cm'],picked_phase=phase,picked_phase_and_velocity=control,
            phase_margin_cm=r[phase]['delta_gate3_cm'] if phase else 0.,
            phase_and_velocity_margin_cm=r[control]['delta_gate3_cm'] if control else 0.,
            actual_later_minus_earlier_cm=delta,strict_both=minus['qualified'] and plus['qualified']))
    return comparisons


def build_effect_table(out):
    dev=read(out/'analysis/development/action_summary.json')['effects']
    rep=read(out/'analysis/replication/action_summary.json')['effects']
    extended=out/'analysis/extension/action_summary.json'
    if extended.is_file():
        rep+=read(extended)['effects']
    repeat=[abs(r['delta_gate3_cm']) for r in dev if r['arm']=='repeat'
            and r['complete'] and r['delta_gate3_cm'] is not None]
    noise=median(repeat) if repeat else 0.
    effect_threshold=max(1.,noise)
    table_out=dict(h_cm=effect_threshold,repeat_abs_cm=repeat,route={},effects={},model_nominees={},evaluations={})
    for shape,_ in PHASES:
        table_out['evaluations'][shape]={}
        source=[(batch,r) for batch,seq in (('dev',dev),('rep',rep)) for r in seq if r['shape']==shape]
        accepted=[(batch,r) for batch,r in source if r['arm'] in MOVES and protected_pair(r)]
        if accepted:
            per_block={}
            per_action={}
            for batch,r in accepted:
                per_block.setdefault((batch,r['block']),[]).append(r['delta_gate3_cm'])
                per_action.setdefault(r['arm'],[]).append(r['delta_gate3_cm'])
            table_out['evaluations'][shape]['exploratory_upper_bounds_cm']=dict(
                opportunistic=mean(max(0.,max(values)) for values in per_block.values()),
                opportunistic_blocks=len(per_block),
                route_averages={a:dict(mean_cm=mean(v),pairs=len(v)) for a,v in per_action.items()})
        nominees={}
        for a in (*MOVES,'K3','K7'):
            measured=[(batch,r) for batch,r in source if r['arm']==a and r['qualified']]
            guard=bool(measured) and all(protected_pair(r) for _,r in measured)
            good=[(batch,r) for batch,r in measured if r['delta_gate3_cm']>=effect_threshold]
            median_gain=median(r['delta_gate3_cm'] for _,r in measured) if measured else None
            passed=guard and len(good)>=2 and any(batch=='rep' for batch,_ in good) and median_gain>=effect_threshold
            table_out['evaluations'][shape][a]=dict(passed=passed,samples=len(measured),guard=guard,
                median_cm=median_gain,replication_positive=sum(batch=='rep' for batch,_ in good),
                ids=[batch+'/'+r['id'] for batch,r in measured])
            if passed:
                nominees[a]=median_gain
        ranked=sorted((a for a in nominees if a in MOVES),key=lambda a:(nominees[a],a),reverse=True)
        table_out['route'][shape]=ranked[0] if ranked else 'B0'
        table_out['model_nominees'][shape]=[a for a in ('K3','K7') if a in nominees]
        # Compare alternatives to the actual route policy in the same blocks. The state
        # label comes from B0 at the common, pre-edit PS freeze, with no future crossing.
        route=table_out['route'][shape]
        errors=[(abs(r['base_progress_eta_error_ms']),abs(r['base_eta_error_ms'])) for _,r in source
                if r['arm'] in MOVES and r['base_progress_eta_error_ms'] is not None and r['base_eta_error_ms'] is not None]
        deadzone=max(15.,median(x[0] for x in errors)) if errors else 15.
        table_out['evaluations'][shape]['deadzone_ms']=deadzone
        table_out['evaluations'][shape]['exploratory_phase_replay']=paired_diagnosis(source,deadzone)
        for a in MOVES:
            if a==route or (route!='B0' and MOVES[route][0]!=MOVES[a][0]):
                continue
            n,sign=MOVES[a]
            effects=[]
            based={(batch,r['block']):r for batch,r in source if r['arm']==route and r['qualified']}
            for batch,r in source:
                epsilon=r.get('base_progress_error_ms')
                if r['arm']!=a or not protected_pair(r) or epsilon is None or sign*epsilon<deadzone:
                    continue
                base=based.get((batch,r['block']))
                if route!='B0' and (base is None or not protected_pair(base)):
                    continue
                gain=r['delta_gate3_cm']-(base['delta_gate3_cm'] if base else 0.)
                if base and any(r[k]-base[k]<-1.3 for k in ('delta_gate2_cm','delta_gate4_cm','delta_fleet_cm')):
                    continue
                effects.append((batch,epsilon,gain,r['id']))
            if len(effects)>=2 and any(x[0]=='rep' for x in effects) and min(x[2] for x in effects)>=effect_threshold:
                key=f'{shape}/M{n}'
                table_out['effects'].setdefault(key,[]).append(dict(shift_ms=30*sign,
                    prior_ms=30*MOVES[route][1] if route!='B0' else 0,
                    min_error_ms=min(x[1] for x in effects),max_error_ms=max(x[1] for x in effects),
                    gain_cm=median(x[2] for x in effects),evidence=[x[0]+'/'+x[3] for x in effects]))
        if route!='B0':
            n,sign=MOVES[route]
            restore=[(batch,r) for batch,r in source if r['arm']==route and protected_pair(r)
                     and r['base_progress_error_ms'] is not None and -sign*r['base_progress_error_ms']>=deadzone
                     and r['delta_gate3_cm']<=-effect_threshold
                     and max(r[k] for k in ('delta_gate2_cm','delta_gate4_cm','delta_fleet_cm'))<=1.3]
            if len(restore)>=2 and any(batch=='rep' for batch,_ in restore):
                key=f'{shape}/M{n}'
                table_out['effects'].setdefault(key,[]).append(dict(shift_ms=0,prior_ms=30*sign,
                    min_error_ms=min(r['base_progress_error_ms'] for _,r in restore),
                    max_error_ms=max(r['base_progress_error_ms'] for _,r in restore),
                    gain_cm=median(-r['delta_gate3_cm'] for _,r in restore),
                    evidence=[batch+'/'+r['id'] for batch,r in restore]))
    write_json(out/'effect_table.json',table_out)
    return table_out


def freeze_extension(out):
    rules=read(out/'effect_table.json')
    if any(a!='B0' for a in rules['route'].values()):
        return
    summary=read(out/'offline/coverage_before.json')['summary']
    # In this baseline M1–M3 were comfortably ahead of the gate. Gate 3
    # leads in the frozen historical CSV supply the predeclared M4 trigger.
    import csv
    with (out/'offline/window_map.csv').open(encoding='utf-8') as f:
        spans=[float(r['lead_ms']) for r in csv.DictReader(f) if r['number']=='4' and r['lead_ms']]
    if not spans or sum(t<=0 for t in spans)<.15*len(spans):
        return
    definitions=[('single',4.21,-1,129),('single',4.40,1,130),('reverse',4.39,1,131),('reverse',4.53,-1,132)]
    rows=[]
    for i,definition in enumerate(definitions,1):
        c=case(45,definition)
        small,base,aliases=roster(c,logical_table(c),[i+4,i+19,i+34])
        target=f'Drone{(i-1)%3+1}'
        for k,arm in enumerate(('B0','M4-') if i%2 else ('M4-','B0'),1):
            (q,jobs),identity,w=conditional_row(small,base,target,arm,30,definition[0])
            direction=definition[2] if i%2==0 else 0
            rows.append(dict(id=f'ext_{i}_{arm}',block=i,order=k,arm=arm,shape=definition[0],
                condition='gust' if direction else 'calm',direction=definition[2],case=q,jobs=jobs,target=target,
                gate=3,gate_ms=w['gate3'],window=w,logical_job_id=identity,roster=aliases,
                wind=wind(w['gate3'],direction),wind_direction=direction))
    freeze(out/'extension',rows,'extension',30,
           m4_after_gate=sum(t<=0 for t in spans),m4_total=len(spans),
           historical_windows=summary['midpoints'])


def route_shift(c,original,action,profile,step):
    if action=='B0':
        return original,{}
    n,sign=MOVES[action]
    committed=original
    log={}
    window=[(o,midpoints(c,original,o)[n-1]) for o in c['vehicles']]
    for owner,w in sorted(window,key=lambda p:(p[1]['t'],p[0])):
        trial=ordered([dict(j,release_ms=w['t']+step*sign) if
                       (j['vehicle'],j['release_ms'])==(owner,w['t']) else j for j in committed])
        check=check_calendar(trial,profile,BUDGET_US)
        log[owner]={'accepted':check['feasible'],'reason':check['reason'],'first_failed':check['first_failed']}
        if check['feasible']:
            committed=trial
    return committed,log


def fleet_rows(rules,profile,*,preflight=False):
    campaign=[]
    holdout=(('single',4.19,1,141),('single',4.32,-1,142),('single',4.47,1,143),
             ('reverse',4.32,-1,144),('reverse',4.47,1,145),('reverse',4.57,-1,146))
    development=(('single',4.37,-1,133),('reverse',4.49,1,135))
    arms=('Aeq','B','Bphi','C4-T')
    order=(('Aeq','B','C4-T','Bphi'),('B','Bphi','Aeq','C4-T'),
           ('Bphi','C4-T','B','Aeq'),('C4-T','Aeq','Bphi','B'))
    no_policy=not rules['effects']
    for i,definition in enumerate(development if preflight else holdout,1):
        shape=definition[0]
        c=case(45,definition)
        baseline=logical_table(c)
        route=rules['route'][shape]
        phi,edits=route_shift(c,baseline,route,profile,30)
        slots=[(v,dict(w,shape=shape)) for v in c['vehicles'] for w in midpoints(c,baseline,v)
               if f"{shape}/M{w['number']}" in rules['effects'] or w['number'] in (1,3)]
        shadow,shadow_jobs=attach(c,phi,slots,30,'shadow' if rules['effects'] else 'observe',rules['effects'])
        if no_policy:
            live,live_jobs=shadow,shadow_jobs
        else:
            live,live_jobs=attach(c,phi,slots,30,'online',rules['effects'])
        common=lambda js:{k:x[:2] for k,x in active_signature(js).items()}
        assert common(baseline)==common(phi)==common(live_jobs)
        g=sorted(zip((times[2] for times in c['gate_times']),c['vehicles']))
        at=((i-1)%3)*15
        gt=g[at:at+15]
        targets=[v for _,v in gt]
        gms=round(1000*median(x for x,_ in gt))
        chosen,_,_=best_fixed(c,profile,sum(j['model']==16 for j in phi))
        phi_arm=(c,phi) if preflight or no_policy else (shadow,shadow_jobs)
        same_phi=active_signature(baseline)==active_signature(phi)
        cases={'Aeq':chosen,'B':(c,baseline),'Bphi':phi_arm,'C4-T':(live,live_jobs),'observe':(shadow,shadow_jobs)}
        for n,condition in enumerate(('calm','gust') if i%2 else ('gust','calm')):
            group=order[((i-1)*2+n)%4] if not preflight else ('B','Bphi','observe','Aeq','C4-T')
            for k,label in enumerate(group,1):
                if label=='Bphi' and preflight and same_phi:
                    continue
                q,jobs=cases[label]
                direction=definition[2] if condition=='gust' else 0
                gust_phase=(-150,0,150,0,150,-150)[i-1]
                campaign.append(dict(id=f'{i}_{condition}_{label}',block=i,condition=condition,arm=label,
                    order=k,shape=shape,direction=definition[2],case=q,jobs=jobs,targets=targets,target_gate=3,
                    wind=wind(gms,direction,gust_phase),onset_ms=gms+gust_phase-1800,wind_direction=direction,
                    observer_only=label in ('Bphi','observe') or label=='C4-T' and no_policy,
                    route_action=route,route_edit_status=edits,
                    alias_Bphi='B' if same_phi and (preflight or no_policy) else None))
    if not preflight and all(r['alias_Bphi']=='B' for r in campaign):
        return [r for r in campaign if r['arm']!='Bphi']
    return campaign


def best_fixed(c,profile,count):
    for period in (170,173,168,180,164):
        fixed=dict(c,initial_phase_ms=[period*i//45 for i in range(45)])
        jobs=[dict(j,logical_job_id=f"{j['vehicle']}:{j['release_ms']}") for j in table(fixed,[(period,16)]*45)]
        check=check_calendar(jobs,profile,BUDGET_US)
        if abs(len(jobs)-count)<=.03*count and check['feasible']:
            return (fixed,jobs),period,check
    raise ValueError('no eligible same-cost fixed table')


def freeze_fleet(out,preflight=False):
    source=out/'effect_table.json'
    rules=read(source) if source.exists() else dict(route=dict(single='B0',reverse='B0'),effects={})
    phase='preflight' if preflight else 'formal'
    profile=read(OLD/'profile/profile.json')
    rows=fleet_rows(rules,profile,preflight=preflight)
    identity=out/'runtime/arm_resources/ps_central_admission'
    freeze(out/phase,rows,phase,30,binary_sha256=digest(identity),rule=rules,
           effect_sha256=digest(source) if source.exists() else None,
           planned_blocks=2 if preflight else 6,nominal_slots=16 if preflight else 48)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('command',choices=('prepare','verify-technical','replication','preflight','formal','effect-table','extension'))
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    if args.command=='prepare':
        freeze(args.out/'technical',development_rows(30,technical=True),'technical',30)
        freeze(args.out/'development',development_rows(30),'development',30)
    elif args.command=='verify-technical':
        verify_technical(args.out)
    elif args.command=='replication':
        freeze_replication(args.out)
    elif args.command=='effect-table':
        build_effect_table(args.out)
    elif args.command=='extension':
        freeze_extension(args.out)
    else:
        freeze_fleet(args.out,args.command=='preflight')
