"""Read registered first attempts, verify receipts and report paired physical outcomes."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product, zip_longest
import json
from pathlib import Path
from statistics import mean, median

from .admission_trial_identity import reconcile
from .fullroute_plan import write_json
from .frozen_schedule import open_schedule
from .gate_risk_audit import emit
from .hetero_trials import STAGES
from .recovery_slack_audit import compare_runs
from .run_fullroute import read
from .run_single_period_contrast import digest
from .time_joint_audit import evaluate


def runtime(path,contract=None):
    rows=read(path/'result.json')['requests'] if (path/'result.json').exists() else []
    base=[j for j in rows if j.get('recovery_role')=='base']
    miss=[j for j in base if j['status']!='adopted']
    plans=[j['admission_transfer'] for j in rows if 'admission_transfer' in j]
    starts=[j['plan_start'] for j in rows if 'plan_start' in j]
    use=[j for j in rows if j.get('dpu_run_us') is not None]
    fixed_errors=[]
    if contract and rows:
        schedules=defaultdict(list)
        for j in rows:
            schedules[j['vehicle']].append(j)
        for v,(model,period,phase) in contract.items():
            actual=schedules[v]
            if not actual or any(j['release_ms']!=phase+i*period or j['model']!=model or
                j.get('inferred_model',model)!=model for i,j in enumerate(actual)):
                fixed_errors.append(v)
    def locks(p):
        v=sorted(r['lock_us'] for r in plans)
        return v[round(p*(len(v)-1))] if v else None
    def peak(width):
        # Observed API time of starts assigned to a rolling dispatch window.
        # Calendar admission budgets use release instead of dispatch.
        a=sorted((j['dpu_start_ns'],j['dpu_run_us']) for j in use if 'dpu_start_ns' in j)
        high=total=start=0
        for end,(t,us) in enumerate(a):
            total+=us
            while start<end and a[start][0]<=t-width*1_000_000:
                total-=a[start][1]
                start+=1
            high=max(high,total)
        return high if a else None
    return dict(base=len(base),base_miss=len(miss),first_miss={k:miss[0].get(k) for k in
        ('vehicle','tag','status','release_ms','visible_ns','cutoff_ns')} if miss else None,
        plans=len(plans),installs=sum(j['installed'] for j in plans),fixed_errors=fixed_errors,
        reread=sum(bool(j.get('target_extra_rpc')) for j in starts),
        plan_skip=dict(Counter(j['status'] for j in starts)),
        lock_p50_us=locks(.50),lock_p95_us=locks(.95),lock_p99_us=locks(.99),
        peak45_dispatch_api_us=peak(45),peak100_dispatch_api_us=peak(100))


def named_contact_after_board_exit(raw,state,score):
    failure=score.get('error')
    if score.get('contact') is not None or not isinstance(failure,dict) or 'board command exited' not in failure.get('error',''):
        return []
    files=('board.stdout','config.json','start_clock.json','adoption_wire.json','tracks.json','contact.json','gates.json')
    if not all((raw/f).is_file() for f in files):
        return []
    try:
        with (raw/'board.stdout').open(encoding='utf-8') as f:
            header,board=(json.loads(line) for line in f if line.strip())
    except ValueError:
        return []
    cfg,clock=(read(raw/f) for f in ('config.json','start_clock.json'))
    nonce=state.get('nonce')
    origin=clock['release_origin_ns']
    if (nonce!=header.get('trial_id') or nonce!=board.get('trial_id') or nonce!=clock.get('trial_id') or
            origin!=header.get('route_origin_ns') or origin!=board.get('server_origin_ns') or
            len(board.get('requests',()))!=len(cfg['jobs'])):
        return []
    checked,issues=reconcile(board,read(raw/'adoption_wire.json'),nonce,origin,cfg['trial_command_base'])
    if issues or not checked:
        return []
    del board,checked
    track=read(raw/'tracks.json')
    first={v:next((s['sim_ns'] for s in lane if s['host_ns']>=origin-15_000_000),None) for v,lane in track.items()}
    active={g['name'] for g in read(raw/'gates.json')}
    return [e for e in read(raw/'contact.json')['events'] if e['object_name'] in active and
            first.get(e['vehicle']) is not None and e['sim_ns']>=first[e['vehicle']]]


def outcomes(out,stage,verify):
    d=out/stage
    f=d/'gate3_freeze.json'
    p=d/'positions'
    if not f.is_file():
        return [],[]
    measured={}
    if p.is_dir() and any(p.glob('*.json')):
        evaluate(out,stage,verify)
        measured=read(out/('recompute' if verify else 'analysis')/stage/'time_joint_audit.json')
    measured_runs={r['id']:r for r in measured.get('runs',[])}
    rows=[]
    _,registered=open_schedule(f)
    for row in registered:
        id=row['id']
        raw=d/id
        path=p/f'{id}.json'
        state=read(path) if path.exists() else {}
        score=read(raw/'measurement.json') if (raw/'measurement.json').is_file() else {}
        event_file=raw/'contact.json'
        bars=score.get('bar_events',[])
        recovered=named_contact_after_board_exit(raw,state,score)
        if recovered:
            bars=recovered
        if bars and event_file.exists():
            journal=read(event_file)
            evidence=journal['events'] if isinstance(journal,dict) else journal
            keys={(x['vehicle'],x['object_name'],x['sim_ns']) for x in evidence}
            if any((x['vehicle'],x['object_name'],x['sim_ns']) not in keys for x in bars):
                raise ValueError(f'Named contact missing from journal: {id}')
        near=sorted(x['cm'] for x in score.get('gate_points',[]) if x['gate']==3)
        fixed=dict(zip(row['case']['vehicles'],row['fixed_configuration'])) if row['arm'] in (
            'A','A19','A20','A16','U','Mix') else None
        fixture=transfer_fixture(raw,row['fixture_tags']) if row.get('fixture_tags') else None
        rows.append(dict(stage=stage,id=id,width_m=row['inner_width_m'],block=row['block'],arm=row['arm'],
            condition=row['condition'],state=state.get('state','not_run'),source_fixed=row['source_fixed'],
            unknown=measured_runs.get(id,{}).get('unknown'),disputed=measured_runs.get(id,{}).get('disputed'),
            finish=score.get('finished'),
            timing=score.get('timing'),contact=True if recovered else score.get('contact'),
            contact_source='board_exit_original_engine_journal' if recovered else 'saved_measurement' if score else None,
            rods=sorted({x['object_name'] for x in bars}),gate3_contact=any(
                x['object_name'].endswith(('_3_left','_3_right')) for x in bars),
            clean=bool(score.get('finished') and score.get('contact') is False),
            cm=score.get('min_cm'),gate3_tail_cm=median(near[:max(1,(len(near)+19)//20)]) if near else None,
            bend_cm=score.get('bend_cm'),dpu_us=score.get('dpu_us'),fixture=fixture,**runtime(raw,fixed)))
    return rows,measured.get('pairs',[])


def transfer_fixture(path,tags):
    if not (path/'result.json').is_file() or not (path/'adoption_audit.json').is_file():
        return dict(passed=False,reason='missing_board_log_or_adoption')
    rows=read(path/'result.json')['requests']
    donor,target=(rows[t-1] for t in tags)
    adopted={e['id'] for v in read(path/'adoption_audit.json').values() for e in v['events']}
    successor=next((r for r in rows[donor['tag']:] if r['vehicle']==donor['vehicle']
                    and r.get('recovery_role')=='base'),{})
    handed=(donor.get('transfer_to')==target['tag'] and target.get('transfer_from')==donor['tag'])
    withdrawn=(donor['status']=='recovery_transferred' and 'dpu_start_ns' not in donor and donor['tag'] not in adopted)
    used=target['status']=='adopted' and target['tag'] in adopted
    next_used=successor.get('status')=='adopted' and successor['tag'] in adopted
    return dict(passed=handed and withdrawn and used and next_used,donor=donor['tag'],target=target['tag'],
        donor_final_status=donor['status'],target_adopted=used,successor=successor.get('tag'),successor_adopted=next_used,
        link_confirmed=handed,attempts=target.get('admission_transfer',{}).get('donors',[]))


def preplanned_contrast(out,dest,groups):
    comparison={}
    for stage in ('middle','middle_ref'):
        report=dest/stage/'audit.json'
        if not report.is_file():
            return
        for r in read(report)['runs']:
            key=('middle_preplanned',r['block'],r['condition'])
            p=out/stage/r['id']
            m=read(p/'measurement.json') if (p/'measurement.json').exists() else {}
            comparison.setdefault(key,{})[r['arm']]=(p,r,m)
    pairs,_=compare_runs(comparison,(('A','B'),('B','C'),('A19','C'),('Mix','C')),True)
    emit(dest/'hetero_middle_references.csv',pairs)
    action_file=dest/'middle/actions.csv'
    if not action_file.is_file():
        return
    by_run={r['id']:(block,condition) for (stage,block,condition),arms in groups.items()
            if stage=='middle' for r in arms.values()}
    options={}
    _,rows=open_schedule(out/'middle_ref/gate3_freeze.json')
    for r in rows:
        if r['arm']=='B':
            options[r['block'],r['condition']]={(j['vehicle'],str(j['release_ms'])):j['model']
                                               for j in r['jobs'] if not j.get('optional')}
    with action_file.open(encoding='utf-8-sig',newline='') as stream:
        actions=list(csv.DictReader(stream))
    evidence=[]
    for j in actions:
        block,sky=by_run[j['run']]
        table=options[block,sky]
        prior=table.get((j['vehicle'],j['release_ms']))
        evidence.append(dict(j,expected_preplanned_model=prior,not_in_preplanned_table=prior is None,
            new_adopted=prior is None and j['status']=='adopted' and bool(j['adopt_ms'])))
    emit(dest/'hetero_middle_actions_vs_preplanned.csv',evidence)


def fixed_tables(out,dest):
    result=[]
    for stage in STAGES:
        path=out/stage/'gate3_freeze.json'
        if not path.is_file():
            continue
        per_vehicle=dest/stage/'aircraft.csv'
        metrics={}
        if per_vehicle.is_file():
            with per_vehicle.open(encoding='utf-8-sig',newline='') as stream:
                metrics={(r['run'],r['vehicle']):r for r in csv.DictReader(stream)}
        _,rows=open_schedule(path)
        for row in rows:
            if row['arm'] not in ('A','A19','A20','A16','U','Mix'):
                continue
            planned=Counter(j['vehicle'] for j in row['jobs'] if not j.get('optional'))
            for v,(model,period,phase) in zip(row['case']['vehicles'],row['fixed_configuration']):
                m=metrics.get((row['id'],v),{})
                result.append(dict(stage=stage,run=row['id'],vehicle=v,model=model,period_ms=period,phase_ms=phase,
                    dispatch='adjacent guarded EDF',planned=planned[v],on_time_adoptions=m.get('adopted'),
                    dpu_us=m.get('dpu_us'),inferred_models=m.get('models')))
    emit(dest/'hetero_fixed_aircraft.csv',result)


def verify_width_schedule(out,dest):
    stages=('middle','narrow','wide')
    paths=[out/stage/'gate3_freeze.json' for stage in stages]
    if not all(p.is_file() for p in paths):
        return
    schedules=[open_schedule(p) for p in paths]
    headers,rows=zip(*schedules)
    keys=('block','order','arm','condition','wind','layout_sha256','fixed_configuration','jobs')
    for k in ('binary_sha256','profile_sha256','selected_static','dispatch_basis'):
        if len({h[k] for h in headers})!=1:
            raise ValueError(f'Frozen widths disagree on {k}')
    seen=set()
    widths={}
    for same_position in zip_longest(*rows):
        first=same_position[0]
        if any(row is None or any(row[k]!=first[k] for k in keys) for row in same_position):
            raise ValueError('Frozen widths disagree on trial order or configuration')
        signature=tuple(first[k] for k in ('block','condition','arm'))
        if signature in seen:
            raise ValueError('Duplicated frozen position')
        seen.add(signature)
        for stage,row in zip(stages,same_position):
            width=row['inner_width_m']
            if width!=widths.setdefault(stage,width) or any(abs(g['3']-row['case']['bar_m']-width)>1e-12
                for g in row['case']['gate_widths'].values()):
                raise ValueError(f'Inconsistent physical inner width in {stage}')
    if len(seen)!=24 or not widths['narrow']<widths['middle']<widths['wide']:
        raise ValueError('Expected 24 distinct positions per width and three ordered widths')
    write_json(dest/'hetero_freeze_integrity.json',dict(positions_per_width=len(seen),total_positions=len(seen)*len(stages),
        binary_sha256=headers[0]['binary_sha256'],profile_sha256=headers[0]['profile_sha256'],
        selected_static=headers[0]['selected_static'],equal_fields=keys,
        settings={stage:dict(width_m=widths[stage],sha256=digest(path)) for stage,path in zip(stages,paths)}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    dest=a.out/('recompute' if a.verify else 'analysis')
    dest.mkdir(exist_ok=True)
    if a.verify:
        verify_width_schedule(a.out,dest)
    full=[]
    groups=defaultdict(dict)
    continuous={}
    for stage in STAGES:
        rows,pairs=outcomes(a.out,stage,a.verify)
        full.extend(rows)
        for r in rows:
            groups[stage,r['block'],r['condition']][r['arm']]=r
        for d in pairs:
            if d['reference']=='A' and d['arm']=='C':
                continuous[stage,d['block'],d['condition']]=d
    emit(dest/'hetero_first_runs.csv',full)
    contrast=[]
    for key,arms in groups.items():
        stage,block,wind=key
        if stage not in ('middle','narrow','wide') or 'A' not in arms or 'C' not in arms:
            continue
        x,y=arms['A'],arms['C']
        label=('only_A_contact' if y['contact'] is False and x['contact'] is True else
               'only_C_contact' if x['contact'] is False and y['contact'] is True else
               'both_contact' if x['contact'] is True and y['contact'] is True else
               'both_clean_finished' if x['clean'] and y['clean'] else 'other_or_unknown')
        q=continuous.get(key,{})
        contrast.append(dict(stage=stage,block=block,condition=wind,width_m=x['width_m'], outcome=label,
            a=x['state'],c=y['state'],a_rods=x['rods'],c_rods=y['rods'],strict=q.get('strict'),
            both_attempted=x['state']!='not_run' and y['state']!='not_run',
            clean_changed=int(y['clean'])-int(x['clean']),
            common_bends=q.get('common_bends'),comparable=q.get('comparable'),
            delta_cm=q.get('min_cm_delta') if q.get('comparable') else None,
            delta_bend_cm=q.get('common_bend_cm') if q.get('comparable') else None,
            delta_dpu_us=y['dpu_us']-x['dpu_us'] if None not in (x['dpu_us'],y['dpu_us']) else None))
    emit(dest/'hetero_width_pairs.csv',contrast)
    preplanned_contrast(a.out,dest,groups)
    fixed_tables(a.out,dest)
    for stage in ('technical','development'):
        observed=[r for r in full if r['stage']==stage and r['arm']=='C']
        fixtures=[r['fixture'] for r in full if r['stage']==stage and r['arm']=='Fix']
        if len(observed)!=(2 if stage=='technical' else 4):
            continue
        if (all(r['base'] and r['base_miss']==0 and r['unknown'] is False and r['disputed']==0 for r in observed)
                and all(r and r['passed'] for r in fixtures)):
            write_json(a.out/'runtime'/f'{stage}_qualified.json',dict(protected_release_ready=True,
                installed_candidates=sum(r['installs'] for r in observed),ids=[r['id'] for r in observed],
                plan_sha256=digest(a.out/stage/'gate3_freeze.json')))
    physical=[]
    paired_summaries=[]
    for stage in ('middle','narrow','wide'):
        for condition in ('calm','gust'):
            matched=[r for r in contrast if r['stage']==stage and r['both_attempted'] and
                     ('calm' if r['condition']=='calm' else 'gust')==condition]
            if matched:
                n=len(matched)
                changes=[r['clean_changed'] for r in matched]
                boot=sorted(mean(s) for s in product(changes,repeat=n)) if n>=3 else []
                valid=[r for r in matched if r['comparable']]
                paired_summaries.append(dict(stage=stage,condition=condition,n=n,valid=len(valid),
                    outcomes=dict(Counter(r['outcome'] for r in matched)),
                    clean_delta=mean(changes),paired_layout_bootstrap_95=(
                        [boot[int(.025*(len(boot)-1))],boot[int(.975*(len(boot)-1))]] if boot else None),
                    delta_cm=mean(s) if (s:=[r['delta_cm'] for r in valid if r['delta_cm'] is not None]) else None,
                    delta_bend_cm=mean(s) if (s:=[r['delta_bend_cm'] for r in valid if r['delta_bend_cm'] is not None]) else None,
                    delta_dpu_us=mean(s) if (s:=[r['delta_dpu_us'] for r in valid if r['delta_dpu_us'] is not None]) else None))
            for arm in ('A','C'):
                q=[r for r in full if r['stage']==stage and r['arm']==arm and
                    ('calm' if r['condition']=='calm' else 'gust')==condition]
                if not q:
                    continue
                physical.append(dict(stage=stage,width_m=q[0]['width_m'],condition=condition,arm=arm,
                    assigned=len(q),first_attempts=sum(r['state']!='not_run' for r in q),
                    gate3_named_contact=sum(r['gate3_contact'] for r in q),
                    other_contact=sum(r['contact'] is True and not r['gate3_contact'] for r in q),
                    contact_unknown=sum(r['contact'] is None and r['state']!='not_run' for r in q),
                    clean=sum(r['clean'] for r in q),base_miss=sum(r['base_miss'] for r in q)))
    emit(dest/'hetero_physical_points.csv',physical)
    emit(dest/'hetero_paired_summary.csv',paired_summaries)
    write_json(dest/'hetero_campaign.json',dict(registered=len(full),
        attempted=sum(r['state']!='not_run' for r in full),
        attempted_formal=sum(r['stage'] in ('middle','narrow','wide') and r['state']!='not_run' for r in full),
        pairs=contrast,physical=physical,paired_summary=paired_summaries))


if __name__=='__main__':
    main()
