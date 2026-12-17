"""Freeze just the six preregistered pairs and audit their first attempts."""
import argparse
from collections import Counter
from statistics import mean
from pathlib import Path

from .base19_trials import BUDGET_US, compact, configure, freeze_campaign, layout, signal, trial
from .block_reallocation import content_hash, wind
from .fullroute_plan import write_json
from .frozen_schedule import open_schedule
from .gate_risk_audit import emit
from .hetero_audit import outcomes
from .hetero_fixed import Fixed, configured
from .hetero_trials import add_candidates
from .run_fullroute import read
from .run_single_period_contrast import digest


WIDTH = 1.620
PREVIOUS = Path('controller_architecture_study/results/central_45_hetero_gatewidth_20261217_003')
ORDER = (('X', 'calm', 'AC'), ('Y', 'wind+', 'CA'), ('Y', 'wind-', 'AC'),
         ('Y', 'calm', 'CA'), ('X', 'wind+', 'AC'), ('X', 'wind-', 'CA'))


def rows(profile, stage, first_block):
    template = read(PREVIOUS/'offline/holdout_choices/layout_1.json')['configured']['U']
    fixed = tuple(Fixed(*v) for v in template)
    assert len(fixed) == 45 and all((f.model, f.period) == (19, 106) for f in fixed)
    cases = {key:layout(4.40, direction, seed, 2, permute=True)
             for key, direction, seed in (('X', 1, 27171), ('Y', -1, 27172))}
    if stage == 'technical':
        for key in ('vehicles', 'layouts', 'offsets', 'bends', 'gate_times', 'score_spans_m',
                    'initial_offsets', 'initial_phase_ms', 'lane_sources'):
            cases['X'][key] = cases['X'][key][:3]
    for block, (key, cond, arms) in enumerate(ORDER if stage == 'formal' else (('X', 'wind+', 'C'),), 1):
        if block<first_block:
            continue
        scene = cases[key]
        table = fixed if stage == 'formal' else tuple(Fixed(19, 106, t) for t in (0, 35, 70))
        for order, arm in enumerate(arms, 1):
            q,base = configured(scene,table)
            q.update(gate_widths={v:{'3':WIDTH+scene['bar_m']} for v in q['vehicles']},physical_gate_audit=True)
            jobs = add_candidates(q,base,profile) if arm == 'C' else base
            c = configure(q,jobs,65,sigma=False)
            enabled = compact(jobs,profile)
            assert enabled['enabled'] == len(base) and enabled['feasible']
            c['recovery'].update(hetero_grid=True,admission=False,
                half_width_m=WIDTH/2-scene['body_plus_margin_m'])
            if arm == 'C':
                candidates = [dict(receiver=k,donors=[],upgrade_models=[]) for k,j in enumerate(jobs) if j['optional']]
                assert Counter(jobs[v['receiver']]['vehicle'] for v in candidates) == dict.fromkeys(q['vehicles'],2)
                extra_api = len(table)*profile['costs']['19']['api_us']
                assert enabled['reserved_us']+extra_api<=BUDGET_US
                # The board's edited cap also charges actual base overrun to
                # date. One optional activation per owner bounds the added
                # reservation independently of that whole-flight meter.
                c['recovery'].update(risk_lite=True,limited_planning=True,online_windows=True,
                    edited_api_cap_us=BUDGET_US,reassign=candidates)
            gust=signal(scene,cond,1 if key == 'X' else 2) if stage == 'formal' else wind(
                round(scene['gate_times'][0][2]*1000),1,0)
            yield trial(c,jobs,stage,block,cond,arm,order,gust,
                        content_hash(scene),inner_width_m=WIDTH,source_fixed='U',fixed_configuration=table,layout=key)


def freeze(out, stage, preview=False, first_block=1):
    rt=out/'runtime'
    profile=rt/'seven_profile.json' if not preview else PREVIOUS/'runtime/seven_profile.json'
    data=list(rows(read(profile),stage,first_block))
    if preview:
        write_json(out/'offline'/f'{stage}_preview.json', [dict(id=r['id'],count=len(r['jobs']),
            base=sum(not j['optional'] for j in r['jobs']),layout=r['layout'],case_hash=r['layout_sha256'],
            candidates=len(r['case']['recovery'].get('reassign',())), order=r['order']) for r in data])
        return
    cal=read(rt/'width_calibration.json')
    assert cal['inner_m']==[WIDTH] and cal['engine_named_contacts_verified']
    freeze_campaign(out/stage,data,stage,profile,rt/'arm_resources/ps_central_admission',
        risk_lite_sha256=digest(Path(__file__)),width_calibration=cal,first_block=first_block,
        scheduling='same constrained EDF; risk-filtered rate edits only')


def verify_freeze(out, stage, dest):
    folder=out/stage
    header,registered=open_schedule(folder/'gate3_freeze.json')
    assert header['profile_sha256']==digest(folder/'profile/profile.json')
    assert header['binary_sha256']==digest(folder/'runtime/arm_resources/ps_central_admission')
    first=header.get('first_block',1)
    checked=[]
    other=None
    for row in registered:
        c=row['case']; recovery=c['recovery']
        base=[j for j in row['jobs'] if j['recovery_role']=='base']
        extras=[j for j in row['jobs'] if j['recovery_role']=='extra']
        assert all(not j['optional'] and j['period_ms']==106 and j['model']==19 for j in base)
        assert all(f[0:2]==[19,106] for f in row['fixed_configuration'])
        assert all(abs(w['3']-c['bar_m']-WIDTH)<1e-12 for w in c['gate_widths'].values())
        assert recovery['local_edf'] and not recovery['time_joint_order']
        if header.get('first_block') is not None:
            assert recovery['edited_api_cap_us']==BUDGET_US
        assert len(extras)==(90 if stage=='formal' else 6) if row['arm']=='C' else not extras
        assert all(j['optional'] and j['model']==19 and j['period_ms']==53 for j in extras)
        assert not extras or Counter(j['vehicle'] for j in extras)==dict.fromkeys(c['vehicles'],2)
        signature=(row['block'],row['condition'],row['layout_sha256'],row['wind'],row['fixed_configuration'],base)
        if stage=='formal':
            if other is None:
                other=(row['arm'],signature)
            else:
                assert row['arm']!=other[0] and signature==other[1]
                other=None
        checked.append(dict(id=row['id'],block=row['block'],arm=row['arm'],condition=row['condition'],
                            base=len(base),extra_disabled=len(extras),layout=row['layout'],
                            api_us=row['admission']['reserved_us']))
    assert len(checked)==(2*(7-first) if stage=='formal' else 1) and other is None
    if stage=='formal':
        assert [(r['layout'],r['condition'],r['arm']) for r in checked]==[
            (case,wind,arm) for case,wind,arms in ORDER[first-1:] for arm in arms]
    write_json(dest/'verified_freeze.json',dict(rows=checked,schedule_sha256=digest(folder/'gate3_freeze.json'),
                                               binary_sha256=header['binary_sha256']))


def audit(out, stage, verify):
    full,pairs=outcomes(out,stage,verify)
    dest=out/('recompute' if verify else 'analysis')/stage
    dest.mkdir(parents=True,exist_ok=True)
    if verify:
        verify_freeze(out,stage,dest)
    choices=[]
    quality={}
    for r in full:
        p=out/stage/r['id']
        measured=read(p/'measurement.json') if (p/'measurement.json').is_file() else {}
        gates={x['vehicle']:x['cm'] for x in measured.get('gate_points',[]) if x['gate']==3}
        rods={s.split('_')[1] for s in r['rods'] if '_3_' in s}
        r['gate3_reached']=len(gates) if r['contact'] is not None or gates else None
        r['gate3_rod_aircraft']=len(rods) if r['contact'] is not None else None
        r['gate3_tail_mean_cm']=mean(sorted(gates.values())[:max(1,(len(gates)+19)//20)]) if gates else None
        quality[r['id']]=(gates,rods,r['contact'] is not None)
        if not (p/'result.json').is_file():
            continue
        raw=read(p/'result.json')
        events=read(p/'adoption_audit.json') if (p/'adoption_audit.json').is_file() else {}
        by_tag={e['id']:e for v in events.values() for e in v['events']}
        r['base_used']=sum(j['status']=='adopted' and j['tag'] in by_tag
                           for j in raw['requests'] if j['recovery_role']=='base')
        first=r['first_miss']
        contacts=measured.get('bar_events',[])
        r['miss_to_first_contact']='no_miss' if r['base_miss']==0 else 'no_contact' if r['contact'] is False else 'unknown'
        if first and contacts and (p/'tracks.json').is_file():
            hit=min(contacts,key=lambda e:e['sim_ns'])
            lane=read(p/'tracks.json')[hit['vehicle']]
            lo=max((x['host_ns'] for x in lane if x.get('sim_ns',0)<hit['sim_ns']),default=None)
            hi=min((x['host_ns'] for x in lane if x.get('sim_ns',0)>=hit['sim_ns']),default=None)
            deadline=first.get('cutoff_ns')
            if None not in (deadline,lo,hi):
                origin=raw['server_origin_ns']
                r['miss_to_first_contact']='before' if origin+deadline<lo else 'after' if origin+deadline>hi else 'overlaps'
        for i,j in enumerate(raw['requests']):
            if 'risk_lite' not in j:
                continue
            adopted=by_tag.get(j['tag'],{})
            following=next((n for n in raw['requests'][i+1:i+130] if n['vehicle']==j['vehicle'] and
                            n['recovery_role']=='base'),{})
            d=j.get('admission_transfer',{})
            following_adoption=by_tag.get(following.get('tag'),{})
            commit=j.get('time_joint_model',{}).get('committed_ns')
            choices.append(dict(run=r['id'],vehicle=j['vehicle'],tag=j['tag'],release_ms=j['release_ms'],
                **j['risk_lite'],plan_status=j.get('plan_start',{}).get('status'),
                check_start_ns=j.get('plan_start',{}).get('at_ns'),
                plan_limit=j.get('plan_start',{}).get('limit_reason'),
                first_detail=next((x['reason'] for x in d.get('donors',())),None),
                detail_lock_us=d.get('lock_us'),detail_visible_ns=d.get('receiver',{}).get('visible_ns'),
                detail_lead_s=d.get('receiver',{}).get('lead_s'),commit_ns=commit,
                installed=d.get('installed',False),model=j.get('inferred_model'),dpu_us=j.get('dpu_run_us'),
                adopted_ms=(adopted['adopted_ns']-raw['server_origin_ns'])/1e6 if adopted else None,
                next_adopted_ms=(following_adoption['adopted_ns']-raw['server_origin_ns'])/1e6 if following_adoption else None,
                base_successor_status=following.get('status')))
        del raw
    emit(dest/'first_attempts.csv',full)
    emit(dest/'risk_actions.csv',choices)
    emit(dest/'paired_scores.csv',pairs)
    by_pair={}
    for r in full:
        by_pair.setdefault(r['block'],{})[r['arm']]=r
    values=[]; aircraft=[]
    for block, pair in by_pair.items():
        if not {'A','C'}<=pair.keys():
            continue
        a,c=pair['A'],pair['C']
        ra,rc=a['gate3_rod_aircraft'],c['gate3_rod_aircraft']
        ua,uc=a['dpu_us'],c['dpu_us']
        ga,ca,ka=quality[a['id']]
        gc,cc,kc=quality[c['id']]
        aa,co,common=ca-cc,cc-ca,ca&cc
        for v in sorted(ga.keys()|gc.keys()|ca|cc,key=lambda x:int(x[5:])):
            aircraft.append(dict(block=block,condition=a['condition'],a=a['id'],c=c['id'],vehicle=v,
                a_third_rod=v in ca if ka else None,c_third_rod=v in cc if kc else None,
                a_gate3_cm=ga.get(v),c_gate3_cm=gc.get(v),a_reached=v in ga if ka else None,
                c_reached=v in gc if kc else None))
        values.append(dict(block=block,condition=a['condition'],a=a['id'],c=c['id'],
            a_third_rod=ra,c_third_rod=rc,third_rod_delta=rc-ra if None not in (ra,rc) else None,
            a_reached=a['gate3_reached'],c_reached=c['gate3_reached'],
            a_clean=a['clean'] if ka else None,c_clean=c['clean'] if kc else None,
            only_a=','.join(sorted(aa)) if ka and kc else None,only_c=','.join(sorted(co)) if ka and kc else None,
            both_rod=','.join(sorted(common)) if ka and kc else None,
            both_cross_no_rod=len((ga.keys()&gc.keys())-ca-cc) if ka and kc else None,
            a_cm=a['cm'],c_cm=c['cm'],a_bend=a['bend_cm'],c_bend=c['bend_cm'],
            a_dpu_us=ua,c_dpu_us=uc,dpu_delta_pct=100*(uc/ua-1) if ua and uc is not None else None,
            a_miss=a['base_miss'],c_miss=c['base_miss'],c_installed=c['installs']))
    emit(dest/'primary_pairs.csv',values)
    emit(dest/'paired_aircraft.csv',aircraft)
    write_json(dest/'summary.json',dict(expected=len(full),attempted=sum(r['state']!='not_run' for r in full),
        choices=Counter(x['plan_status'] for x in choices),adopted=sum(x['adopted_ms'] is not None for x in choices),
        pairs=values))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('preview','freeze','audit','verify'))
    p.add_argument('out',type=Path)
    p.add_argument('--stage',choices=('technical','formal'),default='formal')
    p.add_argument('--first-block',type=int,choices=range(1,7),default=1)
    a=p.parse_args()
    if a.action in ('preview','freeze'):
        freeze(a.out,a.stage,a.action=='preview',a.first_block)
    else:
        audit(a.out,a.stage,a.action=='verify')


if __name__=='__main__':
    main()
