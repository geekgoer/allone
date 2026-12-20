"""Freeze and audit the end-to-end joint-policy pilot on the parallel DPU path."""
import argparse
from collections import Counter
from pathlib import Path

from .fullroute_plan import VEHICLES, calendar, reference, write_json
from .joint18_catalog import RESULTS
from .run_fullroute import fly, read, track_metrics
from .run_single_period_contrast import digest
from .turn_score import spatial_score


def freeze(out):
    path = out / 'joint_policy_freeze.json'
    if path.exists():
        raise FileExistsError(path)
    phase_file = RESULTS / 'central_joint18_stage2_20261207_001/phase_summary.json'
    route_file = RESULTS / 'central_switchback_duel_20261207_001/transfer_freeze.json'
    measurements, old = read(phase_file), read(route_file)
    models = measurements['models']
    if set(map(int, models)) != set(range(1, 19)) or any(r['successes'] != 846 for r in models.values()):
        raise ValueError('incomplete release001 development measurements')
    case = old['case']
    case['initial_phase_ms'] = [0, 0, 0]
    base = [dict(j, model=9) for j in calendar(case, [180]*3)]
    grid = []
    for job in base:
        grid.append(job)
        t = job['release_ms'] + 90
        # Only offer a midpoint when a regular endpoint exists in the horizon.
        if t+90 < case['duration_ms']:
            grid.append(dict(job, release_ms=t, optional=True))
    grid.sort(key=lambda row: (row['release_ms'], row['priority']))
    scheduled = [dict(job) for job in base]
    for w in old['windows']:
        cutoff = (w['switchback']['reversal_s']-.18)*1000
        for job in [j for j in scheduled if j['vehicle'] == w['vehicle'] and j['release_ms'] >= cutoff][:2]:
            job['model'] = 5
    errors = {g: {m: r['groups']['development'][g]['int8_mse'] for m,r in models.items()}
              for g in models['5']['groups']['development']}
    out.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(case=case, budget_us=75000, costs=old['costs'], phase_mse=errors,
                          price_per_100us=.04, arms=dict(A=base, B=scheduled, C=grid),
                          sources={str(p): digest(p) for p in (phase_file,route_file)}))


def score(folder, *, raw=None, cfg=None, tracks=None):
    raw = read(folder/'result.json') if raw is None else raw
    cfg = read(folder/'config.json') if cfg is None else cfg
    case, rows = cfg['case'], raw['requests']
    if raw.get('ready_policy')!=cfg['joint18'].get('ready_policy','edf'):
        raise ValueError('wrong dispatcher in board result')
    audit = read(folder/'adoption_audit.json')
    tracks = read(folder/'tracks.json') if tracks is None else tracks
    planned = cfg['jobs']
    if len(rows) != len(planned):
        raise ValueError('incomplete reservation log')
    best_effort = cfg['joint18'].get('fleet60_best_effort',False)
    if best_effort and (not raw.get('fleet60_best_effort') or
                        not cfg['joint18'].get('fleet60_study')):
        raise ValueError('wrong overload dispatcher in board result')
    # In the overload experiment both protected and optional releases are
    # original demand. A refused request remains in the scoring denominator.
    expected = {i: j['model'] for i,j in enumerate(planned,1) if best_effort or not j.get('optional')}
    demand=len(expected)
    if cfg['joint18'].get('fleet48_mode'):
        if raw.get('fleet48_mode')!=cfg['joint18']['fleet48_mode']:
            raise ValueError('wrong 48-aircraft experiment mode')
        for j,p in zip(rows,planned,strict=True):
            if j['status']=='fleet48_not_committed':
                d=j['fleet48_feedback']
                if ('feedback_edge' not in p or d['kept'] or 'input_begin_ns' in j or 'dpu_start_ns' in j):
                    raise ValueError('invalid uncommitted frequency slot')
                expected.pop(j['tag'])
    withdrawn=[]
    if 'recovery' in cfg['joint18']:
        for j,p in zip(rows,planned):
            if j['status']!='recovery_withdrawn':
                continue
            a=j.get('recovery_admission',{})
            if (j['tag'] not in expected or p.get('recovery_role')!='extra' or a.get('status')!='withdrawn'
                    or a['at_ns']+1_000_000>=j['release_ns'] or a['slack_us']<=0
                    or 'dpu_start_ns' in j or 'command_send_ns' in j):
                raise ValueError('invalid recovery withdrawal')
            expected.pop(j['tag'])
            withdrawn.append(j['tag'])
    edits, orders, decisions = [], [], []
    if cfg['case'].get('isolated_trial'):
        renamed=set()
        for row in rows:
            model=row.get('time_joint_model')
            if model and model['direct']:
                r=row['tag']
                pair_target=model.get('pair_target')
                trace=rows[pair_target-1]['admission_transfer'] if pair_target else row['admission_transfer']
                if pair_target:
                    peer=rows[pair_target-1]['time_joint_model']
                    base19=cfg['joint18'].get('recovery',{}).get('base19',False)
                    costs=cfg['joint18']['costs']
                    expected_delta=(costs[str(peer['after'])]['api_us']
                                    -costs[str(peer['before'])]['api_us']*peer['was_enabled']
                                    +costs[str(model['after'])]['api_us']-costs[str(model['before'])]['api_us'])
                    if (peer.get('pair_donor')!=r or (base19 and
                            (model['after']!=19 or peer['delta_us']!=expected_delta or
                             model['committed_ns']!=peer['committed_ns'])) or (not base19 and
                            (peer['before']!=model['after'] or peer['after']!=model['before'] or
                             peer['delta_us']!=0)) or
                            planned[pair_target-1]['vehicle']==planned[r-1]['vehicle']):
                        raise ValueError('invalid same-cost two-aircraft model exchange')
                if (not trace['installed'] or r in renamed or (r in expected)!=model['was_enabled'] or
                        model['before']!=planned[r-1]['model'] or model['after'] not in cfg['joint18']['allowed_models'] or
                        model['committed_ns']+1_000_000>=row['release_ns']):
                    raise ValueError('invalid direct model or activation edit')
                expected[r]=model['after']
                edits.append(r)
                renamed.add(r)
            if 'transfer_from' not in row:
                continue
            d,r=row['transfer_from'],row['tag']
            left,right=planned[d-1],planned[r-1]
            trace=row['admission_transfer']
            end=min(rows[d-1]['release_ns'],row['release_ns'])
            if (not trace['installed'] or d in renamed or r in renamed or d not in expected or
                    (r in expected)!=bool(model and model['was_enabled'])
                    or rows[d-1].get('transfer_to')!=r or rows[d-1]['status']!='recovery_transferred'
                    or left['recovery_role']!='extra' or (r not in expected and right['recovery_role']!='extra')
                    or left['vehicle']==right['vehicle'] or (not model and left['model']!=right['model'])
                    or trace['lock_acquired_ns']+trace['lock_us']*1000+1_000_000>=end):
                raise ValueError('invalid pre-release transfer')
            before=expected.pop(d)
            expected[r]=model['after'] if model else before
            edits.append(r)
            renamed.update((d,r))
    for j in rows:
        d = j.get('joint_decision')
        if not d:
            continue
        decisions.append(d)
        if d['status'] == 'installed':
            if d['state_tag'] != j['tag'] or j['status'] != 'adopted':
                raise ValueError('unconfirmed source command')
            targets = [d['end_tag']] + ([d['mid_tag']] if d['calls']==2 else [])
            for tag in targets:
                target = planned[tag-1]
                if target['vehicle']!=j['vehicle'] or target['release_ms']<=j['release_ms']:
                    raise ValueError('invalid target identity')
                expected[tag]=d['model']
                edits.append(tag)
    if 'rate_quota' in cfg['joint18'] or 'rate_elastic' in cfg['joint18']:
        elastic=cfg['joint18'].get('rate_elastic')
        rate_tags={j['tag'] for j in rows if j.get('rate_selection')=='installed'}
        admitted=set()
        for j in rows:
            group=j.get('rate_group')
            if not group:continue
            chosen=rate_tags.intersection(group['eligible'])
            if len(chosen)!=group['filled'] or len(chosen)>group['budget'] or admitted&chosen:
                raise ValueError('rate allocation differs from accepted quota')
            admitted.update(chosen)
        if admitted!=rate_tags or any(not planned[tag-1].get('optional') for tag in admitted):
            raise ValueError('rate allocation was not reserved')
        if elastic:
            protected={i for i,j in enumerate(planned,1) if j.get('rate_role')=='protected'}
            if len(protected)+len(admitted)>elastic['extras'] or any(
                    planned[t-1].get('rate_role')!='candidate' for t in admitted):
                raise ValueError('elastic rate allocation exceeds the whole-flight policy')
        expected.update((tag,planned[tag-1]['model']) for tag in admitted)
        edits.extend(sorted(admitted))
    if 'gate_risk' in cfg['joint18']:
        committed=sorted((x for j in rows for x in j.get('block_attempts',[])
                          if x.get('status')=='block_installed'),key=lambda x:x['commit_ns'])
        for block in committed:
            off,on=block['off_tags'],block['on_tags']
            if (len(set(off))!=2 or len(on) not in (0,2) or len(set(on))!=len(on)
                    or set(off)&set(on) or any(t not in expected or rows[t-1].get('block_removed')!=block['donor_anchor'] for t in off)
                    or any(t in expected or rows[t-1].get('block_application')!=block['donor_anchor'] for t in on)
                    or any(planned[t-1]['model']!=16 for t in off+on)):
                raise ValueError('invalid two-update atomic commitment')
            for t in off:
                del expected[t]
            expected.update((t,16) for t in on)
            edits.extend(on)
        for j in rows:
            d=j.get('risk_decision',{})
            if d.get('status')=='timing_installed':
                old,new=(d['timing'][k] for k in ('original_tag','selected_tag'))
                win=planned[j['tag']-1]['risk_window']
                allowed={i+1 for i in win['timing_slots']}
                if old not in expected or new in expected or old not in allowed or new not in allowed or \
                        planned[old-1]['logical_job_id']!=planned[new-1]['logical_job_id'] or \
                        rows[new-1].get('timing_application')!=j['tag'] or \
                        expected[old]!=planned[new-1]['model']:
                    raise ValueError('timing switch violates the logical reservation')
                expected[new]=expected.pop(old)
                edits.append(new)
                continue
            if d.get('status')!='installed':
                continue
            arm=d['selected_action']
            if arm not in (1,2,3,4,5):
                raise ValueError('unrecognized gate-risk action')
            window=planned[j['tag']-1]['risk_window']
            if (d['mid_tag'],d['second_tag'])!=(window['mid']+1,window['second']+1):
                raise ValueError('gate-risk commitment moved outside its reserved window')
            tags=([j['tag'],d['second_tag']] if arm in (2,3,4,5) else [])
            if arm in (1,4,5):
                tags.append(d['mid_tag'])
            model=3 if arm in (2,4) else 7 if arm in (3,5) else 16
            if model!=d['selected_model'] or any(tag in edits or rows[tag-1].get('risk_application')!=j['tag'] for tag in tags):
                raise ValueError('gate-risk edit identity mismatch')
            expected.update((tag,model) for tag in tags)
            edits.extend(tags)
    journals={name:{ev['id']:ev for ev in a['events']} for name,a in audit.items()
              if a.get('enabled') and a.get('vehicle')==name}
    adopted={}
    used=Counter()
    origin=raw['server_origin_ns']
    for tag,(row,job) in enumerate(zip(rows,planned),1):
        if (row['tag'],row['vehicle'],row['release_ms'])!=(tag,job['vehicle'],job['release_ms']):
            raise ValueError('reservation identity mismatch')
        if tag not in expected:
            if row['status'] not in ('unused_opportunity','recovery_withdrawn','recovery_transferred','fleet48_not_committed') or 'dpu_start_ns' in row:
                raise ValueError('unplanned dispatch')
            continue
        if row['model']!=expected[tag] or row.get('inferred_model',row['model'])!=expected[tag]:
            raise ValueError('installed and executed models differ')
        if 'inferred_model' in row:
            used[row['inferred_model']]+=1
        ev=journals.get(row['vehicle'],{}).get(tag,{})
        if (ev.get('accepted') and ev.get('adopted_ns') and 'cutoff_ns' in row
                and ev['previous']==row['sample_adopted_id'] and ev['expires_ns']==origin+row['cutoff_ns']
                and ev['received_ns']<=ev['taken_ns']<=ev['adopted_ns']<=ev['expires_ns']):
            adopted[tag]=ev['adopted_ns']
        if row.get('ready_count',0)>1:
            orders.append((tag,row['edf_first_tag']))
    quality={v:dict(gates=track_metrics(tracks.get(v,[]),case,i,origin),
                    bends=[spatial_score(tracks.get(v,[]),origin,case['layouts'][i],reference(case['layouts'][i],a)[0])
                           for a,_ in case['bends'][i]]) for i,v in enumerate(case.get('vehicles',VEHICLES))}
    intervals=[]
    for d in decisions:
        if d['status']=='installed' and d['calls']==2:
            tags=[d['state_tag'],d['mid_tag'],d['end_tag']]
            intervals.append(dict(tags=tags,adoption_gaps_ms=[(adopted[b]-adopted[a])/1e6
                                  if a in adopted and b in adopted else None for a,b in zip(tags,tags[1:])]))
    return dict(clock_consistent=raw['clock_consistent'],planned=len(expected),on_time=len(adopted),
                offered=demand,recovery_withdrawn=len(withdrawn),
                edited=len(edits),edited_on_time=sum(tag in adopted for tag in edits),models=dict(used),
                decisions=dict(Counter(d['status'] for d in decisions)),
                added_updates=sum(planned[tag-1].get('optional',False) or
                                  planned[tag-1].get('rate_role')=='protected' for tag in expected),
                contested=len(orders),different_from_edf=sum(a!=b for a,b in orders),
                shorter_intervals=intervals,
                dpu_us=raw['dpu_us'],budget_us=cfg['budget_us'],quality=quality)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('freeze','jointpilot','jointcompare','jointreference','score'))
    p.add_argument('out',type=Path)
    p.add_argument('--binary')
    p.add_argument('--sim-host',default='192.168.77.1')
    p.add_argument('--port',type=int,default=41593)
    p.add_argument('--jump',default='vitis-vm')
    p.add_argument('--board',default='axu3egb')
    p.add_argument('--remote-dir',default='/home/root/tcs_dnn_actions_20261201_001/validated')
    args=p.parse_args()
    out=args.out
    if args.action=='freeze':
        freeze(out)
        return
    if args.action=='score':
        print(score(out))
        return
    import airsim
    plan=read(out/'joint_policy_freeze.json')
    if not all(digest(Path(k))==v for k,v in plan['sources'].items()):
        raise ValueError('frozen evidence changed')
    args.joint18=True
    client=airsim.MultirotorClient(ip=args.sim_host,port=args.port,timeout_value=8)
    if not client.ping():
        raise RuntimeError('simulator unavailable')
    slots=['smoke_C'] if args.action=='jointpilot' else [
        f'{k}_{arm}' for k,order in enumerate(('ABC','BCA','CAB'),1) for arm in order]
    if args.action=='jointcompare':
        slots=plan.get('comparison_slots',slots)
    reference_table=None
    if args.action=='jointreference':
        reference=read(out/'fixed_reference_freeze.json')
        if digest(out/'joint_policy_freeze.json')!=reference['source_sha256']:
            raise ValueError('fixed reference has a different route or budget')
        reference_table=reference['jobs']
        slots=reference['slots']
    if 'experiment_identity' in plan:
        binary_hash=(out/'arm_resources/SHA256SUMS.txt').read_text().split()[0]
        if binary_hash!=plan['experiment_identity']['arm_sha256']:
            raise ValueError('frozen ARM identity changed')
        for path,expected in plan['experiment_identity']['scoring_sha256'].items():
            if digest(Path(path))!=expected:
                raise ValueError('frozen scorer changed: '+path)
    for name in slots:
        folder=out/name
        if folder.exists():
            print('Preserving first attempt',name,flush=True)
            continue
        spec=plan.get('trials',{}).get(name,{})
        arm=spec.get('arm',name[-1])
        case=plan['case']
        if 'initial_offsets' in spec:
            case={**case,'initial_offsets':spec['initial_offsets']}
        table=reference_table if reference_table is not None else plan['arms'][arm]
        cfg=dict(costs=plan['costs'],ready_policy='edf')
        if arm=='C':
            cfg.update(ready_policy='joint18_v1',phase_mse=plan['phase_mse'],bends=plan['case']['bends'],
                       price_per_100us=plan['price_per_100us'])
        try:
            fly(args,client,folder,case,table,plan['budget_us'],joint18=cfg,mode='PIPE')
            measured=score(folder)
            write_json(folder/'joint_score.json',measured)
            print(name,{k:v for k,v in measured.items() if k not in ('quality','shorter_intervals')},flush=True)
        except Exception as error:
            if folder.exists():
                write_json(folder/'failure.json',dict(error=repr(error)))
            if args.action=='jointpilot':
                raise
            print(name,repr(error),flush=True)


if __name__=='__main__':
    main()
