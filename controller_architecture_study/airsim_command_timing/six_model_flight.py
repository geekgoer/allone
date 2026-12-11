"""Freeze and audit the six-model development flights."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

from .bend_severity_audit import physical_details
from .capacity_study import union
from .fullroute_plan import write_json
from .joint18_board_stage import GOLDEN_TOLERANCE
from .joint18_catalog import RESULTS
from .large_pool_equal_audit import observed
from .large_pool_flight import geometry, run_case, safe_budget, scene, settings
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_contact_audit import measure, paired
from .speed_ac_study import table
from .turn_score import spatial_score


MODELS=(3,16,7,17,2,6)
PREVIOUS=RESULTS/'central_large_pool_20261210_001'
TARGETS={'low':(180,16),'rate':(90,16),'rate_repeat':(90,16),'model':(90,7)}
ORDERS=(('low','rate','model','rate_repeat'),('rate_repeat','model','rate','low'))


def freeze(out):
    path=out/'development_freeze.json'
    if path.exists():
        design=read(path)
        check_admission(out,design['rows'][0]['case'],read(out/'profile/profile.json'))
        return design
    source=PREVIOUS/'profile/profile.json'
    profile=read(source)
    profile['allowed_models']=list(MODELS)
    profile['default_model']=16
    for key in ('costs','models'):
        profile[key]={str(m):profile[key][str(m)] for m in MODELS}
    profile['phase_mse']={k:{str(m):e[str(m)] for m in MODELS} for k,e in profile['phase_mse'].items()}
    (out/'profile').mkdir(parents=True,exist_ok=True)
    profile_path=out/'profile/profile.json'
    write_json(profile_path,profile)
    rows=[]
    for direction,order in zip((1,-1),ORDERS):
        c=scene(1,'single',4.75,direction,4)
        geometry(c)
        for k in order:
            config=[TARGETS[k]]
            jobs=table(c,config)
            budget,limits=safe_budget(c,jobs,profile)
            rows.append(dict(id=f"single_{'right' if direction==1 else 'left'}_{k}",key=k,direction=direction,
                             case=c,config=config,jobs=jobs,budget_us=budget,limits=limits))
    check_admission(out,rows[0]['case'],profile)
    write_json(path,dict(rows=rows,source_sha256=digest(source),profile_sha256=digest(profile_path),
                         straight_span_m=[10.,25.],bend_group=0,net_loss_cm=1.30,min_bend_cm=1.,
                         min_phase_difference_cm=1.,time_window_ms=360))
    return read(path)


def check_admission(out,c,profile):
    high=table(c,[(90,6)])
    overlap=sorted([dict(j,release_ms=j['release_ms']+i) for j in high for i in range(3)],key=lambda j:j['release_ms'])
    assert safe_budget(c,high,profile)[1]['feasible']
    assert not safe_budget(c,overlap,profile)[1]['feasible']
    write_json(out/'admission_examples.json',dict(single_id6=safe_budget(c,high,profile)[1],
               overlapping_id6=safe_budget(c,overlap,profile)[1],api_us=profile['costs']['6']['api_us']))


def check_deployment(out):
    root=out/'runtime'
    if (root/'flight_hashes.json').exists():
        f=read(root/'flight_hashes.json')
        if f['arm_sha256']!=digest(root/'arm_resources/ps_central_admission') or f['plugin']!=(root/'plugin_hash.txt').read_text().strip():
            raise RuntimeError('six-model flight deployment changed')
    else:
        write_json(root/'flight_hashes.json',dict(arm_sha256=digest(root/'arm_resources/ps_central_admission'),
                   plugin=(root/'plugin_hash.txt').read_text().strip(),goldens_sha256=digest(root/'goldens_board.json')))
    raw=read(root/'goldens_board.json')
    if raw['wire_tag_hex']!='9253dd1fc87f8d7f':raise ValueError('wrong golden release')
    models={r['identity']['id']:r['rows'] for r in raw['models']}
    passed={}
    for model in MODELS:
        rr=models[model]
        error=max(abs(a-b) for r in rr for a,b in zip(r['actual'],r['reference']))
        if len(rr)!=32 or any(r['status']!=0 for r in rr) or error>GOLDEN_TOLERANCE:raise ValueError(f'golden ID {model}')
        passed[model]=dict(count=len(rr),max_abs=error)
    write_json(root/'goldens_six.json',passed)


def develop_six(out,args,client,profile):
    check_deployment(out)
    des=freeze(out)
    for r in des['rows']:
        run_case(out,args,client,r['id'],r['case'],r['config'],profile)
    audit_development(out)


def supplement_development(out,args,client,profile):
    check_deployment(out)
    original=read(out/'development_audit.json')
    des=read(out/'development_freeze.json')
    failed=[original['pairs'][d][k]['upgraded'] for d,k in (('1','model'),('-1','repeat'))
            if not original['pairs'][d][k]['match']['pass_']]
    rows=[dict(r,source=r['id'],id='technical_'+r['id']) for r in des['rows'] if r['id'] in failed]
    freeze_path=out/'technical_development_freeze.json'
    if not freeze_path.exists():write_json(freeze_path,dict(replaced=rows,reason='initial position outside frozen tolerance'))
    for r in read(freeze_path)['replaced']:
        run_case(out,args,client,r['id'],r['case'],r['config'],profile)
    audit_development(out,True)


def audit_development(out,technical=False):
    d=read(out/'development_freeze.json')
    profile=read(out/'profile/profile.json')
    if digest(out/'profile/profile.json')!=d['profile_sha256']:raise ValueError('six-model profile changed')
    by_dir={1:{},-1:{}}
    substitute={r['source']:r for r in read(out/'technical_development_freeze.json')['replaced']} if technical else {}
    for source in d['rows']:
        row=substitute.get(source['id'],source)
        case=row['case']
        name=row['id']
        p=out/name
        r=measure(p,dict(row,arm=row['key'],route=name,speed='5',initial_offsets=case['initial_offsets'],wind={'direction':0}),
                  dict(routes={name:{'5':{'case':case}}},costs=profile['costs']))
        if r.get('branches'):
            cfg=read(p/'config.json')
            if cfg['joint18']!=settings(case,profile,False):raise ValueError('fixed policy changed')
            raw=read(p/'result.json')
            expected=row['config'][0][1]
            if any(x.get('inferred_model',x['model'])!=expected for x in raw['requests']):raise ValueError('fixed model changed')
            track=read(p/'tracks.json')['Drone1']
            flow=observed(p,case,r,d['time_window_ms'])
            r['straight_cm']=spatial_score(track,raw['server_origin_ns'],case['layouts'][0],*d['straight_span_m']).get('equivalent_cm')
            r.update(stages=flow['stages'],windows=flow['gate_windows']['Drone1'],adopted=flow['adopted'],
                     turn_net_cm=min((g['cm'] for g in r['gate_points'] if g['gate'] in (2,3)),default=None))
        by_dir[row['direction']][row['key']]=r
    results={}
    for direction,rr in by_dir.items():
        if not rr:continue
        pairs={}
        for k,a,b in (('repeat','rate','rate_repeat'),('rate','low','rate'),('model','rate','model')):
            first,second=rr[a],rr[b]
            match=paired(first.get('initial',{}),second.get('initial',{}),1)
            valid=match['pass_'] and all(x.get('finished') and x.get('timing') and
                  all(x.get(key) is not None for key in ('straight_cm','bend_cm','turn_net_cm')) for x in (first,second))
            delta={key:second[key]-first[key] for key in ('straight_cm','bend_cm','turn_net_cm','dpu_us')} if valid else {}
            if valid:delta['bend_dpu_us']=second['stages']['bend']['dpu_us']-first['stages']['bend']['dpu_us']
            pairs[k]=dict(valid=valid,match=match,delta=delta,base=first['id'],upgraded=second['id'])
        for k in ('rate','model'):
            action=pairs[k]; repeat=pairs['repeat']
            z=action['delta']; q=repeat['delta']
            action['qualified']=bool(z and q and z['turn_net_cm']>=-d['net_loss_cm'] and
                (z['turn_net_cm']>=max(d['min_bend_cm'],abs(q['turn_net_cm'])) or
                 (-z['bend_cm']>=max(d['min_bend_cm'],abs(q['bend_cm'])) and
                  z['straight_cm']-z['bend_cm']>=d['min_phase_difference_cm'])))
        results[direction]=pairs
    shortlist=[k for k in ('rate','model') if all(x[k]['qualified'] for x in results.values())]
    dest=out/('technical_development_audit.json' if technical else 'development_audit.json')
    write_json(dest,dict(runs=by_dir,pairs=results,shortlist=shortlist))
    return shortlist


def closed_eligibility(out):
    technical=out/'technical_development_audit.json'
    development=read(technical if technical.exists() else out/'development_audit.json')
    device=out/'device/device_summary.json'
    replay=read(device); freeze=read(device.with_name('replay_freeze.json'))
    if set(replay)!=set(freeze['scenarios']) or any('misses' not in x for x in replay.values()):
        raise RuntimeError('capacity first attempts are incomplete')
    sizes=[]
    for n in (12,24,32,48):
        candidates=[x for x in replay.values() if x['n']==n]
        cheap=[x for x in candidates if x['kind']=='base' and x['misses_with_delivery_reserve']==0]
        for action in ('rate','model'):
            upgrade=[x for x in candidates if x['kind']==action]
            physical_pressure=upgrade and all(x['misses_in_bend'] and x['misses_with_busy_arrival'] and
                (x['demand_witness']['ratio']>1 or
                 (x['api_busy']>=.80 and x['misses_with_busy_arrival']/x['requests']>=.01)) for x in upgrade)
            if cheap and physical_pressure:sizes.append(dict(n=n,action=action,upgrade=upgrade))
    qualified=[x for x in sizes if x['action'] in development['shortlist']]
    selection=dict(shortlist=development['shortlist'],device_boundaries=sizes,
                   chosen=qualified[0] if qualified else None,device_sha256=digest(device))
    from .six_model_device import transfer_example
    selection['device_examples']={f"{a}/{n}":e for n in (12,24,32,48) for a in ('rate','model')
                                  if (e:=transfer_example(device.parent,replay,n,a))}
    write_json(out/'closure_eligibility.json',selection)
    profile=read(out/'profile/profile.json')
    admission={}
    for n in (12,24,32,48):
        c=scene(n,'reverse',4.75,1,4,True)
        fleet=admission[n]={}
        for p in (90,120,150,180,195):
            for spread in (False,True):
                use=dict(c,initial_phase_ms=[(p if spread else 90)*i//n for i in range(n)])
                fleet[f'16/{p}/{"spread" if spread else "normal"}']=safe_budget(use,table(use,[(p,16)]*n),profile)[1]
        online=dict(c,initial_phase_ms=[180*i//n for i in range(n)])
        fleet['online_baseline']=safe_budget(online,table(online,[(180,16)]*n,True),profile)[1]
    write_json(out/'closed_admission.json',admission)
    chosen=selection['chosen']
    if chosen is None:
        write_json(out/'closed_verdict.json',dict(qualified=False,reason='eligible device and flight evidence did not overlap'))
        return None
    n=chosen['n']
    if not admission[n]['online_baseline']['feasible']:
        write_json(out/'closed_verdict.json',dict(qualified=False,reason='PS admission rejects the online baseline before flight',
                   n=n,online_baseline=admission[n]['online_baseline']))
        return None
    settings_path=RESULTS/'central_speed_ac_20261210_001/Blocks_speed/diagnostic_settings.json'
    sim=read(settings_path);template=sim['Vehicles']['Drone1']
    sim['Vehicles']={f'Drone{i+1}':dict(template,Y=-66.+12*i) for i in range(chosen['n'])}
    write_json(out/'sim_six_closed.json',sim)
    return chosen


def closed(out,args,client,profile):
    check_deployment(out)
    x=closed_eligibility(out)
    if x is None:raise RuntimeError('development and capacity conditions have no common eligible workload')
    n=x['n']; upgrade=7 if x['action']=='model' else 16
    rows=[]; results={}
    for direction in (1,-1):
        c=scene(n,'reverse',4.75,direction,4,True)
        spread=dict(c,initial_phase_ms=[180*i//n for i in range(n)])
        fleet={
            'base_normal':(c,[(180,16)]*n),
            'base_spread':(spread,[(180,16)]*n),
            'model_long':(spread,[(180,7)]*n),
            'intermediate':(spread,[(150,3)]*n),
            'mixed':(spread,[(90,upgrade) if i%3==0 else (180,16) for i in range(n)]),
            'rate':(c,[(90,16)]*n),
            'online':(spread,[(180,16)]*n),
        }
        for k,(case,config) in fleet.items():
            name=f"pre_{n}_{direction:+}_{k}"
            online=k=='online';jobs=table(case,config,online)
            budget,cap=safe_budget(case,jobs,profile)
            rows.append(dict(id=name,n=n,direction=direction,key=k,case=case,config=config,adaptive=online,
                             jobs=jobs,budget_us=budget,limits=cap))
    pre=out/'closed_development_freeze.json'
    if not pre.exists():write_json(pre,dict(rows=rows,eligibility_sha256=digest(out/'closure_eligibility.json')))
    for row in read(pre)['rows']:
        v=run_case(out,args,client,row['id'],row['case'],row['config'],profile,row['adaptive'])
        results.setdefault(row['key'],[]).append(v)
        write_json(out/'closed_development.json',results)
    viable={k:rr for k,rr in results.items() if len(rr)==2 and all(r.get('finished') and r.get('timing')
            and r.get('bend_cm') is not None for r in rr)}
    if 'online' not in viable or len(viable)<2:
        write_json(out/'closed_verdict.json',dict(qualified=False,reason='fixed or online full-route preflight did not qualify'))
        return
    static=min((k for k in viable if k!='online'),key=lambda k:(-mean(r['min_cm'] for r in viable[k]),
               mean(r['bend_cm'] for r in viable[k]),mean(r['dpu_us'] for r in viable[k])))
    formal=out/'closed_formal_freeze.json'
    if not formal.exists():
        rows=[]
        chosen=next(r for r in read(pre)['rows'] if r['key']==static)
        for variant,(shape,level) in enumerate((('single',4.65),('reverse',4.15),('reverse',4.5))):
            for i,direction in enumerate((1,-1),1):
                block=variant*2+i
                c=scene(n,shape,level,direction,7+variant,shape=='reverse')
                geometry(c)
                for arm in ('AC' if block%2 else 'CA'):
                    online=arm=='C'
                    case=dict(c,initial_phase_ms=[180*i//n for i in range(n)]) if online or 'spread'==static.split('_')[-1] or static in ('model_long','mixed','intermediate') else c
                    config=[(180,16)]*n if online else chosen['config']
                    jobs=table(case,config,online); budget,cap=safe_budget(case,jobs,profile)
                    rows.append(dict(id=f'formal_{n}_{block:02}_{arm}',n=n,block=block,arm=arm,adaptive=online,case=case,
                                     jobs=jobs,config=config,budget_us=budget,limits=cap))
        write_json(formal,dict(rows=rows,static=static,profile_sha256=digest(out/'profile/profile.json'),
                             selection_sha256=digest(pre),board=read(out/'runtime/flight_hashes.json')))
    for row in read(formal)['rows']:
        run_case(out,args,client,row['id'],row['case'],row['config'],profile,row['adaptive'])
    audit_closed(out)


def audit_closed(out):
    f=read(out/'closed_formal_freeze.json')
    profile=read(out/'profile/profile.json')
    if f['profile_sha256']!=digest(out/'profile/profile.json'):raise ValueError('closed profile changed')
    runs={};groups={}
    for row in f['rows']:
        p=out/row['id'];case=row['case'];name=row['id']
        r=measure(p,dict(row,route=name,speed='5',initial_offsets=case['initial_offsets'],wind={'direction':0}),
                  dict(routes={name:{'5':{'case':case}}},costs=profile['costs']))
        if r.get('branches'):
            if read(p/'config.json')['joint18']!=settings(case,profile,row['adaptive']):
                raise ValueError('closed policy changed')
            r.update(physical_details(p,case,r))
            r['flow']=observed(p,case,r,360)
        runs[name]=r
        groups.setdefault(row['block'],{})[row['arm']]=row
    pairs=[]
    for num,g in groups.items():
        a,c=(runs[g[k]['id']] for k in 'AC')
        match=paired(a.get('initial',{}),c.get('initial',{}),g['A']['n'])
        valid=match['pass_'] and a['finished'] and c['finished']
        ds={key:c[key]-a[key] if valid and None not in (a[key],c[key]) else None for key in ('min_cm','bend_cm','dpu_us')}
        w=closed_window(out,a,c,g) if valid else None
        pairs.append(dict(block=num,A=a['id'],C=c['id'],matched=match,A_contact=a['contact'],C_contact=c['contact'],
                          A_passed=a['finished'],C_passed=c['finished'],deltas=ds,witness=w))
    write_json(out/'closed_audit.json',dict(pairs=pairs,runs=runs))


def closed_window(out,a,c,g):
    rows={k:read(out/g[k]['id']/'result.json')['requests'] for k in 'AC'}
    case=g['A']['case']
    fa,fc=a['flow']['gate_windows'],c['flow']['gate_windows']
    for plane,names in fa.items():
        for gate,old in names.items():
            new=fc[plane][gate]
            if not new['bend'] or None in (old['adopted'],new['adopted']) or new['adopted']<=old['adopted']:continue
            anchors={}
            for v,bends in zip(case['vehicles'],case['bends']):
                if v==plane:continue
                for k,w in (('A',old),('C',new)):
                    lo=w['crossing_ms']*1000-360_000;hi=w['crossing_ms']*1000
                    own=[(r['dpu_api_start_ns']/1000,r['dpu_api_end_ns']/1000) for r in rows[k]
                         if r['vehicle']==v and 'dpu_api_start_ns' in r and
                         not any(x<=r['position'][0]/5<y for x,y in bends)]
                    anchors[v,k]=union(own,lo,hi)
            donors=[dict(vehicle=v,A_us=x,C_us=anchors[v,'C'],less_us=x-anchors[v,'C']) for (v,k),x in anchors.items()
                    if k=='A' and x>anchors[v,'C']]
            if donors:
                nets=[next(z['net_cm'] for z in r['gates'] if z['vehicle']==plane and z['gate']==int(gate)) for r in (a,c)]
                return dict(receiver=plane,gate=gate,A=old,C=new,net_cm_A_C=nets,
                            donors=sorted(donors,key=lambda d:-d['less_us']),interpretation='observed correlation')
    return None


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','audit','audit-technical','closed-gate','audit-closed'));parser.add_argument('out',type=Path)
    a=parser.parse_args()
    {'freeze':freeze,'audit':audit_development,'audit-technical':lambda p:audit_development(p,True),
     'closed-gate':closed_eligibility,'audit-closed':audit_closed}[a.action](a.out)
