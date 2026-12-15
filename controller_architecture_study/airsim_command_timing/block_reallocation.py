"""Frozen two-update blocks and equal-budget allocation for Gate 3."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import median

from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .gate3_timing import BUDGET_US, ROOT, case, freeze, logical_table, midpoints, roster, wind
from .gate_risk import gate_frame
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_study import table

PREVIOUS=ROOT/'central_gate3_timing_20261214_001'
PROFILE=PREVIOUS/'formal/profile/profile.json'
SHAPES=('single','reverse')


def windows(c,full):
    data={}
    for v in c['vehicles']:
        m=midpoints(c,full,v)
        for kind,(a,b) in zip(('E','L'),(m[:2],m[2:])):
            data[v,kind]=dict(owner=v,kind=kind,left=a['left'],end=b['right'],
                slots=[a['t'],b['t']],freeze=a['freeze'],g3=a['gate3'],g2=a['gate2'],
                locked=bool(a['gate2_cover'] or b['gate2_cover']))
    return data


def grid(c,full,segments,disabled=(),groups=(),mode='observe',effects=None,h=1.,floor=0.):
    disabled=set(disabled)
    for k in disabled:
        if segments[k]['locked']:
            raise ValueError(f'cannot withdraw a shared Gate 2 block: {k}')
    jobs=[dict(j) for j in full]
    pos={(j['vehicle'],j['release_ms']):i for i,j in enumerate(jobs)}
    for k in disabled:
        for t in segments[k]['slots']:
            jobs[pos[k[0],t]]['optional']=True
    for group,items in enumerate(groups):
        for v,k in items:
            s=segments[v,k]
            if len(items)>1 and s['locked']:
                raise ValueError('shared block cannot be reassigned')
            frame=gate_frame(c,c['vehicles'].index(v),3)
            center,n,_,width,height=frame
            mark=jobs[pos[v,s['left']]]
            if 'risk_window' in mark:
                raise ValueError('anchor registered twice')
            mark['risk_window']=dict(block=True,block_group=group,gate=3,key=f"{c['shape']}/{k}",
                other_on=(v,'E' if k=='L' else 'L') not in disabled,center=center.tolist(),nx=float(n[0]),
                ny=float(n[1]),half_width=width,half_height=height,body=c['body_plus_margin_m'],
                mid=pos[v,s['slots'][0]],second=pos[v,s['slots'][1]])
    settings=dict(enable=True,block_mode=mode,block_h_cm=h,block_floor_cm=floor,effects=effects or {},
                  method='current',dispatch=False)
    return dict(c,gate_risk=settings),jobs


def fleet_case(shape,level,direction,seed,cohort=3):
    c=case(45,(shape,level,direction,seed))
    c['offsets']=[[0.,-66.+(20 if cohort==3 else 64)*i,0.] for i in range(45)]
    if cohort==3:
        return c
    mirror=case(45,(shape,level,-direction,seed))
    source=deepcopy(c)
    for i in range(45):
        # Use the same path and entrance progress for synchronized lanes. Mirroring
        # preserves the centerline length and leaves each lane spatially isolated.
        pool=source if i%2==0 else mirror
        k=0 if cohort==1 else (i//2)%2
        for field in ('layouts','bends','gate_times','score_spans_m','initial_offsets'):
            c[field][i]=deepcopy(pool[field][k])
    from .large_pool_flight import geometry
    geometry(c)
    return c


def develop_rows(section,replication=None):
    if replication is None:
        definitions=[(d,f,121+i,(-80,0,80,280,360,440)[i])
                     for i,(d,f) in enumerate(product((1,-1),(0,1,-1)))]
        base_arms=('00','10','01','11') if section=='reverse' else ('10','11')
    else:
        definitions=[(d,f,141+i,(120,330,250,540)[i]) for i,(d,f) in
                     enumerate(product((1,-1),(1,-1)))]
        base_arms=replication[section]
    rows=[]
    for i,(d,f,seed,phase) in enumerate(definitions,1):
        level=(4.42 if section=='reverse' else 4.30)+(seed%7-3)*.027+(0.065 if replication else 0.)
        c=fleet_case(section,level,d,seed)
        full=logical_table(c)
        choices=windows(c,full)
        anchor=([3,15,32,7,21,40] if replication is None else [6,25,34,12])[i-1]
        target=next((k for k in ((anchor+j)%45 for j in range(45)) if
                     not choices[c['vehicles'][k],'L']['locked']),None)
        if target is None:
            raise ValueError(f'No fully editable late block: {section} {seed}')
        indices=[(target+13)%45,target,(target+28)%45]
        shift=(i-1)%3
        indices=indices[shift:]+indices[:shift]
        v=f'Drone{indices.index(target)+1}'
        n,jobs,aliases=roster(c,full,indices)
        n['offsets']=[[0.,-66.+20*i,0.] for i in range(3)]
        segments=windows(n,jobs)
        arms=base_arms[(i-1)%len(base_arms):]+base_arms[:(i-1)%len(base_arms)]
        if replication is None:
            arms+=('repeat',)
        for k,arm in enumerate(arms,1):
            setting='11' if arm=='repeat' else arm
            off=[(v,b) for b,bit in zip(('E','L'),setting) if bit=='0']
            q,g=grid(n,jobs,segments,off,[[(v,'E')],[(v,'L')]])
            w=segments[v,'L']
            rows.append(dict(id=f'{section}_{i}_{arm}',arm=arm,batch='replication' if replication else 'development',
                block=i,order=k,seed=seed,shape=section,target=v,targets=[v],target_gate=3,gate_ms=w['g3'],
                direction=d,condition={0:'calm',1:'wind+',-1:'wind-'}[f],wind_direction=f,
                wind=wind(w['g3'],f,phase),case=q,jobs=g,segments=[segments[v,b] for b in ('E','L')],
                roster=aliases,source_phases=[c['initial_phase_ms'][j] for j in indices]))
    return rows


def technical_rows(supplement=False):
    c=fleet_case('reverse',4.43,1,151,1)
    full=logical_table(c)
    small,jobs,aliases=roster(c,full,[0,1,3])
    small['offsets']=[[0.,-66.+64*i,0.] for i in range(3)]
    seg=windows(small,jobs)
    rows=[]
    variants=(('auto_shadow','Drone1','Drone2','shadow'),('auto_score','Drone1','Drone2','online')) if supplement else (
        ('original','Drone1','Drone2','observe'),
        ('forward','Drone1','Drone2','force'),
        ('reverse','Drone2','Drone1','force'),
        ('rollback','Drone1','Drone2','shadow'),
        ('score','Drone1','Drone2','online'))
    for i,(arm,donor,receiver,mode) in enumerate(variants,1):
        groups=[[(donor,'L'),(receiver,'L')]]
        off=[(receiver,'L')]
        effects={'reverse/L/1':dict(margin_cm=40.,gain_cm=0.,low_cm=2.,high_cm=.3)}
        if supplement:
            off.append((receiver,'E'))
            effects={'reverse/L/1':dict(margin_cm=48.,gain_cm=0.,low_cm=0.,high_cm=.3),
                     'reverse/L/0':dict(margin_cm=30.,gain_cm=0.,low_cm=2.,high_cm=2.)}
        q,g=grid(small,jobs,seg,off,groups,mode,effects,h=.15)
        g3=seg[receiver,'L']['g3']
        rows.append(dict(id=f'tech_{arm}',arm=arm,batch='technical',block=i,order=i,shape='reverse',
            target=receiver,targets=[receiver],target_gate=3,gate_ms=g3,direction=1,condition='calm',
            wind=wind(g3,0),case=q,jobs=g,roster=aliases,segments=[seg[donor,'L'],seg[receiver,'L']]))
    return rows


def freeze_stage(folder,rows,stage,**metadata):
    if (folder/'gate3_freeze.json').exists():
        return
    if not rows:
        raise ValueError('empty stage')
    layout=dict(zip(rows[0]['case']['vehicles'],rows[0]['case']['offsets']))
    if any(dict(zip(r['case']['vehicles'],r['case']['offsets']))!=layout for r in rows):
        raise ValueError('a stage must use the simulator spawn offsets for all physical gate assets')
    scripts=('block_reallocation.py','block_reallocation_audit.py','block_capacity_replay.py')
    identity={name:digest(Path(__file__).with_name(name)) for name in scripts}
    freeze(folder,rows,stage,0,block_reallocation=True,block_source_sha256=identity,**metadata)
    sim=read(folder/'sim_model16.json')
    for v,xyz in layout.items():
        for axis,coordinate in zip('XYZ',xyz):
            sim['Vehicles'][v][axis]=coordinate
    write_json(folder/'sim_model16.json',sim)


def prepare_campaign(out):
    arm=out/'runtime/arm_resources/ps_central_admission'
    common=dict(binary_sha256=digest(arm))
    freeze_stage(out/'development',develop_rows('reverse')+develop_rows('single'),'development',**common)
    freeze_stage(out/'technical',technical_rows(),'technical',**common)


def locked_jobs(full,segments):
    slots={(v,t) for (v,k),s in segments.items() if not s['locked'] for t in s['slots']}
    return [dict(j,optional=(j['vehicle'],j['release_ms']) in slots) for j in full]


def read_actions(out,batch):
    return read(out/'analysis'/batch/'block_audit.json')['actions']


def margin_values(rows):
    return [r['gate3_cm'] for r in rows if r['gate3_cm'] is not None and r['completed'] and r['no_contact']]


def held_out_gains(rows):
    def motion(r):
        y,v=r['ey_m'],r['vy_mps']
        return 'steady' if abs(v)<.025 else 'outward' if y*v>0 else 'return'
    checked=[]
    for i,r in enumerate(rows):
        train=rows[:i]+rows[i+1:]
        if len(train)<2:
            continue
        prediction=median(z['gate3_cm'] for z in train)
        nearby=[z['gate3_cm'] for z in train if motion(z)==motion(r)]
        conditional=median(nearby) if len(nearby)>=2 else prediction
        checked.append(dict(block=r['block'],condition=r['condition'],trend=motion(r),
                            observed_cm=r['gate3_cm'],pooled_cm=prediction,by_motion_cm=conditional,
                            used_motion=len(nearby)>=2,
                            predicted_margin_cm=r['predicted_margin_cm']))
    return checked


def freeze_replication(out):
    data=read_actions(out,'development')
    selected={}
    for shape in SHAPES:
        x=[r for r in data if r['shape']==shape]
        options={a:margin_values([r for r in x if r['modes']==a]) for a in ('10->11','01->11')}
        # Preserve the other half. Both candidates are marginal relative to the full route.
        best=max(options,key=lambda a:(median(options[a]) if options[a] else -1e6,a=='10->11'))
        if shape=='single':
            best='10->11'
        selected[shape]=tuple(best.split('->'))
    rows=[r for k in ('reverse','single') for r in develop_rows(k,selected)]
    freeze_stage(out/'replication',rows,'replication',selected=selected,
                 binary_sha256=digest(out/'runtime/arm_resources/ps_central_admission'),
                 screening_sha256=digest(out/'analysis/development/block_audit.json'))


def effect_table(out):
    dev=read_actions(out,'development')
    rep=read_actions(out,'replication')
    result=dict(groups={},effects={},can_save=[],qualified_add=[])
    for shape in SHAPES:
        dp=[r for r in dev if r['shape']==shape]
        rp=[r for r in rep if r['shape']==shape]
        repeat=[abs(r['gate3_cm']) for r in dp if r['modes']=='11->repeat' and r['gate3_cm'] is not None]
        repeat_noise=max(.30,median(repeat)) if repeat else 1.
        g=dict(repeat_cm=repeat,noise_cm=repeat_noise,margins={})
        for mode in sorted({r['modes'] for r in dp if 'repeat' not in r['modes']}):
            full=[r for r in dp if r['modes']==mode and r['completed'] and r['no_contact'] and
                  r['gate3_cm'] is not None and r['ey_m'] is not None and r['vy_mps'] is not None]
            z=margin_values(full)
            valid=[r for r in rp if r['modes']==mode and r['strict'] and r['completed'] and r['no_contact']
                   and r['gate3_cm'] is not None and r['adopted_on']==2]
            all_rep=[r for r in rp if r['modes']==mode]
            observed=margin_values(valid)
            error=median(abs(x-median(z[:i]+z[i+1:])) for i,x in enumerate(z)) if len(z)>=3 else repeat_noise
            epsilon=max(repeat_noise,error)
            def repeated_loss(label,sign=1):
                y=[sign*r[label] for r in valid if r[label] is not None and
                   (label!='gate2_cm' or r['action_preceded_gate2'])]
                return len(y)>=2 and sum(x<-1.3 for x in y)>=2 and median(y)<-max(repeat_noise,1.3)
            neighbor=not any(repeated_loss(k) for k in ('gate2_cm','gate4_cm','peer_cm','fleet_cm'))
            contacts=all(r['no_contact'] and r['completed'] for r in all_rep)
            ni=len(valid)
            add_gain=contacts and neighbor and ni>=3 and sum(x>0 for x in observed)>=3 and median(observed)>repeat_noise
            # A removal has a paired quality comparison of its own. On-versus-off
            # gain is a loss when the block is withdrawn.
            save=mode=='10->11' and contacts and ni>=3 and bool(z) and (
                max(observed)<=1.3 and median(observed)<=repeat_noise and
                not any(repeated_loss(k,-1) for k in ('gate2_cm','gate4_cm','peer_cm','fleet_cm')) and
                all(r['bend_cm'] is not None and r['bend_cm']>=-1.3 for r in valid))
            g['margins'][mode]=dict(dev=z,rep=observed,rep_all=margin_values(all_rep),
                errors_cm=epsilon,retention_guard=neighbor,add=add_gain,can_save=save,
                leave_one_block_out=held_out_gains(full))
            if not z or not (add_gain or save):
                continue
            block='L' if mode in ('00->01','10->11') else 'E'
            other=int(mode in ('01->11','10->11'))
            key=f'{shape}/{block}/{other}'
            gain=median(z)
            offset=median(r['base_margin_cm']+100*abs(r['ey_m']) for r in full)
            result['effects'][key]=dict(gain_cm=gain,low_cm=gain-epsilon,high_cm=gain+epsilon,
                margin_cm=offset,motion_weight=0.,development_blocks=len(z),replication_blocks=ni,
                development_pairs=[[r['off'],r['on']] for r in full],
                replication_pairs=[[r['off'],r['on']] for r in valid],
                source=mode,can_save=save,add=add_gain)
            if add_gain:
                result['qualified_add'].append(key)
            if save:
                result['can_save'].append(key)
            for trend in ('outward','return','steady'):
                def matches(r):
                    y,v=r['ey_m'],r['vy_mps']
                    return y is not None and v is not None and (('steady' if abs(v)<.025 else
                            'outward' if y*v>0. else 'return')==trend)
                practice=[r for r in full if matches(r)]
                check=[r for r in valid if matches(r)]
                if (len(practice)>=2 and len(check)>=2 and add_gain and
                        all(r['gate3_cm']>0. for r in check) and median(r['gate3_cm'] for r in check)>repeat_noise):
                    g_i=median(r['gate3_cm'] for r in practice)
                    result['effects'][key+'/'+trend]=dict(result['effects'][key],gain_cm=g_i,
                        low_cm=g_i-epsilon,high_cm=g_i+epsilon,
                        development_pairs=[[r['off'],r['on']] for r in practice],
                        replication_pairs=[[r['off'],r['on']] for r in check],
                        development_blocks=len(practice),replication_blocks=len(check))
        result['groups'][shape]=g
    write_json(out/'effect_table.json',result)
    return result


def feasibility(jobs,profile):
    return {k:v for k,v in check_calendar(jobs,profile,BUDGET_US).items() if k!='rows'}


def assign_shape(c,phase_name):
    q=deepcopy(c)
    n=len(c['vehicles'])
    if phase_name=='interleaved':
        order=sorted(range(n),key=lambda i:(i%5,c['gate_times'][i][2],i))
        q['initial_phase_ms']=[0]*n
        for k,i in enumerate(order):
            q['initial_phase_ms'][i]=180*k//n
    elif phase_name=='gate_crossing':
        order=sorted(range(n),key=lambda i:(c['gate_times'][i][2],i%3,i))
        q['initial_phase_ms']=[0]*n
        for k,i in enumerate(order):
            q['initial_phase_ms'][i]=180*((k*13)%45)//n
    return q


def capacity_screen(out):
    out.mkdir(parents=True,exist_ok=True)
    profile=read(PROFILE); rows=[]
    for shape,cohort in product(SHAPES,(3,2,1)):
        for phase in ('standard','interleaved','gate_crossing'):
            for i,(level,d,seed) in enumerate(((4.34,1,151),(4.45,-1,152)),1):
                c=assign_shape(fleet_case(shape,level,d,seed,cohort),phase)
                full=logical_table(c); seg=windows(c,full)
                b=feasibility(locked_jobs(full,seg),profile); f=feasibility(full,profile)
                rows.append(dict(shape=shape,cohorts=cohort,phase=phase,development=i,layout_hash=content_hash(c),
                    base=b,full=f,editable=sum(not v['locked'] for v in seg.values())))
    eligible=[]
    for shape,cohort in product(SHAPES,(3,2,1)):
        data=[r for r in rows if r['shape']==shape and r['cohorts']==cohort]
        valid=[p for p in ('standard','interleaved','gate_crossing')
               if all(r['base']['feasible'] for r in data if r['phase']==p)]
        if valid and not any(r['full']['feasible'] for r in data):
            eligible.append(dict(shape=shape,cohorts=cohort,phase=valid[0]))
    write_json(out/'capacity_screen.json',dict(variants=rows,naturally_limited=eligible))


def content_hash(c):
    from hashlib import sha256
    from json import dumps
    return sha256(dumps([c[k] for k in ('layouts','bends','gate_times','offsets','initial_phase_ms','initial_offsets')],
                        sort_keys=True).encode()).hexdigest()


def allocation(c,profile,rules,variant='route',*,quantity=None):
    full=logical_table(c); segments=windows(c,full)
    editable={key for key,w in segments.items() if not w['locked']}
    remaining=set(editable)
    if not feasibility(locked_jobs(full,segments),profile)['feasible']:
        raise ValueError('protected Gate 2 and 180 ms baseline cannot be admitted')
    available=risk_effects(rules,c['shape'],'online')
    if variant=='route':
        def key(k):
            v,b=k
            q=segments[k]
            rank=max((e['low_cm'] for name,e in available.items() if name.startswith(f"{c['shape']}/{b}/")),default=0.)
            return (-rank,q['g3'],int(v[5:]),b)
    else:
        def key(k):
            v,b=k
            return b,int(v[5:])%3,int(v[5:]),segments[k]['g3']
    rejected=[]
    changed=[]
    donors=[]
    for k in sorted(editable,key=key):
        if quantity is not None and len(changed)>=quantity:
            break
        q,jobs=grid(c,full,segments,remaining-{k})
        check=feasibility(jobs,profile)
        if check['feasible']:
            remaining.remove(k)
            changed.append(k)
        else:
            rejected.append(dict(owner=k[0],segment=k[1],reason=check['reason'],first_failed=check['first_failed']))
    # Give the route table one exchange to repair its own greedy placement and
    # add a previously rejected block when the equal-cost exchange frees room.
    if quantity is None and rejected:
        skipped=sorted(remaining,key=key)
        old=next((d for k in skipped for d in reversed(changed) if d[1]==k[1] and
                  abs(segments[d]['slots'][0]-segments[k]['slots'][0])<=24),None)
        if old:
            new=next(k for k in skipped if k[1]==old[1] and abs(segments[k]['slots'][0]-segments[old]['slots'][0])<=24)
            probe=(remaining-{new})|{old}
            if feasibility(grid(c,full,segments,probe)[1],profile)['feasible']:
                extra=next((x for x in sorted(probe,key=key) if x!=old and
                            feasibility(grid(c,full,segments,probe-{x})[1],profile)['feasible']),None)
                if extra:
                    remaining=probe-{extra}
                    donors.append(dict(donor=old,receiver=new,extra=extra))
    return full,segments,remaining,dict(q=len(editable)-len(remaining),first_blocked=rejected,
                                        initial_algorithm=variant,repair=donors)


def risk_effects(rules,shape,mode):
    rows={}
    for k,v in rules.get('effects',{}).items():
        if not k.startswith(shape+'/') or mode=='save' and not v['can_save']:
            continue
        e=dict(v)
        if not e['add']:
            e['low_cm']=min(0.,e['low_cm'])
        rows[k]=e
    return rows


def exchange_groups(c,full,seg,off,profile,allow):
    # Limit to disjoint neighboring pairs, so each worker knows one common freeze.
    offered=[]
    reserved=set()
    coverage=Counter()
    other=lambda k:(k[0],'E' if k[1]=='L' else 'L')
    for r in sorted(off,key=lambda a:(seg[a]['slots'][0],a)):
        key=f"{c['shape']}/{r[1]}/{int(other(r) not in off)}"
        if allow and not any(k==key or k.startswith(key+'/') for k in allow):
            continue
        coverage['receiver_windows']+=1
        nearby=sorted((k for k,s in seg.items() if k not in off and not s['locked'] and k[1]==r[1] and
                       k[0]!=r[0] and abs(s['slots'][0]-seg[r]['slots'][0])<=24),
                      key=lambda k:(abs(seg[k]['slots'][0]-seg[r]['slots'][0]),seg[k]['slots'][0],k[0]))
        found=False
        for d in nearby:
            if d in reserved or r in reserved:
                continue
            check=feasibility(grid(c,full,seg,(off-{r})|{d})[1],profile)
            if not check['feasible']:
                coverage['calendar_conflict']+=1
                continue
            offered.append([d,r]);reserved.update((d,r));found=True
            coverage['paired']+=1
            break
        if not found:
            coverage['unpaired']+=1
    return offered,coverage


def fixed_equivalent(c,profile,calls):
    n=len(c['vehicles'])
    for t in sorted(range(160,196),key=lambda n:(abs(n-(22_140*45/calls)),abs(n-170),n)):
        q=dict(c,initial_phase_ms=[t*i//n for i in range(n)])
        jobs=[dict(j,logical_job_id=f"{j['vehicle']}:{j['release_ms']}") for j in table(q,[(t,16)]*n)]
        if feasibility(jobs,profile)['feasible']:
            return q,jobs,t
    raise ValueError('no equivalent fixed baseline')


def flight_layouts(out,stage):
    source=out/'effect_table.json'
    rules=read(source)
    capacity=read(out/'capacity/capacity_screen.json')
    route_option=next((d for d in capacity['naturally_limited'] if any(k.startswith(d['shape']+'/')
                            for k in rules['qualified_add'])),None)
    if route_option:
        strategy='exchange'
    elif rules['can_save']:
        strategy='save'
    elif capacity['naturally_limited']:
        strategy='quota'
        route_option=capacity['naturally_limited'][0]
    else:
        strategy='halves'
    if stage=='formal' and (out/'preflight/gate3_freeze.json').exists():
        plan=read(out/'preflight/gate3_freeze.json')
        strategy=plan['strategy']
        route_option=plan.get('route_option')
        if strategy in ('exchange','save'):
            obs=read(out/'analysis/preflight/block_audit.json')
            eligible=any(any(x.get('supported') is True for x in r.get('attempts',[]))
                         for r in obs['runs'] if r['arm']=='C5') if strategy=='exchange' else any(
                r.get('commitments') for r in obs['runs'] if r['arm']=='C5-S')
            if not eligible:
                route_option=next(iter(capacity['naturally_limited']),None)
                strategy='quota' if route_option else 'halves'
            elif strategy=='save':
                tested=[r for r in obs['runs'] if r['arm']=='C5-S']
                if len(tested)==4 and all(r.get('timing') and r.get('finished') and
                        len(r['commitments'])==r['coverage']['removable']>0 for r in tested):
                    strategy='save_static'
    profile=read(PROFILE)
    definitions=(('reverse',4.36,1,161),('single',4.29,-1,162)) if stage=='preflight' else (
        ('reverse',4.34,-1,171),('reverse',4.51,1,172),('reverse',4.57,-1,173),
        ('single',4.26,1,174),('single',4.37,-1,175),('single',4.47,1,176))
    rounds=[]
    for i,(shape,level,d,seed) in enumerate(definitions,1):
        if strategy in ('exchange','quota'):
            shape=route_option['shape']
            c=assign_shape(fleet_case(shape,level,d,seed,route_option['cohorts']),route_option['phase'])
        else:
            c=fleet_case(shape,level,d,seed)
        full=logical_table(c); seg=windows(c,full)
        if strategy in ('exchange','quota'):
            full,seg,off,detail=allocation(c,profile,rules)
            effects=risk_effects(rules,shape,'online')
            if strategy=='quota':
                _,_,rotated,extra=allocation(c,profile,rules,'rotate')
                shared=min(detail['q'],extra['q'])
                if detail['q']!=shared:
                    _,_,off,detail=allocation(c,profile,rules,quantity=shared)
                if extra['q']!=shared:
                    _,_,rotated,extra=allocation(c,profile,rules,'rotate',quantity=shared)
                a,j,period=fixed_equivalent(c,profile,len(full)-2*len(off))
                pairs,coverage=exchange_groups(c,full,seg,off,profile,{})
                choices={'Aeq':(a,j),'Bq':grid(c,full,seg,off,pairs),
                         'rotate':grid(c,full,seg,rotated,pairs)}
                detail['rotate_q']=extra['q']
            else:
                pairs,coverage=exchange_groups(c,full,seg,off,profile,effects)
                a,j,period=fixed_equivalent(c,profile,len(full)-2*len(off))
                choices={'Aeq':(a,j),'Bq':grid(c,full,seg,off,pairs),
                         'C5':grid(c,full,seg,off,pairs,'online',effects,
                            rules['groups'][shape]['noise_cm'],10.)}
            if stage=='preflight':
                choices.pop('Aeq')
        elif strategy in ('save','save_static'):
            effects=risk_effects(rules,shape,'save')
            if not effects:
                # Train only the validated topology. The opposite topology is
                # still reported in the three-aircraft marginal data.
                shape=rules['can_save'][0].split('/')[0]
                c=fleet_case(shape,level,d,seed);full=logical_table(c);seg=windows(c,full)
                effects=risk_effects(rules,shape,'save')
            old=[k for k,w in seg.items() if k[1]=='L' and not w['locked']]
            pairs=[[k] for k in old] if effects else []
            coverage=dict(removable=len(pairs))
            detail=dict(estimator='one frozen L block per aircraft')
            count=len(old)//3
            if stage=='formal':
                result=read(out/'analysis/preflight/block_audit.json')['runs']
                ids=[len(s.get('commitments',[])) for s in result if s['arm']=='C5-S' and s['shape']==shape]
                count=round(median(ids)) if ids else 0
            planned=sorted(old,key=lambda x:(seg[x]['g3'],int(x[0][5:])))[:count]
            choices={'Bfull':grid(c,full,seg),'Bshort':grid(c,full,seg,planned),
                     'C5-S':grid(c,full,seg,(),pairs,'save',effects,
                         rules['groups'][shape]['noise_cm'],10.)}
            if strategy=='save_static':
                planned=old
                a,j,period=fixed_equivalent(c,profile,len(full)-2*len(planned))
                choices={'Bfull':grid(c,full,seg),'Bshort':grid(c,full,seg,planned),'Aeq':(a,j)}
            if stage=='preflight':
                choices.pop('Bshort')
        else:
            # The single-bend E half can overlap Gate 2. Its valid alternative
            # keeps those shared E slots and drops the independent L half.
            eoff=[k for k,w in seg.items() if k[1]=='E' and not w['locked']]
            loff=[k for k,w in seg.items() if k[1]=='L' and not w['locked']]
            choices={'Bfull':grid(c,full,seg),'Eonly':grid(c,full,seg,loff)}
            if shape=='reverse':
                choices['Lonly']=grid(c,full,seg,eoff)
            else:
                a,j,period=fixed_equivalent(c,profile,len(choices['Eonly'][1])-2*len(loff))
                choices['Aeq']=a,j
            if stage=='preflight':
                choices={k:choices[k] for k in ('Bfull','Eonly')}
            pairs=[];coverage=dict(editable_E=len(eoff),editable_L=len(loff))
            detail=dict(locked=sum(w['locked'] for w in seg.values()))
        order=list(choices)
        if stage=='preflight':
            conditions=('calm','wind+') if i%2 else ('wind-','calm')
        else:
            loop=('calm','wind+','wind-')
            conditions=loop[(i-1)%3:]+loop[:(i-1)%3]
        groups=sorted(zip((t[2] for t in c['gate_times']),c['vehicles']))[15*((i-1)%3):15*((i-1)%3)+15]
        when=round(1000*median(t for t,_ in groups))
        for j,condition in enumerate(conditions):
            start=(i+j-1)%len(order)
            roles=order[start:]+order[:start]
            if i%2==0:
                roles.reverse()
            for k,label in enumerate(roles,1):
                q,jobs=choices[label]
                if not feasibility(jobs,profile)['feasible']:
                    raise ValueError(f'{label} does not pass calendar under layout {i}')
                code={'calm':'calm','wind+':'plus','wind-':'minus'}[condition]
                direction={'calm':0,'wind+':1,'wind-':-1}[condition]
                rounds.append(dict(id=f'{stage}_{i}_{code}_{label}',block=i,order=k,seed=seed,condition=condition,
                    arm=label,batch=stage,shape=shape,direction=d,wind_direction=direction,
                    case=q,jobs=jobs,targets=[v for _,v in groups],target_gate=3,gate_ms=when,
                    layout_sha256=content_hash(c),wind=wind(when,direction,0 if i%2 else 600),
                    allocation=detail,exchange_groups=pairs,coverage=coverage,
                    segments=list(seg.values()) if label!='Aeq' else []))
    freeze_stage(out/stage,rounds,stage,strategy=strategy,route_option=route_option,
                 effect_sha256=digest(source),binary_sha256=digest(out/'runtime/arm_resources/ps_central_admission'))


def actual_tables_differ(out,rows):
    from .gate_risk import truth
    for group in sorted({(r['block'],r['condition']) for r in rows}):
        adopted=[]
        for r in (r for r in rows if (r['block'],r['condition'])==group and r['arm']!='Aeq'):
            path=out/r['id']
            if not (path/'measurement.json').exists() or not read(path/'measurement.json')['finished']:
                continue
            c=r['case']
            raw=read(path/'result.json')
            tracks=read(path/'tracks.json')
            origin=raw['server_origin_ns']
            crossing={}
            for i,v in enumerate(c['vehicles']):
                target=truth(tracks[v],origin,gate_frame(c,i,3))
                if target:
                    crossing[v]=target[2]*1e9
            journal=read(path/'adoption_audit.json')
            used={(v,e['id']) for v,log in journal.items() for e in log['events']
                  if e.get('accepted') and e.get('adopted_ns') and
                  0<crossing.get(v,0.)-(e['adopted_ns']-origin)<=720e6}
            planned={j['logical_job_id'] for j in r['jobs'] if not j.get('optional') and j['period_ms']==90}
            actual={j['logical_job_id'] for j in raw['requests'] if
                    (j['vehicle'],j['tag']) in used and j['period_ms']==90}
            adopted.append((planned,actual))
        if len(adopted)>=2:
            old,used=adopted[0]
            if any((old^other)&(used^after) for other,after in adopted[1:]):
                return True
    return False


def resumable_main():
    p=ArgumentParser()
    p.add_argument('action',choices=('prepare','replication','effects','capacity','preflight','formal','technical-supplement'))
    p.add_argument('out',type=Path)
    args=p.parse_args()
    if args.action in ('preflight','formal'):
        flight_layouts(args.out,args.action)
    elif args.action=='technical-supplement':
        freeze_stage(args.out/'extension',technical_rows(supplement=True),'extension',
                     synthetic_effects=True,
                     binary_sha256=digest(args.out/'runtime/arm_resources/ps_central_admission'))
    else:
        {'prepare':prepare_campaign,'replication':freeze_replication,'effects':effect_table,'capacity':capacity_screen}[args.action](args.out)


if __name__=='__main__':
    resumable_main()
