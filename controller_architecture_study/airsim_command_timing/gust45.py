"""Freeze and run the 45-aircraft route allocation and gust comparison."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from .collision_study import TECHNICAL_LOG, technical
from .elastic45 import BUDGET, EXTRAS, N, bend_jobs, in_window
from .fleet24 import check_calendar
from .fullroute_plan import reference, write_json
from .large_pool_flight import geometry, run_case
from .model16_flights import setup_case
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_audit import initial, paired
from .speed_ac_study import table


RESULTS=Path('controller_architecture_study/results')
PREVIOUS=RESULTS/'central_45_elastic_20261212_001'
FIXED=('156','164','173','180','144-162-180','150-165-180')
HOLDOUT=(('single',4.30,41,1,0,1,-150,False),('single',4.30,41,-1,2,-1,150,True),
         ('reverse',4.50,42,1,1,-1,0,True),('reverse',4.50,42,-1,0,1,150,False),
         ('reverse',4.60,43,1,2,1,0,False),('reverse',4.60,43,-1,1,-1,-150,True))
TRIAL_CAP=5535+EXTRAS


def job_key(j):
    return j['vehicle'],j['release_ms']*1000,j['model']


def shape_key(case):
    return 'single' if case['shape']=='single' else 'reverse'


def difficulty(case):
    return [max(abs(reference(layout,t,2)[1]) for a,b in spans for t in np.linspace(a,b,33))
            for layout,spans in zip(case['layouts'],case['bends'])]


def admitted(jobs,profile):
    active=[j for j in jobs if not j.get('optional')]
    r=check_calendar(active,profile,BUDGET)
    r.pop('rows')
    if len(active)>TRIAL_CAP:r.update(feasible=False,reason='whole_flight_count_budget')
    return dict(r,calls=len(active))


def fixed(case,label,profile):
    periods=[int(x) for x in label.split('-')]
    if len(periods)==1:
        p=periods[0]
        phases=[[p*i//N for i in range(N)]]
        periods*=N
    else:
        weights=difficulty(case)
        order=sorted(range(N),key=lambda i:(-weights[i],i))
        band=dict(zip(order,[p for p in periods for _ in range(15)]))
        periods=[band[i] for i in range(N)]
        within=[0]*N
        for p in sorted(set(periods)):
            for k,i in enumerate(j for j in range(N) if periods[j]==p):within[i]=p*k//15
        phases=[[p*i//N for i,p in enumerate(periods)],within]
    rows=[]
    for i,phase in enumerate(phases):
        c=dict(case,initial_phase_ms=phase)
        jobs=table(c,[(p,16) for p in periods])
        rows.append((admitted(jobs,profile),i,c,jobs))
    check,i,c,jobs=max(rows,key=lambda r:(r[0]['feasible'],r[0]['min_slack_us'],-r[1]))
    check['phase_options']=[dict(r[0],index=r[1]) for r in rows]
    return c,jobs,check


def route_jobs(case,bounds=None):
    base=bend_jobs(case,720,'B')
    original={job_key(j) for j in base}
    rows=[]
    for j in table(case,[(180,16)]*N,True):
        if not j.get('optional'):
            rows.append(j)
            continue
        if job_key(j) in original:
            rows.append(dict(j,optional=False,period_ms=90,rate_role='protected'))
            continue
        times=case['gate_times'][j['priority']][1:3]
        t=j['release_ms']
        eligible=[(round(g*1000),k) for k,g in enumerate(times,2) if round(g*1000)-1800<=t<round(g*1000)-720]
        if not eligible:
            rows.append(dict(j,rate_role='outside'))
            continue
        g,k=min(eligible)
        ahead=g-t
        group=f'{shape_key(case)}/{k}/{0 if ahead<1080 else 1 if ahead<1440 else 2}'
        rows.append(dict(j,rate_role='candidate',rate_gate=k,rate_group_key=group,rate_gate_ms=g,
                         rate_bound_m=(bounds or {}).get(group,{}).get('bound_m',-1.)))
    assert [job_key(j) for j in rows if not j.get('optional')]==[job_key(j) for j in base]
    return rows


def plus_jobs(case,profile,k):
    rows=route_jobs(case)
    base=[j for j in rows if not j.get('optional')]
    nearest={}
    for j in rows:
        if j.get('rate_role')=='candidate':nearest[j['vehicle'],j['rate_gate']]=j
    weights=difficulty(case)
    order=sorted(nearest.values(),key=lambda j:(-weights[j['priority']],j['rate_gate_ms'],j['priority']))
    kept=[]
    for j in order:
        if len(kept)>=k:break
        tentative=dict(j,optional=False,period_ms=90)
        combined=sorted(base+kept+[tentative],key=lambda j:(j['release_ms'],j['priority']))
        if admitted(combined,profile)['feasible']:kept.append(tentative)
    return sorted(base+kept,key=lambda j:(j['release_ms'],j['priority'])),len(kept)


def wind_spec(case,band,direction,lead_ms,strength=4):
    order=sorted(range(N),key=lambda i:(case['gate_times'][i][1],i))
    targets=order[15*band:15*(band+1)]
    g=round(median(case['gate_times'][i][1] for i in targets)*1000)
    onset=g-lead_ms
    return dict(targets=[case['vehicles'][i] for i in targets],direction=direction,onset_ms=onset,
                lead_ms=lead_ms,strength=strength,nominal_gate_ms=g,
                wind=[[onset+t,[0.,direction*v,0.]] for t,v in
                      [(-250,0.),(0,1.),(50,2.),(100,3.),(150,float(strength)),(1000,0.)]])


def entry(case,name,arm,block,wind,**extra):
    return dict(id=name,arm=arm,block=block,case=case,**wind,**extra)


def materialize_trial(row,profile,bounds=None,require_growth=True):
    c=row['case']; arm=row['arm']; cfg=[(180,16)]*N
    if arm in ('A','Aeq'):
        c,jobs,check=fixed(c,row['fixed'],profile)
        cfg=[(p,16) for p in [next(j['period_ms'] for j in jobs if j['priority']==i) for i in range(N)]]
    elif arm=='B+':
        jobs,_=plus_jobs(c,profile,row['k'])
    else:
        jobs=route_jobs(c,bounds)
        c=dict(c,rate_elastic=dict(extras=EXTRAS,gust_enable=arm=='C2',require_growth=require_growth))
    return c,jobs,cfg


def run(out,args,client,profile,row,bounds=None,require_growth=True):
    c,jobs,cfg=materialize_trial(row,profile,bounds,require_growth)
    folder=out/row['id']
    if not (check:=admitted(jobs,profile))['feasible']:
        if not folder.exists():
            folder.mkdir()
            write_json(folder/'not_admitted.json',dict(check,case=c,jobs=jobs))
        return dict(not_admitted=True,**check)
    return run_case(out,args,client,row['id'],c,cfg,profile,'rate_elastic' in c,jobs=jobs,wind=row['wind'])


def logged_proposals(p):
    if not (p/'result.json').exists():return []
    rows=read(p/'result.json')['requests']
    starts={tag:g['frozen_ns'] for j in rows if (g:=j.get('rate_group')) for tag in g['eligible']}
    from .model16_flights import bucket
    freezes={bucket(j['release_ms']):g['frozen_ns'] for j in rows if (g:=j.get('rate_group'))}
    return [(j,p) for j in rows if (p:=j.get('rate_proposal')) and
            (t:=starts.get(j['tag'],freezes.get(bucket(j['release_ms'])))) is not None and
            p['sample_latest_ns']<=t and p['visible_ns']<=t and 0<=t-p['sample_ns']<=36_000_000 and
            j['release_ns']+55_000_000<=p['adopted_ns']+250_000_000 and
            j.get('rate_selection')!='state_missing_or_stale']


def thresholds(out,rows):
    values=defaultdict(list)
    for row in rows:
        for j,p in logged_proposals(out/row['id']):
            values[j['rate_group_key']].append((row['id'],abs(p['predicted_ey_m']),abs(p['ey_m'])))

    def fit(group,excluded=None):
        shape,gate,_=group.split('/')
        prefix=f'{shape}/{gate}/'
        s=[x for x in values[group] if x[0]!=excluded]
        merged=len(s)<30 or len({x[0] for x in s})<2
        if merged:s=[x for k,v in values.items() if k.startswith(prefix) for x in v if x[0]!=excluded]
        sources=sorted({x[0] for x in s})
        d=dict(samples=len(s),sources=sources,merged=merged)
        if len(s)>=30 and len(sources)>=2:
            q50,q95=map(float,np.percentile([x[1] for x in s],[50,95]))
            d.update(q50=q50,q95=q95,bound_m=max(q95,q50+.01))
        return d

    groups=[f'{s}/{g}/{k}' for s in ('single','reverse') for g in (2,3) for k in range(3)]
    for group in groups:values[group]
    results={g:fit(g) for g in groups}
    checks={}
    for row in rows:
        name=row['id']; held={g:fit(g,name) for g in groups}
        samples=[(held[g]['bound_m'],f,e) for g,v in values.items() for n,f,e in v
                 if n==name and 'bound_m' in held[g]]
        checks[name]=dict(observed=sum(n==name for obs in values.values() for n,_,_ in obs),scoreable=len(samples),
                          growing=sum(f>b and f>e for b,f,e in samples),no_growth_gate=sum(f>b for b,f,e in samples))
    return results,checks


def startup_pairs(out,rows):
    result=[]
    for a,b in zip(rows[::2],rows[1::2]):
        p,q=[initial(out/r['id']) if (out/r['id']/'result.json').exists() else {} for r in (a,b)]
        files=[out/r['id']/'start_clock.json' for r in (a,b)]
        clocks=[read(x) if x.exists() else None for x in files]
        frames=[]
        for r in (a,b):
            p2=out/r['id']/'tracks.json'
            if not p2.exists() or not (out/r['id']/'start_clock.json').exists():
                frames.append({});continue
            origin=read(out/r['id']/'start_clock.json')['release_origin_ns']
            traces=read(p2)
            frames.append({v:[{k:j[k] for k in ('host_ns','sim_ns','position','velocity','quaternion')}
                              for j in lane if abs(j['host_ns']-origin)<=65_000_000] for v,lane in traces.items()})
        result.append(dict(ids=[a['id'],b['id']],starts=paired(p,q,N),clocks=clocks,frames=frames))
    return result


def freeze_inputs(out,previous=PREVIOUS):
    prior=read(previous/'development.json')
    profile=read(out/'profile/profile.json')
    path=out/'design.json'
    if path.exists():return read(path)
    cases=prior['cases']
    holdout=[]
    signatures={str(geometry(c)['centers_local_m']) for c in cases}
    signatures.update(str(geometry(r['case'])['centers_local_m']) for r in read(previous/'elastic_formal.json')['rows'])
    for idx,(shape,level,seed,direction,band,sign,shift,gust_first) in enumerate(HOLDOUT):
        c=setup_case(N,shape,level,direction,seed)
        rotate=(idx//2*5+(idx%2)*4)%N
        for k in ('layouts','bends','gate_times','score_spans_m','initial_offsets'):
            c[k]=c[k][rotate:]+c[k][:rotate]
        g=geometry(c)
        sig=str(g['centers_local_m'])
        if sig in signatures:raise ValueError('holdout geometry duplicates another scene')
        signatures.add(sig)
        wind=wind_spec(c,band,sign,1800+shift)
        opp=route_jobs(c)
        holdout.append(dict(case=c,band=band,sign=sign,shift=shift,gust_first=gust_first,geometry=g,
              admitted=admitted(opp,profile),coverage={v:sum(j['vehicle']==v and j.get('rate_gate')==2 and
                  j['release_ms']-55>wind['onset_ms'] for j in opp) for v in wind['targets']}))
    design=dict(cases=cases,holdout=holdout,previous=str(previous),profile_sha=digest(out/'profile/profile.json'),
                fixed_development=[{label:fixed(c,label,profile)[2] for label in FIXED} for c in cases])
    write_json(path,design)
    return design


def launch_set(out,args,client,profile,rows,bounds=None,growth=True):
    return {r['id']:run(out,args,client,profile,r,bounds,growth) for r in rows}


def without_replacing(out,name,data):
    path=out/name
    if not path.exists():write_json(path,data)
    elif read(path)!=data:raise ValueError(f'frozen specification changed: {path}')


def technical_start(out,args,client,profile,cases):
    contact=out/TECHNICAL_LOG
    if not contact.exists():technical(client,out,cases[0],args.log)
    if not read(contact)['passed']:return None
    for correction in (False,True):
        rows=[]
        for block,j in enumerate((2,0),1):
            c=cases[j] if not correction else dict(cases[j],resume_lead_ms=22)
            for rep in (1,2):
                n=f'technical_{int(correction)}_{block}_{rep}'
                rows.append(entry(c,n,'B',block,wind_spec(c,1,0,1800)))
        without_replacing(out,f'technical_{int(correction)}_freeze.json',dict(rows=rows))
        scores=launch_set(out,args,client,profile,rows)
        results=startup_pairs(out,rows)
        write_json(out/f'technical_{int(correction)}_audit.json',results)
        if all(r['starts']['pass_'] for r in results) and all(s.get('finished') and s.get('timing') for s in scores.values()):
            return 22 if correction else 5
    return None


def wind_measure(path,row):
    if not (path/'wind.json').exists():return dict(valid=False)
    from .route_gust_audit import wind_evidence
    t=read(path/'tracks.json') if (path/'tracks.json').exists() else {}
    trace=dict(Drone2=t.get('Drone2',[]))
    raw=read(path/'wind.json')
    return wind_evidence(raw,trace,raw['origin_ns'],row,30) if raw['origin_ns'] is not None else dict(valid=False)


def compared_wind(a,b):
    if not a.get('valid') or not b.get('valid'):return None
    return max(abs(x['return_ms']-y['return_ms']) for x,y in zip(a['steps'],b['steps']))


def state_signal(out,gust,calm,floor):
    wg=wind_measure(out/gust['id'],gust);wc=wind_measure(out/calm['id'],calm)
    gap=compared_wind(wg,wc)
    selector=lambda j:j['vehicle'] in gust['targets'] and j.get('rate_gate')==2
    gs={job_key(j):p for j,p in logged_proposals(out/gust['id']) if selector(j)}
    cs={job_key(j):p for j,p in logged_proposals(out/calm['id']) if selector(j)}
    diffs=defaultdict(list)
    if wg.get('valid') and gap is not None and gap<=20:
        onset=wg['steps'][1]['return_ms']*1e6
        for key in gs.keys()&cs.keys():
            a,b=cs[key],gs[key]
            if b['sample_ns']<=onset:continue
            diffs[key[0]].append(dict(release_us=key[1],calm=a,gust=b,y_m=b['ey_m']-a['ey_m'],
                  vy_mps=b['velocity'][1]-a['velocity'][1],forecast_m=b['predicted_ey_m']-a['predicted_ey_m']))
    selected={v:[s[0],s[-1]] for v,val in diffs.items() if (s:=sorted(val,key=lambda r:r['release_us']))}
    return dict(wind_gap_ms=gap,targets=len(gust['targets']),observed=len(selected),changes=selected,
                measured=sum(any(abs(x['y_m'])>floor for x in v) for v in selected.values()),noise_floor_m=floor)


def freeze_formal(out,design,profile,rank,eq,bounds,growth,k,lead,strength,resume,online,with_wind):
    rows=[]; frozen=[]
    for i,r in enumerate(design['holdout'],1):
        c=dict(r['case'],resume_lead_ms=resume)
        label=next((x for x in rank if fixed(c,x,profile)[2]['feasible']),None)
        st=dict(A=label,Aeq=eq)
        frozen.append(dict(block=i,phase=st,baseline=admitted(route_jobs(c,bounds),profile)))
        arms=['A','B']+(['C2'] if online else [])+(['Aeq'] if eq is not None else [])
        step=(i-1)%len(arms)
        arms=arms[step:]+arms[:step]
        conditions=['gust','calm'] if r['gust_first'] else ['calm','gust']
        for cond in conditions if with_wind else ['calm']:
            order=arms if cond==conditions[0] else list(reversed(arms))
            if cond=='gust' and online and k:
                n=i%(len(order)+1);order=order[:n]+['B+']+order[n:]
            wave=wind_spec(c,r['band'],r['sign'] if cond=='gust' else 0,lead+r['shift'],strength)
            for arm in order:
                name=f'formal_{i:02d}_{cond}_{arm.replace("+","plus")}'
                rows.append(entry(c,name,arm,i,wave,fixed=st.get(arm),k=k,condition=cond))
    runtime={n:digest(out/'runtime'/n) for n in ('arm_resources/ps_central_admission','goldens_board.json','plugin_hash.txt')}
    source={p.name:digest(p) for p in Path(__file__).parent.glob('gust45*.py')}
    return dict(rows=rows,rank=rank,aeq=eq,lead_ms=lead,strength=strength,thresholds=bounds,require_growth=growth,k=k,
                online=online,with_wind=with_wind,checked=frozen,runtime=runtime,source=source)


def campaign(out,args,client,profile):
    design=freeze_inputs(out)
    if set(client.listVehicles())!=set(design['cases'][0]['vehicles']):raise ValueError('wrong AirSim fleet')
    if design['profile_sha']!=digest(out/'profile/profile.json'):raise ValueError('profile changed after design freeze')
    frozen=out/'formal_freeze.json'
    if frozen.exists():
        f=read(frozen)
        for n,h in f['runtime'].items():
            if digest(out/'runtime'/n)!=h:raise ValueError('launch binary no longer matches freeze')
        for n,h in f['source'].items():
            if digest(Path(__file__).with_name(n))!=h:raise ValueError('code changed after freeze')
        launch_set(out,args,client,profile,f['rows'],f['thresholds'],f['require_growth'])
        return
    resume=technical_start(out,args,client,profile,design['cases'])
    if not resume:
        write_json(out/'formal_gate.json',dict(allowed=False,reason='contact calibration or repeated starts failed'))
        return
    cases=[dict(c,resume_lead_ms=resume) for c in design['cases']]
    static=[];calm=[]
    for i,c in enumerate(cases,1):
        wave=wind_spec(c,(i-1)%3,0,1800)
        calm.append(entry(c,f'dev_{i}_calm_B','B',i,wave))
        for label in FIXED[i-1:]+FIXED[:i-1]:
            static.append(entry(c,f'dev_{i}_fixed_{label}','A',i,wave,fixed=label))
    without_replacing(out,'dev_static_freeze.json',dict(rows=static+calm))
    calm_scores=launch_set(out,args,client,profile,calm)
    fixed_scores=launch_set(out,args,client,profile,static)
    bounds,lofo=thresholds(out,calm)
    write_json(out/'calm_thresholds.json',dict(thresholds=bounds,leave_one_out=lofo))

    def rank(label):
        scores=[fixed_scores[r['id']] for r in static if r['fixed']==label]
        good=[s for s in scores if s.get('finished') and s.get('timing') and s.get('contact') is False]
        def typical(k,sign):
            return sign*median(x) if (x:=[s[k] for s in good if s.get(k) is not None]) else -1.e9
        return len(good),typical('min_cm',1),typical('bend_cm',-1),typical('dpu_us',-1)

    ranking=sorted(FIXED,key=rank,reverse=True)
    aims=[s for s in calm_scores.values() if s.get('finished')]
    if not aims or not rank(ranking[0])[0]:
        write_json(out/'formal_gate.json',dict(allowed=False,reason='no complete fixed and B development flights'))
        return
    target=mean(s['dpu_us'] for s in aims)
    per_call=mean(s['dpu_us']/s['planned'] for s in aims)
    estimates={}
    for t in range(156,181):
        checks=[fixed(c,str(t),profile)[2] for c in cases]
        if all(h['feasible'] for h in checks):estimates[t]=per_call*mean(h['calls'] for h in checks)
    matched=abs(-rank(ranking[0])[-1]/target-1)<=.03
    eq=None if matched else str(min(estimates,key=lambda t:(abs(estimates[t]-target),t)))
    cost=dict(ranking=ranking,score={p:list(rank(p)) for p in FIXED},B_us=target,api_per_call_us=per_call,
              estimated_us={str(k):v for k,v in estimates.items()},aeq=eq)
    without_replacing(out,'fixed_selection.json',cost)
    if eq:
        probes=[entry(c,f'dev_{i}_calm_Aeq','Aeq',i,wind_spec(c,(i-1)%3,0,1800),fixed=eq) for i,c in enumerate(cases[:2],1)]
        without_replacing(out,'dev_aeq_freeze.json',dict(rows=probes))
        launch_set(out,args,client,profile,probes)

    floor=max(.01,max((v['position_m'] for pair in read(out/f'technical_{int(resume!=5)}_audit.json')
                      for v in pair['starts']['aircraft'].values()),default=.01))
    lead=1800;strength=4;growth=True;qualified=False;online=False;k=0
    for l,s in ((1800,4),(2100,4),(2100,6)):
        lead=l;strength=s
        gust=[entry(c,f'dev_{i}_gust{l}_{s}_B','B',i,wind_spec(c,(i-1)%3,1 if i%2 else -1,l,s)) for i,c in enumerate(cases,1)]
        counters=gust if l==1800 else [entry(c,f'dev_{i}_calm{l}_B','B',i,wind_spec(c,(i-1)%3,0,l,s))
                                         for i,c in enumerate(cases,1)]+gust
        without_replacing(out,f'dev_gust{l}_{s}_freeze.json',dict(rows=counters))
        launch_set(out,args,client,profile,counters,bounds)
        zero=calm if l==1800 else counters[:4]
        signals=[state_signal(out,a,b,floor) for a,b in zip(gust,zero)]
        write_json(out/f'dev_gust{l}_{s}_signal.json',signals)
        qualified=sum(x['measured']>0 for x in signals)>=2
        if qualified:break
        if not any(x['wind_gap_ms'] is not None and x['wind_gap_ms']<=20 for x in signals):break
        if l==2100 and sum(x['observed']>=8 for x in signals)<2:break

    if qualified:
        energized=[dict(r,id=r['id'][:-1]+'C2',arm='C2') for r in gust]
        calm_online=[dict(c,id=c['id'][:-1]+'C2',arm='C2') for c in (calm[0],calm[2])]
        for allow in (True,False):
            rows=energized+calm_online if allow else [dict(r,id=r['id']+'_no_growth') for r in energized+calm_online]
            without_replacing(out,f'dev_online_{int(allow)}_freeze.json',dict(rows=rows))
            scores=launch_set(out,args,client,profile,rows,bounds,allow)
            from .gust45_audit import timeline
            observed=[timeline(out,r) for r in rows]
            write_json(out/f'dev_online_{int(allow)}_events.json',observed)
            enabled=any(any(j['target_member'] and j['before_target'] and j['after_wind'] for j in s.get('unique',[]))
                        for s in observed[:4] if s.get('wind',{}).get('valid'))
            nonzero=any(s.get('unique') for s in observed[:4] if s.get('wind',{}).get('valid'))
            if enabled:
                online=True;growth=allow
                counts=[len(s['unique']) for r,s in zip(rows[:4],observed[:4]) if scores[r['id']].get('finished')]
                k=int(median(counts)+.5) if counts else 0
                break
            if nonzero:break
        if online:
            late=[]
            for i in (1,2):
                c=cases[i-1];wave=wind_spec(c,(i-1)%3,1 if i==1 else -1,450,strength)
                late.extend(entry(c,f'boundary_{i}_{a}',a,i,wave) for a in ('B','C2'))
            without_replacing(out,'dev_late_freeze.json',dict(rows=late))
            launch_set(out,args,client,profile,late,bounds,growth)
    f=freeze_formal(out,design,profile,ranking,eq,bounds,growth,k,lead,strength,resume,online,qualified and online)
    without_replacing(out,'formal_freeze.json',f)
    write_json(out/'formal_gate.json',dict(allowed=True,online=online,wind_distinguished=qualified,formal_rows=len(f['rows'])))
    launch_set(out,args,client,profile,f['rows'],bounds,growth)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--previous',type=Path,default=PREVIOUS)
    args=p.parse_args()
    freeze_inputs(args.output,args.previous)
