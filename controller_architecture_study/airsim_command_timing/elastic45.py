"""Freeze and fly the 45-aircraft bend-priority period allocation."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
from statistics import mean

from .fleet24 import check_calendar
from .fullroute_plan import write_json
from .large_pool_flight import geometry, run_case
from .model16_flights import setup_case, trial
from .run_fullroute import read
from .run_single_period_contrast import digest
from .six_model_flight import check_deployment
from .speed_ac_study import table


WIDTHS=(720,1080,1440)
N=45
BUDGET=15120000
EXTRAS=854


def in_window(release, gates, width):
    return any(g-width<=release<g for g in gates)


def bend_jobs(case, width, arm):
    gates={v:[round(t*1000) for t in g[1:3]]
           for v,g in zip(case['vehicles'],case['gate_times'])}
    jobs=[]
    for j in table(case,[(180,16)]*N,True):
        if not j.get('optional'):
            jobs.append(j)
            continue
        t=j['release_ms']
        g=gates[j['vehicle']]
        if arm=='C1':
            core=in_window(t,g,360)
            role='protected' if core else 'candidate' if in_window(t,g,width+180) else 'outside'
            jobs.append(dict(j,rate_role=role,optional=not core,period_ms=90 if core else 180))
        elif in_window(t,g,360 if arm=='P' else width):
            jobs.append(dict(j,optional=False,period_ms=90))
    return jobs


def experiment(case,arm,name,block,width=None,period=156,members=()):
    if arm=='C0':
        row=trial(case,'C',members)
    else:
        if arm in ('A156','Aeq'):
            use=period
            case=dict(case,initial_phase_ms=[use*i//N for i in range(N)])
        else:
            use=180
        row=dict(case=case,config=[(use,16)]*N,adaptive=arm=='C1')
    if arm in ('B','P','C1'):
        row['jobs']=bend_jobs(case,width,arm)
        if arm=='C1':row['case']=dict(case,rate_elastic=dict(extras=EXTRAS,width_ms=width))
    return dict(row,id=name,arm=arm,block=block,width_ms=width)


def launch_jobs(row):
    return row.get('jobs') if 'jobs' in row else table(row['case'],row['config'],row['adaptive'])


def admission(row,profile):
    jobs=launch_jobs(row)
    limited=row['arm'] in ('B','P','C1')
    k=sum(not j.get('optional') for j in jobs)-5535
    result=check_calendar(jobs,profile,BUDGET)
    report={key:value for key,value in result.items() if key!='rows'}
    if limited and k>EXTRAS:report.update(feasible=False,reason='whole_flight_rate_budget')
    return dict(report,extra_mandatory=k)


def freeze(out, prior):
    prior=prior/'flight_boundary_r4'
    if (out/'development.json').is_file():return
    design=read(prior/'design.json')
    previous=read(prior/'formal.json')
    profile=read(out/'profile/profile.json')
    cases=[next(r['case'] for r in design['flights'] if r['key']=='M' and r['direction']==d)
           for d in (1,-1)]
    cases.extend(next(r['case'] for r in previous['rows'] if r['block']==i and r['key']=='M') for i in (1,2))
    cases=[{k:v for k,v in c.items() if k not in ('rate_fixed_members','rate_quota')} for c in cases]
    members=design['members']
    rows=[]; checks={}
    arms=('A156','C0','B720','B1080','B1440')
    for i,c in enumerate(cases,1):
        geometry(c)
        order=arms[i-1:]+arms[:i-1]
        for label in order:
            arm='B' if label.startswith('B') else label
            width=int(label[1:]) if arm=='B' else None
            r=experiment(c,arm,f'dev_{i:02d}_{label}',i,width,members=members)
            q=admission(r,profile)
            checks[r['id']]=q
            if q['feasible']:rows.append({k:v for k,v in r.items() if k!='jobs'})
    for name in ('sim_model16.json',):copyfile(prior/name,out/name)
    write_json(out/'development.json',dict(prior=str(prior),cases=cases,members=members,rows=rows,admission=checks,
        profile_sha256=digest(out/'profile/profile.json'),source_sha256={n:digest(prior/n) for n in ('design.json','formal.json')}))


def materialize(row):
    if row['arm'] in ('B','P','C1') and 'jobs' not in row:
        return dict(row,jobs=bend_jobs(row['case'],row['width_ms'],row['arm']))
    return row


def complete(s):
    return s.get('finished') and s.get('contact') is False


def select_width(rows,scores,cases):
    candidates={w:[r for r in rows if r['arm']=='B' and r['width_ms']==w] for w in WIDTHS}
    candidates={w:{r['block']:scores[r['id']] for r in p} for w,p in candidates.items() if len(p)==len(cases)}
    if not candidates:raise ValueError('no common admitted B width')
    common={k:[i for i in range(1,len(cases)+1) if all(complete(s[i]) and s[i].get(k) is not None
                                                        for s in candidates.values())]
            for k in ('min_cm','bend_cm','dpu_us')}
    rating={w:[sum(bool(complete(x)) for x in s.values()),sum(bool(x.get('timing')) for x in s.values())]+
            [sign*mean(s[i][k] for i in common[k]) if common[k] else 0
             for k,sign in (('min_cm',1),('bend_cm',-1),('dpu_us',-1))]
            for w,s in candidates.items()}
    return dict(width_ms=max(rating,key=lambda w:(rating[w],-w)),rating=rating,stat_blocks=common)


def formal_plan(out, f, profile, width, eq):
    rows=[]; checks={}
    dev_cases={tuple(tuple(tuple(x) for x in gates) for gates in geometry(c)['centers_local_m']) for c in f['cases']}
    for idx,(shape,level,seed) in enumerate((('single',4.35,31),('reverse',4.40,32),('reverse',4.65,33))):
        for j,direction in enumerate((1,-1)):
            block=idx*2+j+1
            case=setup_case(N,shape,level,direction,seed)
            shift=(idx*5+j*4)%N
            for key in ('layouts','bends','gate_times','score_spans_m','initial_offsets'):
                case[key]=case[key][shift:]+case[key][:shift]
            g=geometry(case)
            signature=tuple(tuple(tuple(x) for x in gates) for gates in g['centers_local_m'])
            if signature in dev_cases:raise ValueError('formal geometry duplicates development')
            allowed=[w for w in reversed(WIDTHS) if w<=width]
            used=None
            for w in allowed:
                outcomes={a:admission(experiment(case,a,'',block,w),profile) for a in ('B','C1')}
                checks[f'{block}/{w}']=outcomes
                if all(s['feasible'] for s in outcomes.values()):
                    used=w
                    break
            arms=('A156','C0','B','C1')+(('Aeq',) if eq!=156 else ())
            offset=(block-1)%3
            order=arms[offset:]+arms[:offset]
            for a in order if block<=3 else reversed(order):
                name=f'formal_{block:02d}_{a}'
                r=experiment(case,a,name,block,used,eq if a=='Aeq' else 156,f['members']) if (
                    used is not None or a not in ('C1','B')) else dict(id=name,block=block,arm=a,case=case,
                        unadmitted='no common route window',width_ms=None)
                rows.append({key:value for key,value in r.items() if key!='jobs'})
    return dict(rows=rows,admission_checks=checks,width_ms=width,aeq_ms=eq,
                development_sha256=digest(out/'development.json'),runtime=read(out/'runtime/flight_hashes.json'))


def fly_elastic(out,args,client,profile):
    check_deployment(out)
    f=read(out/'development.json')
    if f['profile_sha256']!=digest(out/'profile/profile.json'):raise ValueError('development profile changed')
    if set(client.listVehicles())!=set(f['cases'][0]['vehicles']):raise ValueError('wrong simulator roster')
    def run(rows):
        result={}
        for item in rows:
            r=materialize(item)
            name=r['id']
            if r.get('unadmitted'):
                p=out/name
                p.mkdir(exist_ok=True)
                write_json(p/'not_admitted.json',r)
                result[name]={}
                continue
            result[name]=run_case(out,args,client,name,r['case'],r['config'],profile,r['adaptive'],jobs=r.get('jobs'))
        return result
    def retry_startup(rows,filename):
        dest=out/filename
        if not dest.exists():
            supplements=[]
            for r in rows:
                p=out/r['id']
                if ((p/'failure.json').exists() and not (p/'start_clock.json').exists() and
                        'TimeoutError' in read(p/'failure.json')['error']):
                    supplements.append(dict(r,id='retry_'+r['id'],source_id=r['id']))
            if supplements:write_json(dest,dict(rows=supplements))
        ordered=read(dest)['rows'] if dest.exists() else []
        return ordered,run(ordered)
    scores=run(f['rows'])
    choice=out/'selected_width.json'
    if not choice.exists():write_json(choice,select_width(f['rows'],scores,f['cases']))
    width=read(choice)['width_ms']
    dev=[]
    for i,c in enumerate(f['cases'],1):
        for arm in (('C1','P') if i%2 else ('P','C1')):
            dev.append(experiment(c,arm,f'dev_{i:02d}_{arm}',i,width))
    plain=[{k:v for k,v in r.items() if k!='jobs'} for r in dev]
    if not (out/'online_development.json').exists():write_json(out/'online_development.json',dict(rows=plain))
    next_scores=run(plain)
    supplemental,supplemental_scores=retry_startup(plain,'online_development_supplement.json')
    from .elastic45_report import runtime_check
    audits={}
    for r in plain+supplemental:
        p=out/r['id']/'result.json'
        if r['arm']=='C1' and p.exists():
            audits[r['id']]=runtime_check(read(p),r['case'],profile)
    write_json(out/'online_development_audit.json',audits)
    for r in supplemental:
        attempt=supplemental_scores[r['id']]
        if complete(attempt):next_scores[r['source_id']]=attempt
    valid=[next_scores[r['id']] for r in plain if r['arm']=='C1' and complete(next_scores[r['id']])]
    if not valid:
        write_json(out/'formal_gate.json',dict(allowed=False,reason='no completed C1 development'))
        return
    # A missed base/protected input is recorded as such. A host-admission mismatch
    # must never pass this gate or overwrite first attempts.
    if any(s.get('denied',{}).get('late_before_dpu',0) for s in next_scores.values()
           if s.get('finished') is False):
        write_json(out/'formal_gate.json',dict(allowed=False,reason='development device deadline failed'))
        return
    ac=[scores[r['id']] for r in f['rows'] if r['arm']=='A156' and complete(scores[r['id']])]
    target=mean(x['dpu_us'] for x in valid)
    a156=mean(x['dpu_us'] for x in ac) if ac else target
    gap=(target-a156)/a156
    eq=156; probes=[]; evaluated={}
    if abs(gap)>.03:
        per=mean(x['dpu_us']/x['planned'] for x in ac) if ac else profile['costs']['16']['api_us']
        for t in range(156,181):
            r=experiment(f['cases'][0],'Aeq','',0,period=t)
            if admission(r,profile)['feasible']:evaluated[t]=per*len(launch_jobs(r))
        eq=min(evaluated,key=lambda k:(abs(evaluated[k]-target),k))
        probes=[experiment(c,'Aeq',f'dev_{i:02d}_Aeq',i,period=eq) for i,c in enumerate(f['cases'][:2],1)]
    dest=out/'cost_calibration.json'
    if not dest.exists():write_json(dest,dict(aeq_ms=eq,observed_c1_us=target,observed_a156_us=a156,
                               gap=gap,period_estimates=evaluated,rows=probes))
    else:
        fixed=read(dest);eq=fixed['aeq_ms'];probes=fixed['rows']
    probes_measured=run(probes)
    if probes:
        write_json(out/'cost_calibration_flights.json',probes_measured)
    final=out/'elastic_formal.json'
    if not final.exists():write_json(final,formal_plan(out,f,profile,width,eq))
    write_json(out/'formal_gate.json',dict(allowed=True,completed_online=len(valid)))
    formal_rows=read(final)['rows']
    run(formal_rows)
    retry_startup(formal_rows,'formal_startup_supplement.json')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('previous',type=Path)
    args=p.parse_args()
    freeze(args.output,args.previous)
