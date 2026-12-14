"""Audit the frozen trials and render figures from observed AirSim and DPU records."""
from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path
from statistics import mean, median

import numpy as np

from .elastic45 import BUDGET, EXTRAS, N, launch_jobs, materialize
from .elastic45_replay import peak, score
from .fleet24_report import flight
from .fullroute_plan import reference, write_json
from .large_pool_equal_audit import common_prefix
from .model16_flights import bucket
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_audit import paired


def ordered_check(active,releases,i,cursor,busy,service):
    for j in range(cursor,len(active)):
        if active[j] or i==j:
            t=releases[j]
            busy=max(busy,t+24000)+service
            if busy>=t+30000:return j+1
    return None


def device_pressure(out,prefixes=('dev_','formal_','retry_')):
    width=180_000_000
    fixed_start=np.arange(123,dtype=np.int64)*width
    answer={}
    for p in sorted(out.glob('*_*/result.json')):
        if not p.parent.name.startswith(prefixes):continue
        jobs=read(p)['requests']
        intervals=sorted((j['dpu_api_start_ns'],j['dpu_api_end_ns']) for j in jobs if 'dpu_api_start_ns' in j)
        if not intervals:continue
        starts,ends=np.asarray(intervals,dtype=np.int64).T
        if np.any(starts[1:]<ends[:-1]):raise ValueError('overlapping single-DPU intervals in '+str(p))
        acc=np.r_[0,np.cumsum(ends-starts)]
        def cumulative(ts):
            before=np.searchsorted(ends,ts,side='right')
            i=np.minimum(before,len(starts)-1)
            return acc[before]+np.maximum(0,np.minimum(ts,ends[i])-starts[i])*(before<len(starts))
        roll=np.unique(np.clip(np.r_[starts,ends-width,0],0,22140*1_000_000-width))
        def best(seq):
            use=cumulative(seq+width)-cumulative(seq)
            m=int(np.argmax(use))
            return dict(start_ms=float(seq[m]/1e6),api_ms=float(use[m]/1e6))
        answer[p.parent.name]=dict(fixed_180=best(fixed_start),rolling_180=best(roll))
    write_json(out/'device_window_pressure.json',answer)


def runtime_check(r,case,profile):
    rows=r['requests']; layouts=case['layouts']
    c=profile['costs']['16']
    active=[not j.get('optional') for j in rows]
    releases=[j['release_ms']*1000 for j in rows]
    core=sum(j.get('rate_selection')=='protected' for j in rows)
    used=core
    fits=0; bounded=0; verified=0
    frozen={}; candidates=Counter()
    api_cost=c['api_us']; service=c['service_us']+80
    for i,j in enumerate(rows):
        if j.get('rate_role'):frozen.setdefault(bucket(j['release_ms']),(j['release_ms']-55)*1_000_000)
        if 'rate_proposal' not in j:continue
        p=j['rate_proposal']
        expected=score(p['position'],p['velocity'],p['sample_ns'],j['release_ms'],layouts[j['worker']],
                       api_cost,profile['price_per_100us'])
        if abs(expected-p['gain'])>1e-7 or p['anchor']!=p['state_tag']:raise ValueError('state score differs')
        if j.get('rate_selection')=='installed':candidates[j['vehicle']]+=1
        verified+=1
    groups=[(j,j['rate_group']) for j in rows if 'rate_group' in j]
    groups.sort(key=lambda q:q[1]['started_ns'])
    for own,g in groups:
        visible=[rows[t-1] for t in g['eligible']]
        if g['frozen_ns']!=frozen[bucket(own['release_ms'])] or visible!=sorted(visible,key=lambda j:(
                -j['rate_proposal']['gain'],j['release_ms'],j['tag'])):
            raise ValueError('different frozen ordering')
        for j in visible:
            def valid(p):return (p['gain']>0 and p['visible_ns']<=g['frozen_ns'] and
                p['sample_latest_ns']<=g['frozen_ns'] and g['started_ns']-p['sample_ns']<=36_000_000)
            if not valid(j['rate_proposal']):raise ValueError('ineligible state made visible')
            detail=j.get('rate_check')
            if detail:
                cursor=detail['cursor']-1
                failed=ordered_check(active,releases,j['tag']-1,cursor,detail['begin_us'],service)
                if j['rate_selection']=='installed' and failed is not None:
                    raise ValueError(f"false installation in full calendar at #{failed}")
                if j['rate_selection']=='calendar_rejected' and failed!=detail['end']:
                    raise ValueError('the local rejection differs from the full calendar')
                fits+=j['rate_selection']=='installed';bounded+=1
            if j['rate_selection']=='installed':
                p=j['rate_proposal']
                if (j['rate_role']!='candidate' or detail['commit_ns']+1e6>=j['release_ns'] or
                        detail['commit_ns']-p['sample_ns']>36e6 or detail['checked']>128):
                    raise ValueError('installation violates its own timing guard')
                active[j['tag']-1]=True;used+=1
        if used!=g['whole_used'] or used>EXTRAS or sum(active)*api_cost>BUDGET:
            raise ValueError('whole-flight budget mismatch')
    def timing(x):
        return [float(np.percentile(x,q)) for q in (50,99,100)] if x else None
    return dict(full_calendar_admitted=fits,calendar_checks=bounded,scored=verified,
                protected=core,installed=fits,selected_aircraft=dict(candidates),
                decision_us=timing([g['elapsed_us'] for _,g in groups]),
                check_us=timing([j['rate_check']['elapsed_us'] for j in rows if 'rate_check' in j]),
                group_histogram=Counter(g['filled'] for _,g in groups),
                reasons=Counter(j['rate_selection'] for j in rows if 'rate_selection' in j))


def genuine_crossings(s,body_m):
    passed={(r['vehicle'],r['gate']) for r in s['gate_points'] if r['cm']>-100*body_m}
    flow=s['flow']['gate_windows']
    return sum(w['crossing_ms'] is not None and (v,int(k)) in passed
               for v,g in flow.items() for k,w in g.items())


def narrowed_rows(path,r,profile):
    r=materialize(r);case=r['case']
    if r.get('unadmitted'):return dict(finished=False,reason=r['unadmitted'])
    s=flight(path,case,dict(r,key=r['arm'],jobs=launch_jobs(r),budget_us=BUDGET),profile,strict_adoption=False)
    if not s.get('flow'):return s
    s['actual_gates']=genuine_crossings(s,case['body_plus_margin_m'])
    s['worst_gate']=min(s['gate_points'],key=lambda g:g['cm'],default=None) if s['finished'] else None
    origin=read(path/'result.json');logs=origin['requests']
    calls=[j for j in logs if 'dpu_run_us' in j]
    ordered=sorted(calls,key=lambda j:j['dispatch_ns'])
    if any(j['inferred_model']!=16 for j in calls) or any(a['tag']>=b['tag'] for a,b in zip(ordered,ordered[1:])):
        raise ValueError('changed model or dispatch order')
    s['api_over_budget']=s['dpu_us']>BUDGET
    missing=[x for x in s.get('turns',[]) if 'equivalent_cm' not in x]
    s['track_gaps']=dict(invalid_bends=len(missing),reasons=Counter(x.get('gap','unknown') for x in missing),
                         worst_observed_ms=max((x.get('max_gap_ms',0) for x in missing),default=None))
    phase=dict(zip(case['vehicles'],case['initial_phase_ms']))
    extra=lambda j:(j['release_ms']-phase[j['vehicle']])%180==90
    mid=[j for j in calls if r['arm'] not in ('A156','Aeq') and extra(j)]
    s['midpoint_adopted']=sum(j['status']=='adopted' for j in mid)
    s['peak_midpoint']=peak([j['release_ms'] for j in mid])
    s['peak_releases']=peak([j['release_ms'] for j in calls])
    mid_tags={j['tag'] for j in mid}
    s['seconds']=[dict(base=0,planned=0,extra=0,api_us=0,required_calls=0,protected=0,installed=0)
                  for _ in range(23)]
    for j in logs:
        b=s['seconds'][j['release_ms']//1000]
        b['planned']+=1
        b['required_calls']+=j.get('rate_proposal',{}).get('gain',0)>0
        if j['tag'] in mid_tags:
            b['extra']+=1
            b['protected']+=j.get('rate_selection')=='protected'
            b['installed']+=j.get('rate_selection')=='installed'
        elif 'dpu_run_us' in j:b['base']+=1
        if 'dpu_api_start_ns' in j:
            a,z=j['dpu_api_start_ns'],j['dpu_api_end_ns']
            for second in range(max(0,a//10**9),min(len(s['seconds']),z//10**9+1)):
                s['seconds'][second]['api_us']+=max(0,min(z,(second+1)*10**9)-max(a,second*10**9))/1000
    s['aircraft_updates']={v:dict(candidate=0,installed=0,protected=0,actual_extra=0)
                          for v in case['vehicles']}
    for j in logs:
        tally=s['aircraft_updates'][j['vehicle']]
        tally['candidate']+=j.get('rate_role')=='candidate'
        tally['installed']+=j.get('rate_selection')=='installed'
        tally['protected']+=j.get('rate_selection')=='protected'
        tally['actual_extra']+=j['tag'] in mid_tags and j['status']=='adopted'
    windows=[w for g in s['flow']['gate_windows'].values() for k,w in g.items()
             if k in ('2','3') and w['crossing_ms'] is not None]
    ages=[w['last_age_ms'] for w in windows if w['last_age_ms'] is not None]
    s['gate_approach']=dict(doors=len(windows),adopted_mean=mean(w['adopted'] for w in windows) if windows else None,
                           last_age_p50_ms=median(ages) if ages else None)
    if r['arm']=='C1':
        check=runtime_check(origin,case,profile)
        s['elastic']=check
        s['midpoints']=[dict({k:v for k,v in j.items() if k!='raw237'},
                              adoption_ms=(j['adopt_server_ns']-origin['server_origin_ns'])/1e6
                              if 'adopt_server_ns' in j else None)
                       for j in logs if j.get('rate_selection')=='installed']
    return s


def compare(out,base,a,b,n=N):
    sa,sb=base[a],base[b]
    similar=paired(sa.get('initial',{}),sb.get('initial',{}),n)
    similar['aircraft']=dict(sorted(similar['aircraft'].items()))
    keys=('min_cm','bend_cm','dpu_us','actual_gates','on_time')
    diff={k:sb[k]-sa[k] if sa.get(k) is not None and sb.get(k) is not None else None for k in keys}
    bends=[{(x['vehicle'],x['bend']):x['equivalent_cm'] for x in f.get('turns',[]) if 'equivalent_cm' in x} for f in (sa,sb)]
    common=bends[0].keys()&bends[1].keys()
    per=[]
    for v in similar['aircraft']:
        m=[min((g['cm'] for g in f.get('gate_points',[]) if g['vehicle']==v),default=None) for f in (sa,sb)]
        if None not in m:per.append(dict(vehicle=v,from_cm=m[0],to_cm=m[1],delta_cm=m[1]-m[0]))
    full=bool(sa.get('finished') and sb.get('finished') and
              not (sa.get('unmatched_adoptions') or sb.get('unmatched_adoptions')))
    return dict(fixed=a,online=b,match=similar,complete=full,delta=diff,
                cost_gap=diff['dpu_us']/sa['dpu_us'] if full and sa['dpu_us'] else None,
                common_bend_count=len(common),common_bend_cm=mean(bends[1][k]-bends[0][k] for k in common) if common else None,
                peer_losses=sorted(per,key=lambda r:(r['delta_cm'],r['vehicle'])),
                prefix=None if full else common_prefix(out,[(a,sa),(b,sb)]))


def rejected_addback(out,rows):
    """Restore logged requests one at a time using the counterpart's real input timing."""
    attempts=[]
    index={(r['block'],r['arm']):r['id'] for r in rows}
    for r in rows:
        p=out/r['id']/'result.json'
        if r['arm']!='C1' or not p.exists():continue
        raw=read(p)['requests']
        rejected=[j for j in raw if j.get('rate_selection') in ('calendar_rejected','scan_limit','whole_budget')]
        if not rejected:continue
        source=index.get((r['block'],'B'))
        file=out/source/'result.json' if source else None
        measured=read(file)['requests'] if file and file.exists() else []
        samples={(j['vehicle'],j['release_ms']):j for j in measured if
                 'visible_ns' in j and 'dpu_start_ns' in j}
        for j in rejected:
            ref=samples.get((j['vehicle'],j['release_ms']))
            info=dict(trial=r['id'],source=source,tag=j['tag'],vehicle=j['vehicle'],
                      release_ms=j['release_ms'],reason=j['rate_selection'],physical_input=bool(ref))
            if ref is not None:
                start=j['release_ms']-240; end=j['release_ms']+240
                commands=[x for x in raw if start<=x['release_ms']<=end and 'dpu_start_ns' in x]
                def sweep(extra=()):
                    busy=start*1000
                    result={}
                    for x in sorted([*commands,*extra],key=lambda x:(x['release_ms'],x['worker'])):
                        busy=max(busy,x['visible_ns']//1000)+(x['dpu_done_ns']-x['dpu_start_ns'])//1000
                        result[x['vehicle'],x['release_ms']]=(busy,busy+6000>=x['cutoff_ns']//1000)
                    return result
                first=sweep()
                next_=sweep([ref])
                delta=[(k,n[0]-first[k][0]) for k,n in next_.items()
                       if k in first and n[0]>first[k][0]]
                info.update(first_delayed=delta[:1],new_late=[k for k,n in next_.items() if n[1] and
                            (k not in first or not first[k][1])],
                            added_deadline_margin_us=ref['cutoff_ns']//1000-6000-next_[ref['vehicle'],ref['release_ms']][0])
            attempts.append(info)
    return attempts


def real_windows(g,runs):
    lookup={(r.get('block'),r['arm']):r['id'] for r in g}
    index={r['id']:r for r in g}
    examples=[]
    for r in g:
        if r['arm']!='C1':continue
        scope='P' if (r['block'],'P') in lookup else 'B'
        m=lookup.get((r['block'],scope))
        c=runs[r['id']]
        base=runs.get(m,{})
        if not c.get('flow') or not base.get('flow'):continue
        base_jobs={(j['vehicle'],j['release_ms']) for j in launch_jobs(materialize(index[m]))}
        for j in c['midpoints']:
            v=j['vehicle']
            if j['status']!='adopted':continue
            options=[(k,w) for k,w in c['flow']['gate_windows'][v].items() if k in ('2','3')
                     and w['crossing_ms'] is not None and j.get('adoption_upper_ns',10**18)/1e6<w['crossing_ms']]
            if not options:continue
            k,w=min(options,key=lambda q:q[1]['crossing_ms'])
            b=base['flow']['gate_windows'][v][k]
            if b['crossing_ms'] is None:continue
            if w['crossing_ms']-j['adoption_ms']>2500:continue
            net=lambda s:next((x['cm'] for x in s['gate_points'] if x['vehicle']==v and str(x['gate'])==k),None)
            in_b=(v,j['release_ms']) in base_jobs
            examples.append(dict(block=r['block'],trial=r['id'],reference=m,reference_arm=scope,vehicle=v,gate=int(k),
                reference_plans_midpoint=in_b,command=j,crossing_ms=[b['crossing_ms'],w['crossing_ms']],
                adopted_near_gate=[b['adopted'],w['adopted']],clearance_cm=[net(base),net(c)]))
    return examples


def summarize(runs,views):
    result={}
    for stage,review in views.items():
        result[stage]={}
        for pair,rows in review['comparisons'].items():
            selection={}
            for label,s in (('all_complete',[r for r in rows if r['complete']]),
                            ('matched_complete',[r for r in rows if r['complete'] and r['match']['pass_']])):
                metric={}
                for k in ('min_cm','bend_cm','dpu_us','actual_gates','on_time','cost_gap','common_bend_cm'):
                    x=[r[k] if k in r else r['delta'][k] for r in s]
                    x=[v for v in x if v is not None]
                    metric[k]=dict(n=len(x),mean=mean(x),median=median(x),positive=sum(v>0 for v in x),
                                   negative=sum(v<0 for v in x),zero=sum(v==0 for v in x)) if x else dict(n=0)
                selection[label]=metric
            result[stage][pair]=dict(planned_pairs=len(rows),paired_starts=sum(r['match']['pass_'] for r in rows),
                                    **selection)
    arms={}
    for k,r in runs.items():
        if k.startswith('formal_'):arms.setdefault(k.split('_')[-1],[]).append(r)
    result['formal_arms']={a:dict(count=len(s),finished=sum(bool(r.get('finished')) for r in s),
        timed=sum(bool(r.get('timing')) for r in s),
        contacts=sum(r.get('contact') is True for r in s),
        bar_contacts=sum(r.get('raw_engine_contact_count',0) for r in s),
        gates=sum(r.get('actual_gates',0) for r in s),expected=len(s)*180,
        adopted=sum(r.get('on_time',0) for r in s),planned=sum(r.get('planned',0) for r in s),
        over_budget=sum(bool(r.get('api_over_budget')) for r in s),
        complete_api_us=mean(t) if (t:=[r['dpu_us'] for r in s if r.get('finished')]) else None)
        for a,s in arms.items()}
    return result


def audited(out,refresh=False):
    profile=read(out/'profile/profile.json')
    f=read(out/'development.json')
    stages={'dev':f['rows'].copy()}
    for name in ('online_development','cost_calibration'):
        p=out/(name+'.json')
        if p.exists():stages['dev'].extend(read(p)['rows'])
    supplemental=out/'online_development_supplement.json'
    if supplemental.exists():stages['dev_supplement']=read(supplemental)['rows']
    formal=out/'elastic_formal.json'
    if formal.exists():
        manifest=read(formal)
        if manifest['development_sha256']!=digest(out/'development.json') or manifest['runtime']!=read(out/'runtime/flight_hashes.json'):
            raise ValueError('formal freeze no longer matches deployment')
        stages['formal']=manifest['rows']
    technical=out/'formal_startup_supplement.json'
    if technical.exists():stages['formal_supplement']=read(technical)['rows']
    cache=out/'audited'
    cache.mkdir(exist_ok=True)
    runs={}; views={}
    selected=out/'selected_width.json'
    width=read(selected)['width_ms'] if selected.exists() else None
    requested=[('A156','C1'),('Aeq','C1'),('A156','B'),('B','C1'),('C0','C1'),('P','C1')]
    def comparisons_for(rows):
        by={(r['block'],r['arm']):r['id'] for r in rows}
        if formal.exists() and manifest['aeq_ms']==156:
            by.update({(b,'Aeq'):k for (b,a),k in tuple(by.items()) if a=='A156'})
        return {f'{b}-{a}':[dict(block=i,**compare(out,runs,by[i,a],by[i,b])) for i in
                  sorted({r['block'] for r in rows}) if (i,a) in by and (i,b) in by] for a,b in requested}
    for stage,rows in stages.items():
        for r in rows:
            f=cache/(r['id']+'.json')
            p=out/r['id']
            result=p/'result.json'
            use=not refresh and f.exists() and result.exists() and f.stat().st_mtime>=result.stat().st_mtime
            if use:s=read(f)
            else:
                s=narrowed_rows(p,r,profile)
                if result.exists() and s.get('flow'):write_json(f,s)
            runs[r['id']]=s
        compared=[r for r in rows if stage!='dev' or r['arm']!='B' or r['width_ms']==width]
        views[stage]=dict(comparisons=comparisons_for(compared),examples=real_windows(compared,runs),
                          rejected_addback=rejected_addback(out,compared))
    for stage in ('dev','formal'):
        supplements=stages.get(stage+'_supplement')
        if not supplements:continue
        replacements={r['source_id']:r for r in supplements}
        blocks={r['block'] for r in supplements}
        compared=[replacements.get(r['id'],r) for r in stages[stage] if r['block'] in blocks and
                  (stage!='dev' or r['arm']!='B' or r['width_ms']==width)]
        views[stage+'_technical_pairs']=dict(comparisons=comparisons_for(compared),
                                            examples=real_windows(compared,runs),
                                            rejected_addback=rejected_addback(out,compared))
    write_json(out/'audit.json',dict(trials=runs,views=views))
    write_json(out/'comparison_summary.json',summarize(runs,views))
    with (out/'逐场表.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        cols=('finished','contact','actual_gates','expected_gates','on_time','planned','min_cm','bend_cm',
              'dpu_us','api_over_budget','midpoint_adopted')
        writer.writerow(('trial',*cols,'first failed vehicle','first failed tag','first failed status'))
        for k,v in runs.items():
            bad=v.get('first_failed') or {}
            writer.writerow((k,*(v.get(x) for x in cols),*(bad.get(x) for x in ('vehicle','tag','status'))))
    with (out/'逐对表.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('phase','comparison','block','start matched','both finished','clearance delta cm','bend delta cm',
                         'DPU delta ms','cost gap pct','passed gates delta','on-time commands delta','common bends',
                         'common bend delta cm','shared prefix ms','shared prefix DPU delta ms','three greatest losses'))
        for stage,d in views.items():
            for label,pairs in d['comparisons'].items():
                for p in pairs:
                    delta=p['delta']; cp=p['prefix']
                    writer.writerow((stage,label,p['block'],p['match']['pass_'],p['complete'],delta['min_cm'],delta['bend_cm'],
                        delta['dpu_us']/1000 if delta['dpu_us'] is not None else None,
                        p['cost_gap']*100 if p['cost_gap'] is not None else None,
                        delta['actual_gates'],delta['on_time'],p['common_bend_count'],p['common_bend_cm'],
                        cp['stop_ms'] if cp else None,
                        (cp['api_us_A_C'][1]-cp['api_us_A_C'][0])/1000 if cp else None,
                        ', '.join(f"{x['vehicle']} {x['delta_cm']:+.3f} cm" for x in p['peer_losses'][:3])))


def figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42})
    d=read(out/'audit.json'); runs=d['trials']; views=d['views']
    which='formal' if any(x.startswith('formal_') and r.get('flow') for x,r in runs.items()) else 'dev'
    available=views[which];prefix=which+'_'
    exs=[r for r in available['examples'] if not r['reference_plans_midpoint']]
    if not exs:exs=available['examples']
    exs.sort(key=lambda e:(e['block'],e['command']['release_ms'],e['command']['tag']))
    chosen=exs[0] if exs else None
    blocks=sorted({int(k.split('_')[1]) for k,r in runs.items() if k.startswith(prefix) and r.get('flow')})
    if not blocks:return
    colors=dict(A156='#315d80',Aeq='#775a96',B='#17836e',C0='#767676',C1='#a55132',P='#168366')
    pattern=dict(A156='-',Aeq='-.',B='--',C0=':',C1='-',P='--')
    def save(fig,name):
        fig.savefig(out/f'{name}.png',dpi=180)
        fig.savefig(out/f'{name}.pdf')
        plt.close(fig)
    def name(a):
        key=f'{prefix}{block:02d}_{a}'
        if a=='B' and which=='dev':
            selected=out/'selected_width.json'
            key+=str(read(selected)['width_ms']) if selected.exists() else '720'
        return key
    arms=('A156','C0','B','C1','Aeq')
    block=max(blocks,key=lambda n:sum(bool(runs.get(f'{prefix}{n:02d}_{a}',{}).get('finished')) for a in arms))
    fs,axes=plt.subplots(3,1,figsize=(9,7.2),sharex=True,layout='constrained')
    for a in arms:
        r=runs.get(name(a),{})
        if 'seconds' not in r:continue
        for ax,mult,metric in zip(axes,(1,1,.001),('required_calls','extra','api_us')):
            if metric=='required_calls' and a not in ('C0','C1'):continue
            y=[m[metric]*mult for m in r['seconds']]
            ax.stairs(y,range(len(y)+1),color=colors[a],ls=pattern[a],label=a)
    for ax,lab in zip(axes,('各自规则下的正分申请（条/秒）','实际中点推理（次/秒）','DPU 实耗（ms/秒）')):
        ax.set_ylabel(lab);ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:ax.legend(ncols=5,frameon=False)
    axes[-1].set_xlabel('从首条发布起（s）')
    fs.suptitle(f"{'正式' if which=='formal' else '开发'}第 {block} 区组 · 45 机的计算用在哪些时段")
    save(fs,'01_全航程设备分配')
    fp,axs=plt.subplots(1,3,figsize=(11,3.9),layout='constrained')
    comparators=('C1-A156','C1-Aeq','B-A156','C1-B','C1-C0')
    for v,key,lab in zip(axs,('min_cm','bend_cm','dpu_us'),('最紧净空差（cm）','整弯横偏差（cm）','DPU 实耗差（ms）')):
        for offset,label in enumerate(comparators):
            pairs=available['comparisons'].get(label,[])
            for i,p in enumerate(pairs):
                x=p['block']+(offset-2)*.12
                y=p['delta'][key]
                if key=='dpu_us' and not p['complete'] and p['prefix']:
                    aa,bb=p['prefix']['api_us_A_C'];y=bb-aa
                color=('#315d80','#775a96','#17836e','#a55132','#767676')[offset]
                if y is not None:
                    v.scatter(x,y/1000 if key=='dpu_us' else y,s=28,edgecolors=color,
                              facecolors=color if p['match']['pass_'] else 'none',
                              marker='^' if key=='dpu_us' and not p['complete'] else 'o',
                              label=label if i==0 else None)
                else:
                    v.scatter(x,.03,color=color,s=22,marker='x',transform=v.get_xaxis_transform(),
                              label=label if i==0 else None)
        v.axhline(0,lw=.8,color='#888');v.grid(alpha=.2);v.set(xlabel='配对区组',ylabel=lab)
    axs[0].legend(fontsize=8,frameon=False)
    fp.suptitle('逐场配对 · 空心为起点超差，叉号为缺失，三角为共同前缀')
    save(fp,'02_逐对飞行质量与实耗')
    extra=views.get('formal_technical_pairs',{}).get('examples',[])
    if not chosen and extra:
        chosen=min(extra,key=lambda e:(e['reference_plans_midpoint'],e['block'],e['command']['release_ms']))
        which='formal'
        prefix='formal_'
        block=chosen['block']
    if not chosen and views['dev']['examples']:
        chosen=min(views['dev']['examples'],key=lambda e:(e['block'],e['command']['release_ms']))
        which='dev'
        prefix='dev_'
        block=chosen['block']
    if not chosen:
        target=runs.get(name('C1'),{})
        candidates=[g for g in target.get('gate_points',[]) if g['gate'] in (2,3)]
        if not candidates:return
        g=min(candidates,key=lambda x:x['cm'])
        chosen=dict(vehicle=g['vehicle'],gate=g['gate'],command=None)
    f,axes=plt.subplots(2,1,figsize=(9,6),layout='constrained')
    plane,gate=chosen['vehicle'],str(chosen['gate'])
    rows={r['id']:r for r in read(out/'development.json')['rows']}
    for n in ('online_development','elastic_formal','formal_startup_supplement'):
        p=out/(n+'.json')
        if p.exists():rows.update((r['id'],r) for r in read(p)['rows'])
    profile=read(out/'profile/profile.json')
    for i,a in enumerate(('A156','B','C1')):
        case_id=chosen.get('trial',name(a)) if a=='C1' else name(a)
        s=runs.get(case_id,{})
        if not s.get('flow'):continue
        row=materialize(rows[case_id]);case=row['case']
        s=flight(out/case_id,case,dict(row,key=a,jobs=launch_jobs(row),budget_us=BUDGET),profile,
                 strict_adoption=False,window_ms=720)
        win=s['flow']['gate_windows'][plane][gate]
        t=win['crossing_ms']
        if t is None:continue
        track=read(out/case_id/'tracks.json')[plane]
        layout=rows[case_id]['case']['layouts'][int(plane[5:])-1]
        xg=reference(layout,rows[case_id]['case']['gate_times'][int(plane[5:])-1][int(gate)-1])[0]
        tx=[];ey=[]
        for j in track:
            x,y=j['position'][:2]
            if xg-8.5<=x<=xg+.75:
                tx.append(x-xg);ey.append(100*(y-reference(layout,x/5)[1]))
        axes[0].plot(tx,ey,color=colors[a],ls=pattern[a],label=a)
        for event in win.get('commands',[]):
            axes[1].hlines(i,event['ready_ms']-t,event['adopt_ms']-t,ls=':',color=colors[a])
            axes[1].hlines(i,event['dpu_start_ms']-t,event['dpu_end_ms']-t,lw=4,color=colors[a])
            axes[1].scatter(event['adopt_ms']-t,i,marker='D',color=colors[a],s=23)
            extra=chosen['command']
            if a in ('B','C1') and extra and event['release_ms']==extra['release_ms']:
                stamp=event['adopt_ms']-t
                if a=='C1':axes[1].scatter(stamp,i,marker='*',color=colors[a],s=85)
                axes[1].annotate(f"#{event['id']}",(stamp,i),xytext=(5,6),textcoords='offset points')
    for ax in axes:ax.axvline(0,lw=1,color='#333');ax.grid(alpha=.2)
    axes[0].set(xlabel='离标称门位的纵向距离（m）',ylabel='相对参考横偏（cm）')
    axes[0].legend(frameon=False,ncols=3)
    axes[1].axvline(-360,lw=.8,ls='--',color='#888')
    axes[1].set(xlabel='相对各场实际过门（ms）',yticks=range(3),yticklabels=('A156','B','C1'),
                ylim=(-.5,2.6),xlim=(-720,20))
    note='菱形为采用，星号为现场额外更新' if chosen['command'] else '菱形为采用，本图无现场新增'
    stage=('正式补测' if chosen.get('trial','').startswith('retry_') else '正式') if which=='formal' else '开发'
    f.suptitle(f'{stage}区组 {block} · {plane} 第 {gate} 道门 · {note}')
    save(f,'03_同机门前轨迹与实际采用')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--figures',action='store_true')
    p.add_argument('--refresh',action='store_true')
    p.add_argument('--pressure',action='store_true')
    args=p.parse_args()
    if args.figures:figures(args.output)
    elif args.pressure:device_pressure(args.output)
    else:audited(args.output,args.refresh)
