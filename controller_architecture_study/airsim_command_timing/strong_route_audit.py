"""Reproduce the held-route results, trace a spatially matched decision, and plot."""
import argparse
import json
from bisect import bisect_left
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def state_at(track, stamp):
    i=bisect_left([t['host_ns'] for t in track],stamp)
    if not 0<i<len(track):
        return None
    a,b=track[i-1:i+1]
    if b['host_ns']-a['host_ns']>50_000_000:
        return None
    f=(stamp-a['host_ns'])/(b['host_ns']-a['host_ns'])
    return {k:[s+f*(t-s) for s,t in zip(a[k],b[k])] for k in ('position','velocity')}


def entry_states(folder, plan):
    from .fullroute_plan import SPEED, VEHICLES, reference

    tracks=read(folder/'tracks.json')
    origin=read(folder/'result.json')['server_origin_ns']
    result={}
    for i,plane in enumerate(VEHICLES):
        result[plane]=[]
        for start,_ in plan['case']['bends'][i]:
            x=start*SPEED
            point=None
            for a,b in zip(tracks[plane],tracks[plane][1:]):
                if a['position'][0]<x<=b['position'][0] and b['host_ns']-a['host_ns']<=50_000_000:
                    f=(x-a['position'][0])/(b['position'][0]-a['position'][0])
                    stamp=round(a['host_ns']+f*(b['host_ns']-a['host_ns']))
                    state=state_at(tracks[plane],stamp)
                    if state:
                        ref=reference(plan['case']['layouts'][i],start)
                        point=dict(x_m=x,time_ms=(stamp-origin)/1e6,ey_cm=100*float(state['position'][1]-ref[1]),
                                   vy_mps=state['velocity'][1])
                    break
            result[plane].append(point)
    return result


def intervals(folder):
    from .fullroute_plan import VEHICLES

    raw=read(folder/'result.json')
    journal=read(folder/'adoption_audit.json')
    result={}
    for plane in VEHICLES:
        times={e['id']:e['adopted_ns'] for e in journal[plane].get('events',[]) if e.get('adopted_ns')}
        rows=[j for j in raw['requests'] if j['vehicle']==plane and j['status']!='unused_opportunity']
        by_period={}
        for a,b in zip(rows,rows[1:]):
            if a['tag'] in times and b['tag'] in times:
                dt=(times[b['tag']]-times[a['tag']])/1e6
                by_period.setdefault(str(b['release_ms']-a['release_ms']),[]).append(dt)
        result[plane]={p:dict(n=len(x),p50=median(x),range=[min(x),max(x)]) for p,x in by_period.items()}
    return result


def gate_changes(x,y,key):
    table={(g['aircraft'],g['gate']):g['margin_cm'] for g in x[key]}
    return [dict(g,delta_cm=g['margin_cm']-table[g['aircraft'],g['gate']]) for g in y[key]
            if (g['aircraft'],g['gate']) in table]


def decision_trace(folder, plan):
    from .fullroute_plan import SPEED, VEHICLES, reference
    from .joint_policy_acceptance import GROUPS

    raw=read(folder/'result.json')
    tracks=read(folder/'tracks.json')
    audit=read(folder/'adoption_audit.json')
    events={(v,r['id']):r for v,a in audit.items() if a.get('vehicle')==v and a.get('enabled') for r in a['events']}
    rows={j['tag']:j for j in raw['requests']}
    origin=raw['server_origin_ns']

    def state_only_choice(d):
        # The frozen C grid uses a 90 ms spacing between cohorts of three
        # simultaneous reservations, so each share is 6000/3 microseconds.
        phase=('straight','entry','exit')[d['group']//2]
        trend=('other','outward')[d['group']%2]
        errors=plan['phase_mse'][phase+'/'+trend]
        ranking=[]
        for model,c in plan['costs'].items():
            if c['service_us']+80>2000:
                continue
            for n in (1,2):
                api=n*c['api_us']
                j=errors[model]/errors['5']+(d['growth_mps']*.180/(.08*n))**2+plan['price_per_100us']*api/100
                ranking.append((j,api,n,int(model)))
        chosen=min(ranking)
        return dict(updates=chosen[2],model=chosen[3])

    def linked(tag):
        r=rows[tag]
        expires=r.get('cutoff_ns')
        ev=events.get((r['vehicle'],tag),{})
        if ('inferred_model' not in r or expires is None or not ev.get('adopted_ns') or not ev.get('accepted') or
                ev['expires_ns']!=origin+expires or ev['previous']!=r.get('sample_adopted_id') or
                not ev['received_ns']<=ev['taken_ns']<=ev['adopted_ns']<=ev['expires_ns']):
            return None
        return dict(tag=tag,model=r['inferred_model'],release_ms=r['release_ms'],
                    adopted_ms=(ev['adopted_ns']-origin)/1e6,expire_ms=expires/1e6)

    traced=[]
    for row in rows.values():
        d=row.get('joint_decision')
        if not d or d['status'] not in ('installed','keep') or d['state_tag']!=row['tag']:
            continue
        state=state_at(tracks[row['vehicle']],d['sample_server_ns'])
        if state is None:
            continue
        ids=[row['tag']]+([d['mid_tag']] if d['status']=='installed' and d['calls']==2 else [])+[d['end_tag']]
        received=[linked(tag) for tag in ids]
        if any(t is None for t in received):
            continue
        if d['status']=='installed' and any(t['model']!=d['model'] for t in received[1:]):
            raise ValueError('installed model did not reach the device')
        x,y,_=state['position']
        vx,vy,_=state['velocity']
        idx=VEHICLES.index(row['vehicle'])
        path=plan['case']['layouts'][idx]
        progress=x/SPEED
        error=float(y-reference(path,progress)[1])
        slope=float(vy-reference(path,progress,1)[1]*vx/SPEED)
        traced.append(dict(aircraft=row['vehicle'],block=folder.name.split('_')[0],x_m=x,error_cm=100*error,
                           signed_slope_mps=slope,growth_mps=d['growth_mps'],phase=d['group']//2,
                           group=GROUPS[d['group']],source_release_ms=row['release_ms'],source_tag=row['tag'],
                           action_status=d['status'],adopted=received,state_only=state_only_choice(d)))
    return traced


def schedule_choices(raw, plan):
    from .fullroute_plan import VEHICLES

    rows={r['tag']:r for r in raw['requests']}
    b=plan['arms']['B']
    by_plane={v:{j['release_ms']:j['model'] for j in b if j['vehicle']==v} for v in VEHICLES}
    changed=Counter()
    for row in rows.values():
        d=row.get('joint_decision')
        if not d:
            continue
        a=row['release_ms']
        j=by_plane[row['vehicle']]
        local=tuple((t,m) for t,m in j.items() if a<t<=a+180)
        actual=tuple((r['release_ms'],r['model']) for r in (rows[d['mid_tag']],rows[d['end_tag']])
                     if r['status']!='unused_opportunity')
        changed['compared']+=1
        changed['count_different']+=len(local)!=len(actual)
        changed['time_or_model_different']+=local!=actual
    return dict(changed)


def spatial_example(paths, plan):
    selected=[]
    for p in paths:
        selected.extend(decision_trace(p,plan))
    candidates=[]
    for a,b in combinations(selected,2):
        if a['aircraft']!=b['aircraft'] or a['block']==b['block'] or a['source_release_ms']!=b['source_release_ms']:
            continue
        dx=abs(a['x_m']-b['x_m'])
        if not a['phase'] or a['phase']!=b['phase'] or dx>.04:
            continue
        choice=lambda z:tuple((r['release_ms'],r['model']) for r in z['adopted'][1:])
        changes=choice(a)!=choice(b)
        state_explains=all(z['state_only']['updates']==len(choice(z)) and
                           all(m==z['state_only']['model'] for _,m in choice(z)) for z in (a,b))
        new_count=len(choice(a))!=len(choice(b))
        growth=abs(a['growth_mps']-b['growth_mps'])
        candidates.append((changes,state_explains,new_count,growth,-dx,a,b))
    if not candidates:
        return dict(qualified_examples=0)
    differs,explained,_,_,_,a,b=max(candidates,key=lambda row:row[:5])
    start=a['source_release_ms']
    scheduled=[dict(release_ms=r['release_ms'],model=r['model'],period_ms=r['period_ms']) for r in plan['arms']['B']
               if r['vehicle']==a['aircraft'] and start<r['release_ms']<=start+180]
    return dict(qualified_examples=len(candidates),changed_examples=sum(x[0] for x in candidates),
                chosen_actions_differ=differs,state_only_matches_both=explained,
                same_plane=a['aircraft'],nominal_cell_ms=start,
                x_difference_m=abs(a['x_m']-b['x_m']),frozen_B=scheduled,observations=[a,b])


def score(out, recovery=None, verify=False):
    from .fullroute_plan import write_json
    from .strong_route_study import ORDER, flight

    plan=read(out/'joint_policy_freeze.json')
    if recovery and read(recovery/'joint_policy_freeze.json')['arms']!=plan['arms']:
        raise ValueError('recovery tables differ from first attempts')
    first={}
    repeats={}
    aggregate={}
    for name in plan['comparison_slots']:
        first[name]=flight(out/name,plan['costs'])
        if 'dpu_us' in first[name]:
            first[name]['bend_entry_states']=entry_states(out/name,plan)
            first[name]['actual_adoption_intervals_ms']=intervals(out/name)
        if recovery and (recovery/name).exists():
            repeats[name]=flight(recovery/name,plan['costs'])
            if 'dpu_us' in repeats[name]:
                repeats[name]['bend_entry_states']=entry_states(recovery/name,plan)
                repeats[name]['actual_adoption_intervals_ms']=intervals(recovery/name)
    sources={}
    for i in range(1,len(ORDER)+1):
        keys=[f'{i:02d}_{a}' for a in 'ABC']
        # Failed control runs stay in their original block. Only declared
        # infrastructure reattempts can be admitted from a new directory.
        use_recovery=all(k in repeats for k in keys)
        for name in keys:
            aggregate[name]=repeats[name] if use_recovery else first[name]
            src=(recovery if use_recovery else out)/name
            sources[name]=src
            if 'dpu_us' in aggregate[name]:
                cfg=read(src/'config.json')
                arm=name[-1]
                assert cfg['jobs']==plan['arms'][arm] and cfg['case']['initial_offsets']==plan['trials'][name]['initial_offsets']
                assert cfg['budget_us']==plan['budget_us']
                assert cfg['case']=={**plan['case'],'initial_offsets':plan['trials'][name]['initial_offsets']}
    diffs=[]
    for i in range(1,7):
        for a in ('B','A'):
            x,y=(aggregate[f'{i:02d}_{v}'] for v in (a,'C'))
            v=dict(block=i,against=a,complete=False)
            if all(r.get('flight_complete') and r.get('team_bend_cm') is not None for r in (x,y)):
                v.update(complete=True,margin=y['worst_gate']['margin_cm']-x['worst_gate']['margin_cm'],
                         error=y['team_bend_cm']-x['team_bend_cm'],cost=y['dpu_us']-x['dpu_us'],
                         reference_dpu=x['dpu_us'],c_dpu=y['dpu_us'],bend_gates=gate_changes(x,y,'bend_gates_cm'),
                         straight_gates=gate_changes(x,y,'straight_gates_cm'))
            diffs.append(v)
    stats={}
    for a in ('B','A'):
        rows=[x for x in diffs if x['against']==a and x['complete']]
        if not rows:
            continue
        fields={'margin':[r['margin'] for r in rows], 'error':[r['error'] for r in rows], 'cost':[r['cost'] for r in rows],
                'bend_gates':[mean(v['delta_cm'] for v in r['bend_gates']) for r in rows],
                'straight_gates':[mean(v['delta_cm'] for v in r['straight_gates']) for r in rows]}
        stats[a]=dict(n=len(rows),dpu_percent=100*(mean(r['c_dpu'] for r in rows)/mean(r['reference_dpu'] for r in rows)-1),
                      **{k:dict(mean=mean(v),range=[min(v),max(v)],positive=sum(t>0 for t in v),negative=sum(t<0 for t in v))
                         for k,v in fields.items()})
    c_paths=[p for k,p in sources.items() if k.endswith('_C') and (p/'result.json').is_file()]
    feedback={p.name:schedule_choices(read(p/'result.json'),plan) for p in c_paths}
    audit=dict(trials=aggregate,first_attempts=first,recovery=repeats,comparisons=diffs,stats=stats,
               example=spatial_example(c_paths,plan),feedback=feedback)
    path=out/'acceptance.json'
    if verify:
        assert read(path)==json.loads(json.dumps(audit,allow_nan=False))
        print(len(first),'first attempts and all comparisons independently reproduced')
    else:
        write_json(path,audit)
    return audit


def hashes(out):
    from .fullroute_plan import write_json
    from .run_single_period_contrast import digest

    files=sorted(p for p in out.iterdir() if p.is_file() and p.name!='evidence_sha256.json')
    files.extend(p for d in sorted(out.iterdir()) if d.is_dir() and d.name!='Blocks_joint18'
                 for p in sorted(d.iterdir()) if p.is_file())
    write_json(out/'evidence_sha256.json',{p.relative_to(out).as_posix():digest(p) for p in files})


def figures(data, out):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
    for ax,(label,key) in zip(axes,(('最紧过门净空（厘米）','margin'),('六弯等效横偏（厘米）','error'),('板端推理实耗（毫秒）','cost'))):
        for i in range(1,7):
            values=[]
            for arm in 'ABC':
                r=data['trials'][f'{i:02d}_{arm}']
                values.append((r.get('worst_gate') or {}).get('margin_cm') if key=='margin' else
                              r.get('team_bend_cm') if key=='error' else r['dpu_us']/1000 if 'dpu_us' in r else None)
            ax.plot(list('ABC'),values,marker=('o','s','^','d','P','X')[i-1],alpha=.77,label=f'区组 {i}')
        ax.set_ylabel(label)
        ax.grid(axis='y',alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncols=6,fontsize=8)
    fig.savefig(out/'01_strong_schedule.png',dpi=180)
    plt.close(fig)
    example=data['example']
    if not example.get('observations'):
        return
    fig,axes=plt.subplots(2,1,figsize=(9,4.8),layout='constrained',sharex=True)
    begin=example['nominal_cell_ms']
    for ax,obs in zip(axes,example['observations']):
        for k,p in enumerate(example['frozen_B']):
            ax.scatter(p['release_ms']-begin,0,marker='s',color='#777777')
            ax.annotate(f'模型 {p["model"]}',(p['release_ms']-begin,0),xytext=(0,-16),textcoords='offset points',ha='center',fontsize=8)
        for p in obs['adopted']:
            ax.scatter(p['adopted_ms']-begin,1,marker='o',color='#0072b2')
            ax.annotate(f'#{p["tag"]} · 模型 {p["model"]}',(p['adopted_ms']-begin,1),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
        ax.set(yticks=(0,1),yticklabels=('B 计划发布','C 实际采用'),ylim=(-.45,1.55),
               title=f'区组 {obs["block"]} · 机位 {obs["x_m"]:.3f} m · 外偏增长 {obs["growth_mps"]:.3f} m/s')
        ax.axvline(0,linewidth=.8,color='#555555',linestyle=':')
    axes[-1].set_xlabel('距该基础计划点的时间（毫秒）')
    fig.suptitle(f'{example["same_plane"]} 同一地图位置的现场决定与采用')
    fig.savefig(out/'02_spatial_decision.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--recovery',type=Path)
    p.add_argument('--figures',type=Path)
    p.add_argument('--index-only',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--recompute',action='store_true')
    a=p.parse_args()
    if a.verify:
        from .run_single_period_contrast import digest

        expected=read(a.out/'evidence_sha256.json')
        assert all(digest(a.out/name)==h for name,h in expected.items())
        print(len(expected),'evidence files verified')
    elif a.recompute:
        score(a.out,a.recovery,verify=True)
    elif a.figures:
        figures(read(a.out/'acceptance.json'),a.figures)
    else:
        if not a.index_only:
            score(a.out,a.recovery)
        hashes(a.out)
