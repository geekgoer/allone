"""Read-only validation of three-speed flight pairs and equal-state RAW237."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from ..fast_convex_preprocess import encode
from .fullroute_plan import VEHICLES, reference, write_json
from .gate_duration_teacher import native_window, raw
from .run_fullroute import read
from .run_joint_policy import score
from .run_single_period_contrast import digest
from .speed_ac_study import FORMAL, flight_score


def statistics(rows):
    return dict(n=len(rows),mean=mean(rows) if rows else None,median=median(rows) if rows else None,
                interval=[min(rows),max(rows)] if rows else None,positive=sum(x>0 for x in rows),negative=sum(x<0 for x in rows))


def initial(folder):
    result=read(folder/'result.json'); times=read(folder/'tracks.json'); origin=result['server_origin_ns']; entry={}
    for v in times:
        lane=times.get(v,[])
        if not lane: continue
        past=[r for r in lane if r['host_ns']<=origin]
        after=[r for r in lane if r['host_ns']>origin]
        if not past or not after: continue
        a,b=past[-1],after[0]; delta=b['host_ns']-a['host_ns']
        if not 0<delta<=50_000_000: continue
        fraction=(origin-a['host_ns'])/delta
        entry[v]={key:(np.array(a[key])+(np.array(b[key])-a[key])*fraction).tolist() for key in ('position','velocity','quaternion')}
    return entry


def paired(a,c,expected=3):
    vals={}
    for v in a.keys()&c.keys():
        p,q=a[v],c[v]; norm=lambda k:float(np.linalg.norm(np.array(p[k])-q[k]))
        u,w=map(np.array,(p['quaternion'],q['quaternion']))
        angle=float(2*np.arccos(np.clip(abs(u@w)/(np.linalg.norm(u)*np.linalg.norm(w)),0,1)))
        vals[v]=dict(position_m=norm('position'),velocity_mps=norm('velocity'),angle_rad=angle)
    return dict(aircraft=vals,pass_=len(vals)==expected and all(r['position_m']<=.035 and r['velocity_mps']<=.18 and r['angle_rad']<=.09 for r in vals.values()))


def input_check(out):
    summary=[]; online=[]; f=read(out/'freeze.json')
    for folder in sorted(out.glob('dev_*_C_*')):
        if not (folder/'result.json').exists():continue
        data=read(folder/'result.json'); case=read(folder/'config.json')['case']; origin=data['server_origin_ns']
        inspected=0; mismatch=[]
        for j in data['requests']:
            if 'joint_inputs' not in j: continue
            x=j['joint_inputs']; decision=j['joint_decision']; group=decision['group']
            phase=('straight','entry','exit')[group//2]; trend=('other','outward')[group%2]; mse=f['phase_mse'][phase+'/'+trend]
            candidates=[]
            for key,c in f['costs'].items():
                for n in (1,2):
                    service=c['service_us']+80; cost=n*c['api_us']
                    if cost>x['room_us'] or service>x['end_service_us'] or n==2 and service>x['mid_service_us']:continue
                    drift=decision['growth_mps']*.180/n/.08
                    loss=mse[key]/mse['5']+drift**2+f['price_per_100us']*cost/100
                    candidates.append((loss,cost,n,int(key)))
            best=min(candidates) if candidates else (None,0,0,0); inspected+=1
            if (best[2],best[3])!=(decision['calls'],decision['model']): mismatch.append(j['tag'])
        online.append(dict(trial=folder.name,inspected=inspected,mismatched_tags=mismatch))
        for i,v in enumerate(VEHICLES):
            layout=case['layouts'][i]; win=native_window(layout)
            lane=[j for j in data['requests'] if j['vehicle']==v and 'raw237' in j]
            take=[0.,*[(a+b)/2 for a,b in case['bends'][i]],case['route_finish_ms']/1000-.2]
            if not lane: continue
            for when in take:
                j=min(lane,key=lambda x:abs(x['release_ms']/1000-when)); at=(j['sample_server_ns']-origin)/1e9
                refs=win.window(at,include_body_rates=False); vector=encode(raw(j),refs)
                check=j.get('route_progress',{}); diff={}
                if check:
                    t=max(0.,(j['position'][0]-reference(layout,0.)[0])/reference(layout,0.,1)[0]); e=j['position'][1]-reference(layout,t)[1]
                    growth=j['velocity'][1]-reference(layout,t,1)[1]*j['velocity'][0]/reference(layout,0.,1)[0]
                    phase=next((1 if t<(a+b)/2 else 2 for a,b in case['bends'][i] if a<=t<b+.45*1.6/reference(layout,0.,1)[0]),0)
                    end_x=reference(layout,case['route_finish_ms']/1000)[0]
                    diff=dict(time_s=abs(t-check['s']),remaining_m=abs(max(0.,end_x-j['position'][0])-check['remaining_m']),
                              expected_group=phase*2+int(abs(e)>.01 and e*growth>0.),group=check['group'])
                    for d,k in enumerate(('position','velocity','acceleration')):
                        diff[k]=float(np.max(abs(np.array(check[k])-reference(layout,t,d))))
                summary.append(dict(trial=folder.name,aircraft=v,tag=j['tag'],planned_reference_s=when,sample_s=at,
                    raw237_max_abs=float(np.max(abs(vector-j['raw237']))),progress_delta=diff))
    write_json(out/'input_crosscheck.json',dict(features=summary,policy_replay=online))


def analyze(out):
    f=read(out/'freeze.json'); file=out/'formal_freeze.json'; plan=read(file) if file.exists() else []
    data={}; onset={}; blocks={}; histories={}
    first_technical=[str(p.relative_to(out)) for p in sorted(out.glob('technical_*/**/*'))
                     if p.is_dir() and p.name.startswith(('dev_','formal_'))]
    for s in plan:
        path=out/s['id']; k=s['k']; case=f['rates'][k]['formal']
        if (path/'config.json').exists():
            cfg=read(path/'config.json')
            if (cfg['jobs']!=s['jobs'] or cfg['budget_us']!=f['budget_us']
                    or cfg['case']!=dict(case,initial_offsets=f['formal_starts'][s['block']-1])):
                raise ValueError(f"Trial does not match frozen route, initial state or budget: {path}")
            if s['arm']=='A':
                for v in VEHICLES:
                    if len({(j['period_ms'],j['model']) for j in cfg['jobs'] if j['vehicle']==v})!=1:
                        raise ValueError(f"Static table changed in flight: {path} {v}")
        data[s['id']]=r=flight_score(path,case,f['costs'])
        if (path/'result.json').exists() and (path/'tracks.json').exists(): onset[s['id']]=initial(path)
        blocks.setdefault((k,s['block']),{})[s['arm']]=s['id']
    deltas=[]
    for (k,b),pair in blocks.items():
        if set(pair)!=set('AC'):continue
        a,c=(data[pair[v]] for v in 'AC'); match=paired(onset.get(pair['A'],{}),onset.get(pair['C'],{}))
        include=match['pass_'] and all(r['finished'] and r['bend_cm'] is not None for r in (a,c))
        d=a.get('dpu_us'); ratio=None if not d or c.get('dpu_us') is None else c['dpu_us']/d-1
        deltas.append(dict(k=k,block=b,pair=pair,initial=match,scorable=include,
                           strict=include and a['timing'] and c['timing'],cost_delta_fraction=ratio,
                           cost_diff_gt_5pct=ratio is not None and abs(ratio)>.05,
                           g_M=c['min_cm']-a['min_cm'] if include else None,g_E=a['bend_cm']-c['bend_cm'] if include else None))
    overall={}; speed_change={}
    base=out.parent/'analysis_summary.json'
    baseline=deltas
    if 'primary_freeze_sha256' in f and base.is_file():
        if digest(out.parent/'freeze.json')!=f['primary_freeze_sha256']:
            raise ValueError('Equal-time experiment points to a different primary freeze')
        baseline=read(base)['paired']
    for k in f['rates']:
        q=[r for r in deltas if r['k']==k]
        def metrics(arm):
            flights=[data[s['pair'][arm]] for s in q]
            return dict(bars=sum(bool(z.get('bar_events')) for z in flights),
                        complete=sum(z['finished'] for z in flights),
                        timing=sum(z['timing'] for z in flights),
                        on_time=sum(z.get('on_time',0) for z in flights),
                        planned=sum(z.get('planned',0) for z in flights),
                        contact_locations=[dict(trial=s['pair'][arm],vehicle=z['events'][0]['vehicle'],
                                                object=z['events'][0]['object_name'])
                                           for s,z in zip(q,flights) if z.get('events')],
                        decision_max_us=max((z.get('decision_us',0) for z in flights),default=0),
                        queue_max_ms=max((z['queue_ms']['maximum'] for z in flights if z.get('queue_ms')),default=None),
                        shortest_slack_ms=min((z['adoption_slack_ms']['minimum'] for z in flights
                                               if z.get('adoption_slack_ms')),default=None),
                        metrics_in_common_pairs={m:statistics([z[m] for s,z in zip(q,flights) if s['scorable']])
                                                 for m in ('min_cm','bend_cm')})
        overall[k]=dict(**{arm:Counter('missing' if data[s['pair'][arm]]['contact'] is None else
                                      'contact' if data[s['pair'][arm]]['contact'] else
                                      'complete' if data[s['pair'][arm]]['finished'] else 'incomplete' for s in q) for arm in 'AC'},
                        strict=sum(r['strict'] for r in q),
                        **{m:statistics([r[m] for r in q if r[m] is not None]) for m in ('g_M','g_E')},
                        strict_benefits={m:statistics([r[m] for r in q if r['strict']]) for m in ('g_M','g_E')},
                        physical={arm:metrics(arm) for arm in 'AC'},
                        average_dpu_us={a:statistics([data[s['pair'][a]]['dpu_us'] for s in q if data[s['pair'][a]].get('dpu_us') is not None]) for a in 'AC'},
                        average_dpu_us_per_s={a:statistics([data[s['pair'][a]]['dpu_us_per_s'] for s in q if data[s['pair'][a]].get('dpu_us') is not None]) for a in 'AC'},
                        added_updates=sum(data[s['pair']['C']].get('online',{}).get('added_updates',0) for s in q),
                        contested=sum(data[s['pair']['C']].get('online',{}).get('contested',0) for s in q),
                        different_from_edf=sum(data[s['pair']['C']].get('online',{}).get('different_from_edf',0) for s in q),
                        rescued_blocks=[s['block'] for s in q if s['initial']['pass_'] and data[s['pair']['C']]['finished']
                                        and data[s['pair']['A']].get('bar_events')],
                        added_contact_blocks=[s['block'] for s in q if s['initial']['pass_'] and data[s['pair']['A']]['finished']
                                              and data[s['pair']['C']].get('bar_events')],
                        cost_diff_gt_5pct=sum(s['cost_diff_gt_5pct'] for s in q),
                        planned_attempts=len(q)*2,
                        recorded_attempts=sum((out/s['pair'][a]/'flight_score.json').exists() or
                                              (out/s['pair'][a]/'result.json').exists() for s in q for a in 'AC'))
        if k!='1.0':
            origin={r['block']:r for r in baseline if r['k']=='1.0'}
            speed_change[k]={m:statistics([r[m]-origin[r['block']][m] for r in q if r[m] is not None and
                                           origin.get(r['block'],{}).get(m) is not None]) for m in ('g_M','g_E')}
    historic=read(FORMAL/'acceptance.json')['stats']['A']
    for b in range(1,7):
        for arm in 'AC':
            path=FORMAL/f'{b:02d}_{arm}'
            if (path/'result.json').exists():
                r=score(path); z=list(r['quality'].values())
                margins=[x*100 for a in z for x in a['gates']['margin_by_gate_m'] if x is not None]
                turns=[q.get('equivalent_cm') for a in z for q in a['bends']]
                if len(margins)==12 and all(x is not None for x in turns):histories[b,arm]=(min(margins),mean(turns))
    historical_recheck=[dict(block=b,g_M=histories[b,'C'][0]-histories[b,'A'][0],g_E=histories[b,'A'][1]-histories[b,'C'][1])
                        for b in range(1,7) if (b,'A') in histories and (b,'C') in histories]
    input_check(out)
    result=dict(trials=data,paired=deltas,by_speed=overall,change_from_1x=speed_change,historic=dict(original=historic,recomputed=historical_recheck),
                first_technical_attempts=first_technical)
    write_json(out/'analysis_summary.json',result)
    return result


def example(out,result):
    """Record the commands immediately before a gate where only A made contact."""
    pair=next((q for q in result['paired'] if q['initial']['pass_']
               and result['trials'][q['pair']['A']].get('bar_events')
               and result['trials'][q['pair']['C']]['finished']),None)
    if pair is None:return
    a=result['trials'][pair['pair']['A']]
    contact=a['bar_events'][0]
    vehicle=contact['vehicle']; plane=VEHICLES.index(vehicle)
    first_path=out/pair['pair']['A']
    track=read(first_path/'tracks.json')[vehicle]
    hit=min(track,key=lambda r:abs(r['sim_ns']-contact['sim_ns']))
    hit_x=hit['position'][0]
    evidence={}
    for arm,name in pair['pair'].items():
        path=out/name
        source=read(path/'result.json'); origin=source['server_origin_ns']
        lane=read(path/'tracks.json')[vehicle]
        closest=min((r for r in lane if r['host_ns']>=origin),key=lambda r:abs(r['position'][0]-hit_x))
        t=(closest['host_ns']-origin)/1e9
        actual=read(path/'adoption_audit.json')[vehicle]['events']
        events={r['id']:r for r in actual if r.get('adopted_ns')}
        adopted=[]
        for r in source['requests']:
            e=events.get(r['tag'])
            if not e or r['vehicle']!=vehicle:continue
            at=(e['adopted_ns']-origin)/1e9
            if t-.8<=at<=t:
                adopted.append(dict(tag=r['tag'],t_s=at,model=r['inferred_model'],release_ms=r['release_ms'],
                                    sample_y_m=r['position'][1],roll_rate_rad_s=r['command_rates_throttle'][0]))
        case=read(path/'config.json')['case']
        layout=case['layouts'][plane]; start=reference(layout,0.)[0]
        nominal=(closest['position'][0]-start)/reference(layout,0.,1)[0]
        evidence[arm]=dict(trial=name,nearest_track=closest,t_s=t,adopted=adopted,
                           lateral_error_m=closest['position'][1]-reference(layout,nominal)[1])
    write_json(out/'gate_contact_example.json',dict(pair=pair['pair'],vehicle=vehicle,contact=contact,
               aligned_x_m=hit_x,observations=evidence,
               interpretation='The two whole-route configurations diverged before this gate. This is descriptive, not an ablation.'))


def figures(out,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False})
    pair=result['paired']; speeds=(1.,1.25,1.5)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for a,metric,title in zip(ax,('g_M','g_E'),('最紧净空改善','六弯平均横偏改善')):
        for b in range(1,7):
            rows={float(q['k']):q[metric] for q in pair if q['block']==b and q[metric] is not None}
            a.plot(speeds,[rows.get(k,np.nan) for k in speeds],marker='o',alpha=.55,label=f'区组 {b}')
        a.axhline(0,color='#888888',ls='--'); a.set(title=title,xticks=speeds,xlabel='速度倍率',ylabel='在线 C 相对固定 A（厘米）')
        a.set_xticklabels([f"{k:g} 倍\n{sum(float(r['k'])==k and r[metric] is not None for r in pair)}/6 对" for k in speeds])
        a.grid(alpha=.18)
    ax[1].legend(fontsize=8,ncol=2); fig.savefig(out/'01_同初态提速与在线收益.png',dpi=170); plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout='constrained',sharey=True)
    for a,k in zip(axs,speeds):
        paired0=[r for r in pair if float(r['k'])==k and r['scorable']]
        plotdata=[(arm,result['trials'][r['pair'][arm]]) for r in paired0 for arm in 'AC']
        title=f'{k:g} 倍，{len(paired0)} 对'
        if not paired0:
            plotdata=[('C',result['trials'][r['pair']['C']]) for r in pair if float(r['k'])==k and
                      result['trials'][r['pair']['C']]['finished']]
            if plotdata:title+=f'（展示 C 的 {len(plotdata)} 场完赛）'
        for arm,r in plotdata:
            vals=[x['cm'] for x in r['gate_points']]
            color='#326c98' if arm=='A' else '#ad583b'; style='o' if arm=='A' else '^'
            a.plot(range(12),vals,color=color,alpha=.22,linewidth=1.)
            ix=int(np.argmin(vals)); a.scatter(ix,vals[ix],color=color,marker=style,s=29)
        a.set(title=title,xticks=range(12),xticklabels=[f'{p}-{g}' for p in (1,2,3) for g in (1,2,3,4)],xlabel='机号—门号')
        a.grid(alpha=.18)
    axs[0].set_ylabel('穿面净空（厘米）'); fig.suptitle('逐机逐门净空　蓝圆标固定 A 最紧门，红三角标在线 C 最紧门')
    fig.savefig(out/'02_十二道门的净空.png',dpi=170); plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,3.9),layout='constrained')
    for i,(arm,color) in enumerate(zip('AC',('#326c98','#ad583b'))):
        by=[result['by_speed'].get(str(k),{}) for k in speeds]
        group=[s.get('physical',{}).get(arm,{}) for s in by]
        bars=[x.get('bars',0) for x in group]; complete=[x.get('complete',0) for x in group]
        use=[s.get('average_dpu_us',{}).get(arm,{}).get('mean') for s in by]
        for a,y in zip(axs,(bars,complete,[x/1000 if x is not None else np.nan for x in use])):
            a.bar(np.arange(3)+(i-.5)*.33,y,width=.33,color=color,label=('固定 A' if arm=='A' else '在线 C'))
            a.set_xticks(range(3),labels=[f'{k:g} 倍' for k in speeds])
            a.grid(axis='y',alpha=.18)
    for a,title in zip(axs,('具名物理碰杆（场）','全队无接触完赛（场）','每趟平均 DPU 实耗（毫秒）')):
        a.set_title(title)
    if result['by_speed'].get('1.5',{}).get('physical',{}).get('A',{}).get('bars'):
        axs[2].text(2,.12,'含碰杆后停发',transform=axs[2].get_xaxis_transform(),ha='center',fontsize=9)
    axs[0].legend(); fig.savefig(out/'04_碰杆完赛与板端开销.png',dpi=170); plt.close(fig)
    residual=out/'highspeed_residual.json'
    if residual.exists():
        sets=[r for r in read(residual)['summary'] if r['model'] in (5,9,11) and r['source']=='AirSim actual Q3.5 flight state']
        if not sets:return
        fig,ax=plt.subplots(1,3,figsize=(13.0,4.4),layout='constrained')
        tags=('8_4','8_8','16_4','16_16')
        all_rows=read(residual)['summary']
        groups=[[r for r in all_rows if r['condition']==t and r['source']=='AirSim actual Q3.5 flight state'] for t in tags]
        counts=[(sum(r['valid'] for r in g),sum(r['n'] for r in g)) for g in groups]
        pct=[100*n/d for n,d in counts]
        ax[0].bar(range(4),pct,color='#326c98')
        for i,(n,d) in enumerate(counts):
            ax[0].text(i,pct[i]+2,f'{n}/{d}',ha='center',fontsize=9)
        for j,(m,color) in enumerate(zip((5,9,11),('#326c98','#338777','#ad583b'))):
            q={r['condition']:r for r in sets if r['model']==m}
            for axis,channel in zip(ax[1:],(1,2)):
                values=[q[t]['p95_abs'][channel] if q[t]['p95_abs'] else np.nan for t in tags]
                axis.bar(np.arange(4)+(j-1)*.23,values,width=.22,color=color,label=f'模型 {m}')
        ax[0].set(title='18 档查询的有效比例',ylabel='有效比例（%）',ylim=(0,114))
        ax[1].set(title='滚转速率绝对误差',ylabel='第 95 百分位（弧度/秒）',ylim=(0,None))
        ax[2].set(title='俯仰速率绝对误差',ylim=(0,None))
        for a in ax:
            a.set_xticks(range(4),labels=['路线一\n4 m/s','路线一\n8 m/s','路线二\n4 m/s','路线二\n16 m/s'])
            a.grid(axis='y',alpha=.20)
        ax[2].legend(); fig.suptitle('缓弯 AirSim 状态的真板查询　误差只统计返回有效命令的输入')
        fig.savefig(out/'03_高速缓弯INT8残差.png',dpi=170); plt.close(fig)
    sensitivity=out/'highspeed_sensitivity.json'
    if sensitivity.exists():
        data=read(sensitivity)
        fig,ax=plt.subplots(1,2,figsize=(11,4.5),sharey=True,layout='constrained')
        for a,speed in zip(ax,(8,16)):
            chosen=[r for r in data if r['layout']==f'{speed}_{speed}']
            q=read(out/f'high_{speed}_{speed}_1_80'/'report.json')
            a.axhline(q['min_gate_cm'],ls='--',color='#555555',label='无扰动 MPC')
            for i,r in enumerate(chosen):
                if r['finished']:
                    a.scatter(i,r['min_gate_cm'],color='#326c98')
                else:
                    a.text(i,.06,'未完赛',transform=a.get_xaxis_transform(),ha='center',color='#ad583b')
            a.set_xticks(range(len(chosen)),labels=[f"{r['model']}／{r['scale']:+g}" for r in chosen])
            a.set(title=f'{speed} 米/秒',xlabel='8 米/秒残差来源模型／缩放')
            a.grid(axis='y',alpha=.18)
        ax[0].set_ylabel('完赛时最紧净空（厘米）')
        ax[0].legend(); fig.suptitle('固定周期教师的有符号残差敏感性　16 米/秒为外推情景')
        fig.savefig(out/'05_MPC残差情景敏感性.png',dpi=170); plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path); p.add_argument('--figures',action='store_true'); a=p.parse_args()
    result=analyze(a.out)
    example(a.out,result)
    if a.figures: figures(a.out,result)
