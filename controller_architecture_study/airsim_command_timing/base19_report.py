"""Verify and present the model-19 release, timing, and flight contrasts."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
import numpy as np

from .base19_history import state
from .base19_segment import OLD, risk
from .fullroute_plan import reference, write_json
from .gate_risk_audit import emit
from .recovery_slack_audit import compare_runs
from .run_fullroute import read
from .seven_segment.figures import save
from .seven_segment.study import select_cuts


def segment_qualification(out):
    stage=out/'segment_design/development'
    if not (stage/'segment_audit.json').exists():
        return
    plan=read(stage/'gate3_freeze.json')
    passed=defaultdict(set)
    all_protected=True
    for root in ('development','development2'):
        source=out/'segment_design'/root/'segment_audit.json'
        if not source.exists():
            continue
        for r in read(source)['rows']:
            if r['arm'] not in ('split','yield'):
                continue
            all_protected&=(r['attempt']=='complete' and r.get('planned',0)>0 and
                            r.get('on_time')==r.get('planned') and not r.get('issues'))
            for w in r['windows']:
                if w['first_gate']=='qualified_mechanism_yield':
                    passed[f"{r['long_model']}:{w['cut']}"].add(f"{root}/{r['block']}/"+str(w['short']))
    windows={k:sorted(v) for k,v in passed.items()}
    write_json(out/'segment_design/qualification.json',dict(cuts=plan['qualified_cuts'],
        protected_window_ids=windows,qualified=all_protected and any(len(v)>=3 for v in windows.values()),
        correctness_and_timing_passed=all_protected))


def action_quality(out):
    stage=out/'quality'
    plan=stage/'gate3_freeze.json'
    if not plan.exists():
        return
    rows=[]
    for r in read(plan)['rows']:
        folder=stage/r['id']
        record=folder/'measurement.json'
        if not record.exists():
            rows.append(dict(run=r['id'],block=r['block'],arm=r['arm'],target=r['target'],available=False))
            continue
        score=read(record)
        target=r['target']
        points={(v['vehicle'],v['gate']):v['cm'] for v in score.get('gate_points',[])}
        turns=[t['equivalent_cm'] for t in score.get('turns',[])
               if t['vehicle']==target and 'equivalent_cm' in t]
        commands=read(folder/'result.json')['requests'] if (folder/'result.json').exists() else []
        a,b=r['comparison_window_ms']
        local=[j for j in commands if j['vehicle']==target and a<=j['release_ms']<b and j['status']=='adopted']
        anchor=next((j for j in local if j['release_ms']==a and 'position' in j and 'velocity' in j),None)
        c=r['case']
        plane=c['vehicles'].index(target)
        layout=c['layouts'][plane]
        h,e,v=state(anchor,{target:(layout,c['gate_times'][plane][2],reference(layout,0.)[0],
                                    reference(layout,0.,1)[0])}) if anchor else (None,None,None)
        rows.append(dict(run=r['id'],block=r['block'],arm=r['arm'],target=target,
            available=True,timing=score['timing'],finished=score['finished'],contact=score['contact'],
            target_gate3_cm=points.get((target,3)),target_gate4_cm=points.get((target,4)),
            target_bend_cm=mean(turns) if turns else None,window_api_us=sum(j['dpu_run_us'] for j in local),
            flight_api_us=score.get('dpu_us'),adopted=len(local),models=[j['inferred_model'] for j in local],
            before_action_error_m=e,before_action_slope_mps=v,before_action_gate_lead_s=h))
    analysis=out/'analysis/quality'
    analysis.mkdir(parents=True,exist_ok=True)
    emit(analysis/'target_action_cost.csv',rows)
    pairs=[]
    for block in sorted({r['block'] for r in rows}):
        arms={r['arm']:r for r in rows if r['block']==block}
        for a,b in (('one19','two19'),('one19','one22'),('one22','two19'),('two19','mix20or22')):
            x,y=arms[a],arms[b]
            comparable=all(r.get('available') and r.get('finished') and r.get('timing') and not r['contact'] for r in (x,y))
            delta=lambda k:y[k]-x[k] if comparable and x[k] is not None and y[k] is not None else None
            pairs.append(dict(block=block,target=x['target'],ref=a,arm=b,comparable=comparable,
                gate3_cm_delta=delta('target_gate3_cm'),gate4_cm_delta=delta('target_gate4_cm'),
                bend_cm_delta=delta('target_bend_cm'),window_api_us_delta=delta('window_api_us')))
    emit(analysis/'target_action_pairs.csv',pairs)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),sharex=True)
    labels={'one19':'一次19','one22':'一次22','two19':'两次19','mix20or22':'19加20或22'}
    for arm,label in labels.items():
        selected=[r for r in rows if r['arm']==arm and r.get('finished') and r.get('timing')]
        for ax,key in zip(axes,('target_gate3_cm','target_gate4_cm')):
            points=[r for r in selected if r[key] is not None]
            ax.scatter([r['window_api_us']/1000 for r in points],[r[key] for r in points],label=label)
            ax.set_xlabel('单个基础间隔的实耗 / ms')
    axes[0].set_ylabel('目标机第三门净空 / cm')
    axes[1].set_ylabel('目标机第四门净空 / cm')
    axes[0].legend(frameon=False,ncol=2)
    fig.tight_layout()
    save(fig,out/'figures','06_一次精算与两次快算')


def shadow_windows(out):
    plan=out/'formal/gate3_freeze.json'
    if not plan.exists():
        return
    cuts={r['model']:r for r in select_cuts(OLD)}
    output=[]
    pressure=[]
    flights=0
    models=Counter()
    for r in read(plan)['rows']:
        if r['arm']!='C':
            continue
        flight=out/'formal'/r['id']
        if not (flight/'result.json').exists():
            continue
        flights+=1
        jobs=read(flight/'result.json')['requests']
        models.update(j['inferred_model'] for j in jobs if 'inferred_model' in j)
        services=read(flight/'config.json')['joint18']['costs']
        for width in (45,100):
            def peak(releases):
                releases.sort()
                return max((bisect_left(releases,t+width)-i,t)
                           for i,t in enumerate(releases)) if releases else (0,None)
            planned=peak([j['release_ms'] for j in r['jobs'] if not j['optional']])
            used=peak([j['release_ms'] for j in jobs if j['status'] not in
                       ('unused_opportunity','recovery_transferred','recovery_withdrawn')])
            missed=[j for j in jobs if j['status'] not in
                    ('adopted','unused_opportunity','recovery_transferred','recovery_withdrawn')]
            pressure.append(dict(run=r['id'],window_ms=width,planned_peak=planned[0],
                planned_peak_start_ms=planned[1],actual_peak=used[0],actual_peak_start_ms=used[1],
                first_missed_tag=missed[0]['tag'] if missed else None,
                first_missed_release_ms=missed[0]['release_ms'] if missed else None))
        for long in jobs:
            q=long.get('segment_probe')
            if not q or long.get('inferred_model') not in cuts:
                continue
            short=jobs[q['peer']-1]
            if short.get('inferred_model')!=19:
                continue
            cut=cuts[long['inferred_model']]
            start=long.get('dpu_api_start_ns')
            visible=short.get('visible_ns')
            if start is None or visible is None:
                continue
            s=risk(r['case'],short)
            if s is None:
                continue
            duration=services['19']['service_us']+80
            estimated_edge=start+1000*cut['front_us']
            s_done=estimated_edge+(duration+350)*1000
            l_done=s_done+cut['resumed_us']*1000
            gain=s['weight']*cut['tail_us']-q['long_weight']*(duration+cut['resumed_us']-cut['tail_us'])
            output.append(dict(run=r['id'],long=long['tag'],short=short['tag'],
                long_model=long['inferred_model'],cut=cut['cut'],ready_count_one=q['one_ready'],
                old_prediction=q['prediction'],already_ready=q['already_ready'],
                after_start_in_modeled_front=start<visible<=estimated_edge,
                short_at_gate=s['inside'],short_outward=s['outward'],
                long_weight=q['long_weight'],short_weight=s['weight'],gain_us=gain,
                both_device_cutoffs_fit=(s_done+6_000_000<short['cutoff_ns'] and l_done+6_000_000<long['cutoff_ns']),
                scope='posthoc_shadow_no_suffix_or_actuation_claim'))
    dest=out/'analysis/formal'
    dest.mkdir(parents=True,exist_ok=True)
    emit(dest/'segment_shadow.csv',output,fields=(
        'run','long','short','long_model','cut','ready_count_one','old_prediction','already_ready',
        'after_start_in_modeled_front','short_at_gate','short_outward','long_weight','short_weight',
        'gain_us','both_device_cutoffs_fit','scope'))
    write_json(dest/'segment_shadow_summary.json',dict(
        flights_with_raw=flights,models=dict(sorted(models.items())),
        split_eligible_main_models=sorted(cuts),shadow_rows=len(output)))
    emit(dest/'online_release_pressure.csv',pressure)


def development_pressure(out,folder):
    rows=[]
    series={}
    for stage in ('development','guarded','calibrate'):
        plans=out/stage/'gate3_freeze.json'
        if not plans.exists():
            continue
        for trial in read(plans)['rows']:
            flight=out/stage/trial['id']
            active=sorted(j['release_ms'] for j in trial['jobs'] if not j['optional'])
            peak=lambda span:max(bisect_left(active,t+span)-i for i,t in enumerate(active))
            used={}
            missed=None
            if (flight/'result.json').exists():
                jobs=read(flight/'result.json')['requests']
                missed=next((j for j in jobs if j['status'] not in
                             ('adopted','unused_opportunity','recovery_withdrawn','recovery_transferred')),None)
                if trial['block']==1 and trial['arm'] in ('A19','C130','C150') and stage!='calibrate':
                    bins=range(7750,9750,100)
                    planned=[bisect_left(active,t+100)-bisect_left(active,t) for t in bins]
                    backlog=[[(j['dpu_start_ns']-j['visible_ns'])/1e6 for j in jobs
                              if t<=j['release_ms']<t+100 and 'dpu_start_ns' in j and 'visible_ns' in j]
                             for t in bins]
                    series[stage,trial['arm']]=(list(bins),planned,
                                               [float(np.median(q)) if q else np.nan for q in backlog])
                used=read(flight/'measurement.json') if (flight/'measurement.json').exists() else {}
            rows.append(dict(stage=stage,run=trial['id'],arm=trial['arm'],planned=len(active),
                peak_45ms=peak(45),peak_100ms=peak(100),timing=used.get('timing'),
                actual_on_time=used.get('on_time'),actual_dpu_us=used.get('dpu_us'),
                first_failed_tag=missed['tag'] if missed else None,
                first_failed_plane=missed['vehicle'] if missed else None,
                first_failed_release_ms=missed['release_ms'] if missed else None,
                first_failed_status=missed['status'] if missed else None))
    if not rows:
        return
    emit(out/'analysis/development_release_pressure.csv',rows)
    if not series:
        return
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True)
    labels={'development':'原排表','guarded':'压低短窗密度'}
    for (stage,arm),(bins,planned,wait) in series.items():
        xs=[t/1000 for t in bins]
        axes[0].step(xs,planned,where='post',label=f'{labels[stage]} {arm}')
        axes[1].plot(xs,wait,marker='.',linewidth=1.)
    axes[0].set_ylabel('每 100 ms 预排发布数')
    axes[1].set_ylabel('可见至开算中位数 / ms')
    axes[1].set_xlabel('从起飞起算 / s')
    axes[0].legend(frameon=False,ncol=2,fontsize=8)
    fig.tight_layout()
    save(fig,folder,'07_门前任务密度与排队')


def flight_figures(out,folder):
    p=out/'recompute/formal/time_joint_audit.json'
    if not p.exists():
        return
    data=read(p)
    formal=out/'formal'
    registered=read(formal/'gate3_freeze.json')['rows']
    records={r['id']:r for r in data['runs']}
    table=[]
    for arm in dict.fromkeys(r['arm'] for r in registered):
        planned=[r for r in registered if r['arm']==arm]
        runs=[records[r['id']] for r in planned]
        scores=[read(formal/r['id']/'measurement.json') for r in planned
                if (formal/r['id']/'measurement.json').exists()]
        useful=[r for r in runs if r['finished'] and not r['contact'] and not r.get('unknown')]
        cost=[r['dpu_us'] for r in useful if r['dpu_us'] is not None]
        bends=[r['bend_cm'] for r in useful if r['bend_cm'] is not None]
        table.append(dict(arm=arm,first_runs=len(planned),
            with_start=sum((formal/r['id']/'start_clock.json').is_file() for r in planned),
            completed_without_contact=len(useful),missing_raw=sum(r.get('unknown',False) for r in runs),
            timed=sum(bool(r['timing']) for r in runs),
            runs_with_bar_contact=sum(bool(r.get('bar_events')) for r in scores),
            bar_events=sum(len(r.get('bar_events',[])) for r in scores),
            preflight_offered=sum(r['offered'] or 0 for r in runs),
            command_due=sum(m.get('planned') or 0 for m in scores),
            adopted=sum(r['on_time'] or 0 for r in runs),
            basis_due=sum(r['mandatory'] or 0 for r in runs),
            basis_missing=sum((r['mandatory'] or 0)-(r['mandatory_on_time'] or 0) for r in runs),
            over_cap=sum((m.get('dpu_us') or 0)>(m.get('budget_us') or float('inf')) for m in scores),
            fully_scored_flights=len(bends),
            scoring_bends=sum(sum('equivalent_cm' in x for x in m.get('turns',[])) for m in scores),
            completed_mean_cm=mean(values) if (values:=[r['min_cm'] for r in useful if r['min_cm'] is not None]) else None,
            completed_mean_bend_cm=mean(bends) if bends else None,
            completed_mean_dpu_us=mean(cost) if cost else None,
            completed_median_dpu_us=median(cost) if cost else None))
    emit(out/'analysis/formal/arm_outcomes.csv',table)
    points={}
    for r in registered:
        score=formal/r['id']/'measurement.json'
        points[r['block'],r['condition'],r['arm']]={
            (g['vehicle'],g['gate']):g['cm'] for g in read(score).get('gate_points',[])
        } if score.exists() else {}
    gate_pairs=[]
    for r in data['pairs']:
        if r['arm']!='C' or r['reference'] not in ('A19','A20','A16','U'):
            continue
        key=(r['block'],r['condition'])
        ref=points[(*key,r['reference'])]
        online=points[(*key,'C')]
        for g in (3,4):
            paired={v:online[v,g]-ref[v,g] for v,gg in ref if gg==g and (v,g) in online} if r['comparable'] else {}
            minimum=min(paired,key=paired.get) if paired else None
            gate_pairs.append(dict(layout=key[0],weather=key[1],reference=r['reference'],
                gate=g,shared_aircraft=len(paired),mean_change_cm=mean(paired.values()) if paired else None,
                worst_aircraft=minimum,worst_change_cm=paired.get(minimum),
                harmed=sum(c<0 for c in paired.values()),improved=sum(c>0 for c in paired.values()),
                worst_gate_ref_cm=min(ref[v,g] for v in paired) if paired else None,
                worst_gate_online_cm=min(online[v,g] for v in paired) if paired else None))
    emit(out/'analysis/formal/gate3_gate4_pairs.csv',gate_pairs)
    labels={'A19':'固定19','A20':'固定20','A16':'固定16','U':'固定高频上限',
            'T':'只加频','TC':'加频和换模','TCS':'整网风险派发','C':'在线联合'}
    rows=[r for r in data['runs'] if r.get('finished') and r.get('timing') and r['arm'] in labels]
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True)
    for arm,label in labels.items():
        pts=[r for r in rows if r['arm']==arm]
        for k,ax in zip(('min_cm','bend_cm'),axes):
            points=[r for r in pts if r[k] is not None]
            if points:ax.scatter([r['dpu_us']/1e6 for r in points],[r[k] for r in points],alpha=.7,
                                 label=label if k=='min_cm' else None)
            ax.set_xlabel('整趟 DPU API 时间 / s')
    axes[0].set_ylabel('全队最紧净空 / cm')
    axes[1].set_ylabel('整弯横偏 / cm')
    axes[0].legend(frameon=False,ncol=2,fontsize=8)
    fig.suptitle('无接触完赛且命令全部按时的首跑')
    fig.tight_layout()
    save(fig,folder,'01_固定各档与在线的真实实耗')

    fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True,sharey='row')
    for col,arm in enumerate(('A19','A20','A16')):
        ps=[r for r in data['pairs'] if r['reference']==arm and r['arm']=='C']
        for weather,label,marker in (('calm','无风','s'),('wind+','正向风','^'),('wind-','反向风','v')):
            group=[r for r in ps if r['condition']==weather and r['comparable']]
            for ax,k in zip(axes[:,col],('cm_gain','bend_improvement_cm')):
                valid=[r for r in group if r[k] is not None]
                ax.plot([r['block'] for r in valid],[r[k] for r in valid],marker=marker,label=label)
                ax.axhline(0,color='.4',linewidth=.65)
        axes[0,col].set_title(labels[arm]+'与在线联合')
        axes[1,col].set_xlabel('留出布局')
    axes[0,0].set_ylabel('在线净空增加 / cm')
    axes[1,0].set_ylabel('在线横偏减少 / cm')
    axes[0,0].legend(frameon=False)
    fig.tight_layout()
    save(fig,folder,'02_各风向与布局的飞行差')

    switch=data.get('decisions_by_arm',{}).get('C',{})
    if switch:
        fig,ax=plt.subplots(figsize=(7.5,3.8))
        labels=('决策机会', '状态有效', '有效状态中横偏至少8厘米', '实际安装', '按时采用')
        values=[switch[k] for k in ('decisions','valid_receivers','visible_error_exceed_8cm')]
        values.extend((sum(switch['installed'].values()),switch['installations_adopted']))
        ax.barh(labels[::-1],values[::-1],color='#176b84')
        for i,n in enumerate(values[::-1]):ax.text(n,i,f'  {n:,}',va='center')
        ax.set_xlim(0,max(1,max(values))*1.14)
        ax.set_xlabel('决策次数')
        ax.set_title('第三门前的现场判断与实际采用')
        save(fig,folder,'03_第三门触发与采用')


def equal_cost_pairs(out):
    source=out/'recompute/equal/audit.json'
    if not source.exists():
        return
    trial_root=out/'equal'
    plans=read(trial_root/'gate3_freeze.json')['rows']
    original={r['id']:r for r in read(out/'recompute/formal/audit.json')['runs']}
    supplement={r['id']:r for r in read(source)['runs']}
    comparisons=[]
    for r in plans:
        a,b=supplement[r['id']],original[r['compared_with']]
        da,db=trial_root/a['id'],out/'formal'/b['id']
        score=lambda folder:read(folder/'measurement.json') if (folder/'measurement.json').exists() else {}
        pair=dict(zip((a['arm'],b['arm']),((da,a,score(da)),(db,b,score(db)))))
        result,_=compare_runs({('equal',r['block'],r['condition']):pair},((a['arm'],b['arm']),),True)
        comparisons.extend(dict(q,first_run=a['id'],paired_formal=b['id'],supplement_to=r['supplement_to'])
                           for q in result)
    emit(out/'analysis/equal/against_original_online.csv',comparisons)


def segment_figures(out,folder):
    p=out/'segment_design/formal/segment_audit.json'
    if not p.exists():
        return
    report=read(p)
    windows=[(r,w) for r in report['rows'] if r['arm']=='yield' for w in r['windows']
             if w.get('long_event',{}).get('adopted_relative_ns') is not None
             and w.get('short_event',{}).get('adopted_relative_ns') is not None]
    if windows:
        r,w=max(windows,key=lambda x:(x[1].get('actual_yield',False),x[1].get('risk_higher',False),
                                    x[1].get('check',{}).get('benefit_us',-10000)))
        fig,ax=plt.subplots(figsize=(10,3.8))
        base=w['long_event']['release_ns']
        prefix=w.get('parts',[])
        if prefix:
            a,b=((prefix[0][key]-base)/1e6 for key in ('api_start_ns','api_end_ns'))
            ax.axvspan(a,b,color='#176b84',alpha=.10,zorder=0)
        for i,role in enumerate(('long','short')):
            q=w[role+'_event']
            parts=prefix if role=='long' and prefix else [
                dict(api_start_ns=q['dpu_api_start_ns'],api_end_ns=q['dpu_api_end_ns'])]
            names=('前段','尾段') if len(parts)>1 else ('整网',)
            for k,name in zip(parts,names):
                a,b=((k[x]-base)/1e6 for x in ('api_start_ns','api_end_ns'))
                ax.barh(i,b-a,left=a,height=.34,color=('#176b84','#bc613e')[i])
                ax.text((a+b)/2,i,name,ha='center',va='center',color='white',fontsize=9)
            for key,mark,label,dy in (('visible_ns','o','输入可见',0),('received_relative_ns','v','机侧接收',0),
                                      ('taken_relative_ns','+','飞控取件',-.085),('adopted_relative_ns','D','飞控采用',.085)):
                if q.get(key) is not None:
                    ax.scatter((q[key]-base)/1e6,i+dy,c='#333333',marker=mark,
                               label=label if i==0 else None,zorder=3)
        ax.set_yticks([0,1],[f"长任务 · 模型 {w['long_event']['inferred_model']}",
                             f"短任务 · 模型 {w['short_event']['inferred_model']}"])
        ax.set_xlabel('相对长任务发布 / ms')
        ax.set_title('实际段间让行' if w.get('actual_yield') else '最接近让行的实测窗口')
        ax.set_ylim(-.6,1.6)
        ax.legend(ncol=4,frameon=False,loc='upper center')
        save(fig,folder,'04_长短任务到飞控采用')
    rows=report['arms']
    labels={'whole':'整网立即','wait':'整网等待','split':'连续两段','yield':'允许让行'}
    fig,axes=plt.subplots(1,2,figsize=(9,3.7))
    for ax,metric in zip(axes,('dpu_us','executed_wait_us')):
        vals=[rows[arm].get(metric) for arm in labels]
        ax.bar(list(labels.values()),[v['median']/1000 if v else np.nan for v in vals],color='#176b84')
        ax.set_ylabel('每趟 DPU 用时中位 / ms' if metric=='dpu_us' else '实际等待中位 / ms')
    fig.tight_layout()
    save(fig,folder,'05_连续分段代价与整网等待')


def main(out):
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'pdf.fonttype':42})
    folder=out/'figures'
    folder.mkdir(exist_ok=True)
    segment_qualification(out)
    action_quality(out)
    development_pressure(out,folder)
    shadow_windows(out)
    flight_figures(out,folder)
    equal_cost_pairs(out)
    segment_figures(out,folder)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
