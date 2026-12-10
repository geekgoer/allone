"""Recompute ten-model flight outcomes, per-window budgets, and actual adoption."""
import argparse
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np

from .bend_severity_audit import physical_details
from .capacity_study import union
from .fullroute_plan import reference, write_json
from .large_pool_profile import MODELS
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_contact_audit import adoption, commands, common_cost, measure, paired, statistics
from .turn_score import spatial_score


def p95(v):return float(np.percentile(v,95)) if len(v) else None


def trace(folder):
    config=read(folder/'config.json'); c=config['case']; policy=config['joint18']
    raw=read(folder/'result.json'); timeline=read(folder/'tracks.json')
    origin=raw['server_origin_ns']; duration=c['route_finish_ms']*1000; vehicles=c['vehicles']
    observed={n:r['adopted_ns'] for v in vehicles for n,r in adoption(folder,v).items()}
    requests={r['tag']:r for r in raw['requests']}; by=Counter(); groups={}; part={}
    violations=[]; candidates={}; holds={}
    running=sorted((r['dpu_api_start_ns']//1000,r['dpu_api_end_ns']//1000,r['tag']) for r in requests.values() if 'dpu_api_start_ns' in r)
    starts=[v[0] for v in running]
    blocked=[]
    for i,v in enumerate(vehicles):
        spans=c['bends'][i]; bends=sum(b-a for a,b in spans); seen=[]
        groups[v]=dict(straight_us=0,bend_us=0,straight_s=c['route_finish_ms']/1000-bends,bend_s=bends,
                       windows=[dict(start_s=a,end_s=b,jobs=[]) for a,b in spans])
        for r in sorted((j for j in requests.values() if j['vehicle']==v),key=lambda j:j['release_ms']):
            if r['model'] not in MODELS or r.get('inferred_model',r['model']) not in MODELS:violations.append(r['tag'])
            if 'joint_decision' in r and 'joint_inputs' in r:
                d=r['joint_decision']; x=r['joint_inputs']; costs=policy['costs']
                group=('straight','entry','exit')[d['group']//2]+'/'+('other','outward')[d['group']%2]
                error=policy['phase_mse'][group]
                outputs=[]
                for m in MODELS:
                    for n in (1,2):
                        api=costs[str(m)]['api_us']; service=costs[str(m)]['service_us']+80
                        why=('total_budget' if n*api>x['room_us'] else 'endpoint_window' if service>x['end_service_us'] else
                             'midpoint_window' if n==2 and service>x['mid_service_us'] else
                             'shared_window' if n==2 and 2*service>x['shared_service_us'] else None)
                        score=error[str(m)]/error['8']+(d['growth_mps']*.18/n/.08)**2+policy['price_per_100us']*n*api/100
                        outputs.append(dict(model=m,calls=n,rejected_by=why,score=score,api_cost_us=n*api))
                best=min((j for j in outputs if not j['rejected_by']),
                         key=lambda j:(j['score'],j['api_cost_us'],j['calls'],j['model']),default=dict(calls=0,model=0))
                candidates[str(r['tag'])]=dict(options=outputs,agrees=all(d[k]==best[k] for k in ('model','calls')))
                by[d['status']]+=1
            if 'dpu_start_ns' not in r:continue
            t=max(0.,r['position'][0]/5); bucket=next((w for w in groups[v]['windows'] if w['start_s']<=t<w['end_s']),None)
            if r['release_ms']*1000<duration:
                groups[v]['bend_us' if bucket else 'straight_us']+=r['dpu_run_us']
            adopt=(observed[r['tag']]-origin)/1e6 if r['tag'] in observed else None
            row=dict(vehicle=v,tag=r['tag'],release_ms=r['release_ms'],model=r.get('inferred_model'),period_ms=r['period_ms'],
                     ready_ms=r['ready_ns']/1e6,dpu_ms=r['dpu_start_ns']/1e6,api_us=r['dpu_run_us'],adopt_ms=adopt,
                     status=r['status'],in_bend=bucket is not None)
            if bucket:bucket['jobs'].append(row)
            if adopt is not None:seen.append(adopt)
            part[(v,r['release_ms'])]=row
        holds[v]=max(np.diff(seen),default=0.)
    waits=[]
    for row in part.values():
        t=int(row['ready_ms']*1000);j=bisect_right(starts,t)-1
        if j>=0 and t<running[j][1] and row['tag']!=running[j][2]:
            waits.append(row)
            blocked.append(dict(ready_vehicle=row['vehicle'],ready_tag=row['tag'],active_tag=running[j][2],
                                remaining_api_us=running[j][1]-t))
    windows=[(v,w) for v,g in groups.items() for w in g['windows']]
    windows_with_wait=sum(any(w['start_s']*1000<=r['ready_ms']<w['end_s']*1000 for r in waits) for v,w in windows)
    sim_rate=[(lane[-1]['sim_ns']-lane[0]['sim_ns'])/(lane[-1]['host_ns']-lane[0]['host_ns'])
              for lane in timeline.values() if len(lane)>1]
    def delay(a,b):return p95([(r[b]-r[a])/1e6 for r in requests.values() if a in r and b in r])
    totals={key:sum(g[key] for g in groups.values()) for key in ('straight_us','bend_us','straight_s','bend_s')}
    data=dict(groups=groups,stages=totals,installations=by,rejected_menu_tags=violations,holds_ms=holds,
              busy=union([(a,b) for a,b,tag in running],0,c['duration_ms']*1000)/(c['duration_ms']*1000),
              wait95_ms=delay('ready_ns','dpu_start_ns'),input95_ms=delay('input_begin_ns','input_end_ns'),
              delivery95_ms=delay('command_send_ns','command_rpc_return_ns'),receipt95_ms=delay('command_send_ns','receipt_ns'),
              dispatch95_us=p95([r['dispatch_choice_ns']/1000 for r in requests.values() if 'dispatch_choice_ns' in r]),
              plan95_us=p95([r['joint_decision']['decision_us'] for r in requests.values() if 'joint_decision' in r]),
              realized_models=Counter(j['model'] for j in part.values() if j['adopt_ms'] is not None),
              max_ready=max((r.get('ready_count',0) for r in requests.values()),default=0),
              clock_span_us=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])/1000,
              sim_rate_min=min(sim_rate,default=None),window_fraction=windows_with_wait/max(1,len(windows)),
              blocked_ready=len(waits),blocked_over_step=sum(r['dpu_ms']-r['ready_ms']>=3 for r in waits),
              blocked_requests=blocked,proposal_agreement=dict(n=len(candidates),pass_=sum(v['agrees'] for v in candidates.values())))
    return data,part,requests,candidates


def witness(a,c,case,summary_a,summary_c):
    data,cp,cr,_=c; ap=a[1]
    spans=[(x,y) for g in case['bends'] for x,y in g]
    first=next((r for r in sorted(cr.values(),key=lambda r:r.get('dispatch_ns',float('inf')))
                if r.get('ready_count',0)>1 and any(x<=r['dispatch_ns']/1e9<y for x,y in spans)),None)
    if first:ids=[j['tag'] for j in first['dispatch_snapshot']['jobs']]
    else:
        blocked=next((b for b in data['blocked_requests'] if any(x<=cr[b['ready_tag']]['ready_ns']/1e9<y for x,y in spans)),None)
        if not blocked:return None
        ids=[blocked['active_tag'],blocked['ready_tag']];first=cr[blocked['active_tag']]
    events=[]
    for tag in ids:
        r=cr[tag]; key=(r['vehicle'],r['release_ms']); left=ap.get(key); right=cp.get(key)
        i=case['vehicles'].index(key[0]); pos=r.get('position',[0.])[0]/5
        gate=next((g for g,t in enumerate(case['gate_times'][i],1) if t>=pos),len(case['gate_times'][i]))
        net=[next((q['net_cm'] for q in s.get('gates',[]) if (q['vehicle'],q['gate'])==(key[0],gate)),None)
             for s in (summary_a,summary_c)]
        events.append(dict(key=key,A=left,C=right,adopt_C_minus_A_ms=(right['adopt_ms']-left['adopt_ms']
                    if left and right and None not in (left['adopt_ms'],right['adopt_ms']) else None),next_gate=gate,net_cm=net))
    return dict(dispatch_ns=first['dispatch_ns'],kind='simultaneously_ready' if 'dispatch_snapshot' in first else 'arrived_during_running',
                winner=first['tag'],edf=first['edf_first_tag'],participants=events)


def stage_delta(a,c):
    out={}
    for k in ('straight','bend'):
        cost=f'{k}_us'; time=f'{k}_s'
        out[k]=dict(A_us=a[cost],C_us=c[cost],delta_us=c[cost]-a[cost],
                    delta_us_per_aircraft_s=c[cost]/c[time]-a[cost]/a[time] if min(a[time],c[time])>0 else None)
    return out


def single_report(out):
    rows={}
    for f in sorted(out.glob('single_*/result.json')):
        d=f.parent;cfg=read(d/'config.json'); c=cfg['case']; raw=read(f); t=read(d/'tracks.json')['Drone1']
        s=read(d/'measurement.json'); info,_,_,_=trace(d)
        score=spatial_score(t,raw['server_origin_ns'],c['layouts'][0],6.,17.)
        geom=physical_details(d,c,dict(s,first=None)); stamps={}
        for i,gate_time in enumerate(c['gate_times'][0],1):
            x=reference(c['layouts'][0],gate_time)[0]
            gate=next((r['host_ns']-raw['server_origin_ns'] for r in t if r['host_ns']>=raw['server_origin_ns'] and r['position'][0]>=x),None)
            stamps[i]=commands(d,'Drone1',raw['server_origin_ns'],max(0,gate-400e6),gate) if gate else []
        rows[d.name]=dict(straight_cm=score.get('equivalent_cm'),bend_cm=s['bend_cm'],min_cm=s['min_cm'],
                          straight_gate_cm=next((g['cm'] for g in s['gate_points'] if g['gate']==1),None),
                          adopted=s['on_time'],planned=s['planned'],contact=s['contact'],timing=s['timing'],
                          stages=info['stages'],dpu_us=s['dpu_us'],per_gate=geom['gates'],adopted_before_reference_station=stamps)
    write_json(out/'single_stage_audit.json',rows)


def pilot_report(out):
    rows={}
    for d in sorted(out.glob('pilot_*')):
        if not (d/'result.json').exists():continue
        flight,by_release,requests,_=trace(d); summary=read(d/'measurement.json')
        rows[d.name]=dict(summary=summary,execution=flight)
        if d.name=='pilot_3_C':
            source=next((r for r in requests.values() if (a:=r.get('joint_decision',{})).get('status')=='installed'
                         and a['calls']==2 and a['group'] in (3,5)),None)
            if source:
                decision=source['joint_decision']; tags={decision[k] for k in ('state_tag','mid_tag','end_tag')}
                selected=[r for r in by_release.values() if r['tag'] in tags]
                start=source['release_ms']; stop=start+180
                rows[d.name]['first_outward_bend_insert']=dict(decision=decision,selected=selected,
                    window=[r for r in by_release.values() if start<=r['release_ms']<=stop])
    if rows:write_json(out/'pilot_audit.json',rows)


def audit(out):
    single_report(out)
    pilot_report(out)
    final=out/'formal_freeze.json'
    if not final.exists():return
    freeze=read(final)
    pinned={'profile':out/'profile/profile.json','replay_sha256':out/'device/device_summary.json',
            'selection_sha256':out/'static_selection.json','board_sha256':out/'runtime/arm_resources/ps_central_admission'}
    if any(freeze[h]!=digest(path) for h,path in pinned.items()):raise RuntimeError('inputs changed after formal freeze')
    costs=read(out/'profile/profile.json')['costs']; pairs={}; runs={}; paths={}
    for row in freeze['rows']:
        c=row['scene']; name=row['id']; p=out/name
        plan=dict(row,route=name,speed='5.0',initial_offsets=c['initial_offsets'],wind={'direction':0},budget_us=c['route_finish_ms']*700)
        bridge=dict(routes={name:{'5.0':{'case':c}}},costs=costs)
        s=measure(p,plan,bridge); runs[name]=s
        if s.get('branches'):
            s.update(physical_details(p,c,s)); paths[name]=trace(p)
            data,_,_,candidate_checks=paths[name]
            s['execution']=data
            if candidate_checks:write_json(out/(name+'_candidate_checks.json'),candidate_checks)
        q=pairs.setdefault((row['n'],row['block']),dict(case=c));q[row['arm']]=name
    results=[]
    for (n,b),q in pairs.items():
        a,c=(runs[q[k]] for k in 'AC'); comparable=paired(a.get('initial',{}),c.get('initial',{}),n)
        clean=a['finished'] and c['finished']; ok=clean and comparable['pass_'] and None not in (a['bend_cm'],c['bend_cm'])
        label=('both_finish' if clean else 'A_only_bar_C_finish' if a['contact'] and c['finished'] else
               'C_only_bar_A_finish' if c['contact'] and a['finished'] else 'both_bar' if a['contact'] and c['contact'] else
               'unknown' if None in (a['contact'],c['contact']) else 'other')
        xs=[r['farthest_x_m'] for s in (a,c) for r in s.get('branches',{}).values()]
        x=min(xs) if len(xs)==2*n and None not in xs else None
        matched=q['A'] in paths and q['C'] in paths
        sample=witness(paths[q['A']],paths[q['C']],q['case'],a,c) if matched else None
        results.append(dict(n=n,block=b,A=q['A'],C=q['C'],label=label,initial=comparable,
                            net_cm=c['min_cm']-a['min_cm'] if ok else None,bend_cm=a['bend_cm']-c['bend_cm'] if ok else None,
                            extra_us=c['dpu_us']-a['dpu_us'] if clean else None,common_x_m=x,
                            common_cost_us=[common_cost(out,r,x) for r in (a,c)],first_bend_ready_group=sample,
                            stage_dpu_delta=stage_delta(a['execution']['stages'],c['execution']['stages']) if clean and matched else None))
    aggregates={}
    for n in sorted({r['n'] for r in results}):
        q=[r for r in results if r['n']==n]
        summary={k:statistics([r[k] for r in q if r[k] is not None]) for k in ('net_cm','bend_cm','extra_us')}
        aggregates[n]=dict(**summary,endpoint=Counter(r['label'] for r in q))
    data=dict(pairs=results,runs=runs,aggregates=aggregates)
    write_json(out/'closed_loop_audit.json',data)
    return data


def figures(out,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42})
    def save(fig,name):
        for ext in ('png','pdf'):fig.savefig(out/f'{name}.{ext}',dpi=180)
        plt.close(fig)

    replay=out/'device/device_summary.json'
    dev=read(out/'single_stage_audit.json')
    if dev:
        keys=[(8,180),(18,180),(7,180),(18,90)]
        fig,axes=plt.subplots(1,3,layout='constrained',figsize=(11,3.4))
        for ax,k,scale,label in zip(axes,('straight_cm','bend_cm','dpu_us'),(1,1,.001),
                                   ('直段等效横偏（cm）','整弯等效横偏（cm）','全程 DPU 实耗（ms）')):
            for i,direction in enumerate(('原向','镜像'),1):
                y=[dev.get(f'single_{i}_{m}_{t}',{}).get(k) for m,t in keys]
                keep=[(j,v*scale) for j,v in enumerate(y) if v is not None]
                if keep:
                    x,y=zip(*keep);ax.scatter([j+(-.08 if i==1 else .08) for j in x],y,marker='o' if i==1 else 's',
                                             c='#246B91' if i==1 else '#AC4B30',label=direction)
            ax.set(xlabel='模型／周期',ylabel=label,xticks=range(len(keys)),
                   xticklabels=[f'{m}／{t} ms' for m,t in keys],ylim=(0,None));ax.grid(alpha=.22)
        axes[-1].legend();fig.suptitle('单机开发 · 四种配置各飞原向和镜像一次')
        save(fig,'00_单机阶段配置与DPU')
    if replay.exists():
        rows=read(replay); normal=sorted((r for r in rows.values() if r['kind']=='normal'),key=lambda r:r['n'])
        fig,axes=plt.subplots(1,3,layout='constrained',figsize=(11,3.4))
        for ax,axis,mul,label in zip(axes,('busy','wait95_us','window_fraction'),(100,.001,100),
                                    ('DPU 调用区间占比（%）','就绪到开算 P95（ms）','有运行中阻塞的弯窗（%）')):
            ax.plot([r['n'] for r in normal],[r[axis]*mul for r in normal],'o-',c='#246B91',label='错峰回放')
            aligned=[r for r in rows.values() if r['kind']=='aligned']
            if aligned:ax.scatter([r['n'] for r in aligned],[r[axis]*mul for r in aligned],marker='s',color='#AC4B30',label='同步发布')
            ax.set(xlabel='回放控制路数',ylabel=label,xticks=[r['n'] for r in normal],ylim=(0,None));ax.grid(alpha=.22)
        axes[-1].legend(loc='lower right');fig.suptitle('真板设备回放 · 三条真实控制轨迹按相位复用')
        save(fig,'01_真板DPU负载和等待')
    if not data:return
    fig,axes=plt.subplots(1,3,layout='constrained',figsize=(11,3.6)); pairs=data['pairs']
    fleet=sorted({x['n'] for x in pairs})
    for ax,key,unit,label in zip(axes,('net_cm','bend_cm','extra_us'),(1,1,.001),
                                ('最紧净空 C−A（cm）','整弯横偏 A−C（cm）','DPU 实耗 C−A（ms）')):
        for j,n in enumerate(fleet):
            for p in [p for p in pairs if p['n']==n]:
                x=j+(p['block']-3.5)*.075;y=p[key]
                if y is None:ax.scatter(x,.04,marker='x',c='#666666',transform=ax.get_xaxis_transform())
                else:ax.scatter(x,y*unit,marker='o' if p['block']%2 else 's',c='#246B91' if j==0 else '#AC4B30')
        ax.set(xlabel='闭环飞机数',ylabel=label,xticks=range(len(fleet)),xticklabels=[str(n) for n in fleet],xlim=(-.5,len(fleet)-.5))
        ax.axhline(0,lw=.8,color='#45515F',ls='--');ax.grid(alpha=.22)
    fig.suptitle('真实 DPU 联仿的 A/C 配对差值 · 轴底灰叉为缺少可比结果')
    save(fig,'02_闭环同负载配对')

    examples=[x for x in pairs if x['first_bend_ready_group']]
    if not examples:return
    largest=max(x['n'] for x in examples); p=next(x for x in examples if x['n']==largest)
    e=p['first_bend_ready_group']; parts=e['participants']
    anchor=min(r['ready_ms'] for j in parts for r in (j['A'],j['C']) if r)
    fig,ax=plt.subplots(figsize=(9,1.8+.65*len(parts)),layout='constrained')
    for i,part in enumerate(parts):
        for j,k in enumerate('AC'):
            row=part[k];y=2*i+j*.76;color='#246B91' if k=='A' else '#AC4B30'
            if not row:continue
            ready,start,used=row['ready_ms']-anchor,row['dpu_ms']-anchor,row['api_us']/1000
            ax.hlines(y,ready,start,color=color,linestyle=':');ax.barh(y,used,left=start,height=.38,color=color,alpha=.8)
            if row['adopt_ms'] is not None:ax.scatter(row['adopt_ms']-anchor,y,marker='D',c=color,s=28)
    ax.set(yticks=[2*i+j*.76 for i in range(len(parts)) for j in (0,1)],
           yticklabels=[f"{p['key'][0]} · {k}" for p in parts for k in 'AC'],xlabel='距离图中最早就绪（ms）')
    note='首个弯窗同时就绪' if e['kind']=='simultaneously_ready' else '弯窗就绪时已有推理运行'
    ax.grid(axis='x',alpha=.25);ax.set_title(f"{largest} 机第 {p['block']} 对 · {note}\n点线为等待，实块为 DPU，菱形为采用")
    save(fig,'03_同窗口的DPU与实际采用')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('out',type=Path)
    parser.add_argument('--figures',action='store_true');a=parser.parse_args()
    data=audit(a.out)
    if a.figures:figures(a.out,data)
