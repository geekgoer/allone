"""Audit equal-cost flights and count commands adopted within 360 ms before each gate."""
import argparse
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import mean

import numpy as np

from .bend_severity_audit import physical_details
from .fullroute_plan import gates, write_json
from .gate_guard_audit import rotation
from .large_pool_audit import p95
from .large_pool_equal_cost import check_hashes
from .run_fullroute import read
from .speed_contact_audit import measure, paired, statistics


def window_at_gate(gate,lane,commands,origin,window_ms):
    normal=rotation(gate.orientation)[:,0]
    pos=np.array([r['position'] for r in lane])
    x=(pos-gate.center)@normal if len(pos) else np.array([])
    candidates=np.flatnonzero((x[:-1]<=0)&(x[1:]>0))
    if not len(candidates):return dict(crossing_ms=None,adopted=None)
    i=int(candidates[0]);left=lane[i]['host_ns'];right=lane[i+1]['host_ns']
    if right-left>250e6:return dict(crossing_ms=None,adopted=None)
    stamp=left+round((right-left)*(-x[i])/(x[i+1]-x[i]));lo=stamp-window_ms*1e6
    # Use the flight's own gate-crossing time and original local adoption journal.
    used=[r for r in commands if lo<=origin+r['adopt_ms']*1e6<stamp]
    t=(stamp-origin)/1e6
    return dict(crossing_ms=t,adopted=len(used),commands=used,
                intervals_ms=[b['adopt_ms']-a['adopt_ms'] for a,b in pairwise(used)],
                last_age_ms=t-used[-1]['adopt_ms'] if used else None)


def observed(folder,case,outcome,window_ms,matched=None):
    raw=read(folder/'result.json'); tracks=read(folder/'tracks.json')
    audit=read(folder/'adoption_audit.json') if matched is None else None
    start=raw['server_origin_ns']; requests=raw['requests']; by_tag={r['tag']:r for r in requests}
    hit=outcome.get('first'); stop=hit['sim_ns'] if hit else float('inf')
    by_vehicle={}; stages={k:dict(dpu_us=0,adopted=0,nominal_aircraft_s=0.) for k in ('straight','bend','tail')}
    missing=0
    for i,v in enumerate(case['vehicles']):
        events=(matched.get(v,{}) if matched is not None else
            {r['id']:r for r in audit.get(v,{}).get('events',[]) if r.get('accepted') and r.get('adopted_ns')})
        if any(by_tag[tag]['vehicle']!=v for tag in events):raise ValueError('command assigned to wrong vehicle')
        lane=[r for r in tracks.get(v,[]) if r['host_ns']>=start and r['sim_ns']<stop]
        selected=[]; spans=case['bends'][i]
        bend_s=sum(b-a for a,b in spans)
        stages['bend']['nominal_aircraft_s']+=bend_s
        stages['straight']['nominal_aircraft_s']+=case['route_finish_ms']/1000-bend_s
        stages['tail']['nominal_aircraft_s']+=(case['duration_ms']-case['route_finish_ms'])/1000
        for r in (r for r in requests if r['vehicle']==v and 'dpu_run_us' in r):
            # Use sampled position for longitudinal phase, and release time for the tail.
            t=max(0.,r['position'][0]/5.)
            phase=('tail' if r['release_ms']>=case['route_finish_ms'] else
                   'bend' if any(a<=t<b for a,b in spans) else 'straight')
            stages[phase]['dpu_us']+=r['dpu_run_us']
            ev=events.get(r['tag'])
            if not ev:continue
            if r['sample_adopted_id']!=ev['previous'] or start+r['cutoff_ns']!=ev['expires_ns']:
                missing+=1;continue
            stages[phase]['adopted']+=1
            selected.append(dict(id=r['tag'],model=r['inferred_model'],period_ms=r['period_ms'],release_ms=r['release_ms'],
                                 adopt_ms=(ev['adopted_ns']-start)/1e6,ready_ms=r['ready_ns']/1e6,
                                 dpu_start_ms=r['dpu_start_ns']/1e6,dpu_end_ms=r['dpu_done_ns']/1e6,phase=phase,
                                 api_us=r['dpu_run_us']))
        selected.sort(key=lambda r:r['adopt_ms'])
        by_vehicle[v]={str(g.index):dict(bend=any(a<=t<b for a,b in spans),
            **window_at_gate(g,lane,selected,start,window_ms)) for g,t in zip(gates(case,i),case['gate_times'][i])}
    for s in stages.values():s['us_per_aircraft_s']=s['dpu_us']/s['nominal_aircraft_s']
    invoked=[r for r in requests if 'dpu_run_us' in r]
    if sum(s['dpu_us'] for s in stages.values())!=raw['dpu_us']:raise ValueError('actual DPU intervals do not balance')
    intervals=sorted((r['dpu_api_start_ns'],r['dpu_api_end_ns'],r['tag']) for r in invoked if 'dpu_api_start_ns' in r)
    begin=np.array([a for a,b,tag in intervals],dtype=np.int64)
    blocked=[]
    for r in requests:
        if 'ready_ns' not in r:continue
        j=int(np.searchsorted(begin,r['ready_ns'],side='right'))-1
        if j>=0 and intervals[j][2]!=r['tag'] and r['ready_ns']<intervals[j][1]:blocked.append(r['tag'])
    def latency(a,b,scale):return p95([(r[b]-r[a])/scale for r in requests if a in r and b in r])
    adoption_count=sum(s['adopted'] for s in stages.values())
    return dict(gate_windows=by_vehicle,stages=stages,calls=len(invoked),adopted=adoption_count,unmatched=missing,
                models=Counter(r['inferred_model'] for r in invoked),max_ready=max((r.get('ready_count',0) for r in requests),default=0),
                contended=sum(r.get('ready_count',0)>1 for r in requests),blocked=blocked,
                wait_p95_ms=latency('ready_ns','dpu_start_ns',1e6),
                dispatch_p95_us=p95([r['dispatch_choice_ns']/1000 for r in requests if 'dispatch_choice_ns' in r]),
                planning_p95_us=p95([r['joint_decision']['decision_us'] for r in requests if 'joint_decision' in r]),
                clock_span_us=(raw['clock_offset_ns'][1]-raw['clock_offset_ns'][0])/1000)


def common_prefix(out,arms):
    ends=[]; traces=[]
    for name,r in arms:
        p=out/name
        if not all((p/f).exists() for f in ('tracks.json','result.json','adoption_audit.json')):return None
        raw=read(p/'result.json');tracks=read(p/'tracks.json'); journal=read(p/'adoption_audit.json')
        if not all(tracks.values()):return None
        end=min(lane[-1]['host_ns']-raw['server_origin_ns'] for lane in tracks.values())/1e6
        limits=[(end,'遥测截止',None,None)]
        if r.get('first'):limits.append((r['first']['t_ms'],'具名门杆接触',None,None))
        if not r['finished']:
            for v in tracks:
                jobs=[x for x in raw['requests'] if x['vehicle']==v]
                used={e['id'] for e in journal.get(v,{}).get('events',[]) if e.get('accepted') and e.get('adopted_ns')}
                last=max((x['release_ms'] for x in jobs if x['tag'] in used),default=-1)
                terminal=next((x for x in jobs if x['release_ms']>last and x['status']!='unused_opportunity'),None)
                if terminal:
                    limits.append((terminal['release_ms'],'此后未再采用命令的首个发布',v,terminal['tag']))
        ends.append((min(limits,key=lambda x:x[0]),name));traces.append(raw)
    (end,reason,vehicle,tag),trial=min(ends,key=lambda x:x[0][0])
    t=max(0.,end); costs=[]
    for raw in traces:
        costs.append(sum(max(0,min(r['dpu_api_end_ns'],round(t*1e6))-max(0,r['dpu_api_start_ns']))/1000
                         for r in raw['requests'] if 'dpu_api_start_ns' in r))
    return dict(stop_ms=t,api_us_A_C=costs,trial=trial,reason=reason,vehicle=vehicle,tag=tag)


def audit(out):
    costs=read(out/'profile/profile.json')['costs']; result={}; pair_names={}
    first_freeze=read(out/'formal_freeze.json'); end_freeze=out/'fleet12_technical_supplement/formal_freeze.json'
    frozen=[(out,first_freeze)]; development=read(out/'cost_selection.json')
    if end_freeze.exists():
        other=end_freeze.parent; second=read(end_freeze); frozen.append((other,second))
        extra=read(other/'cost_selection.json')['12']
        for row in extra['first_a']+extra['c']+extra.get('corrected_a',[]):
            row['trial']=(other/row['trial']).resolve().relative_to(out.resolve()).as_posix()
        development['12']=extra
    for base,f in frozen:
        check_hashes(base,f)
        for row in f['rows']:
            c=row['case']; folder=base/row['id'];name=folder.relative_to(out).as_posix()
            trial=dict(row,route=name,speed='5.0',initial_offsets=c['initial_offsets'],wind={'direction':0})
            r=measure(folder,trial,dict(routes={name:{'5.0':{'case':c}}},costs=costs)); result[name]=r
            if r.get('branches'):
                cfg=read(folder/'config.json')
                if cfg['joint18']!=row['policy']:raise ValueError('actual configuration differs from freeze')
                r.update(physical_details(folder,c,r));r['observed']=observed(folder,c,r,f['window_ms'])
            pair_names.setdefault((row['n'],row['block']),dict(label=row['label'],direction=row['direction']))[row['arm']]=name
    records=[]; examples={}
    for (n,block),q in pair_names.items():
        a,c=(result[q[k]] for k in 'AC')
        pre=paired(a.get('initial',{}),c.get('initial',{}),n)
        full=a['finished'] and c['finished']; ok=full and pre['pass_']
        label=('双方无接触完赛' if full else '双方碰杆' if a['contact'] and c['contact'] else
               '未知或未完赛' if None in (a['contact'],c['contact']) else '仅 A 碰杆' if a['contact'] else
               '仅 C 碰杆' if c['contact'] else '未知或未完赛')
        windows=[]
        if 'observed' in a and 'observed' in c:
            net_a={(g['vehicle'],g['gate']):g['net_cm'] for g in a['gates']}
            net_c={(g['vehicle'],g['gate']):g['net_cm'] for g in c['gates']}
            for v,gates_a in a['observed']['gate_windows'].items():
                for g,w in gates_a.items():
                    cc=c['observed']['gate_windows'][v][g]
                    delta=cc['adopted']-w['adopted'] if None not in (w['adopted'],cc['adopted']) else None
                    gate=int(g)
                    windows.append(dict(vehicle=v,gate=gate,bend=w['bend'],adoption_C_minus_A=delta,A=w,C=cc,
                                        gate_net_cm_A=net_a[v,gate],gate_net_cm_C=net_c[v,gate]))
        rec=dict(n=n,block=block,**q,initial=pre,endpoint=label,
                 net_cm=c['min_cm']-a['min_cm'] if ok and None not in (a['min_cm'],c['min_cm']) else None,
                 bend_cm=c['bend_cm']-a['bend_cm'] if ok and None not in (a['bend_cm'],c['bend_cm']) else None,
                 relative_gap=(a['dpu_us']-c['dpu_us'])/c['dpu_us'] if full else None,
                 dpu_gap_us=a['dpu_us']-c['dpu_us'] if full else None,
                 common_prefix=common_prefix(out,[(q['A'],a),(q['C'],c)]) if not full else None,windows=windows)
        records.append(rec)
        example=next((w for w in windows if w['bend'] and w['adoption_C_minus_A'] not in (None,0)),None)
        if example:examples.setdefault(str(n),dict(pair=block,**example))
    fleet={}
    for n in sorted({r['n'] for r in records}):
        group=[r for r in records if r['n']==n];full=[r for r in group if r['relative_gap'] is not None]
        aa,cc=([result[r[k]]['dpu_us'] for r in full] for k in 'AC')
        gap=(mean(aa)-mean(cc))/mean(cc) if full else None
        windows=Counter(w['adoption_C_minus_A'] for r in group for w in r['windows'] if w['bend'])
        fleet[str(n)]=dict(n=len(group),complete=len(full),costs_us_A_C=[mean(aa),mean(cc)] if full else None,
                          g=gap,match=gap is not None and abs(gap)<=first_freeze['cost_tolerance'],relative=statistics([r['relative_gap'] for r in full]),
                          net_cm=statistics([r['net_cm'] for r in group if r['net_cm'] is not None]),
                          bend_cm=statistics([r['bend_cm'] for r in group if r['bend_cm'] is not None]),
                          endpoints=Counter(r['endpoint'] for r in group),bend_windows={str(k):v for k,v in windows.items()})
    paused=[r for r in first_freeze['paused'] if str(r['n']) not in fleet]
    out_data=dict(runs=result,pairs=records,fleet=fleet,examples=examples,development=development,paused=paused,
                  initially_paused=first_freeze['paused'])
    write_json(out/'equal_cost_audit.json',out_data)
    tables(out,out_data)
    return out_data


def tables(out,d):
    def show(x,mul=1):return '—' if x is None else f'{mul*x:.3f}'
    dev=['# 开发配平', '', '| 机数 | 方向 | 试次 | DPU 实耗（ms） | DPU 次数 | 按时采用 | PS 派发 P95（µs） | PS 规划 P95（µs） |',
         '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for n,s in d['development'].items():
        for batch in (s['first_a'],s['c'],s.get('corrected_a',[])):
            for info in batch:
                name=info['trial']; p=out/name; x={}
                if (p/'result.json').is_file():
                    cfg=read(p/'config.json'); x=observed(p,cfg['case'],{},360)
                dev.append(f"| {n} | {'镜像' if 'mirror' in name else '原向'} | [{name}]({name}/) | "
                           f"{show(info.get('dpu_us'),.001)} | {x.get('calls','—')} | {info.get('on_time','—')}/{info.get('planned','—')} | "
                           f"{show(x.get('dispatch_p95_us'))} | {show(x.get('planning_p95_us'))} |")
        first,final=show(s['first_gap'],100),show(s['final_gap'],100)
        dev+=['',f"{n} 机初次差 {first}%，最终差 {final}%，冻结固定周期 {s['period_ms']} ms。",'']
    (out/'开发配平.md').write_text('\n'.join(dev)+'\n',encoding='utf-8')
    pair=['# 留出首跑与配对', '', '| 规模·区组 | 原始 A | 原始 C | 结局 | 起点配对 | 两场按时采用 A／C | 实耗 A／C（ms） | A 比 C 多耗（%） | '
          '最紧净空 C−A（cm） | 横偏 C−A（cm） | 各场最紧门 A／C |',
          '| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for r in d['pairs']:
        a,c=(d['runs'][r[k]] for k in 'AC')
        def gate(x):
            z=x.get('limiting_gate')
            return f"{z['vehicle']} 第 {z['gate']} 门" if z else '—'
        pair.append(f"| {r['n']}·{r['block']} | [{r['A']}]({r['A']}/) | [{r['C']}]({r['C']}/) | {r['endpoint']} | "
                    f"{'通过' if r['initial']['pass_'] else '未通过'} | "
                    f"{a.get('on_time','—')}/{a.get('planned','—')} vs {c.get('on_time','—')}/{c.get('planned','—')} | "
                    f"{show(a.get('dpu_us'),.001)}／{show(c.get('dpu_us'),.001)} | {show(r['relative_gap'],100)} | "
                    f"{show(r['net_cm'])} | {show(r['bend_cm'])} | {gate(a)}／{gate(c)} |")
    pair+=['','## 未完赛配对的共同前缀','']
    for r in d['pairs']:
        p=r['common_prefix']
        if p:
            a,c=p['api_us_A_C']
            event=' / '.join(str(x) for x in (p['reason'],p['vehicle'],p['tag']) if x is not None)
            pair.append(f"- {r['n']} 机第 {r['block']} 对，在 {p['trial']} 的 {p['stop_ms']:.3f} ms 截止（{event}）。A／C 用时 {a/1000:.3f}／{c/1000:.3f} ms。")
    (out/'逐对首跑.md').write_text('\n'.join(pair)+'\n',encoding='utf-8')
    allocation=['# 直段、弯段与尾段', '', '| 规模·区组 | 策略 | 航段 | DPU（ms） | 每机每秒 DPU（ms） | 实际采用条数 |',
                '| --- | --- | --- | ---: | ---: | ---: |']
    for r in d['pairs']:
        for k in 'AC':
            summary=d['runs'][r[k]].get('observed',{})
            for stage,label in (('straight','直段'),('bend','弯段'),('tail','尾段')):
                s=summary.get('stages',{}).get(stage,{})
                allocation.append(f"| {r['n']}·{r['block']} | {k} | {label} | {show(s.get('dpu_us'),.001)} | "
                                  f"{show(s.get('us_per_aircraft_s'),.001)} | {s.get('adopted','—')} |")
    (out/'航段计算分配.md').write_text('\n'.join(allocation)+'\n',encoding='utf-8')
    gate=['规模,区组,飞机,门,弯窗,A采用,C采用,C-A,A采用间隔ms,C采用间隔ms,'
          'A距最后采用ms,C距最后采用ms,A过门净空cm,C过门净空cm']
    def intervals(w):return '|'.join(f'{x:.3f}' for x in w.get('intervals_ms',[]))
    for r in d['pairs']:
        for w in r['windows']:
            gate.append(','.join(str(v if v is not None else '') for v in (r['n'],r['block'],w['vehicle'],w['gate'],int(w['bend']),
                w['A']['adopted'],w['C']['adopted'],w['adoption_C_minus_A'],intervals(w['A']),intervals(w['C']),
                w['A'].get('last_age_ms'),w['C'].get('last_age_ms'),w['gate_net_cm_A'],w['gate_net_cm_C'])))
    (out/'逐门采用计数.csv').write_text('\n'.join(gate)+'\n',encoding='utf-8-sig')


def figures(out,d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42})
    def save(fig,name):
        for extension in ('png','pdf'):fig.savefig(out/f'{name}.{extension}',dpi=180)
        plt.close(fig)

    fig,axes=plt.subplots(1,3,layout='constrained',figsize=(11,4))
    for ax,key,scale,label in zip(axes,('net_cm','bend_cm','relative_gap'),(1,1,100),
            ('最紧过门净空 C−A（cm）','整弯横偏 C−A（cm）','实耗差 (A−C)／C（%）')):
        for r in d['pairs']:
            x=r['block']; value=r[key]; n=r['n']; marker='o' if n==12 else 's'; color='#285E87' if n==12 else '#A94C32'
            if value is not None:ax.scatter(x+(.08 if n==12 else -.08),scale*value,c=color,marker=marker)
            else:ax.scatter(x+(.08 if n==12 else -.08),.03,c='#606060',marker='x',transform=ax.get_xaxis_transform())
        ax.axhline(0,color='#646464',lw=.7,ls='--');ax.grid(alpha=.2);ax.set(xlabel='冻结配对编号',ylabel=label,xticks=range(1,7))
    axes[-1].axhspan(-3,3,color='#94B6A0',alpha=.22)
    axes[0].legend(handles=[Line2D([],[],color=c,marker=m,ls='',label=f'{n} 机') for n,c,m in
                            ((12,'#285E87','o'),(3,'#A94C32','s')) if str(n) in d['fleet']])
    fig.suptitle('按实际 DPU 用时配平后的留出首跑\n轴底叉号表示该指标缺少可比数据')
    save(fig,'01_等实耗逐对净空横偏与成本')

    if not d['examples']:return
    examples=sorted(d['examples'].items(),key=lambda x:-int(x[0]));fig,ax=plt.subplots(len(examples),1,squeeze=False,
                       figsize=(10,2.8*len(examples)),layout='constrained')
    for i,(n,e) in enumerate(examples):
        axis=ax[i,0]
        for j,k in enumerate('AC'):
            w=e[k]; origin=w['crossing_ms'];color='#285E87' if k=='A' else '#A94C32'
            for r in w['commands']:
                start=r['dpu_start_ms']-origin;end=r['dpu_end_ms']-origin;t=r['adopt_ms']-origin
                axis.hlines(j,r['ready_ms']-origin,t,color=color,lw=.8,linestyle=':')
                axis.barh(j,end-start,left=start,height=.25,color=color)
                axis.scatter(t,j,marker='D',c=color,s=29)
                axis.annotate(f"#{r['id']} · {r['model']}",(t,j),xytext=(0,10),textcoords='offset points',ha='center',fontsize=8)
        axis.axvline(0,color='#333333',lw=1);axis.axvline(-360,color='#777777',lw=.75,ls='--')
        axis.set(yticks=[0,1],yticklabels=[f"{k} · {e[k]['adopted']} 条" for k in 'AC'],ylim=(-.45,1.52),
                 xlabel='相对本场过门时刻（ms）',title=f"{n} 机 · 第 {e['pair']} 对 · {e['vehicle']} 第 {e['gate']} 门")
        axis.grid(axis='x',alpha=.2)
    fig.suptitle('从就绪到飞控采用 · 每档首个采用数有差异的弯窗\n实块为 DPU，菱形为采用，编号后为模型 ID，纵实线为过门')
    save(fig,'02_弯前窗口实际采用时间线')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('--figures',action='store_true')
    a=p.parse_args();d=audit(a.out)
    if a.figures:figures(a.out,d)
