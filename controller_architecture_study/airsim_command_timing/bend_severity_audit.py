"""Offline audit of the 48 severity trials, physical endpoints and paired costs."""
import argparse
from collections import Counter
from itertools import product
from math import copysign
from pathlib import Path

import numpy as np

from gate_route import segment_gate_crossing
from .fullroute_plan import VEHICLES, gates, reference, write_json
from .gate_guard_audit import rotation
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_contact_audit import adoption, aggregate, common_cost, contact_detail, input_audit, measure, paired, statistics, witness


ARMS='AC'
CELLS=(('single',1),('single',-1),('reverse',1),('reverse',-1))
CELL_NAMES=('单弯原向','单弯镜像','双弯原向','双弯镜像')
WIDTHS={'normal':'普通门 2.05 m','narrow':'窄门，第 3 门 1.40 m'}
COLORS={'A':'#27668C','C':'#AC492E'}


def physical_details(folder,case,result):
    raw=read(folder/'result.json'); tracks=read(folder/'tracks.json')
    vehicles=case.get('vehicles',VEHICLES)
    origin=raw['server_origin_ns']; stamp=result['first']['sim_ns'] if result['first'] else float('inf')
    sectors=[]
    for i,v in enumerate(vehicles):
        lane=[r for r in tracks[v] if r['host_ns']>=origin and r['sim_ns']<stamp]
        layout=case['layouts'][i]
        for g,t in zip(gates(case,i),case['gate_times'][i]):
            width=case.get('gate_widths',{}).get(v,{}).get(str(g.index),case['width_m'])
            crossing=next((cross for a,b in zip(lane,lane[1:])
                           if (cross:=segment_gate_crossing(a['position'],b['position'],g))),None)
            ay=reference(layout,t,2)[1]
            side=-copysign(1.,ay) if abs(ay)>1e-6 else None
            sectors.append(dict(vehicle=v,gate=g.index,opening_m=width-case['bar_m'],
                y_cm=100*crossing.lateral_offset if crossing else None,
                outward_cm=100*side*crossing.lateral_offset if crossing and side else None,
                z_cm=100*crossing.vertical_offset if crossing else None,
                net_cm=100*(min((width-case['bar_m'])/2-abs(crossing.lateral_offset),
                        (case['height_m']-case['bar_m'])/2-abs(crossing.vertical_offset))-case['body_plus_margin_m']) if crossing else None))
    last={}; first={}; observed={}
    for v in vehicles:
        seen=adoption(folder,v)
        observed.update(seen)
        applied=sorted((r for r in raw['requests'] if r['vehicle']==v and r['tag'] in seen),
                       key=lambda r:seen[r['tag']]['adopted_ns'])
        for dst,j in ((first,applied[:1]),(last,applied[-1:])):
            if j:
                tag=j[0]['tag']; dst[v]=dict(tag=tag,model=j[0]['inferred_model'],at_ms=(seen[tag]['adopted_ns']-origin)/1e6)
    limit={j['tag']:min(j.get('cutoff_ns',j['release_ns']+55e6),j['release_ns']+55e6)
           for j in raw['requests'] if j['status']!='unused_opportunity'}
    bad=[j for j in raw['requests'] if j['tag'] in limit and
         (j['tag'] not in observed or observed[j['tag']]['adopted_ns']>origin+limit[j['tag']])]
    early=min(bad,key=lambda a:limit[a['tag']],default=None)
    fail=None
    if early:
        at=observed.get(early['tag'],{}).get('adopted_ns')
        fail=dict(tag=early['tag'],vehicle=early['vehicle'],release_ms=early['release_ms'],
                  deadline_ms=limit[early['tag']]/1e6,status=early['status'],actual_adoption_ms=(at-origin)/1e6 if at else None)
        if result['first']:fail['before_first_contact']=fail['deadline_ms']<result['first']['t_ms']
    outputs=[r for r in raw['requests'] if 'dnn_output' in r]
    lower=[2.,-3.,-3.,-2.]; upper=[20.,3.,3.,2.]
    clipping=[r['tag'] for r in outputs if np.any(np.array(r['dnn_output'])<lower) or np.any(np.array(r['dnn_output'])>upper)]
    rejected=[dict(tag=r['tag'],model=r['inferred_model'],channels=r['saturated_input_channels']) for r in raw['requests']
              if r.get('saturated_input_channels')]
    edits=[r['joint_decision'] for r in raw['requests'] if r.get('joint_decision',{}).get('status')=='installed']
    reserved=[d['mid_tag'] for d in edits if d['calls']==2]
    order=[r for r in raw['requests'] if r.get('ready_count',0)>1 and r['edf_first_tag']!=r['tag']]
    effects=dict(actual_models=Counter(r['inferred_model'] for r in raw['requests'] if r['tag'] in observed),
                 added_updates_adopted=sum(t in observed for t in reserved),
                 different_dispatch_adopted=sum(r['tag'] in observed for r in order))
    values=[g for g in sectors if g['net_cm'] is not None]
    if result['first']:result['first']['engine_detail']=contact_detail(folder,result['first'])
    return dict(gates=sectors,limiting_gate=min(values,key=lambda r:r['net_cm'],default=None),first_adoption=first,last_adoption=last,
                first_failed_command=fail,clipped_output_tags=clipping,saturation_requests=rejected,
                installations=result['online']['decisions'],first_contact=result['first'],physical_effects=effects)


def gather(out):
    design_file=out/'design_freeze.json'; design=read(design_file); f=read(out/'formal_freeze.json')
    hashes={'design_sha256':design_file,'selection_sha256':out/'static_selection.json',
            'qualification_sha256':out/'contact_and_reference_sweep.json','golden_sha256':out/'golden_int8.jsonl'}
    if any(f[key]!=digest(path) for key,path in hashes.items()):raise ValueError('frozen materials changed')
    source=Path(__file__).parent
    if any(digest(source/name)!=expected for name,expected in f['sources'].items()):
        raise ValueError('frozen flight source changed')
    if (f['plugin']!=(out/'plugin_hash.txt').read_text().strip()
            or any(line.split()[0]!=f['arm_artifact'] for line in
                   (out/'board_binary_verify.log').read_text().splitlines() if line.strip())):
        raise ValueError('frozen plugin or board executable changed')
    bridge=dict(costs=design['costs'],routes={n:{'5.0':{'case':v}} for n,v in design['routes'].items()})
    trials={}; retries={}
    for row in f['trials']:
        name=row['id']; folder=out/name
        if not row['geometry_feasible']:
            trials[name]=dict(id=name,contact=None,finished=False,endpoint='参考不可行',present=False)
            continue
        mt=measure(folder,row,bridge); trials[name]=mt
        if not mt['present']:
            mt.update(endpoint='未开跑',reason='no attempt directory')
        if mt.get('branches'):
            mt.update(physical_details(folder,design['routes'][row['route']],mt))
        else:
            events=folder/'contact.log'
            if events.is_file() and (folder/'gates.json').is_file():
                from .collision_study import contact_journal
                names={b['name'] for b in read(folder/'gates.json')}
                hits=[r for r in contact_journal(events,0) if r['vehicle'] in VEHICLES and r['object_name'] in names]
                if hits:
                    mt.update(contact=True,endpoint='碰杆',first=hits[0])
        files=sorted((out/'retries').glob(name+'_*'))
        for folder in files:
            recovery=measure(folder,row,bridge)
            if recovery.get('branches'):
                recovery.update(physical_details(folder,design['routes'][row['route']],recovery))
            recovery.update(path=folder.relative_to(out).as_posix())
            retries.setdefault(name,[]).append(recovery)
    pairs=[]
    for s in design['pairs']:
        p=dict(s,**{k:f"formal_{s['pair']:02d}_{k}" for k in ARMS})
        a,c=(trials[p[k]] for k in ARMS)
        start=paired(a.get('initial',{}),c.get('initial',{}))
        clean=a['finished'] and c['finished']; same=clean and start['pass_']
        positions=[x['farthest_x_m'] for y in (a,c) for x in y.get('branches',{}).values()]
        edge=min(positions) if len(positions)==6 and None not in positions else None
        reason=('有场次未开跑' if any(r['endpoint']=='未开跑' for r in (a,c)) else
                '结局未知' if any(r['contact'] is None for r in (a,c)) else
                '起点超差' if clean and not start['pass_'] else '未共同完赛' if not clean else
                '弯段覆盖不足' if None in (a.get('bend_cm'),c.get('bend_cm')) else None)
        p.update(label='双方完赛' if clean else '仅 A 碰、C 完赛' if a['contact'] and c['finished'] else
                 '仅 C 碰、A 完赛' if c['contact'] and a['finished'] else '双方碰杆' if a['contact'] and c['contact'] else '其他或未知',
                 paired_initial=start,missing_continuous=reason,
                 common_x_m=edge,common_dpu_us={k:common_cost(out,trials[p[k]],edge) for k in ARMS},
                 min_delta_cm=c['min_cm']-a['min_cm'] if same and reason is None else None,
                 bend_delta_cm=a['bend_cm']-c['bend_cm'] if same and reason is None else None,
                 cost_delta_us=a['dpu_us']-c['dpu_us'] if clean else None)
        pairs.append(p)
    by={}
    for w in WIDTHS:
        by[w]={}
        for j in sorted({r['level'] for r in pairs if r['width']==w}):
            some=[r for r in pairs if r['width']==w and r['level']==j]
            by[w][str(j)]=aggregate(trials,some)
    groups={w:[p for p in pairs if p['width']==w] for w in WIDTHS}
    groups['hard_normal']=[p for p in pairs if p['width']=='normal' and p['level']>=4]
    totals={k:aggregate(trials,g) for k,g in groups.items()}
    for k,g in groups.items():
        totals[k]['completed_cost_saving_us']=statistics([p['cost_delta_us'] for p in g if p['cost_delta_us'] is not None])
    split=[]
    for w in WIDTHS:
        for level in sorted({p['level'] for p in pairs if p['width']==w}):
            for shape in ('single','reverse'):
                q=sorted((p for p in pairs if (p['width'],p['level'],p['shape'])==(w,level,shape)),
                         key=lambda p:-p['dir'])
                split.append(dict(width=w,level=level,shape=shape,original=q[0]['pair'],mirror=q[1]['pair'],
                                  net_cm=[r['min_delta_cm'] for r in q],bend_cm=[r['bend_delta_cm'] for r in q]))
    chosen=[next((p for p in pairs if p['label']==label),None) for label in ('仅 A 碰、C 完赛','仅 C 碰、A 完赛')]
    chosen=[p for p in chosen if p]
    if not chosen:
        hit=next((p for p in pairs if p['label']=='双方碰杆'),None)
        if hit:chosen=[hit]
        else:
            ready=[p for p in groups['normal'] if p['label']=='双方完赛']
            if ready:chosen=[min(ready,key=lambda p:min(trials[p[k]]['min_cm'] for k in ARMS))]
    def approach(p,arm,target):
        w=witness(out,bridge,trials,[p],p['route'],target)
        if w:
            case=design['routes'][p['route']]; plane=VEHICLES.index(w['vehicle'])
            t=case['gate_times'][plane][w['gate']-1]; ay=reference(case['layouts'][plane],t,2)[1]
            for k in ARMS:
                for r in w['arms'][k]['near'].values():
                    sign=-copysign(1.,ay) if abs(ay)>1e-6 else None
                    r.update(outward_cm=sign*r['side_cm'] if sign else None,
                             outward_mps=sign*r['velocity_mps'][1] if sign else None)
            w.update(label=p['label'],level=p['level'],shape=p['shape'],width=p['width'],dir=p['dir'],
                     representative_arm=arm)
        return w
    collision_approaches={}
    for p in pairs:
        views={}
        for k in ARMS:
            hit=trials[p[k]].get('first')
            if hit:
                target=dict(vehicle=hit['vehicle'],gate=int(hit['object_name'].split('_')[2]))
                view=(target['vehicle'],target['gate'])
                if view not in views:views[view]=approach(p,k,target)
        if views:
            collision_approaches[str(p['pair'])]=[dict(vehicle=v,gate=g,comparison=w) for (v,g),w in views.items()]
    examples=[]
    for p in chosen:
        if str(p['pair']) in collision_approaches:
            w=collision_approaches[str(p['pair'])][0]['comparison']
        else:
            arm=min(ARMS,key=lambda k:trials[p[k]]['min_cm']); x=trials[p[arm]]['limiting_gate']
            w=approach(p,arm,dict(vehicle=x['vehicle'],gate=x['gate']))
        if w:examples.append(w)
    first_attempts=dict(frozen=len(trials),attempted=sum(r['present'] for r in trials.values()),
                        with_flight_data=sum('branches' in r for r in trials.values()),
                        timing_pass=sum(r.get('timing',False) for r in trials.values()),
                        endpoint_by_strategy={k:Counter(trials[p[k]]['endpoint'] for p in pairs) for k in ARMS})
    result=dict(first_attempts=first_attempts,trials=trials,pairs=pairs,by_level=by,totals=totals,
                mirrors=split,examples=examples,collision_approaches=collision_approaches,retries=retries)
    write_json(out/'severity_audit.json',result)
    return result


def tables(out,data):
    out_rows=[]; gate_rows=[]; pair_rows=[]
    def value(x,digits=2):return '—' if x is None else f'{x:.{digits}f}'
    for p in data['pairs']:
        a,c=(data['trials'][p[k]] for k in ARMS)
        label=WIDTHS[p['width']]; shape=CELL_NAMES[CELLS.index((p['shape'],p['dir']))]
        costs={k:value(data['trials'][p[k]].get('dpu_us'),0) for k in ARMS}
        shared={k:value(p['common_dpu_us'][k],0) for k in ARMS}
        pair_rows.append(f"| {p['pair']:02d} | {label} | {p['level']:g} | {shape} | {a['endpoint']}／{c['endpoint']} | "
                         f"{value(a.get('min_cm'))}／{value(c.get('min_cm'))} | {value(p['min_delta_cm'])} | "
                         f"{value(a.get('bend_cm'))}／{value(c.get('bend_cm'))} | {value(p['bend_delta_cm'])} | "
                         f"{costs['A']}／{costs['C']} | {shared['A']}／{shared['C']} | {p['missing_continuous'] or '可比'} |")
        for k in p['arms']:
            r=data['trials'][p[k]]; hit=r.get('first'); raw=r.get('gates',[])
            name=f"[{p[k]}]({p[k]}/)" if r['present'] else p[k]
            out_rows.append(f"| {name} | {label} | {p['level']:g} | {shape} | "
                            f"{r['endpoint']} | {hit['object_name'] if hit else '—'} | "
                            f"{r.get('on_time','—')}/{r.get('planned','—')} | {r.get('dpu_us','—')} |")
            gate_rows.extend(dict(trial=p[k],**g) for g in raw)
    prefix=['| 首跑 | 门宽组 | 难度 m/s² | 路线与方向 | 物理结局 | 首碰杆 | 按时采用 | DPU µs |',
            '| --- | --- | ---: | --- | --- | --- | ---: | ---: |']
    (out/'逐场首跑.md').write_text('# 逐场首跑\n\n'+'\n'.join(prefix+out_rows)+'\n',encoding='utf-8')
    prefix=['| 对号 | 门宽组 | 难度 m/s² | 路线与方向 | A／C | 净空 A／C cm | C 净空增益 cm | 横偏 A／C cm | C 横偏改善 cm | 实耗 A／C µs | 共同路段实耗 A／C µs | 净空和横偏配对 |',
            '| ---: | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    group_rows=['| 分组 | 对数 | A 碰杆 | C 碰杆 | 仅 A 碰、C 完赛 | 仅 C 碰、A 完赛 | 双碰 | 双方完赛 | 其他已知 | 含未知 |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    groups=[(w,WIDTHS[w]) for w in WIDTHS]+[('hard_normal','普通门困难档 4–5 m/s²')]
    by_level=[(f"{WIDTHS[w]} · {level} m/s²",q) for w,s in data['by_level'].items() for level,q in s.items()]
    for name,q in [(label,data['totals'][k]) for k,label in groups]+by_level:
        bins=q['buckets']; endpoints=q['endpoints']
        unknown=q['pairs']-q['contact_pair_known']
        nums=[q['pairs'],endpoints['A']['碰杆'],endpoints['C']['碰杆']]
        nums.extend(bins[k] for k in ('仅 A 碰、C 完赛','仅 C 碰、A 完赛','双方碰杆','双方完赛'))
        nums.extend((bins['其他或未知']-unknown,unknown))
        group_rows.append('| '+name+' | '+' | '.join(map(str,nums))+' |')
    summary=data['first_attempts']
    intro=f"冻结 {summary['frozen']} 场，首跑目录 {summary['attempted']} 场，有可复算飞行记录 {summary['with_flight_data']} 场。"
    (out/'逐对结果.md').write_text('# 逐对结果\n\n'+intro+'\n\n'+'\n'.join(group_rows)+
                                '\n\n净空增益为 C 减 A，横偏改善为 A 减 C。实耗保留逐场原值，碰杆后停发时比较共同路段。\n\n'+
                                '\n'.join(prefix+pair_rows)+'\n',encoding='utf-8')
    write_json(out/'逐门净空.json',gate_rows)
    if data['retries']:
        lines=['# 技术补跑', '', '首跑原分母与下列补跑分开。', '',
               '| 首跑 | 补跑目录 | 补跑结局 | 首碰杆 | DPU µs |', '| --- | --- | --- | --- | ---: |']
        for name,attempts in data['retries'].items():
            for r in attempts:
                first=r.get('first') or {}
                lines.append(f"| [{name}]({name}/) | [{r['path']}]({r['path']}/) | {r['endpoint']} | "
                             f"{first.get('object_name','—')} | {value(r.get('dpu_us'),0)} |")
        (out/'技术补跑.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def phase_audit(out,ids):
    trials={}
    for trial in ids:
        folder=out/trial
        if not (folder/'result.json').is_file():continue
        rows=read(folder/'result.json')['requests']
        case=read(folder/'config.json')['case']; bad=[]; count=0
        for i,v in enumerate(VEHICLES):
            layout=case['layouts'][i]; x0=reference(layout,0.)[0]; vx=reference(layout,0.,1)[0]
            for row in (r for r in rows if r['vehicle']==v and 'route_progress' in r):
                t=max(0.,(row['position'][0]-x0)/vx)
                part=next((1 if t<(a+b)/2 else 2 for a,b in case['bends'][i] if a<=t<b+.45*1.6/vx),0)
                e=row['position'][1]-reference(layout,t)[1]
                slope=row['velocity'][1]-reference(layout,t,1)[1]*row['velocity'][0]/vx
                wanted=2*part+int(abs(e)>.01 and e*slope>0.)
                got=row['route_progress']['group']; count+=1
                if got!=wanted:bad.append(dict(tag=row['tag'],expected=wanted,reported=got,t_s=t))
        trials[trial]=dict(checked=count,disagreements=bad)
    write_json(out/'phase_audit.json',trials)


def figures(out,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon,Rectangle
    from scipy.spatial import ConvexHull

    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42})
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=175)
        fig.savefig(out/(name+'.pdf'))
        plt.close(fig)
    rows=data['trials']; pairs=data['pairs']
    states={'完赛':('o','#217568'),'碰杆':('X','#A04430'),'未知':('s','#666C76'),'未开跑':('_','#8C98A4')}
    bars={'left':'左','right':'右','top':'上','bottom':'下'}
    fig,ax=plt.subplots(1,2,figsize=(12.5,5.4),gridspec_kw={'width_ratios':[2,1]},layout='constrained')
    for axis,w in zip(ax,WIDTHS):
        levels=sorted({p['level'] for p in pairs if p['width']==w})
        for p in (r for r in pairs if r['width']==w):
            ix=levels.index(p['level']); iy=3-CELLS.index((p['shape'],p['dir']))
            axis.add_patch(Rectangle((ix-.48,iy-.46),.96,.92,fc='#F0F5F8',ec='white'))
            for j,k in enumerate(ARMS):
                r=rows[p[k]];x=ix+(-.23 if j==0 else .23)
                mark,col=states.get(r['endpoint'],('^','#84611B'))
                axis.scatter(x,iy+.15,c=col,s=71,marker=mark,zorder=3)
                name=k
                if r.get('first'):
                    _,v,g,part=r['first']['object_name'].split('_')
                    name+=f' {v[-1]}机{g}门{bars[part]}'
                elif r['endpoint']!='完赛':name+=' '+r['endpoint']
                axis.text(x,iy-.10,name,ha='center',va='center',fontsize=7)
            axis.text(ix,iy+.365,f"{p['pair']:02d}",ha='center',fontsize=7,color='#526474')
        axis.set(title=WIDTHS[w],xlim=(-.53,len(levels)-.47),ylim=(-.53,3.57),xticks=range(len(levels)),
                 xticklabels=[f'{x:g}' for x in levels],yticks=range(4),yticklabels=CELL_NAMES[::-1] if w=='normal' else [],xlabel='峰值横向参考加速度（m/s²）')
        axis.tick_params(length=0)
        for sp in axis.spines.values():sp.set_visible(False)
    fig.suptitle('三机正式配对的实体门结局\n圆点＝无接触完赛　叉形＝具名碰杆　方形＝未知　横线＝未开跑　三角＝其他结局')
    save(fig,'01_分级逐对碰杆')

    fig,ax=plt.subplots(2,3,figsize=(14,7),sharey='col',layout='constrained')
    locations=list(zip(CELLS,('o','s','^','D'),('#216282','#267D6C','#A4472F','#825291'),
                       (-.18,-.06,.06,.18),CELL_NAMES))
    incomplete={'有场次未开跑':'_', '结局未知':'s', '未共同完赛':'x', '起点超差':'v', '弯段覆盖不足':'P'}
    reasons=set()
    for i,w in enumerate(WIDTHS):
        own=[p for p in pairs if p['width']==w]
        for j,(metric,title) in enumerate((('min_delta_cm','最紧净空增益（cm）'),('bend_delta_cm','等效横偏减少（cm）'),
                                          ('cost_delta_us','DPU 节省（ms）'))):
            q=ax[i,j]
            for cell,marker,color,offset,_ in locations:
                for p in [r for r in own if (r['shape'],r['dir'])==cell]:
                    value=p[metric];x=p['level']+offset
                    if value is None:
                        reason=p['missing_continuous']; reasons.add(reason)
                        q.scatter(x,.065,marker=incomplete[reason],c='#747474',s=23,transform=q.get_xaxis_transform())
                    else:
                        q.scatter(x,value/(1000 if j==2 else 1),marker=marker,c=color,s=38)
            levels=sorted({r['level'] for r in own})
            q.axhline(0,color='#717171',ls='--',lw=.7);q.grid(alpha=.19)
            q.set(xlim=(levels[0]-.4,levels[-1]+.4),title=title,xticks=levels,xlabel='弯道难度（m/s²）')
        ax[i,0].set_ylabel(WIDTHS[w])
    handles=[Line2D([],[],marker=marker,c=color,ls='',label=label) for _,marker,color,_,label in locations]
    ax[0,2].legend(handles=handles,fontsize=8,ncol=2,loc='upper right')
    if reasons:
        handles=[Line2D([],[],marker=marker,c='#747474',ls='',label=reason)
                 for reason,marker in incomplete.items() if reason in reasons]
        ax[1,2].legend(handles=handles,fontsize=8,ncol=2,loc='upper right',title='轴底灰色符号')
    fig.suptitle('正值表示在线 C 改善\n净空与横偏要求起点可比且双方完赛，整趟 DPU 仅比较双方完赛')
    save(fig,'02_净空横偏与DPU')

    ex=data['examples']
    if not ex:return
    fig,axes=plt.subplots(len(ex),1,figsize=(10,4.4*len(ex)),squeeze=False,layout='constrained')
    for axis,z in zip(axes.flat,ex):
        geom=z['geom']; w,b=(geom[k]*100 for k in ('width','bar'))
        for sign in (-1,1):axis.add_patch(Rectangle((-b/2,sign*w/2-b/2),b,b,color='#333C44',zorder=4))
        axis.axvline(0,color='#888888',lw=.75,ls=':');axis.axhline(0,color='#888888',lw=.75,ls=':')
        for k in ARMS:
            a=z['arms'][k];coords=np.array([e['gate_cm'] for e in a['track']])
            axis.plot(coords[:,0],coords[:,1],color=COLORS[k],ls='-' if k=='A' else '--',label=f'策略 {k}')
            if a['adopt']:
                pt=np.array([r['gate_cm'] for r in a['adopt']])
                axis.scatter(pt[:,0],pt[:,1],s=16,c=COLORS[k],marker='o' if k=='A' else 's')
            if a['last_before_gate']:
                r=a['last_before_gate'];xy=r['gate_cm'][:2]
                axis.annotate(f"{k} 末次 #{r['tag']}  模型 {r['model']}",xy,xytext=(-10,29 if k=='A' else -30),
                             textcoords='offset points',ha='right',fontsize=9,color=COLORS[k],
                             arrowprops=dict(arrowstyle='-',color=COLORS[k],linewidth=.7))
            ix=int(np.argmin(abs(coords[:,0])))
            hit=z['contact_pose'].get(k); detail=hit['detail'] if hit else None
            q=detail['quaternion'] if detail else a['track'][ix]['q']
            orient=np.array(geom['rotation'])@rotation(q)
            scale=np.array(detail['body_scale']) if detail else np.ones(3)
            extents=detail['body_half_extents_cm'] if detail else [49.0847,49.0847,14.6496]
            body_origin=detail['body_origin_cm'] if detail else np.zeros(3)
            center=hit['center_cm'] if hit else coords[ix]
            corners=((np.array(list(product((-1,1),repeat=3)))*extents+body_origin)*scale)@orient.T+center
            hull=ConvexHull(corners[:,:2])
            axis.add_patch(Polygon(corners[hull.vertices,:2],edgecolor=COLORS[k],fc='none',alpha=.60))
            if k in z['contact_xy']: axis.scatter(*z['contact_xy'][k][:2],c=COLORS[k],marker='X',s=80,zorder=6)
        axis.set(aspect='equal',title=f"{WIDTHS[z['width']]} · 第 {z['pair']:02d} 对 · 难度 {z['level']:g} · {z['vehicle']} 第 {z['gate']} 门",
                 xlim=(-310,145),xlabel='门面纵向距离（cm）',ylabel='横向位置（cm）')
        axis.grid(alpha=.18);axis.legend(loc='upper left')
    fig.suptitle('同一扇门的轨迹、机身投影与实际采用\n深色块为左右门杆，圆点和方块为飞控采用，叉形为引擎接触点')
    save(fig,'03_同门轨迹和真实采用')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    p.add_argument('--figures',action='store_true');p.add_argument('--inputs',action='store_true');a=p.parse_args()
    r=gather(a.out);tables(a.out,r)
    if a.figures:figures(a.out,r)
    if a.inputs:
        ids=[*r['trials'],*(row['path'] for runs in r['retries'].values() for row in runs)]
        input_audit(a.out,ids)
        phase_audit(a.out,ids)
