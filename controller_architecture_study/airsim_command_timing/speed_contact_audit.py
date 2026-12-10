"""Recompute the paired contact endpoints and presentation figures without a board."""
import argparse
from collections import Counter
from itertools import product
from math import comb
from pathlib import Path
from statistics import median

import numpy as np

from gate_visualization import _gate_parts
from environment import Gate
from .collision_study import contact_journal
from .fullroute_plan import VEHICLES, gates, write_json
from .gate_guard_audit import rotation
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_ac_audit import initial, paired, statistics
from .speed_ac_study import flight_score
from .speed_contact_run import check_packets, wind_check


LABELS={'single':'路线一 · 单弯','reverse':'路线二 · 反向双弯'}


def event_list(folder,source,tracks,vehicles=VEHICLES):
    journal=folder/'contact.log'
    if not journal.is_file():return None
    events=contact_journal(journal,0)
    if (folder/'contact.json').is_file() and events!=read(folder/'contact.json')['events']:
        raise ValueError(f'{folder}: structured contacts disagree with the engine log')
    origin=source['server_origin_ns']
    lo={v:next((r['sim_ns'] for r in tracks.get(v,[]) if r['host_ns']>=origin-15_000_000),None) for v in vehicles}
    return [e for e in events if lo.get(e['vehicle']) is not None and e['sim_ns']>=lo[e['vehicle']]]


def motion(lane):
    if not lane:return None
    v=np.array([r['velocity'] for r in lane])
    return dict(forward_mps=np.quantile(v[:,0],[.05,.5,.95]).tolist(),
                total_mps=np.quantile(np.linalg.norm(v,axis=1),[.05,.5,.95]).tolist())


def adoption(folder,v):
    e=read(folder/'adoption_audit.json').get(v,{}).get('events',[])
    return {r['id']:r for r in e if r.get('accepted') and r.get('adopted_ns')}


def check_gate_geometry(folder,case):
    fixtures=read(folder/'gates.json'); actual={r['name']:r for r in fixtures}
    pose_errors=[];scale_errors=[];angles=[]
    for i,v in enumerate(case.get('vehicles',VEHICLES)):
        for g in gates(case,i):
            world=Gate(g.index,g.center+case['offsets'][i],g.orientation)
            width=case.get('gate_widths',{}).get(v,{}).get(str(g.index),case['width_m'])
            for side,center,scale in _gate_parts(world,width,case['height_m'],case['bar_m']):
                r=actual[f'FullRoute_{v}_{g.index}_{side}']
                pose_errors.append(float(np.linalg.norm(r['position']-center)))
                scale_errors.append(float(max(abs(2*np.array(r['actor_scale'])-scale))))
                q=np.array(r['orientation']);angles.append(float(2*np.arccos(np.clip(abs(q@g.orientation)/np.linalg.norm(q),0,1))))
    if not(len(fixtures)==len(actual)==len(pose_errors) and max(pose_errors)<.025 and max(scale_errors)<.003 and max(angles)<.005):
        raise ValueError(f'{folder}: gate fixtures do not match frozen geometry')
    return dict(position_max_m=max(pose_errors),size_max_m=max(scale_errors),angle_max_rad=max(angles))


def measure(folder,trial,design):
    case=design['routes'][trial['route']][trial['speed']]['case']
    vehicles=case.get('vehicles',VEHICLES)
    tick=folder/'result.json'
    verdict=dict(id=trial['id'],arm=trial['arm'],contact=None,finished=False,endpoint='未知',
                 wind=wind_check(folder,trial['wind']),present=folder.is_dir())
    required=('result.json','tracks.json','gates.json','config.json','contact.json','adoption_audit.json')
    if not all((folder/f).is_file() for f in required):
        verdict['reason']=read(folder/'failure.json')['error'] if (folder/'failure.json').exists() else 'no complete flight journal'
        return verdict
    cfg=read(folder/'config.json')
    expected=dict(case,initial_offsets=trial['initial_offsets'])
    if cfg['case']!=expected or cfg['jobs']!=trial['jobs'] or cfg['budget_us']!=trial['budget_us']:
        raise ValueError(f'{folder} differs from the frozen launch')
    raw=read(tick); tracks=read(folder/'tracks.json'); origin=raw['server_origin_ns']
    geometry=check_gate_geometry(folder,case)
    physics=event_list(folder,raw,tracks,vehicles)
    names={b['name'] for b in read(folder/'gates.json')}
    bars=[r for r in physics or [] if r['object_name'] in names]
    covered=all((lane:=tracks.get(v,[])) and lane[0]['host_ns']<=origin and
                lane[-1]['host_ns']>=origin+(case['duration_ms']-120)*1e6 and
                max(np.diff([r['host_ns'] for r in lane]),default=1e9)<=2.5e8 for v in vehicles)
    telemetry_named={r['collision'] for v in vehicles for r in tracks.get(v,[])
                     if r['host_ns']>=origin and r['collision'] in names}
    contact=True if bars else False if covered and physics is not None and not telemetry_named else None
    score=flight_score(folder,case,design['costs'])
    path_finish=case['route_finish_ms']
    end_source=[max((r['release_ms'] for r in raw['requests'] if r['vehicle']==v and r['status']=='adopted'),default=-1e9)
                for v in vehicles]
    controlled=min(end_source)>=path_finish-250
    finished=bool(score['finished'] and contact is False and controlled)
    status=('碰杆' if contact else '未知' if contact is None else '完赛' if finished else
            '其他接触' if physics else '控制停发' if not controlled else '漏门或未离门')
    first=min(bars,key=lambda r:r['sim_ns'],default=None)
    if first:
        first=dict(first)
        v=first['vehicle']; tr=tracks[v]; sim=np.array([r['sim_ns']-first['sim_ns'] for r in tr])
        host=int(np.interp(0.,sim,[r['host_ns']-origin for r in tr]))+origin
        last=max((r for r in adoption(folder,v).values() if r['adopted_ns']<=host),
                 key=lambda r:r['adopted_ns'],default=None)
        near=min(tr,key=lambda r:abs(r['sim_ns']-first['sim_ns']))
        first.update(t_ms=(host-origin)/1e6,cmd_id=last['id'] if last else None,
                     quaternion=near['quaternion'],velocity=near['velocity'])
    split={}
    for i,v in enumerate(vehicles):
        lane=[j for j in tracks.get(v,[]) if j['host_ns']>=origin and (not first or j['sim_ns']<first['sim_ns'])]
        spans=case['score_spans_m'][i]
        a=spans[0][0]
        split[v]=dict(approach=motion([z for z in lane if max(0.,a-8)<=z['position'][0]<a]),
                      curves=motion([z for z in lane if any(l<=z['position'][0]<=h for l,h in spans)]),
                      farthest_x_m=max((z['position'][0] for z in lane),default=None),
                      elapsed_sim_s=(lane[-1]['sim_ns']-lane[0]['sim_ns'])/1e9 if len(lane)>1 else None,
                      elapsed_host_s=(lane[-1]['host_ns']-lane[0]['host_ns'])/1e9 if len(lane)>1 else None)
    verdict.update(score,contact=contact,finished=finished,first=first,branches=split,endpoint=status,geometry=geometry,
                   covered=bool(covered),raw_engine_contact_count=len(bars),unmatched_telemetry=sorted(telemetry_named-
                    {r['object_name'] for r in bars}),initial=initial(folder))
    return verdict


def common_cost(out,data,minimum_x):
    if minimum_x is None:return None
    folder=out/data['id']
    raw=read(folder/'result.json'); tracks=read(folder/'tracks.json')
    origin=raw['server_origin_ns']; total=0
    for v in tracks:
        line=next((r for r in tracks[v] if r['host_ns']>=origin and r['position'][0]>=minimum_x),None)
        if line is None:return None
        # All earlier requests have a logged completion. Use per-lane crossing
        # times so a faster peer cannot hide device work by crossing first.
        edge=line['host_ns']-origin
        total+=sum(r['dpu_run_us'] for r in raw['requests'] if r['vehicle']==v and
                   'dpu_done_ns' in r and r['dpu_done_ns']<=edge)
    return total


def aggregate(trials,pairs):
    ends={k:Counter(trials[p[k]]['endpoint'] for p in pairs) for k in 'AC'}
    valid=[p for p in pairs if all(trials[p[k]]['contact'] is not None for k in 'AC')]
    a=sum(trials[p['A']]['contact'] and not trials[p['C']]['contact'] for p in valid)
    c=sum(trials[p['C']]['contact'] and not trials[p['A']]['contact'] for p in valid)
    exact=min(1.,2*sum(comb(a+c,j) for j in range(min(a,c)+1))/2**(a+c))
    return dict(pairs=len(pairs),endpoints=ends,buckets=Counter(p['label'] for p in pairs),
                contact_pair_known=len(valid),only_A_bar=a,only_C_bar=c,
                collision_delta=(a-c)/len(valid) if valid else None,exact_mcnemar=exact if valid else None,
                net_cm=statistics([p['min_delta_cm'] for p in pairs if p['min_delta_cm'] is not None]),
                bend_cm=statistics([p['bend_delta_cm'] for p in pairs if p['bend_delta_cm'] is not None]),
                mean_cost_us={k:statistics([trials[p[k]]['dpu_us'] for p in pairs if trials[p[k]].get('dpu_us') is not None]) for k in 'AC'})


def commands(folder,v,origin,lo,hi):
    raw=read(folder/'result.json')
    evt=adoption(folder,v)
    records=[]
    for req in raw['requests']:
        e=evt.get(req['tag'])
        if req['vehicle']!=v or not e or not lo<=e['adopted_ns']-origin<=hi:continue
        records.append(dict(tag=req['tag'],t_ms=(e['adopted_ns']-origin)/1e6,
                            release_ms=req['release_ms'],model=req['inferred_model'],rates=req['command_rates_throttle'],
                            queue_ms=(req['dpu_start_ns']-req['ready_ns'])/1e6,
                            adopted_ns=e['adopted_ns'],source_id=req['sample_adopted_id'],
                            slack_ms=(req['cutoff_ns']-req['adoption_upper_ns'])/1e6))
    for left,right in zip(records,records[1:]):right['gap_ms']=right['t_ms']-left['t_ms']
    return records


def contact_detail(folder,hit):
    key=f"FALCON_CONTACT_DETAIL {hit['vehicle']} {hit['sim_ns']} {hit['object_name']} "
    for line in (folder/'contact.log').read_text(encoding='utf-8',errors='replace').splitlines():
        if key not in line:continue
        body,bar,*fields=line.split(key,1)[1].split()
        x=[float(y) for y in fields]
        return dict(body_component=body,bar_component=bar,quaternion=x[:4],impact_point=x[4:7],normal=x[7:10],
                    depth=x[10],body_origin_cm=x[11:14],body_half_extents_cm=x[14:17],body_scale=x[17:20])
    return None


def witness(out,design,flight,pairs,route,target=None):
    own=[r for r in pairs if r['route']==route and r['speed']=='5.0']
    available=[r for r in own if all(flight[r[k]].get('branches') for k in 'AC')]
    if not available:return None
    p=next((r for r in available if flight[r['A']]['contact']!=flight[r['C']]['contact']),available[0])
    case=design['routes'][route]['5.0']['case']
    hit=next((flight[p[k]]['first'] for k in 'AC' if flight[p[k]]['contact']),None)
    v=target['vehicle'] if target else hit['vehicle'] if hit else 'Drone2'
    g=target['gate'] if target else int(hit['object_name'].split('_')[2]) if hit else p['wind']['gate']
    plane=case.get('vehicles',VEHICLES).index(v); gate=list(gates(case,plane))[g-1]
    width=case.get('gate_widths',{}).get(v,{}).get(str(g),case['width_m'])
    basis=rotation(gate.orientation).T; series={}; window={}; contact_pose={}; choices={}; install=None
    for arm in 'AC':
        folder=out/p[arm]; raw=read(folder/'result.json'); origin=raw['server_origin_ns']
        tr=[r for r in read(folder/'tracks.json')[v] if r['host_ns']>=origin]
        pos=np.array([r['position'] for r in tr]); coord=(pos-gate.center)@basis.T
        hs=np.array([r['host_ns']-origin for r in tr])
        active=np.flatnonzero((coord[:,0]>=-3)&(coord[:,0]<=1.4))
        if not len(active):return None
        first=active[0];last=active[-1]
        if flight[p[arm]]['contact']:
            cutoff=flight[p[arm]]['first']['t_ms']*1e6
            last=min(last,int(np.searchsorted(hs,cutoff,side='left'))-1)
        if last<first:return None
        through_gate=np.flatnonzero(coord[:last+1,0]>=0)
        end_ms=hs[through_gate[0]] if len(through_gate) else hs[last]
        if flight[p[arm]]['first']:end_ms=min(end_ms,round(flight[p[arm]]['first']['t_ms']*1e6))
        adopted=commands(folder,v,origin,0,hs[-1])
        adopt=[r for r in adopted if hs[first]<=r['adopted_ns']-origin<=hs[last]]
        for c in adopt:
            c['gate_cm']=[float(np.interp(c['t_ms']*1e6,hs,coord[:,i])*100) for i in range(3)]
        nearest={}
        for target in (-2.,-1.,-.5,0.,.62):
            ids=np.flatnonzero((coord[:last,0]<target)&(coord[1:last+1,0]>=target))
            if len(ids):
                ix=ids[0];f=(target-coord[ix,0])/(coord[ix+1,0]-coord[ix,0])
                xy=coord[ix]+f*(coord[ix+1]-coord[ix])
                q=np.array(tr[ix]['quaternion']); support=abs(basis@rotation(q))@np.array([.490847,.490847,.146496])
                t_ms=float((hs[ix]+f*(hs[ix+1]-hs[ix]))/1e6)
                last_command=next((r for r in reversed(adopted) if r['t_ms']<=t_ms),None)
                nearest[str(target)]=dict(t_ms=t_ms,side_cm=float(xy[1]*100),
                    side_room_cm=float(((width-case['bar_m'])/2-abs(xy[1])-support[1])*100),
                    last_command=last_command,command_age_ms=t_ms-last_command['t_ms'] if last_command else None,
                    velocity_mps=(basis@np.array(tr[ix]['velocity'])).tolist(),quaternion=q.tolist())
        segment=[dict(gate_cm=(coord[i]*100).tolist(),q=tr[i]['quaternion'],t_ms=float(hs[i]/1e6)) for i in range(first,last+1)]
        first_hit=flight[p[arm]]['first']
        if first_hit and first_hit['vehicle']==v and int(first_hit['object_name'].split('_')[2])==g:
            detail=contact_detail(folder,first_hit)
            center=(np.array(first_hit['position'])-gate.center)@basis.T*100
            if detail:
                point=(np.array(detail['impact_point'])-gate.center)@basis.T*100
                window[arm]=point.tolist()
            contact_pose[arm]=dict(center_cm=center.tolist(),detail=detail)
        latest=next((row for row in reversed(adopt) if row['gate_cm'][0]<0),None)
        series[arm]=dict(track=segment,near=nearest,adopt=adopt,last_before_gate=latest,
                         adopted_last_0p8s=[r for r in adopted if end_ms/1e6-.8e3<=r['t_ms']<=end_ms/1e6])
        received={r['tag']:r for r in adopted}
        if arm=='C':
            shift=next((r['joint_decision'] for r in raw['requests'] if r['vehicle']==v and
                        r.get('joint_decision',{}).get('status')=='installed' and r['release_ns']<=hs[last]),None)
            if shift:
                install=dict(decision=shift,source_receipt=received.get(shift['state_tag']),
                             midpoint_receipt=received.get(shift['mid_tag']),endpoint_receipt=received.get(shift['end_tag']))
        choices[arm]={r['release_ms']:dict(model=r['model'],tag=r['tag'],
                      receipt=received.get(r['tag']),decision=r.get('joint_decision'))
                      for r in raw['requests'] if r['vehicle']==v and r['status']!='unused_opportunity'
                      and r['release_ns']<=hs[last]}
    diff=next((t for t in sorted(choices['A'].keys()|choices['C'].keys())
               if choices['A'].get(t,{}).get('model')!=choices['C'].get(t,{}).get('model')),None)
    first=dict(release_ms=diff,**{k:choices[k].get(diff) for k in 'AC'}) if diff is not None else None
    return dict(pair=p['pair'],route=route,vehicle=v,gate=g,geom=dict(width=width,bar=case['bar_m'],
                center=gate.center.tolist(),rotation=basis.tolist()),arms=series,contact_xy=window,contact_pose=contact_pose,
                first_different_release=first,first_C_installation=install)


def analyze(out):
    design_path=out/'design_freeze.json'; design=read(design_path)
    formal=read(out/'formal_freeze.json')
    if formal['design_sha256']!=digest(design_path) or formal['selection_sha256']!=digest(out/'static_selection.json'):
        raise ValueError('design or static freeze changed')
    trials={}; retries={}
    for row in formal['trials']:
        n=row['id']; trials[n]=measure(out/n,row,design)
        alternative=sorted((out/'retries').glob(n+'_*'))
        if alternative:retries[n]=[measure(f,row,design) for f in alternative]
    pairs=[]
    for s in design['pairs']:
        p=dict(s,**{k:f"formal_{s['pair']:02d}_{k}" for k in 'AC'})
        a,c=(trials[p[k]] for k in 'AC'); match=paired(a.get('initial',{}),c.get('initial',{}))
        good=a['finished'] and c['finished'] and match['pass_']
        defined=all('branches' in z for z in (a,c))
        upper=[w['farthest_x_m'] for z in (a,c) for w in z.get('branches',{}).values()]
        edge=min(upper) if defined and upper and None not in upper else None
        label=('双方完赛' if a['finished'] and c['finished'] else '仅 A 碰、C 完赛' if a['contact'] and c['finished'] else
               '仅 C 碰、A 完赛' if c['contact'] and a['finished'] else '双方碰杆' if a['contact'] and c['contact'] else '其他或未知')
        p.update(label=label,paired_initial=match,common_x_m=edge,
                 common_dpu_us={k:common_cost(out,trials[p[k]],edge) for k in 'AC'},
                 min_delta_cm=c['min_cm']-a['min_cm'] if good else None,
                 bend_delta_cm=a['bend_cm']-c['bend_cm'] if good and None not in (a['bend_cm'],c['bend_cm']) else None)
        pairs.append(p)
    subsets={str(s):aggregate(trials,[p for p in pairs if float(p['speed'])==s]) for s in (4.5,5.,5.5)}
    per_route={r:aggregate(trials,[p for p in pairs if p['route']==r and p['speed']=='5.0']) for r in LABELS}
    calm={(r['route'],r['speed'],r['seed']):r for r in pairs if not r['wind']['direction']}
    gust=[]
    for r in pairs:
        if not r['wind']['direction']:continue
        base=calm[(r['route'],r['speed'],r['seed'])]
        arms={}
        for k in 'AC':
            a,c=trials[base[k]],trials[r[k]]
            both=a['finished'] and c['finished']
            arms[k]=dict(calm=a['endpoint'],gust=c['endpoint'],
                         gust_minus_calm_min_cm=c['min_cm']-a['min_cm'] if both else None,
                         gust_minus_calm_bend_cm=c['bend_cm']-a['bend_cm'] if both and None not in (
                             a['bend_cm'],c['bend_cm']) else None)
        gust.append(dict(pair=r['pair'],calm_pair=base['pair'],arms=arms))
    examples=[e for route in LABELS if (e:=witness(out,design,trials,pairs,route))]
    result=dict(trials=trials,pairs=pairs,by_speed=subsets,main_by_route=per_route,retries=retries,
                gust_vs_calm=gust,examples=examples)
    write_json(out/'contact_audit.json',result)
    return result


def input_audit(out,ids):
    rows={}
    for n in ids:
        folder=out/n
        if not (folder/'result.json').is_file():continue
        data=check_packets(folder,all_samples=True)
        rows[n]=dict(n=len(data),max_RAW237=max((r['packet_max_abs'] for r in data),default=None),
                     max_guide=max((r['max_reference_disagreement'] for r in data if r['max_reference_disagreement'] is not None),default=None),
                     max_reference_thrust=max((r['ref_specific_thrust_mps2'] for r in data),default=None),
                     packet_outliers=[r for r in data if r['packet_max_abs']>2.e-5])
    write_json(out/'input_audit.json',rows)


def write_table(out,result):
    files=result['trials']
    lines=['# 逐场首跑', '',
           '| 试次 | 路线 | 速度 m/s | 初态与风向 | 物理结局 | 首碰杆 | 按时采用 | DPU µs | 起风核对 |',
           '| --- | --- | ---: | --- | --- | --- | ---: | ---: | --- |']
    for p in result['pairs']:
        for k in p['arms']:
            v=files[p[k]]; hit=v.get('first')
            flow='—' if 'planned' not in v else f"{v['on_time']}/{v['planned']}"
            direction=p['wind']['direction']; wind={0:'无风',1:'正向',-1:'反向'}[direction]
            wind_ok='无风' if not direction else '通过' if v['wind']['valid'] else '未通过或未触发'
            lines.append(f"| [{p[k]}]({p[k]}/) | {LABELS[p['route']]} | {p['speed']} | {p['seed']} / {wind} | "
                         f"{v['endpoint']} | {hit['object_name'] if hit else '—'} | {flow} | {v.get('dpu_us','—')} | {wind_ok} |")
    (out/'逐场首跑.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def figures(out,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon,Rectangle
    from scipy.spatial import ConvexHull

    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False})
    pairs=result['pairs']; rows=result['trials']; colors={'A':'#2D6795','C':'#B75031'}
    fig,ax=plt.subplots(1,2,figsize=(12.5,7.6),layout='constrained',sharey=True)
    states={'碰杆':('X','#B75031'),'完赛':('o','#207A6B'),'未知':('s','#8A8A8A')}
    for axis,route in zip(ax,LABELS):
        own=sorted((p for p in pairs if p['route']==route),key=lambda p:(float(p['speed']),p['seed'],-p['wind']['direction']))
        for y,p in enumerate(own[::-1]):
            s=p['speed']; d=p['wind']['direction']; label={0:'无风',1:'正风',-1:'反风'}[d]
            if s=='5.0':axis.axhspan(y-.46,y+.46,color='#E8F2F8',zorder=0)
            axis.text(.02,y,f"{int(p['pair']):02d}｜{float(s):g} m/s · 初态{p['seed']} · {label}",va='center',fontsize=10)
            for x,k in zip((.50,.78),'AC'):
                f=rows[p[k]]; status=f['endpoint']; mark,color=states.get(status,('^','#7B6229'))
                axis.scatter(x,y,marker=mark,color=color,s=46)
                name=f.get('first')
                if name:
                    _,u,g,bar=name['object_name'].split('_')
                    status=f"机{u[-1]} 门{g} {dict(left='左',right='右',top='上',bottom='下')[bar]}杆"
                axis.text(x+.026,y,status,va='center',fontsize=9.5)
        axis.set(xlim=(0,1.02),ylim=(-.65,8.05),xticks=[],yticks=[],title=LABELS[route])
        axis.text(.5,7.66,'固定 A',weight='bold');axis.text(.78,7.66,'在线 C',weight='bold')
        for spine in axis.spines.values():spine.set_visible(False)
    fig.suptitle('三机碰杆配对 · 蓝底为 5 m/s 主试验\n圆点表示全队无接触完赛，叉形旁标首碰门杆')
    fig.savefig(out/'01_配对碰杆与完赛.png',dpi=175);plt.close(fig)
    examples=result['examples']
    if not examples:return
    fig,ax=plt.subplots(len(examples),1,figsize=(9.4,4.15*len(examples)),squeeze=False,layout='constrained')
    for axis,z in zip(ax.flat,examples):
        geom=z['geom']; w,b=(geom[k]*100 for k in ('width','bar'))
        for sign in (-1,1):
            axis.add_patch(Rectangle((-b/2,sign*w/2-b/2),b,b,color='#31373C',zorder=4))
        axis.axvline(0,color='#888888',lw=.8,ls=':')
        axis.axhline(0,color='#AAAAAA',lw=.8,ls=':')
        for k in 'AC':
            s=z['arms'][k]; coords=np.asarray([r['gate_cm'] for r in s['track']])
            axis.plot(coords[:,0],coords[:,1],color=colors[k],ls='-' if k=='A' else '--',
                      label=('固定 A' if k=='A' else '在线 C'))
            if s['adopt']:
                pts=np.asarray([r['gate_cm'] for r in s['adopt']])
                axis.scatter(pts[:,0],pts[:,1],color=colors[k],s=16,marker='o' if k=='A' else 's')
                if (r:=s['last_before_gate']):
                    p=r['gate_cm']
                    axis.annotate(f"{k} 门前末次 #{r['tag']} / 模型 {r['model']}",p[:2],
                                  xytext=(-8,25 if k=='A' else -28),textcoords='offset points',ha='right',fontsize=9,color=colors[k],
                                  arrowprops=dict(arrowstyle='-',color=colors[k],linewidth=.7))
            i=int(np.argmin(abs(coords[:,0])))
            state=s['track'][i]; r=rotation(state['q']); frame=np.asarray(geom['rotation'])
            corners=(np.array(list(product((-1,1),repeat=3)))*[49.0847,49.0847,14.6496])@(frame@r).T+coords[i]
            flat=corners[:,:2]
            axis.add_patch(Polygon(flat[ConvexHull(flat).vertices],closed=True,edgecolor=colors[k],facecolor='none',alpha=.55))
            if k in z['contact_xy']:
                p=z['contact_xy'][k]
                axis.scatter(p[0],p[1],marker='X',color=colors[k],s=75,zorder=6)
        axis.set_aspect('equal')
        axis.set(title=f"{LABELS[z['route']]} · 第 {z['pair']:02d} 对 · 机 {z['vehicle'][-1]} 第 {z['gate']} 门",
                 xlabel='距门面的纵向距离（厘米）',ylabel='横向位置（厘米）',xlim=(-305,145),ylim=(-140,140))
        axis.grid(alpha=.19);axis.legend(loc='upper left')
    note='深色小方块为左右门杆，叉形为引擎首碰位置' if any(x['contact_xy'] for x in examples) else '深色小方块为左右门杆，两组均无接触穿门'
    fig.suptitle('同一门坐标中的轨迹、机体投影与实际采用命令\n'+note)
    fig.savefig(out/'02_门前轨迹与实际采用.png',dpi=175);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    p.add_argument('--figures',action='store_true');p.add_argument('--inputs',action='store_true');a=p.parse_args()
    r=analyze(a.out)
    write_table(a.out,r)
    if a.figures:figures(a.out,r)
    if a.inputs:input_audit(a.out,r['trials'])
