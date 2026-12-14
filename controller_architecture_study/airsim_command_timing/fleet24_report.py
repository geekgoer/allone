"""Audit link flights and render the admission and replay timing evidence."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from .capacity_study import union
from .fullroute_plan import write_json
from .large_pool_equal_audit import observed
from .run_fullroute import read
from .speed_contact_audit import measure, paired


def flight(folder,case,row,profile,strict_adoption=True,*,window_ms=360):
    r=measure(folder,dict(row,arm=row['key'],route=row['id'],speed='5',initial_offsets=case['initial_offsets'],
              wind={'direction':0}),dict(routes={row['id']:{'5':{'case':case}}},costs=profile['costs']))
    if not r.get('branches'):return r
    r['actual_gates']=len(r['gate_points'])
    r['expected_gates']=sum(map(len,case['gate_times']))
    books=read(folder/'adoption_audit.json')
    raw=read(folder/'result.json')
    start=raw['server_origin_ns']; jobs=raw['requests']
    source={j['tag']:j for j in jobs}
    matched={}; unmatched=[]
    for v,book in books.items():
        matches=matched.setdefault(v,{})
        for e in book.get('events',[]):
            if not (e['accepted'] and e['adopted_ns']):continue
            j=source.get(e['id'],{})
            if (j.get('vehicle')==v and 'inferred_model' in j and 'cutoff_ns' in j and
                    e['previous']==j.get('sample_adopted_id') and e['expires_ns']==start+j['cutoff_ns'] and
                    e['received_ns']>=start+j['release_ns']):
                matches[e['id']]=e
            else:
                unmatched.append(dict(vehicle=v,event=e,raw_status=j.get('status'),
                                      logged_release_ms=j.get('release_ms')))
    if unmatched and strict_adoption:raise ValueError(f"Unmatched flight adoption in {row['id']}")
    r['unmatched_adoptions']=unmatched
    arrivals={tag:e for lane in matched.values() for tag,e in lane.items()}
    r['status_counts']=Counter(j['status'] for j in jobs)
    r['decisions']=Counter(j['joint_decision']['status'] for j in jobs if 'joint_decision' in j)
    r['model_counts']=Counter(j['inferred_model'] for j in jobs if j['tag'] in arrivals)
    r['flow']=observed(folder,case,r,window_ms,matched)
    r['raw237_by_aircraft']=Counter(j['vehicle'] for j in jobs if len(j.get('raw237',[]))==237)
    if r['flow']['adopted']!=len(arrivals) or r['flow']['unmatched']:
        raise ValueError(f"Unmatched flight adoption in {row['id']}")
    def timing(key,seq):
        x=list(seq)
        if x:r[key]=[float(np.percentile(x,95)),float(np.percentile(x,99)),float(max(x))]
    for name,a,b in (('input_ms','input_begin_ns','input_end_ns'),('queue_ms','ready_ns','dpu_start_ns'),
                     ('send_after_dpu_ms','dpu_done_ns','command_send_ns'),
                     ('command_ms','dpu_done_ns','receipt_ns')):
        timing(name,((j[b]-j[a])/1e6 for j in jobs if a in j and b in j))
    timing('adoption_after_dpu_ms',((arrivals[j['tag']]['adopted_ns']-start-j['dpu_done_ns'])/1e6
                                    for j in jobs if j['tag'] in arrivals and 'dpu_done_ns' in j))
    timing('receipt_after_adoption_ms',((start+j['receipt_ns']-arrivals[j['tag']]['adopted_ns'])/1e6
                                       for j in jobs if j['tag'] in arrivals and 'receipt_ns' in j))
    timing('decision_us',(j['joint_decision']['decision_us'] for j in jobs if 'joint_decision' in j))
    r['first_failed']=next((j for j in jobs if j['status'] not in ('adopted','unused_opportunity')),None)
    return r


def physical_window(root,runs,rows,model=7):
    m,c=(runs[k] for k in ('mixed_24','online_24'))
    if 'flow' not in m or 'flow' not in c:return None
    case=rows['mixed_24']['case']
    mx={j['vehicle']:[] for j in rows['mixed_24']['jobs']}
    cx={v:[] for v in mx}
    for label,by_v in (('mixed_24',mx),('online_24',cx)):
        for j in read(root/label/'result.json')['requests']:
            if 'dpu_api_start_ns' in j:by_v[j['vehicle']].append(j)
    def gate_net(x,v,g):
        return next((j['cm'] for j in x['gate_points'] if j['vehicle']==v and j['gate']==g),None)
    for v,(_,fixed) in zip(case['vehicles'],rows['mixed_24']['config']):
        if fixed==7:continue
        for g,w in c['flow']['gate_windows'][v].items():
            if not w['bend'] or not w.get('commands'):continue
            a=m['flow']['gate_windows'][v][g]
            if not a.get('commands'):continue
            high=[j for j in w['commands'] if j['model']==model]
            if model!=7:
                # Fallback illustration requires an added update and a model change.
                installed={j['tag'] for j in cx[v] if j.get('optional')}
                high=[j for j in high if j['id'] in installed]
                if w['adopted']<=a['adopted']:continue
            if not high:continue
            donors=[]
            for p,spans in zip(case['vehicles'],case['bends']):
                if p==v:continue
                def used(group,end):
                    dw=[(j['dpu_api_start_ns']/1000,j['dpu_api_end_ns']/1000) for j in group[p]
                        if not any(x<=j['position'][0]/5<y for x,y in spans)]
                    return union(dw,end*1000-360_000,end*1000) if dw else 0
                aa=used(mx,a['crossing_ms']);cc=used(cx,w['crossing_ms'])
                if aa>cc:
                    mn=[j['cm'] for j in m['gate_points'] if j['vehicle']==p]
                    cn=[j['cm'] for j in c['gate_points'] if j['vehicle']==p]
                    donors.append(dict(vehicle=p,M_us=aa,C_us=cc,saved_us=aa-cc,
                                       gates_M_C=[len(mn),len(cn)],
                                       min_net_M_C_cm=[min(mn,default=None),min(cn,default=None)]))
            if donors:
                example=dict(vehicle=v,gate=int(g),M_window=a,C_window=w,earliest_high=high[0],
                             net_M_C_cm=[gate_net(m,v,int(g)),gate_net(c,v,int(g))],
                             donors=sorted(donors,key=lambda j:-j['saved_us']),target_model=model)
                example['device_counterfactual']=restore_donor(mx,cx,example)
                example['calendar_reconstruction']=reconstruct_calendar(root,high[0]['id'])
                return example
    return None


def restore_donor(mixed,online,example):
    """Hold C releases and input readiness fixed and restore the donor's M schedule locally."""
    target=example['earliest_high']['id']
    receiver=example['vehicle']
    donor=example['donors'][0]['vehicle']
    donors={j['vehicle'] for j in example['donors']}
    end=example['C_window']['crossing_ms']*1000
    lo=end-360_000
    target_job=next(j for j in online[receiver] if j['tag']==target)
    if target_job['release_ns']/1000<lo:
        lo=target_job['release_ns']/1000
    def local(j):return lo<=j['release_ns']/1000<end
    jobs=[j for lane in online.values() for j in lane]
    committed=max((j['dpu_done_ns']/1000 for j in jobs if not local(j) and j['release_ns']/1000<lo),default=lo)
    unchanged=[j for j in jobs if local(j) and j['vehicle']!=donor]
    def run(group):
        now=committed
        for j in sorted(group,key=lambda j:(j['release_ns'],j['worker'],j['tag'])):
            begin=max(now,j['visible_ns']/1000)
            now=begin+(j['dpu_done_ns']-j['dpu_start_ns'])/1000
            if j['vehicle']==receiver and j['tag']==target:
                return dict(start_us=begin,finish_us=now,slack_with_6ms_us=j['cutoff_ns']/1000-6000-now)
        raise ValueError('target missing from device replay')
    original=run(unchanged+[j for j in online[donor] if local(j)])
    restored=run(unchanged+[j for j in mixed[donor] if local(j)])
    restored_all=run([j for j in jobs if local(j) and j['vehicle'] not in donors]+
                     [j for v in donors for j in mixed[v] if local(j)])
    return dict(source='measured flight service; device-only ordered replay, C peers unchanged',
                donor=donor,initial_available_us=committed,
                recorded_finish_us=target_job['dpu_done_ns']/1000,
                baseline=original,restored=restored,added_wait_us=restored['finish_us']-original['finish_us'],
                all_donors=sorted(donors),restored_all=restored_all,
                all_added_wait_us=restored_all['finish_us']-original['finish_us'])


def reconstruct_calendar(root,target):
    """Replay one accepted edit with independent full and stopping-point scans."""
    path=root/'online_24'
    log=read(path/'result.json')['requests']
    cfg=read(path/'config.json')
    costs=cfg['joint18']['costs']
    decisions=[(r['receipt_ns']+1000*r['joint_decision']['decision_us'],r)
               for r in log if r.get('joint_decision',{}).get('status')=='installed']
    selected_edit=next(((t,r) for t,r in decisions if r['joint_decision']['end_tag']==target or
                        (r['joint_decision']['calls']==2 and r['joint_decision']['mid_tag']==target)),None)
    if selected_edit is None:return None
    stamp,anchor=selected_edit
    selected=anchor['joint_decision']
    slots={i:(j['release_ms']*1000,j['model'],not j.get('optional')) for i,j in enumerate(cfg['jobs'],1)}
    def edit(r,rows):
        j=r['joint_decision']
        for tag in [j['end_tag'],*([j['mid_tag']] if j['calls']==2 else [])]:
            rows[tag]=(rows[tag][0],j['model'],True)
    for t,r in sorted(decisions,key=lambda x:x[0]):
        if t>=stamp:break
        edit(r,slots)
    pending={r['tag'] for r in log if r.get('dispatch_ns',2**63)>stamp}
    running=[r for r in log if r.get('dpu_start_ns',2**63)<=stamp<r.get('dpu_done_ns',-1)]
    finish=max([stamp/1000]+[r['dpu_start_ns']/1000+costs[str(r['model'])]['service_us']+80 for r in running])
    before=slots.copy()
    edit(anchor,slots)
    keys=[i for i in slots if i in pending and (before[i][2] or slots[i][2])]
    def scan(assignment):
        time=finish; marks={}
        for tag in keys:
            release,model,active=assignment[tag]
            if active:time=max(time,release+24000)+costs[str(model)]['service_us']+80
            marks[tag]=dict(finish_us=time,slack_us=release+30000-time,model=model,active=active)
        return marks
    old,new=scan(before),scan(slots)
    end=selected['end_tag']
    rejoin=next((i for i in keys if i>=end and new[i]['finish_us']<=old[i]['finish_us']),keys[-1])
    return dict(method='offline reconstruction using receipt plus logged decision duration; measured vs simulated times kept separate',
                observed_anchor=anchor['tag'],target=target,rejoin=rejoin,estimated_commit_us=stamp/1000,
                runtime_checked_indices=anchor.get('calendar_checked'),full_active_count=len(keys),
                min_full_slack_us=min(r['slack_us'] for r in new.values() if r['active']),
                local=[dict(tag=i,vehicle=log[i-1]['vehicle'],before=old[i],after=new[i]) for i in keys if i<=rejoin])


def audit(out):
    result={}
    for mode in ('link','link_verified'):
        root=out/mode
        profile=read(root/'profile/profile.json')
        f=read(root/'link_freeze.json'); rr={r['id']:r for r in f['rows']}
        runs={k:flight(root/k,v['case'],v,profile) for k,v in rr.items()}
        result[mode]=dict(runs=runs)
        if mode=='link_verified':
            m,c=(runs[k] for k in ('mixed_24','online_24'))
            companions={}
            for v in rr['mixed_24']['case']['vehicles']:
                own=[[g['cm'] for g in r.get('gate_points',[]) if g['vehicle']==v] for r in (m,c)]
                companions[v]=dict(gates_M_C=[len(x) for x in own],min_net_M_C_cm=[min(x,default=None) for x in own])
            result[mode].update(match=paired(m.get('initial',{}),c.get('initial',{}),24),
                                primary_window=physical_window(root,runs,rr),
                                window=physical_window(root,runs,rr,model=3),companions=companions)
    write_json(out/'flight_link_audit.json',result)
    fields=['# 联仿首跑','',
            '| 试次 | 按时采用 | 过门 | 实接触 | 最紧净空（cm） | 整弯横偏（cm） | DPU（ms） |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    def num(v):return '—' if v is None else f'{v:.3f}'
    for mode,group in result.items():
        for name,r in group['runs'].items():
            use=f"{r.get('on_time','—')}/{r.get('planned','—')}"
            gates=f"{r.get('actual_gates','—')}/{r.get('expected_gates','—')}"
            dpu=r.get('dpu_us')
            fields.append(f"| [{mode}/{name}]({mode}/{name}/) | {use} | {gates} | {r.get('contact')} | "
                          f"{num(r.get('min_cm'))} | {num(r.get('bend_cm'))} | {num(dpu/1000 if dpu is not None else None)} |")
    fields+=['','## 同一原向开发场景的 24 架飞机','',
             '| 飞机 | M 过门 | C 过门 | M 最紧净空（cm） | C 最紧净空（cm） | C−M（cm） |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for v,j in result['link_verified']['companions'].items():
        a,c=j['min_net_M_C_cm']; na,nc=j['gates_M_C']
        delta=c-a if a is not None and c is not None else None
        fields.append(f'| {v} | {na} | {nc} | {num(a)} | {num(c)} | {num(delta)} |')
    (out/'联仿逐场与逐机.md').write_text('\n'.join(fields)+'\n',encoding='utf-8')
    return result


def plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42})
    q=read(out/'replay_review.json')
    def save(fig,name):
        for ext in ('png','pdf'):fig.savefig(out/f'{name}.{ext}',dpi=180)
        plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for k,label,stroke in (('old','原成本','--'),('measured_service','实测单次服务',':'),
                           ('measured_service_and_dispatch','再计有任务等待时的间隔','-.'),('observed','原真板','-')):
        x=q['n24_model_normal'][k]
        axs[0].plot(np.array(x['times_us'])/1e6,x['queue'],ls=stroke,label=label)
    for k,label,stroke in (('inline1','即时写日志 1','-'),('inline2','即时写日志 2','--'),
                           ('buffered1','结束再落盘 1','-'),('buffered2','结束再落盘 2','--')):
        x=q['n24_model_normal_'+k]['observed']
        axs[1].plot(np.array(x['times_us'])/1e6,x['queue'],ls=stroke,label=label)
    for i,ax in enumerate(axs):
        ax.set(xlabel='距回放开始（秒）',ylabel='已就绪、尚未开始的请求数',
               title=('旧日志复算','独立真板复测')[i]);ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('同一张 24 路模型 7／90 ms 表的队列')
    save(fig,'01_设备队列预测与复测')

    row=read(out/'link/old_rejection_window.json')['24_online']
    win=row['window']; t0=win[0]['release_us']; fig,ax=plt.subplots(figsize=(10,5.3),layout='constrained')
    for i,j in enumerate(win):
        at=lambda k:(j[k]-t0)/1000
        ax.hlines(i,at('release_us'),at('command_due_us'),color='#a6abb2',lw=1)
        ax.barh(i,j['service_us']/1000,left=at('start_us'),height=.44,color='#306580')
        ax.scatter(at('device_due_us'),i,marker='|',color='#9C5026')
    ax.set(xlabel='距窗口首条发布（ms）',yticks=range(len(win)),
           yticklabels=[f"{j['vehicle']} #{j['tag']}" for j in win],
           title=f"旧规则累计 {row['old']['max_neighbor_service_us']/1000:.3f} ms 后拒绝；逐任务最小余量 {min(j['slack_us'] for j in win)/1000:.3f} ms")
    ax.grid(axis='x',alpha=.18);ax.invert_yaxis()
    save(fig,'02_预检拒绝窗口与逐条余量')

    path=out/'flight_link_audit.json'
    if not path.exists():return
    d=read(path)['link_verified'];example=d['primary_window'] or d['window']
    if not example:return
    fig,ax=plt.subplots(figsize=(9,3.5),layout='constrained')
    for i,k in enumerate(('M','C')):
        gate=example[k+'_window']
        end=gate['crossing_ms']
        for r in gate['commands']:
            ax.hlines(i,r['ready_ms']-end,r['adopt_ms']-end,color='#777',ls=':')
            ax.hlines(i,r['dpu_start_ms']-end,r['dpu_end_ms']-end,color='#306580',lw=5)
            ax.scatter(r['adopt_ms']-end,i,marker='D',color='#b65830')
            ax.annotate(f"#{r['id']} · {r['model']}",(r['adopt_ms']-end,i),xytext=(0,10),
                        textcoords='offset points',fontsize=8,ha='center')
    ax.axvline(0,color='#222')
    ax.set(xlabel='相对各场过门时刻（ms）',yticks=(0,1),yticklabels=('固定八架高档','现场调周期及模型'),
           ylim=(-.4,1.55),title=f"{example['vehicle']} 第 {example['gate']} 门的真实飞控采用 · 开发诊断")
    save(fig,'03_固定混配和在线采用')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);p.add_argument('--figures',action='store_true')
    a=p.parse_args()
    audit(a.out)
    if a.figures:plots(a.out)
