"""Close the loop between reservations, measured adoption, and gate outcomes."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean, quantiles

from .fleet24_report import flight
from .fullroute_plan import write_json
from .large_pool_equal_audit import common_prefix
from .model16_flights import bucket, fixed_jobs
from .run_fullroute import read
from .run_single_period_contrast import digest
from .speed_contact_audit import paired


def measured(path):
    raw=read(path/'result.json')
    captures=read(path/'adoption_audit.json')
    adopted={e['id']:e for v in captures.values() for e in v['events'] if e['accepted'] and e['adopted_ns']}
    calls=[j for j in raw['requests'] if 'dpu_run_us' in j]
    origin=raw['server_origin_ns']
    for j in calls:
        recorded=adopted.get(j['tag'])
        if j['inferred_model']!=16:raise ValueError('unexpected runtime model')
        if recorded:
            if recorded['previous']!=j['sample_adopted_id'] or recorded['expires_ns']!=origin+j['cutoff_ns']:
                raise ValueError('flight revision mismatch')
            j['physical_adopted_ms']=(recorded['adopted_ns']-origin)/1e6
    ordered=sorted(calls,key=lambda j:j['dispatch_ns'])
    if any(a['tag']>=b['tag'] for a,b in zip(ordered,ordered[1:])):raise ValueError('reservation order changed')
    return raw['requests'],calls


def midpoint(j,phases):
    return (j['release_ms']-phases[j['vehicle']])%180==90


def gate_count(score,vehicle,body_cm):
    margins={g['gate'] for g in score['gate_points'] if g['vehicle']==vehicle and g['cm']>-body_cm}
    return sum(w['crossing_ms'] is not None and int(k) in margins
               for k,w in score['flow']['gate_windows'][vehicle].items())


def counterfactual(calls,extra,target):
    first=min(extra['release_ms'],target['release_ms'])
    begin=first*1000
    prefix=[j for j in calls if j['release_ms']<first]
    suffix=[j for j in calls if j['release_ms']>=first]
    seed=max((j['dpu_done_ns']/1000 for j in prefix),default=0.)
    def simulate(jobs):
        finish=max(seed,begin); record=None; late=[]
        for j in sorted(jobs,key=lambda j:(j['release_ms'],j['worker'])):
            t=max(finish,j['visible_ns']/1000)
            finish=t+(j['dpu_done_ns']-j['dpu_start_ns'])/1000
            slack=j['cutoff_ns']/1000-6000-finish
            key=[j['vehicle'],j['release_ms']]
            if slack<0:late.append(key)
            if j is target:record=dict(start_us=t,finish_us=finish,slack_us=slack,within_cutoff=slack>=0)
        return record,late
    original,original_late=simulate(suffix)
    restored,restored_late=simulate([*suffix,extra])
    if original is None or restored is None:raise ValueError('target absent from device counterfactual')
    return dict(available=True,baseline=original,with_donor=restored,
                delay_us=restored['finish_us']-original['finish_us'],
                reconstruction_error_us=original['finish_us']-target['dpu_done_ns']/1000,
                newly_late=[j for j in restored_late if j not in original_late])


def match_windows(mc,cc,c_mid,m,c,row):
    case=row['case']
    body=case['body_plus_margin_m']*100
    phases=dict(zip(case['vehicles'],case['initial_phase_ms']))
    bends=dict(zip(case['vehicles'],case['bends']))
    members=set(row['members'])
    donors={}
    for j in mc:
        v=j['vehicle']
        counterpart=c_mid.get((v,j['release_ms']))
        if (v in members and midpoint(j,phases) and counterpart and counterpart[0]=='unused_opportunity' and
                j.get('physical_adopted_ms') is not None and j['status']=='adopted' and
                not any(lo<=j['position'][0]/5<hi for lo,hi in bends[v])):
            donors.setdefault(bucket(j['release_ms']),[]).append(j)
    def clearance(score,v,gate=None):
        x=[g['cm'] for g in score['gate_points'] if g['vehicle']==v and (gate is None or gate==g['gate'])]
        return min(x,default=None)
    uses=[]
    for target in cc:
        v=target['vehicle']; tag=target['tag']; stamp=target.get('physical_adopted_ms')
        if v in members or target.get('rate_selection')!='installed' or stamp is None or target['status']!='adopted':
            continue
        if not any(lo<=target['position'][0]/5<hi for lo,hi in bends[v]):continue
        gates=c['flow']['gate_windows'][v]
        entry=next(((g,w) for g,w in gates.items() if w['bend'] and
                    any(x['id']==tag for x in w.get('commands',[]))),None)
        if not entry:continue
        gate,window=entry
        entries=[]
        for d in donors.get(bucket(target['release_ms']),[]):
            donor=d['vehicle']
            entries.append(dict(vehicle=donor,removed=d,min_clearance_cm=[clearance(m,donor),clearance(c,donor)],
                                gates=[gate_count(x,donor,body) for x in (m,c)],
                                saved_api_us=d['dpu_run_us'],
                                online_outcome=c_mid[donor,d['release_ms']][1],
                                counterfactual=counterfactual(cc,d,target)))
        uses.append(dict(receiver=v,gate=int(gate),command=target,donors=entries,
                         clearance_cm=[clearance(m,v,int(gate)),clearance(c,v,int(gate))],
                         M_window=m['flow']['gate_windows'][v][gate],C_window=window))
    return uses


def audit(out):
    result={}
    for folder in sorted(out.glob('flight*')):
        if not (folder/'design.json').exists():continue
        design=read(folder/'design.json')
        profile=read(folder/'profile/profile.json'); runs={}; raw={}; mids={}; groups={}
        formal=folder/'formal.json'
        if formal.exists():
            plan=read(formal)
            if plan['design_sha256']!=digest(folder/'design.json') or plan['runtime']!=read(folder/'runtime/flight_hashes.json'):
                raise ValueError('formal calendar or runtime changed')
        calibration=folder/'cost_calibration.json'
        adjusted=read(calibration)['rows'] if calibration.exists() else []
        supplement=folder/'technical_supplement.json'
        extra=[read(supplement)['row']] if supplement.exists() else []
        all_rows=design['flights']+adjusted+extra+(read(formal)['rows'] if formal.exists() else [])
        for row in all_rows:
            key=row['id'];p=folder/key;c=row['case']
            phases=dict(zip(c['vehicles'],c['initial_phase_ms']))
            score=flight(p,c,dict(row,jobs=fixed_jobs(row),budget_us=700*c['route_finish_ms']),profile)
            if score.get('flow'):
                rr,calls=measured(p); raw[key]=calls
                if row['key']=='C':
                    mids[key]={(j['vehicle'],j['release_ms']):(j['status'],j.get('rate_selection'))
                               for j in rr if j.get('optional')}
                if row['key']=='C' and read(p/'config.json')['joint18']['rate_quota']!=c['rate_quota']:
                    raise ValueError('flight used a different rate quota')
                keys=Counter((j.get('status'),row['key'] in ('M','C') and midpoint(j,phases)) for j in rr)
                lookup={j['tag']:j for j in rr}
                rate_groups=[j for j in rr if 'rate_group' in j]
                proposals=[j['rate_proposal'] for j in rr if 'rate_proposal' in j]
                price=profile['price_per_100us']
                cost=profile['costs']['16']['api_us']
                for p in proposals:
                    estimate=.75*(p['growth_mps']*.180/.08)**2-price*cost/100.
                    if abs(estimate-p['gain'])>1e-7:
                        raise ValueError('replayed proposal score differs')
                for own in rate_groups:
                    g=own['rate_group']
                    ordered=sorted(g['eligible'],key=lambda t:(-lookup[t]['rate_proposal']['gain'],lookup[t]['release_ms'],t))
                    frozen=c['rate_quota'].get(str(bucket(own['release_ms'])),0)
                    if ordered!=g['eligible'] or g['filled']>g['budget'] or g['budget']!=frozen or any(
                            lookup[t]['rate_proposal']['visible_ns']>g['frozen_ns'] for t in ordered):
                        raise ValueError('unreproducible rate decision')
                epoch_extra=Counter(j['release_ms']//180 for j in rr if row['key'] in ('M','C') and midpoint(j,phases)
                                    and j['status']=='adopted')
                score.update(extra_adopted=keys['adopted',True] if row['key'] in ('M','C') else None,
                             basic_adopted=keys['adopted',False],calls=len(calls),epoch_extra=epoch_extra,
                             decision_outcomes=Counter(j['rate_selection'] for j in rr if 'rate_selection' in j),
                             quota=sum(j['rate_group']['budget'] for j in rate_groups),
                             decision_p99_us=quantiles([j['rate_group']['elapsed_us'] for j in rate_groups],n=100)[98]
                             if len(rate_groups)>1 else None,
                             decision_max_us=max((j['rate_group']['elapsed_us'] for j in rate_groups),default=None),
                             formula_checks=len(proposals),
                             groups_with_choice=sum(len(j['rate_group']['eligible'])>1 and j['rate_group']['budget']>0
                                                    for j in rate_groups))
                if max(epoch_extra.values(),default=0)>design['k']:
                    raise ValueError('adopted extra updates exceed frozen epoch budget')
                score['actual_gates']=sum(gate_count(score,v,c['body_plus_margin_m']*100) for v in c['vehicles'])
            runs[key]=score
            stage=key.split('_',1)[0] if key.startswith(('calibrated_','supplement_')) else 'dev'
            g=row.get('block',f"{stage}_{row['direction']:+d}")
            groups.setdefault(g,{})[row['key']]=row
        for r in adjusted+extra:
            d=r['direction']
            group=r['id'].split('_',1)[0]
            groups[f"{group}_{d:+d}"]['C']=groups[f"dev_{d:+d}"]['C']
        pairs=[]
        for block,arms in groups.items():
            if not all(k in arms for k in 'MC'):continue
            mrow,crow=arms['M'],arms['C']
            maf,caf=[runs[arms[k]['id']] for k in 'MC']
            pair=paired(maf.get('initial',{}),caf.get('initial',{}),design['n'])
            both=maf.get('finished') and caf.get('finished')
            sources=all(x['id'] in raw for x in (mrow,crow))
            windows=match_windows(raw[mrow['id']],raw[crow['id']],mids[crow['id']],maf,caf,mrow) if sources else []
            delta={k:caf[k]-maf[k] if maf.get(k) is not None and caf.get(k) is not None else None
                   for k in ('actual_gates','dpu_us','min_cm','bend_cm')}
            ma,ca=({(t['vehicle'],t['bend']):t['equivalent_cm'] for t in s.get('turns',[])
                    if 'equivalent_cm' in t} for s in (maf,caf))
            common=sorted(ma.keys()&ca.keys())
            common_bends=dict(count=len(common),expected=sum(map(len,mrow['case']['score_spans_m'])),
                              change_cm=mean(ca[k]-ma[k] for k in common) if common else None)
            per_plane=[]
            for v in mrow['case']['vehicles']:
                values=[[j['cm'] for j in s.get('gate_points',[]) if j['vehicle']==v] for s in (maf,caf)]
                body=mrow['case']['body_plus_margin_m']*100
                per_plane.append(dict(vehicle=v,gates=[gate_count(s,v,body) if s.get('flow') else None for s in (maf,caf)],
                                      min_cm=[min(x,default=None) for x in values]))
            entry=dict(block=block,M=mrow['id'],C=crow['id'],match=pair,both_finished=both,
                       delta=delta,witness_windows=windows,per_plane=per_plane,common_bends=common_bends,
                       common_prefix=None if both or not sources else common_prefix(folder,
                                      [(mrow['id'],maf),(crow['id'],caf)]))
            if 'A' in arms:
                uniform=runs[arms['A']['id']]
                entry['uniform']=dict(id=arms['A']['id'],match=paired(uniform.get('initial',{}),
                        caf.get('initial',{}),design['n']),both_finished=uniform.get('finished') and caf.get('finished'),
                    delta={k:caf[k]-uniform[k] if caf.get(k) is not None and uniform.get(k) is not None else None for k in delta})
            pairs.append(entry)
        result[folder.name]=dict(n=design['n'],k=design['k'],members=design['members'],runs=runs,pairs=pairs,
                                 formal=any(isinstance(r['block'],int) for r in pairs))
    write_json(out/'flight_audit.json',result)
    def fmt(v,scale=1):
        return '—' if v is None else f'{v/scale:.3f}'
    sheet=['# 模型 16 联仿逐场','',
           '| 结果目录 / 试次 | 机数 | 过门 | 碰杆 | 按时采用 | 实际采用中点 | 净空（cm） | 横偏（cm） | DPU（ms） |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for folder,g in result.items():
        for name,r in g['runs'].items():
            gate=f"{r.get('actual_gates','—')}/{r.get('expected_gates',g['n']*4)}"
            adopted=f"{r.get('on_time','—')}/{r.get('planned','—')}"
            sheet.append(f"| [{folder}/{name}]({folder}/{name}/) | {g['n']} | {gate} | {r.get('contact')} | {adopted} | "
                         f"{r.get('extra_adopted','—')} | {fmt(r.get('min_cm'))} | {fmt(r.get('bend_cm'))} | {fmt(r.get('dpu_us'),1000)} |")
    sheet+=['','## 在线 C 相对固定 M 的逐对差值','',
             '| 结果目录 / 区组 | 起点配对 | 完成 | 门数差 | 净空差（cm） | 横偏差（cm） | 共同有效弯与横偏差（cm） | 实耗差（ms） | 弯前采用窗口 |',
             '| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |']
    for folder,g in result.items():
        for p in g['pairs']:
            d=p['delta']
            bend=p['common_bends']
            sheet.append(f"| {folder}/{p['block']} | {p['match']['pass_']} | {p['both_finished']} | "
                         f"{d['actual_gates']} | {fmt(d['min_cm'])} | {fmt(d['bend_cm'])} | "
                         f"{bend['count']}/{bend['expected']}，{fmt(bend['change_cm'])} | "
                         f"{fmt(d['dpu_us'],1000)} | {len(p['witness_windows'])} |")
    sheet+=['','## 在线 C 相对全队 156 ms 固定 A 的逐对差值','',
             '| 结果目录 / 区组 | 起点配对 | 完成 | 门数差 | 净空差（cm） | 横偏差（cm） | 实耗差（ms） |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for folder,g in result.items():
        for p in g['pairs']:
            if 'uniform' not in p:continue
            a=p['uniform'];d=a['delta']
            sheet.append(f"| {folder}/{p['block']} | {a['match']['pass_']} | {a['both_finished']} | "
                         f"{d['actual_gates']} | {fmt(d['min_cm'])} | {fmt(d['bend_cm'])} | {fmt(d['dpu_us'],1000)} |")
    (out/'逐场与逐对.md').write_text('\n'.join(sheet)+'\n',encoding='utf-8')
    with (out/'供受双方更新.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(('目录','区组','起点通过','接收机','门号','指令编号','接收发布时间_ms','输入就绪_ms',
                         'DPU开始_ms','DPU完成_ms','接收采用_ms','C过门_ms','接收门净空M_cm','接收门净空C_cm',
                         '直飞供方','供方原指令','供方发布时间_ms','供方原采用_ms','供方节省API_us',
                         '供方最紧M_cm','供方最紧C_cm','供方过门M','供方过门C','回放加回后延迟_us',
                         '回放加回后余量_us','回放加回后及时','回放新超期数'))
        for folder,g in result.items():
            for p in g['pairs']:
                for w in p['witness_windows']:
                    t=w['command']
                    keys=('ready_ns','dpu_start_ns','dpu_done_ns')
                    stem=[folder,p['block'],p['match']['pass_'],w['receiver'],w['gate'],t['tag'],t['release_ms'],
                          *(t[k]/1e6 for k in keys),t['physical_adopted_ms'],w['C_window']['crossing_ms'],
                          *w['clearance_cm']]
                    if not w['donors']:writer.writerow(stem)
                    for donor in w['donors']:
                        r=donor['removed']; cf=donor['counterfactual']
                        writer.writerow([*stem,donor['vehicle'],r['tag'],r['release_ms'],r['physical_adopted_ms'],
                                         donor['saved_api_us'],*donor['min_clearance_cm'],*donor['gates'],cf['delay_us'],
                                         cf['with_donor']['slack_us'],cf['with_donor']['within_cutoff'],len(cf['newly_late'])])
    return result


def first_example(data):
    options=[(name,g,p) for name,g in data.items() for p in g['pairs'] if p['witness_windows']]
    options.sort(key=lambda t:(not t[2]['match']['pass_'],not isinstance(t[2]['block'],int),-t[1]['n']))
    return next(((name,g,p,w) for name,g,p in options for w in p['witness_windows']
                 if w['donors'] and w['M_window']['crossing_ms'] is not None),None)


def freeze_restoration(out):
    import numpy as np

    root=out/'donor_board_replay'
    if (root/'replay_freeze.json').exists():return
    example=first_example(read(out/'flight_audit.json'))
    if not example:return
    folder,_,pair,w=example
    extra=w['donors'][0]['removed']; target=w['command']
    origin=min(extra['release_ms'],target['release_ms'])-240
    cutoff=max(extra['release_ms'],target['release_ms'])+240
    paths=[out/folder/pair[k]/'result.json' for k in ('M','C')]
    calls=[j for j in read(paths[1])['requests'] if 'dpu_run_us' in j and origin<=j['release_ms']<=cutoff]
    root.mkdir(exist_ok=True)
    plain=[(i,j) for i,j in enumerate(calls,1)]
    mixed=[*plain,(len(plain)+1,extra)]
    target_id=next(i for i,j in plain if j['tag']==target['tag'])
    with (root/'raw237.bin').open('wb') as f:
        np.asarray([len(mixed)],dtype='<u4').tofile(f)
        np.asarray([j['raw237'] for _,j in mixed],dtype='<f4').tofile(f)
    scenarios={}
    for name,group in (('kept_c_buffered1',plain),('restored_donor_buffered1',mixed)):
        group=sorted(group,key=lambda ij:(ij[1]['release_ms'],ij[1]['worker']))
        items=[dict(id=i,input=i-1,model=16,priority=j['worker'],vehicle=j['vehicle'],
                    release_us=(j['release_ms']-origin)*1000,ready_us=j['visible_ns']//1000-origin*1000,
                    device_due_us=j['cutoff_ns']//1000-origin*1000-6000) for i,j in group]
        spec=root/(name+'.json')
        write_json(spec,dict(jobs=items,edf=False))
        scenarios[name]=dict(sha256=digest(spec))
    for file in ('capacity_replay','SHA256SUMS.txt'):
        copyfile(out/'device_coarse_1'/file,root/file)
    write_json(root/'replay_freeze.json',dict(scenarios=scenarios,private_staging=True,target=target_id,
               donor=len(mixed),origin_ms=origin,pair=pair['block'],run_folder=folder,
               originals={str(p.relative_to(out)):digest(p) for p in paths},vectors_sha256=digest(root/'raw237.bin')))


def audit_restoration(out):
    root=out/'donor_board_replay'
    freeze=read(root/'replay_freeze.json')
    if digest(root/'raw237.bin')!=freeze['vectors_sha256']:raise ValueError('restoration vectors changed')
    if any(digest(out/name)!=expected for name,expected in freeze['originals'].items()):
        raise ValueError('restoration flight source changed')
    summary={}
    for name,meta in freeze['scenarios'].items():
        raw=root/(name+'.jsonl')
        src=raw.with_suffix('.json')
        if digest(src)!=meta['sha256']:raise ValueError('restoration order changed')
        jobs=read(src)['jobs']
        with raw.open(encoding='utf-8') as f:
            info=json.loads(next(f))
            rows=[json.loads(line) for line in f]
        if not info.get('buffered') or [r['id'] for r in rows]!=[j['id'] for j in jobs]:
            raise ValueError('wrong board replay journal')
        summary[name]=dict(rows=len(rows),late=[j['id'] for j,r in zip(jobs,rows)
            if r['outcome']!='completed' or r['end_us']>j['device_due_us']],
            target=next(dict(j,actual=r,slack_us=j['device_due_us']-r['end_us'])
                       for j,r in zip(jobs,rows) if j['id']==freeze['target']))
    write_json(root/'board_audit.json',summary)


def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42})
    def save(fig,name):
        fig.savefig(out/f'{name}.png',dpi=180)
        fig.savefig(out/f'{name}.pdf')
        plt.close(fig)
    raw=read(out/'capacity_audit.json')
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    marks={180:'o',90:'^'}
    for group,cases in raw.items():
        for i,a in enumerate(cases.values()):
            if a['period_ms']!=a['phase_ms']:continue
            n=a['n']+(0.13 if group.endswith('_2') else -.13)
            color={180:'#306580',90:'#9c5026'}[a['period_ms']]
            for ax,y in zip(axs,(a['api_busy']*100,100*a['misses']['device']/a['count'])):
                ax.scatter(n,y,marker=marks[a['period_ms']],color=color,s=29,
                           alpha=.65 if group.endswith('_2') else .95)
    for ax,ylab in zip(axs,('DPU API 忙占（%）','设备超期或拒绝（%）')):
        ax.set(xlabel='整航程回放的逻辑控制流数',ylabel=ylab); ax.grid(alpha=.25)
        selected=out/'selected_load.json'
        if selected.exists():
            n=json.loads(selected.read_text(encoding='utf-8-sig'))['size']
            ax.axvline(n,ls=':',lw=1,color='#727272')
            ax.set_xticks(sorted({24,32,40,n,48}))
        for p,color in ((180,'#306580'),(90,'#9c5026')):
            ax.scatter([],[],marker=marks[p],color=color,label=f'{p} ms')
        ax.legend()
    fig.suptitle('模型 16 整航程真板回放 · 按各自周期均匀错峰')
    save(fig,'01_整航程真板容量')
    data=read(out/'flight_audit.json')
    pairs=[p for g in data.values() for p in g['pairs']]
    formal=[p for p in pairs if isinstance(p['block'],int)]
    cases=formal or [p for p in pairs if p['delta']['dpu_us'] is not None]
    if cases:
        fig,axes=plt.subplots(1,3,figsize=(10,3.8),layout='constrained')
        for ax,k,label in zip(axes,('min_cm','bend_cm','dpu_us'),('最紧净空差（cm）','整弯横偏差（cm）','DPU 实耗差（ms）')):
            for i,pair in enumerate(cases):
                v=pair['delta'][k]
                incomplete=k=='dpu_us' and not pair['both_finished']
                if incomplete and pair['common_prefix']:
                    fixed,online=pair['common_prefix']['api_us_A_C']
                    ax.scatter(i,(online-fixed)/1000,marker='^',color='#9c5026')
                    continue
                if v is None:
                    ax.scatter(i,.05,marker='x',color='#555',transform=ax.get_xaxis_transform())
                elif pair['match']['pass_']:
                    ax.scatter(i,v/1000 if k=='dpu_us' else v,color='#306580')
                else:
                    ax.scatter(i,v/1000 if k=='dpu_us' else v,facecolors='none',edgecolors='#306580')
            ax.axhline(0,color='#666',lw=.9);ax.grid(alpha=.25);ax.set(xlabel='配对区组',ylabel=label)
            ax.set_xticks(range(len(cases)),[p['block'] for p in cases])
            if not formal:ax.tick_params(axis='x',labelrotation=25)
        fig.suptitle('在线轮换 C − 固定 M · 空心为起点超差，叉号为指标缺失，三角为共同前缀')
        save(fig,'02_逐对质量和实耗')
    example=first_example(data)
    if not example:return
    _,g,_,x=example
    donor=x['donors'][0]
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    for i,k in enumerate(('M','C')):
        w=x[k+'_window']; end=w['crossing_ms']
        for j in w.get('commands',[]):
            ax.hlines(i,j['ready_ms']-end,j['adopt_ms']-end,color='#999',ls=':')
            ax.hlines(i,j['dpu_start_ms']-end,j['dpu_end_ms']-end,color='#306580',lw=5)
            ax.scatter(j['adopt_ms']-end,i,marker='D',color='#9c5026')
            ax.annotate('#'+str(j['id']),(j['adopt_ms']-end,i),xytext=(0,6),textcoords='offset points',ha='center')
    d=donor['removed']; end=x['M_window']['crossing_ms']
    adopted=d['physical_adopted_ms']-end
    ax.hlines(2,d['ready_ns']/1e6-end,adopted,color='#999',ls=':')
    ax.hlines(2,d['dpu_start_ns']/1e6-end,d['dpu_done_ns']/1e6-end,color='#306580',lw=5)
    ax.scatter(adopted,2,color='#9c5026',marker='D')
    ax.annotate('#'+str(d['tag']),(adopted,2),xytext=(0,6),textcoords='offset points',ha='center')
    ax.plot([],[],':',color='#999',label='就绪到采用')
    ax.plot([],[],'-',color='#306580',lw=4,label='设备执行')
    ax.scatter([],[],color='#9c5026',marker='D',label='飞控采用')
    ax.legend(loc='lower right',ncols=3,frameon=False)
    ax.axvline(0,color='#242424')
    ax.set(xlabel='相对接收方过门（ms）',ylim=(-.45,2.45),yticks=(0,1,2),
           yticklabels=('接收机 M','接收机 C',f"{donor['vehicle']} 让出的更新在 M"),title=f"{g['n']} 机 · {x['receiver']} 第 {x['gate']} 门")
    save(fig,'03_供受双方更新窗口')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--figures',action='store_true',help='plot the saved capacity and flight audits')
    p.add_argument('--freeze-restoration',action='store_true')
    p.add_argument('--audit-restoration',action='store_true');a=p.parse_args()
    if a.audit_restoration:
        audit_restoration(a.out)
    elif a.freeze_restoration:
        freeze_restoration(a.out)
    elif a.figures:
        plot(a.out)
    else:
        audit(a.out)
