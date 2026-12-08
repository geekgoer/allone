"""Plot command adoption and one matched two-aircraft reversal from the frozen audit."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D


BLUE='#08678f'
ORANGE='#a54e0b'


def effect_summary(rows,field):
    data=[r[field] for r in rows if r.get(field) is not None]
    return dict(n=len(data),mean=mean(data) if data else None,median=median(data) if data else None,
                positive=sum(x>0 for x in data),negative=sum(x<0 for x in data))


def select_example(pairs):
    first=None
    for p in pairs:
        if not p.get('wind_ok'):
            continue
        keys={r['key'] for r in p['keys']}
        for m in sorted(p['mechanisms'],key=lambda m:float(m['favored'].split('@')[-1])):
            if m['winner_gain_ms'] is None or not all(v['on_time'] for a in ('edf','sigma') for v in m[a].values()):
                continue
            if first is None:
                first=(p,m)
            ends=m['favored_stages']
            start_gain=ends['release_input']+ends['device_wait']
            interval=m['interval_ms']
            if (m['favored'] in keys and start_gain>.10 and interval and interval[0]<=0<=interval[1] and
                    abs(m['winner_gain_ms'])<start_gain):
                return p,m
    return first


def summary(audit):
    trials=audit['trials']
    outcomes={}
    for name in trials:
        t=trials[name]
        if 'error' in t:
            outcomes[name]={'error':t['error']}
            continue
        outcomes[name]={k:t[k] for k in ('planned','on_time','dpu_us','budget_met','flight_complete','clock_consistent',
                        'team_bend_cm','minimum_gate','dispatch_overhead_ns','counts','choices','replayed_choices','added_updates','models','decision_us')}
        outcomes[name]['wind_error_ms']=t['wind']['max_error_ms']
        outcomes[name]['critical_planned']=len(t['critical'])
        outcomes[name]['critical_used']=sum(r['adopted_ms'] is not None for r in t['critical'].values())
        outcomes[name]['critical_on_time']=sum(r['on_time'] for r in t['critical'].values())
        outcomes[name]['per_plane']={v:{k:r[k] for k in ('worst_margin_cm','gates_clear','gates','contacts')} for v,r in t['per_plane'].items()}
    pair_rows=[]
    groups={}
    for cond in ('zero','gust'):
        pairs=[r for r in audit['pairs'] if r['condition']==cond and 'errors' not in r]
        groups[cond]=dict(adoption=effect_summary(pairs,'median_gain_ms'),directions=dict(sum(
                         (Counter(r['directions']) for r in pairs),Counter())),
                         clock_unresolved_medians=sum(bool(r['median_interval_ms'] and r['median_interval_ms'][0]<=0<=r['median_interval_ms'][1]) for r in pairs),
                         contests=sum(r['contested_keys'] for r in pairs),key_pairs=sum(len(r['keys']) for r in pairs),
                         **{k:effect_summary([p['flight'] for p in pairs],k) for k in ('margin_delta_cm','bend_delta_cm','dpu_delta_us')})
        by_pair=[]
        for r in pairs:
            e=trials[f"{r['block']:02d}_{r['condition']}_edf"]
            s=trials[f"{r['block']:02d}_{r['condition']}_sigma"]
            both=e['all_commands'].keys() & s['all_commands'].keys()
            comp={k:median([j['peer_effects'][k] for j in r['mechanisms'] if j['peer_effects'][k] is not None])
                  for k in ('wait_extra_ms','ready_to_adopt_extra_ms','sample_to_adopt_extra_ms')
                  if any(j['peer_effects'][k] is not None for j in r['mechanisms'])}
            by_pair.append(comp)
            pair_rows.append(dict({k:r[k] for k in ('block','condition','wind_ok','wind_gap_ms','median_gain_ms','median_interval_ms',
                                 'directions','contested_keys','flight')},n=len(r['keys']),matched_reversals=len(r['mechanisms']),peer=comp,
                                 after_edf_only=len(e['all_commands'].keys()-both),after_sigma_only=len(s['all_commands'].keys()-both),
                                 common_different_models=sum(e['all_commands'][k]['inferred_model']!=s['all_commands'][k]['inferred_model'] for k in both)))
        groups[cond]['peer']= {k:effect_summary(by_pair,k) for k in ('wait_extra_ms','ready_to_adopt_extra_ms','sample_to_adopt_extra_ms')}
    pair_rows.extend(r for r in audit['pairs'] if 'errors' in r)
    selection=select_example(audit['pairs'])
    return dict(trials=outcomes,summary=groups,pair_rows=pair_rows,
                example=dict(block=selection[0]['block'],condition=selection[0]['condition'],**selection[1]) if selection else None)


def pairs_plot(audit,out):
    fig,axes=plt.subplots(1,4,figsize=(13,4.6),layout='constrained',sharey=True)
    for p in audit['pairs']:
        y=p['block']+(-.11 if p['condition']=='zero' else .11)
        style=dict(marker='o',color=BLUE,markerfacecolor='white') if p['condition']=='zero' else dict(marker='D',color=ORANGE,markerfacecolor=ORANGE)
        for ax,value,m in zip(axes,[p.get('median_gain_ms')]+[p.get('flight',{}).get(k) for k in
                              ('margin_delta_cm','bend_delta_cm','dpu_delta_us')],(1,1,1,.001)):
            if value is None:
                ax.text(.02,y,'无数据',va='center',transform=ax.get_yaxis_transform(),fontsize=8)
                continue
            ax.plot(value*m,y,**style,markersize=6)
        if interval:=p.get('median_interval_ms'):
            axes[0].hlines(y,*interval,color=style['color'],lw=1.5)
    for ax,(title,xlabel) in zip(axes,(('关键命令采用提前 (ms)','正数表示 σ 先用'),('全队最紧净空 (cm)','正数表示 σ 余量更大'),
                   ('整弯等效横偏 (cm)','负数表示 σ 更贴线'),('全程 DPU 实耗 (ms)','负数表示 σ 少用时间'))):
        ax.axvline(0,color='#33414e',lw=.8)
        ax.grid(axis='x',color='#d9e0e6',lw=.7)
        ax.set(title=title,xlabel=xlabel,yticks=range(1,7),ylim=(6.45,.55))
    axes[0].set_ylabel('初态区组')
    axes[-1].legend(handles=[Line2D([],[],color=BLUE,marker='o',markerfacecolor='white',ls='',label='无风'),
                             Line2D([],[],color=ORANGE,marker='D',ls='',label='阵风')],loc='best')
    fig.suptitle('只换 DPU 派发顺序 · 采用提前与飞行结果',fontsize=16,weight='bold')
    fig.savefig(out,dpi=170)
    plt.close(fig)


def mechanism_plot(m,out):
    paths=[('EDF',m['edf'],BLUE),('σ',m['sigma'],ORANGE)]
    stages=('ready_ms','dpu_start_ms','dpu_done_ms','command_send_ms','received_ms','taken_ms','adopted_ms')
    symbols=('o','>','<','|','d','x','s')
    labels=('输入就绪','DPU 开始','DPU 结束','PS 发送','机侧收到','飞控取走','飞控采用')
    fig,axes=plt.subplots(2,1,figsize=(9,5.8),layout='constrained',sharex=True)
    origin=min(p[m['favored']]['release_ms'] for _,p,_ in paths)
    for ax,target,role in zip(axes,('favored','peer'),('σ 调到前面的任务','EDF 原先会先发的任务')):
        for y,(name,arm,color) in enumerate(paths):
            r=arm[m[target]]
            ts=[r[k]-origin for k in stages]
            ax.plot(ts,[y]*len(ts),color=color,alpha=.7)
            ax.axvline(r['release_ms']-origin,color='#c1cbd3',lw=.7)
            for t,s in zip(ts,symbols):
                ax.plot(t,y,marker=s,color=color,markersize=8,markerfacecolor='white' if s in ('o','>','<') else color)
            ax.annotate(f"#{r['tag']}，模型 {r['inferred_model']}",(ts[-1],y),xytext=(-3,10),
                        textcoords='offset points',ha='right',fontsize=8)
        ax.set(yticks=[0,1],yticklabels=['EDF','σ'],ylim=(-.4,1.6),title=f"{role}  {m[target]}")
        ax.grid(axis='x',color='#d9e0e6',lw=.7)
    axes[-1].set_xlabel(f'相对航程 {origin/1000:.3f} s 的记录时刻 (ms)')
    fig.legend(handles=[Line2D([],[],color='#394553',marker=s,ls='',label=l) for s,l in zip(symbols,labels)],
               loc='outside lower center',ncol=4,fontsize=9)
    fig.suptitle(f"区组 {m['block']} · {'阵风' if m['condition']=='gust' else '无风'} · 就绪集合及模型相同时的实际时序",
                 fontsize=14,weight='bold')
    fig.savefig(out,dpi=170)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('audit',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--summary',type=Path)
    a=p.parse_args()
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    data=json.loads(a.audit.read_text(encoding='utf-8'))
    compact=summary(data)
    a.out.mkdir(parents=True,exist_ok=True)
    pairs_plot(data,a.out/'关键采用与飞行配对.png')
    if compact['example'] is not None:
        mechanism_plot(compact['example'],a.out/'双机争用实际采用时间轴.png')
    if a.summary:
        a.summary.write_text(json.dumps(compact,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
