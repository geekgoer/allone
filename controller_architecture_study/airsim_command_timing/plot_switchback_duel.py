"""Plot paired switchback scores and real controller timestamps."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .run_fullroute import read


def plot(out):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    if (out/'switch_summary.json').exists():
        rows=read(out/'switch_summary.json')['records']
        arms=['fixed5','fixed9','point','state']
        fig,axes=plt.subplots(1,3,figsize=(11.4,4.1),layout='constrained')
        for block in range(1,5):
            ys=[rows.get(f'{block:02d}_{a}',{}) for a in arms]
            for ax,values in zip(axes,([r.get('space',{}).get('equivalent_cm') for r in ys],
                                      [r.get('margin_cm') for r in ys],
                                      [r.get('switch',{}).get('release_ms')/1000
                                       if r.get('switch') else None for r in ys])):
                ax.plot(range(4),[v if v is not None else np.nan for v in values],'.-',label=f'区组 {block}')
                ax.set(xticks=range(4),xticklabels=['固定 5','固定 9','定点切回','状态切回'])
        for ax,title in zip(axes,('整弯等效横偏（厘米）','实门最小净空（厘米）','切回发布（秒）')):
            ax.set_ylabel(title)
        axes[0].legend(frameon=False,fontsize=8)
        fig.suptitle('单机切回对照 · 线连接同区组 · 缺轨迹不插值')
        fig.savefig(out/'switchback_scores.png',dpi=165)
        plt.close(fig)
    if (out/'duel_summary.json').exists():
        rows=read(out/'duel_summary.json')['results']
        complete=[(n,r) for n,r in rows.items() if n.endswith('_split') and r.get('live_arrival')=='during_prefix']
        if not complete:
            complete=[(n,r) for n,r in rows.items() if n.endswith('_split') and r.get('duel',{}).get('yielded')]
        if not complete:
            complete=[(n,r) for n,r in rows.items() if n.endswith('_split') and r.get('adopted_probe',{}).get('donor')]
        if not complete:
            return
        run=complete[0][0].split('_')[0]
        fig,axes=plt.subplots(3,1,figsize=(10,6.8),sharex=True,layout='constrained')
        for ax,arm,title in zip(axes,('whole','defer','split'),('整网派发','暂缓整网','段间让行策略')):
            r=rows.get(run+'_'+arm,{})
            for pos,(name,color) in enumerate((('donor','#D55E00'),('urgent','#0072B2'))):
                job=r.get('adopted_probe',{}).get(name)
                if not job:
                    continue
                j=job['row']
                zero=3760
                t=lambda k:j[k]/1e6-zero if j.get(k) is not None else None
                if t('dpu_start_ns') is not None:
                    s=t('dpu_start_ns')
                    f=t('dpu_done_ns')
                    if 'segments' in j:
                        h=j['segments']
                        ax.hlines(pos,s,h['prefix_end_ns']/1e6-zero,color=color,lw=4)
                        ax.hlines(pos,h['suffix_start_ns']/1e6-zero,f,color=color,lw=4)
                    else:
                        ax.hlines(pos,s,f,color=color,lw=4)
                ready=t('ready_ns')
                released=t('release_ns')
                uptake=job['upper_ms']
                if released is not None:
                    ax.scatter(released,pos,color=color,marker='|',s=45)
                if ready is not None:
                    ax.scatter(ready,pos,color=color,marker='o',s=24)
                if uptake is not None:
                    ax.scatter(uptake-zero,pos,color=color,marker='D',s=29)
                    ax.hlines(pos,uptake-zero-r['clock_width_ms'],uptake-zero,colors=color,linestyles=':',lw=1)
                if job['receipt'] is not None:
                    ax.scatter(job['receipt']/1e6-zero,pos,color=color,marker='x',s=29)
            ax.set(yticks=(0,1),yticklabels=('飞机 1','飞机 2'),ylim=(-.55,1.55),title=title)
        axes[-1].set_xlabel('距名义争用窗口的毫秒数')
        fig.suptitle(f'双机区组 {run} · 短竖线 发布 · 圆点 就绪 · 粗线 DPU · 菱形 采用上界 · 叉号 PS 确认')
        fig.savefig(out/'duel_timeline.png',dpi=165)
        plt.close(fig)
    for group,key,title in (('transfer','runs','三机开发'),('formal','trials','三机正式')):
        summary=out/(group+'_summary.json')
        if not summary.exists():
            continue
        rows=read(summary)[key]
        fig,axes=plt.subplots(1,3,figsize=(11,4),layout='constrained')
        n=list(rows)
        colors=[{'A':'#0072B2','B':'#D55E00','C':'#009E73'}[k[-1]] for k in n]
        for ax,key,label in zip(axes,('team_turn_cm','min_gate_margin_cm','dpu_us'),
                               ('全队六弯横偏（厘米）','最小实门净空（厘米）','DPU 实耗（毫秒）')):
            values=[rows[k].get(key) for k in n]
            ax.bar(n,[np.nan if v is None else v/(1000 if key=='dpu_us' else 1) for v in values],color=colors)
            ax.set_ylabel(label)
            if group=='formal':
                ax.tick_params(axis='x',labelrotation=65,labelsize=7)
        fig.suptitle(title+' · A 全程固定 · B 路线预排 · C 状态在线')
        fig.savefig(out/(group+'_scores.png'),dpi=165)
        plt.close(fig)
        if group=='formal':
            fig,axes=plt.subplots(1,3,figsize=(10.8,3.9),layout='constrained')
            pairs=read(summary)['pairs']
            for ax,label in zip(axes,('整弯改善（厘米）','最差单机的净空变化（厘米）','DPU 变化（毫秒）')):
                ax.axhline(0,c='#777777',lw=.8)
                ax.set(xlabel='预先冻结的区组',ylabel=label,xticks=range(1,7))
            axes[1].axhline(-1.30,c='#777777',ls=':',lw=1)
            for r in pairs:
                gate=r['gate_changes_cm'].values()
                values=(r['gain_cm'],min(gate) if None not in gate else None,
                        r['dpu_delta_us']/1000 if r['dpu_delta_us'] is not None else None)
                for ax,v in zip(axes,values):
                    if v is None:
                        continue
                    color='#0072B2' if r['against']=='A' else '#D55E00'
                    m='o' if r['against']=='A' else '^'
                    ax.scatter(r['block']+(-.12 if m=='o' else .12),v,marker=m,edgecolor=color,
                               facecolor=color if r['paired'] else 'white')
            fig.suptitle('现场 C 的逐区组变化 · 圆点对 A，三角对 B，空心为不合格配对')
            fig.savefig(out/'formal_pairs.png',dpi=165)
            plt.close(fig)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    plot(p.parse_args().out)
