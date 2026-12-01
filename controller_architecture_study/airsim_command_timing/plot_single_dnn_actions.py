"""Plot paired clearance and DPU-time differences from a frozen action matrix."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


LABELS = {'straight_nominal':'直段 · 名义初态', 'straight_outward':'直段 · 向外偏',
          'entry_nominal':'入弯 · 名义初态', 'entry_outward':'入弯 · 向外偏',
          'exit_nominal':'出弯 · 名义初态', 'exit_outward':'出弯 · 向外偏'}
ARMS = {'period': ('缩短周期','#0072B2','o',-.14), 'model': ('更换模型','#B34D00','^',.14)}


def draw(data, path):
    with mpl.rc_context({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                         'pdf.fonttype':42,'font.size':10}):
        fig, (margin, cost) = plt.subplots(1,2,figsize=(10.4,4.2),sharey=True,
                                          layout='constrained',width_ratios=[1.25,1.])
        labels=[]
        for i, key in enumerate(LABELS):
            row=data[key]
            available=sum(p['clearance_gain_m'] is not None
                          for action in row['actions'].values() for p in action['pairs'])
            labels.append(f'{LABELS[key]}（{available}/6）')
            if row['threshold_m'] is not None:
                threshold=row['threshold_m']*100
                margin.fill_betweenx([i-.36,i+.36],-threshold,threshold,color='#E6E9ED',zorder=0)
            for arm,(label,color,marker,offset) in ARMS.items():
                for j,pair in enumerate(row['actions'][arm]['pairs']):
                    flags={'marker':marker,'edgecolors':color,'linewidths':1.25,
                           'facecolors':color if pair['matched'] and
                           not any(pair['contacts']) and all(pair['crossing']) else 'none',
                           's':35}
                    y=i+offset+(j-1)*.06
                    gain=pair['clearance_gain_m']
                    if gain is not None:
                        margin.scatter(100*gain,y,**flags)
                    a,b=pair['dpu_run_us']
                    if a and b:
                        cost.scatter((b-a)/1000,y,**flags)
        for axis in (margin,cost):
            axis.axvline(0,color='#454545',linestyle='--',linewidth=.85)
            axis.spines[['top','right']].set_visible(False)
            axis.grid(axis='x',color='#DFE5EA',linewidth=.6,alpha=.7)
            axis.set_axisbelow(True)
        margin.set(yticks=range(len(LABELS)),yticklabels=labels,
                   xlabel='穿门时净空变化（厘米，正值表示余量增加）',
                   title='实体门框几何净空')
        margin.invert_yaxis()
        cost.set(xlabel='DPU 调用内运行时间变化（毫秒）',title='全程推理开销')
        for label,color,marker,_ in ARMS.values():
            cost.scatter([],[],c=color,marker=marker,label=label,s=35)
        fig.legend(*cost.get_legend_handles_labels(),loc='outside lower center',frameon=False,ncol=2)
        fig.suptitle('同一初态下调整周期或模型\n每点一对，空心为不合格配对，括号为有净空差值的对数，灰带为比较门槛',
                     fontsize=13)
        for suffix in ('.png','.pdf'):
            target=path.with_suffix(suffix)
            if target.exists():
                raise FileExistsError(target)
            fig.savefig(target,dpi=280,facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary',type=Path)
    p.add_argument('output',type=Path)
    opts=p.parse_args()
    draw(json.loads(opts.summary.read_text(encoding='utf-8')),opts.output)
