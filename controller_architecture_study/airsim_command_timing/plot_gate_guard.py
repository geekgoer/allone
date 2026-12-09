"""Plot audited contact geometry and applied command timing with no board."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot(out):
    data=json.loads((out/'development_summary.json').read_text(encoding='utf8'))
    geo=data['geometry_trace']
    if geo:
        fig,axes=plt.subplots(1,len(geo['examples']),figsize=(9,3.8),layout='constrained',squeeze=False)
        for ax,ex in zip(axes[0],geo['examples']):
            r=ex['trace']
            for y,label,line in [('old_cm','旧球半径估计','--'),('proxy_cm','姿态外包范围','-')]:
                ax.plot([p['t_ms']/1000 for p in r],[p[y] for p in r],line,label=label)
            if ex['first_hit_ms'] is not None:
                ax.axvline(ex['first_hit_ms']/1000,color='#a73d25',label='引擎首次触杆')
            ax.axhline(0,color='.45',lw=1)
            ax.set(title='实际碰杆的一场' if ex['first_hit_ms'] is not None else '无接触完赛的一场',
                   xlabel='航程时间（秒）',ylabel='按门杆估计的分离间隔（厘米）')
            ax.legend(fontsize=8)
        fig.savefig(out/'1_门杆接触与间隔.png',dpi=160)
        plt.close(fig)
    pairs=[p for p in data['paired'] if 'scheduled_and_adopted' in p and p['trial'].startswith('both_hit_')]
    if pairs:
        example=next((p for p in pairs if p['comparable'] and p['result'][1]['complete']),
                     next((p for p in pairs if p['comparable']),pairs[0]))
        fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained')
        keys=[('release_ms','发布','|'),('input_ready_ms','输入就绪','o'),('dpu_done_ms','推理结束','d'),
              ('adopted_ms','飞控采用','s'),('earliest_motion_ms','最早可能改变推力','x')]
        for i,events in enumerate(example['scheduled_and_adopted']):
            for j,((k,label,marker),color) in enumerate(zip(keys,['#17588c','#a56a11','#277c6b','#6848a5','#6d5940'])):
                x=[r[k]-example['start_ms'] for r in events if r[k] is not None]
                ax.scatter(x,[i*6+j]*len(x),marker=marker,color=color,label=label if i==0 else None,s=26)
            for row in events:
                if i and row['model'] not in (None,5) and row['adopted_ms'] is not None:
                    ax.annotate(f"模型 {row['model']}",(row['adopted_ms']-example['start_ms'],9),
                                xytext=(5,-13),textcoords='offset points',fontsize=8,color='#6848a5')
            endpoint=example['contact_ms'][i]
            if endpoint is not None:
                ax.scatter([endpoint-example['start_ms']],[i*6+4],marker='X',color='#a73d25',label='首次触杆' if i==0 else None)
        ax.set(xlabel='距窗口起点的时间（毫秒）',yticks=[2,8],yticklabels=['固定 F','局部改动'],
               title='正向阵风下的同起点配对' if example['comparable'] else '正向阵风下的配对（起点超差）')
        ax.legend(ncols=3,fontsize=8)
        ax.grid(axis='x',alpha=.25)
        fig.savefig(out/'2_命令采用与首次碰杆.png',dpi=160)
        plt.close(fig)
    stages=[p for p in data['paired'] if len(p['result'])==2 and not p['trial'].startswith('repeat_')]
    if stages:
        fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
        for i,p in enumerate(stages):
            for j,r in enumerate(p['result']):
                symbol,color= ('x','#a73d25') if r['contact'] is True else ('o','#187b67') if r['complete'] else ('s','#666666')
                ax.scatter(i+(.13 if j else -.13),j,marker=symbol,color=color,facecolors='none' if symbol=='s' else color)
            if not p['comparable']:
                ax.text(i,-.26,'超差',ha='center',fontsize=7)
        ax.scatter([],[],marker='x',color='#a73d25',label='碰杆')
        ax.scatter([],[],marker='o',color='#187b67',label='无接触完赛')
        ax.scatter([],[],marker='s',facecolors='none',edgecolors='#666666',label='其他失败或未知')
        labels=[p['trial'].replace('only_old_C_hit','仅旧C碰').replace('both_hit','原来都碰')
                .replace('both_clean','原来都过').replace('early','早').replace('late','晚')
                .replace('extra_1','补测一').replace('extra_2','补测二').replace('_advance','提前一条')
                .replace('_Tc','联合').replace('_T','加频').replace('_c','换模').replace('_',' ') for p in stages]
        ax.set(xticks=range(len(stages)),xticklabels=labels,
               yticks=[0,1],yticklabels=['固定 F','局部改动'],ylim=(-.43,1.38),title='开发配对的真实碰杆与完赛')
        ax.tick_params(axis='x',labelrotation=50)
        ax.legend(ncols=3,loc='upper center',fontsize=8)
        fig.savefig(out/'3_开发配对全队结果.png',dpi=160)
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    plot(args.out)
