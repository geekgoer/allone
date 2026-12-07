"""Render board calibration, phase proxies, and replay rejection counts."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .run_fullroute import read


def plot(output):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    catalog=read(output/'model_catalog.json')
    rows=catalog['models']
    fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True,sharey=True,layout='constrained')
    phase_labels={'straight':'直段','entry':'入弯到弯顶','exit':'弯顶到出弯／门前'}
    for ax,(group,table) in zip(axes.flat,catalog['frontiers'].items()):
        for key,m in rows.items():
            cost=m['board_service_us']['p99']/1000
            score=m['fp32_phase']['development'][group]['mse']
            if score is None:
                continue
            eligible=int(key) in table['pareto']
            color='#D55E00' if eligible else '#0072B2'
            ax.scatter(cost,score,marker='^' if eligible else 'o',color=color,s=26)
            offsets={'1':(4,-8),'3':(4,5),'4':(-10,4),'7':(5,-6),'8':(-11,-8),'12':(4,6),
                     '13':(-12,-8),'14':(4,9),'15':(4,4),'16':(-10,-8),'17':(5,7),'18':(-1,9)}
            ax.annotate(key,(cost,score),xytext=offsets.get(key,(4,3)),textcoords='offset points',fontsize=8)
        p,growth=group.split('/')
        ax.set_title(f'{phase_labels[p]} · {"偏差扩大" if growth=="outward" else "其他"} '
                     f'({table["development_rows"]} 条)')
        ax.set(xscale='log',yscale='log',xlim=(.067,16))
    axes[1,0].set_ylabel('FP32 对教师的标准化 MSE')
    for ax in axes[-1]:
        ax.set_xlabel('真实板端服务时间 P99（ms）')
    fig.suptitle('开发样本的分阶段教师拟合 · 三角形为该阶段成本—误差前沿')
    fig.savefig(output/'phase_model_tradeoffs.png',dpi=170)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.8,4.7),layout='constrained')
    for key,m in rows.items():
        cost=m['board_run_api_us']['p99']/1000
        q=m['final480_teacher']['standardized_mse']
        ax.scatter(cost,q,color='#0072B2')
        ax.annotate(key,(cost,q),xytext=(4,5 if int(key)%2 else -10),textcoords='offset points',fontsize=9)
    ax.set(xscale='log',xlabel='DPU API 墙钟 P99（ms）',ylabel='INT8 对教师的标准化 MSE',
           title='锁定 final480 的真板结果 · 每档 480 条')
    fig.savefig(output/'board_model_tradeoffs.png',dpi=170)
    plt.close(fig)

    replay=read(output/'joint_replay.json')
    all_rows=[c for f in replay['fullroute'] for a in f.get('opportunities',[]) for c in a['candidates']]
    proposals=[c for c in all_rows if c['action']!='keep']
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    kinds=('T','c','sigma','T+c')
    labels=('改期','换模','换序','改期＋换模')
    totals=[sum(c['action']==k for c in proposals) for k in kinds]
    feasible=[sum(c['action']==k and c['planning_path_feasible'] for c in proposals) for k in kinds]
    x=np.arange(len(kinds))
    a.bar(x-.17,totals,.34,color='#0072B2',label='生成')
    a.bar(x+.17,feasible,.34,color='#D55E00',label='通过预约检查')
    a.set(xticks=x,xticklabels=labels,ylabel='候选数',title='同一批历史三机窗口')
    a.legend(frameon=False)
    tested=[c for c in proposals if c['local_full_equivalent'] is not None]
    observed=[sum(len(c['owners'])==i for c in tested) for i in (1,2,3)]
    b.bar((1,2,3),observed,color='#009E73',label='局部涉及机数')
    b.axhline(0,color='black',lw=.6)
    b.set(xticks=(1,2,3),xlabel='候选涉及飞机数',ylabel='有可核对预约的候选数',
          title=f'同候选复核 · {len(tested)} 个有完整提案')
    fig.savefig(output/'replay_candidates.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    plot(parser.parse_args().output)
