"""Show the control screen and separate measured from estimated DPU load."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

from .fullroute_plan import write_json
from .run_single_period_contrast import digest


LABELS={'period16':'模型 16 · 180→90 ms','model22':'模型 19→22 · 90 ms','period19':'模型 19 · 106→53 ms'}
ROLES={'L':'全程低档','H':'全程高档','B':'仅难段高档'}
COLORS={'L':'#506780','H':'#a9472b','B':'#166a61'}


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def main(out):
    source=(out/'analysis/control_envelope.csv',out/'offline/load_estimates.csv',out/'offline/old_capacity_boundary.csv')
    flight,estimate,board=map(rows,source)
    estimates={(r['combination'],r['arm']):float(r['service_pct']) for r in estimate
               if r['N']=='45' and r['overlap']=='low'}
    measured={(r['N'],r['source']):100*int(r['device_miss'])/int(r['count']) for r in board if r['table']=='fast'}
    fig,axes=plt.subplots(1,3,figsize=(13,4.7),layout='constrained',gridspec_kw={'width_ratios':(1.45,1.35,1)})
    plt.rcParams['axes.unicode_minus']=False
    ax=axes[0]
    trials=list(dict.fromkeys(r['trial'] for r in flight))
    starts={row['trial']:row for row in flight}
    for i,trial in enumerate(trials):
        for r in (r for r in flight if r['trial']==trial):
            x=list(ROLES).index(r['arm'])
            finished=r.get('finished')=='True'; hit=bool(r.get('first_rod')); on_time=r.get('all_on_time')=='True'
            status='碰杆' if hit else '通过' if finished and on_time else '超期' if finished else '未知'
            marker='X' if hit else 'o' if finished and on_time else 's'
            ax.scatter(x,i,color=COLORS[r['arm']] if finished and not hit and on_time else '#333333',marker=marker,s=75)
            ax.text(x+.14,i,status,ha='left',va='center',fontsize=9)
    ax.set(yticks=range(len(trials)),yticklabels=[f"{i+1}  {LABELS[starts[t]['combo']]}\n{float(starts[t]['inner_width_m'])*100:.1f} cm · "
        +('原向' if starts[t]['direction']=='1' else '镜像') for i,t in enumerate(trials)],
        xticks=range(3),xticklabels=list(ROLES.values()),xlim=(-.15,2.6))
    ax.invert_yaxis(); ax.grid(axis='y',alpha=.18)
    ax.set_title('真实门杆 · 每行一次三机短测')
    ax=axes[1]
    for i,(combo,label) in enumerate(LABELS.items()):
        for j,(arm,key) in enumerate(zip(ROLES,('all_low','all_high','staged'))):
            ax.barh(i+(j-1)*.22,estimates[combo,key],height=.19,color=COLORS[arm],
                    label=ROLES[arm] if i==0 else None)
    ax.axvline(100,color='.3',ls='--',lw=1)
    ax.set(yticks=range(3),yticklabels=list(LABELS.values()),xlabel='设备服务需求（%）',xlim=(0,133))
    ax.invert_yaxis(); ax.set_title('离线估算 · 45 路 · 低重叠')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=3,fontsize=8,frameon=False)
    ax=axes[2]
    for k,n in enumerate(('44','45')):
        for j,tag in enumerate(('1','2')):
            ax.scatter(k+(.10 if j else -.10),measured[n,tag],s=52,color=('#16597d','#a9472b')[j],
                       marker=('o','s')[j])
    ax.set(xticks=[0,1],xticklabels=['44 路','45 路'],ylabel='请求超期比例（%）',ylim=(-4,100),xlim=(-.5,1.5))
    ax.set_title('历史真板回放 · 16／90 ms')
    ax.legend(handles=[Line2D([],[],linestyle='None',marker=m,color=c,label=f'独立输入 {i+1}')
               for i,(m,c) in enumerate(zip(('o','s'),('#16597d','#a9472b')))],loc='upper left',fontsize=8)
    ax.grid(axis='y',alpha=.2)
    fig.suptitle('六场低档均过门 · 历史 45 路高档回放出现持续超期',fontsize=15)
    dest=out/'figures'; dest.mkdir(exist_ok=True)
    for ext in ('png','pdf'):
        fig.savefig(dest/f'01_控制与容量筛查.{ext}',dpi=220)
    plt.close(fig)
    write_json(dest/'sources.json',dict(raw_tables={p.name:digest(p) for p in source},dpi=220,
        notes='Left: first-run flights. Center: deterministic whole-route demand estimate. Right: archived board device measurements.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    plt.rcParams.update({'font.family':FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(),
                         'axes.unicode_minus':False,'pdf.fonttype':42})
    main(p.parse_args().out)
