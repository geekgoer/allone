"""Export separate figures and tables for flight development and device replay."""
from argparse import ArgumentParser
from pathlib import Path

from .run_fullroute import read


def export(out,draw=False):
    dev=read(out/'development_audit.json')
    replay=read(out/'device/device_summary.json')
    table=['# 真板设备容量回放','',
           '| 路数 | 设备配置 | 估计需求 % | 真板 API 忙占 % | 请求 | 设备超期／拒绝 | 给下发留 6 ms 时的超期／拒绝 | 到达时另有推理 | 排队 P95 ms | 区间需求比 |',
           '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,r in replay.items():
        if 'misses' not in r:
            table.append(f"| {r['n']} | [{name}](device/{name}.jsonl) | — | — | {r['requests']} | — | — | — | — | — |")
            continue
        table.append(f"| {r['n']} | [{name}](device/{name}.jsonl) | {100*r['estimate_api_p50']:.1f} | "
                     f"{100*r['api_busy']:.1f} | {r['requests']} | {r['misses']} | {r['misses_with_delivery_reserve']} | "
                     f"{r['blocked']} | {r['wait95_us']/1000:.2f} | {r['demand_witness']['ratio']:.2f} |")
    (out/'容量逐场.md').write_text('\n'.join(table)+'\n',encoding='utf-8')
    if not draw:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    curves=[('base','16／180 ms','o'),('rate','16／90 ms','s'),('model','7／90 ms','^'),
            ('rotate_rate','弯段加频','d'),('rotate_model','弯段换模并加频','v')]
    for k,label,marker in curves:
        rows=sorted((r for r in replay.values() if r['kind']==k and r['phase']=='normal' and 'misses' in r),
                    key=lambda r:r['n'])
        x=[r['n'] for r in rows]
        axs[0].plot(x,[100*r['api_busy'] for r in rows],marker=marker,label=label)
        axs[1].plot(x,[100*r['misses']/r['requests'] for r in rows],marker=marker,label=label)
    for a in axs:a.set(xlabel='回放控制流数量',xticks=[12,24,32,48],ylim=(0,None));a.grid(alpha=.2)
    axs[0].set_ylabel('真板 DPU API 忙占（%）')
    axs[1].set_ylabel('设备超期或拒绝（%）')
    axs[0].legend(loc='upper left',fontsize=8)
    if replay.get('n12_rate_normal',{}).get('longest_no_service_after_ready',{}):
        rate=replay['n12_rate_normal']
        axs[1].annotate('首跑有约 2 秒无服务空档',xy=(12,100*rate['misses']/rate['requests']),
                        xytext=(15,33),arrowprops={'arrowstyle':'-','color':'#606060'},fontsize=8)
    fig.suptitle('正常错峰 · 真实输入在一块 DPU 上回放')
    for ext in ('png','pdf'):fig.savefig(out/f'01_真板设备容量.{ext}',dpi=180)
    plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
    technical=out/'technical_development_audit.json'
    extra=read(technical) if technical.exists() else None
    for i,(direction,label) in enumerate((('1','原向'),('-1','镜像'))):
        color=('#1f77b4','#d46a15')[i]
        for j,item in enumerate(('rate','model')):
            r=dev['pairs'][direction][item]
            pos=j+(-.075 if i==0 else .075)
            for ax,k in zip(axs,('turn_net_cm','bend_cm')):
                if r['valid']:ax.scatter(pos,r['delta'][k],label=label if j==0 else None,marker='os'[i],color=color)
                else:
                    ax.scatter(pos,.035,marker='x',color='gray',transform=ax.get_xaxis_transform())
                    if extra and extra['pairs'][direction][item]['valid']:
                        ax.scatter(pos,extra['pairs'][direction][item]['delta'][k],facecolors='none',
                                   edgecolors=color,marker='os'[i])
    for ax,y in zip(axs,('困难弯过门净空变化（cm）','整弯横偏变化（cm）')):
        ax.axhline(0,color='#777',ls='--',lw=.8);ax.grid(alpha=.2)
        ax.set(ylabel=y,xticks=[0,1],xticklabels=['16 加频至 90 ms','90 ms 从 16 换 7'])
        ax.margins(y=.15)
    axs[0].legend()
    fig.suptitle('单机开发试飞 · 叉号为首跑配对或评分缺失，空心为技术补充')
    for ext in ('png','pdf'):fig.savefig(out/f'02_单机升级收益.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);p.add_argument('--figures',action='store_true')
    a=p.parse_args();export(a.out,a.figures)
