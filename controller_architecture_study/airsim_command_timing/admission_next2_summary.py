"""Compact seven-arm report and measured actual successor outcomes."""
import argparse
import ast
from collections import Counter, defaultdict
from pathlib import Path

from .admission_next2_history import DEFAULT, load
from .continuity_audit import NEXT2_PAIRS
from .gate_risk_audit import emit


def successors(analysis):
    out=[]
    for path in sorted((analysis/'per_trial').glob('formal_*_dispatch_events.csv')):
        for row in load(path):
            if row['reason']!='1':
                continue
            for label in ('edf','displaced'):
                tag=int(row[label])
                if not tag or tag==int(row['selected']):
                    continue
                base=ast.literal_eval(row[f'{label}_after_base'])
                case=''.join(str(int(x['on_time']=='True')) for x in base) if len(base)==2 else 'unknown'
                out.append(dict(id=row['id'],arm=row['id'].split('_')[-1],role=label,tag=tag,
                    vehicle=row[f'{label}_vehicle'],target=row['selected'],target_outcome=row['selected_outcome'],
                    outcome=row[f'{label}_outcome'],case=case,successors=base,
                    has_long_gap=float(row[f'{label}_max_gap_ms'])>250))
    emit(analysis/'actual_successors.csv',out)
    counts=Counter((r['arm'],r['role'],r['case']) for r in out)
    emit(analysis/'actual_successor_summary.csv',[dict(arm=a,role=r,case=c,events=n)
         for (a,r,c),n in sorted(counts.items())])
    return out


def report(out):
    d=out/'analysis'
    groups=load(d/'group_summary.csv')
    trials=load(d/'formal_trials.csv')
    phases=load(d/'formal_aircraft.csv')
    pairs=load(d/'pair_summary.csv')
    donors=successors(d)
    group_lines=['# 60 机七种方案首跑汇总','',
       '每组计划五场。长断更指超过 250 ms 未获按期采用。基础率仍按原发布表判定。', '',
       '| 方案 | 完整／计划场次 | 全队无接触完赛 | 全队基础按期 | 全队原需求按期 | 无接触完赛架次 | 碰杆架次 | 未碰未完赛 | 未知 | 长断更 | 基础按期 | 额外保留／实际采用／原始 | 平均 DPU 秒 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in (r for r in groups if r['condition']=='all'):
        n,ok=int(float(r['base_n'])),int(float(r['base_ok']))
        basic=f'{ok:,}/{n:,}' if n else '—'
        extras=[int(float(r[x])) for x in ('extra_enabled','extra_adopted','extra_n')]
        u=f'{float(r["avg_api_us"])/1e6:.3f}' if r['avg_api_us'] else '—'
        unknown=int(float(r['unknown_physical']))+int(r['unobserved_aircraft'])
        group_lines.append('| '+' | '.join([r['arm'],f'{r["complete"]}/{r["scheduled"]}',r['full_clean'],
            r['full_base_timing'],r['full_timing'],*[str(int(float(r[k]))) for k in ('clean','contact','incomplete')],
            str(unknown),str(int(float(r['long_gap']))),
            basic,'／'.join(f'{x:,}' for x in extras),u])+' |')
    group_lines+=['','## 同区组配对','',
        '| 对照 | 风况 | 完整区组数 | 无接触完赛差 | 碰杆差 | 长断更差 | 第三门净空差（厘米） | 横偏差（厘米） | 完整配对 DPU 实耗差合计（秒） | 近等实耗对数 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a,b in NEXT2_PAIRS:
        for r in (r for r in pairs if r['reference']==a and r['candidate']==b):
            group_lines.append('| '+' | '.join([f'{a} → {b}',{'all':'全部','wind-':'反向风','calm':'无风'}[r['condition']],r['blocks'],
                *[str(int(float(r[k]))) for k in ('delta_clean','delta_contact','delta_long_gap')],
                *[f'{float(r[k]):+.2f}' if r[k] else '—' for k in ('delta_third_cm_mean','delta_bend_cm_mean')],
                f'{float(r["delta_api_us"])/1e6:+.3f}',r['equal_api']])+' |')
    terminal=Counter((p['arm'],p['terminal_phase'],p['first_batch_lane']) for p in phases if p['terminal_phase'])
    group_lines+=['','## 断更所在的时段','',
        '| 方案 | 第一批前 | 第一批机群 | 第一批期间其他机 | 其余时段 |',
        '|---|---:|---:|---:|---:|']
    for r in (r for r in groups if r['condition']=='all'):
        arm=r['arm']
        group_lines.append(f'| {arm} | {sum(terminal[arm,"before",k] for k in ("True","False"))} | '
                           f'{terminal[arm,"first_batch","True"]} | {terminal[arm,"first_batch","False"]} | '
                           f'{sum(terminal[arm,"later",k] for k in ("True","False"))} |')
    allocation=defaultdict(Counter)
    for p in phases:
        a=allocation[p['arm'],p['vehicle']]
        for field in ('extra_planned','extra_enabled','extra_on_time','gate3_lead_360_adopted'):
            if p[field]!='':
                a[field]+=int(p[field])
                a[field+'_observed']+=1
    emit(d/'allocation_by_vehicle.csv',[dict(arm=arm,vehicle=vehicle,**counts)
         for (arm,vehicle),counts in allocation.items()])
    (d/'seven_arm_summary.md').write_text('\n'.join(group_lines)+'\n',encoding='utf-8')
    print(f'{len(trials)} formal slots; {len(donors)} affected-role event rows')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',nargs='?',type=Path,default=DEFAULT)
    report(p.parse_args().out)
