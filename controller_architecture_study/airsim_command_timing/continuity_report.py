"""Produce an independent-access index and compact group, pair and trial tables."""
import argparse
import ast
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean


def load(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def value(row,key):
    return float(row[key]) if row.get(key) else None


def sha(path):
    h=sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda:src.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def emit(path,rows):
    if not rows:
        path.write_text('',encoding='utf-8')
        return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,keys)
        writer.writeheader()
        writer.writerows(rows)


FIELDS=('planned','on_time','long_gap','terminal','actual_long_gap','contact','clean','incomplete','unknown_physical',
        'clean_wind','clean_others','contact_wind','contact_others','api_us','ps_dpu_service_us',
        'protected_moves','protected_adopted','protected_refused','early_rejected','receipt_issues')


def main(out,next2=False):
    d=out/'analysis'
    rows=load(d/'formal_trials.csv')
    assert len(rows)==(35 if next2 else 30) and sum(int(r['planned']) for r in rows)==(465283 if next2 else 402606)
    complete=[r for r in rows if r.get('dispatches')]
    arms=[]
    variants=('EP','EQ','AQ','LD','LP','LG','LQ') if next2 else ('EO','ED','EP','LO','LD','LP')
    fields=FIELDS+('base_n','base_ok','extra_n','extra_ok','extra_adopted','enabled','extra_enabled','enabled_deadline_on_time',
                   'frequency_admitted','frequency_not_admitted','frequency_withdrawn_ready','base_consecutive_events',
                   'first_batch_other','q_checked','q_accepted') if next2 else FIELDS
    for arm in variants:
        for condition in ('all','wind-','calm'):
            subset=[r for r in rows if r['arm']==arm and (condition=='all' or r['wind']==condition)]
            matched=[r for r in subset if r.get('dispatches')]
            arms.append(dict(arm=arm,condition=condition,scheduled=len(subset),complete=len(matched),
                aircraft_planned=60*len(subset),aircraft_complete=60*len(matched),
                full_timing=sum(r['all_timing']=='True' for r in matched),
                full_clean=sum(int(r['clean'])==60 for r in matched),
                full_base_timing=sum(r.get('all_base_timing')=='True' for r in matched),
                unobserved_aircraft=60*(len(subset)-len(matched)),
                **{k:sum(float(r[k]) for r in matched if r.get(k)) for k in fields},
                planned_all=sum(int(r['planned']) for r in subset),
                avg_api_us=mean(float(r['api_us']) for r in matched) if matched else None))
    emit(d/'group_summary.csv',arms)
    pairs=load(d/'formal_pairs.csv')
    summaries=[]
    for ref,target in dict.fromkeys((r['reference'],r['candidate']) for r in pairs):
        for condition in ('all','wind-','calm'):
            usable=[r for r in pairs if r['reference']==ref and r['candidate']==target and
                    (condition=='all' or (r['block']=='5')==(condition=='calm')) and r['group']=='all']
            good=[r for r in usable if r.get('delta_clean')]
            counts=Counter()
            for r in good:
                counts.update(ast.literal_eval(r['outcome_counts']))
            sums={k:sum(value(r,k) or 0 for r in good) for k in ('delta_long_gap','delta_terminal','delta_clean',
                    'delta_contact','delta_incomplete','delta_api_us','delta_clean_wind','delta_clean_others')}
            summaries.append(dict(reference=ref,candidate=target,condition=condition,blocks=len(good),
                block_positions=len(usable),counts=dict(counts),equal_api=sum(r['equal_api']=='True' for r in good),
                **sums,**{k+'_mean':mean(v) if (v:=[value(r,k) for r in good if value(r,k) is not None]) else None
                            for k in ('delta_third_cm','delta_bend_cm')}))
    emit(d/'pair_summary.csv',summaries)
    # The strict rows of formal_pairs retain the fleet-wide resource and outcome
    # differences. Compute the restricted outcome differences from the matched
    # aircraft themselves, so the two denominators cannot be confused.
    strict_rows=load(d/'formal_pair_aircraft.csv')
    strict_summary=[]
    for ref,target in dict.fromkeys((r['reference'],r['candidate']) for r in strict_rows):
        for block in (4,5,6,7,8,'all'):
            subset=[r for r in strict_rows if r['reference']==ref and r['candidate']==target and
                    r['strict']=='True' and (block=='all' or int(r['block'])==block)]
            count=Counter(r['change'] for r in subset)
            differences={k:sum(int(r['candidate_result']==k)-int(r['reference_result']==k) for r in subset)
                         for k in ('clean','contact','incomplete','unknown')}
            gaps=sum(int(float(r['candidate_gap'])>250)-int(float(r['reference_gap'])>250)
                     for r in subset if r['candidate_gap'] and r['reference_gap'])
            strict_summary.append(dict(reference=ref,candidate=target,block=block,aircraft=len(subset),
                outcome_counts=dict(sorted(count.items())),delta_long_gap=gaps,
                **{'delta_'+k:v for k,v in differences.items()},
                **{k+'_mean':mean(v) if (v:=[value(r,k) for r in subset if value(r,k) is not None]) else None
                   for k in ('delta_third_cm','delta_bend_cm')}))
    emit(d/'strict_pair_summary.csv',strict_summary)
    header=['位置','区组','方案','风况','原始需求','按期采用','断更架次','碰杆','无接触完赛','未知','DPU 毫秒','保护前移']
    if next2:
        header+=['基础按期','额外获准后保留','额外按期','首批其他机终止断更']
    def show(r,k):
        return r.get(k) or '—'
    lines=['# 60 机正式首跑逐场表','',
           '每行代表一次独立启动。缺失留空标记。断更指仅计按期采用时存在超过 250 ms 的间隔。','',
           '| '+' | '.join(header)+' |','|'+'---|'*len(header)]
    for r in rows:
        vals=[show(r,k) for k in ('slot','block','arm','wind','planned','on_time','long_gap','contact','clean','unknown')]
        vals.extend((f"{float(r['api_us'])/1000:.2f}" if r.get('api_us') else '—',show(r,'protected_moves')))
        if next2:
            vals.extend(show(r,k) for k in ('base_ok','extra_enabled','extra_ok','first_batch_other'))
        lines.append('| '+' | '.join(vals)+' |')
    (d/'formal_trials.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    index=[]
    for folder in ('technical','formal','supplement','runtime'):
        for p in sorted((out/folder).rglob('*')):
            if p.is_file() and 'arm_resources' not in p.parts:
                index.append(dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    binary=out/'runtime/fleet_board/arm_resources/ps_central_admission'
    index.append(dict(path=binary.relative_to(out).as_posix(),bytes=binary.stat().st_size,sha256=sha(binary)))
    for p in sorted(d.glob('*_freeze.json')):
        index.append(dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    emit(d/'raw_sha256.csv',index)
    recomputed=d/'recomputed'
    if (recomputed/'formal_pairs.csv').exists():
        expected=sorted(d.glob('formal_*.csv'))+sorted((d/'per_trial').glob('formal_*.csv'))
        actual=[p for p in recomputed.rglob('formal_*.csv') if p.is_file()]
        assert {p.relative_to(d) for p in expected}=={p.relative_to(recomputed) for p in actual}
        checks=[]
        for p in expected:
            relative=p.relative_to(d)
            first,second=sha(p),sha(recomputed/relative)
            checks.append(dict(path=relative.as_posix(),original_sha256=first,recomputed_sha256=second,
                               identical=first==second))
        emit(d/'recompute_hashes.csv',checks)
        assert all(r['identical'] for r in checks), 'raw-data recomputation differs'
        print('independent output hashes matched',len(checks))
    print('complete logs',len(complete),'planned',len(rows),'indexed files',len(index))
    for r in arms:
        if r['condition']=='all':
            print(r)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--next2',action='store_true')
    a=p.parse_args()
    main(a.out,a.next2)
