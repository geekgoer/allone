"""Rebuild the two historical group-meeting comparisons and the overload trace."""
import argparse
import csv
from pathlib import Path
from statistics import mean, median

from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .run_fullroute import read


RESULTS = Path('controller_architecture_study/results')
CURRENT = RESULTS/'central_45_hetero_gatewidth_20261217_001'
PREVIOUS = RESULTS/'central_45_base19_risk_segment_20261216_001'
CAMPAIGNS = (
    ('12 月 15 日 · 16／172 ms', RESULTS/'central_45_online_admission_20261215_001', 'online_pairs.csv', 'A'),
    ('12 月 16 日 · 19／113 ms', PREVIOUS, 'pairs.csv', 'A19'),
)
WIND = {'calm':'无风', 'wind+':'正向阵风', 'wind-':'反向阵风'}


def summary():
    for title, root, pair_file, reference in CAMPAIGNS:
        with (root/'analysis/formal'/pair_file).open(encoding='utf-8-sig', newline='') as source:
            pairs = list(csv.DictReader(source))
        for wind, label in WIND.items():
            group = [p for p in pairs if (p['reference'],p['arm'],p['condition'])==(reference,'C',wind)]
            qualified = [p for p in group if p['comparable']=='True']
            assert len(group)==6 and qualified
            metrics = []
            paths = []
            for arm in (reference,'C'):
                raw = []
                for pair in group:
                    suffix = {'calm':'calm','wind+':'plus','wind-':'minus'}[wind]
                    run = root/'formal'/f"formal_{pair['block']}_{suffix}_{arm}"
                    m = read(run/'measurement.json') if (run/'measurement.json').is_file() else {}
                    if m.get('bar_events'):
                        native = read(run/'contact.json')['events']
                        assert all(event in native for event in m['bar_events']),run
                    if m.get('timing'):
                        assert m['on_time']==m['planned'],run
                    paths.append(str(run))
                    raw.append(m)
                metrics.append((sum(m.get('finished') is True for m in raw),
                                sum(bool(m.get('bar_events')) for m in raw),
                                sum(m.get('contact') is None for m in raw)))
            yield dict(batch=title, wind=label, n=len(group), paired=len(qualified),
                before_cm=mean(float(p['min_cm_before']) for p in qualified),
                after_cm=mean(float(p['min_cm_after']) for p in qualified),
                bend_cm_reduced=mean(-float(p['common_bend_cm']) for p in qualified),
                dpu_before_s=mean(float(p['dpu_us_before']) for p in qualified)/1e6,
                dpu_after_s=mean(float(p['dpu_us_after']) for p in qualified)/1e6,
                delta_dpu_pct=mean(100*(float(p['dpu_us_after'])/float(p['dpu_us_before'])-1) for p in qualified),
                finished_a=metrics[0][0],finished_c=metrics[1][0],bars_a=metrics[0][1],bars_c=metrics[1][1],
                unknown_a=metrics[0][2],unknown_c=metrics[1][2],paths=paths)


def pressure(out):
    start,end = 9_100_000_000,9_200_000_000
    rows,firsts = [],[]
    for run in ('formal_3_minus_T','formal_3_minus_C','formal_3_plus_C','formal_4_calm_C',
                'formal_6_minus_C','formal_6_plus_C'):
        folder=PREVIOUS/'formal'/run
        jobs=read(folder/'result.json')['requests']
        offered=[j for j in jobs if j['status'] not in
                 ('unused_opportunity','recovery_transferred','recovery_withdrawn')]
        in_window=[j for j in offered if start<=j['release_ns']<end]
        trace=[j['admission_transfer'] for j in jobs if 'admission_transfer' in j]
        intervals=[(x['lock_acquired_ns'],x['lock_acquired_ns']+x['lock_us']*1000) for x in trace]
        delays=[(j['dispatch_ns']-j['visible_ns'])/1e6 for j in in_window
                if 'visible_ns' in j and 'dispatch_ns' in j]
        rows.append(dict(run=run,window_ms=[start/1e6,end/1e6],requests=len(in_window),
            decisions=sum(start<=a<end for a,b in intervals),
            observed_locked_ms=sum(max(0,min(end,b)-max(start,a)) for a,b in intervals)/1e6,
            visible_to_dispatch_median_ms=median(delays) if delays else None,
            inferred_models=sorted({j['inferred_model'] for j in in_window if 'inferred_model' in j})))
        for vehicle in sorted({j['vehicle'] for j in offered}):
            lane=[j for j in offered if j['vehicle']==vehicle]
            for i,j in enumerate(lane):
                if j.get('recovery_role')!='base' or j['status']=='adopted':
                    continue
                next_base=next((s for s in lane[i+1:] if s.get('recovery_role')=='base'),{})
                after=next((s for s in lane[i+1:] if s['status']=='adopted'),{})
                firsts.append(dict(run=run,vehicle=vehicle,tag=j['tag'],release_ms=j['release_ms'],
                    status=j['status'],visible_ns=j.get('visible_ns'),dispatch_ns=j.get('dispatch_ns'),
                    cutoff_ns=j.get('cutoff_ns'),next_base_tag=next_base.get('tag'),next_base=next_base.get('status'),
                    following_adoption_ns=after.get('adoption_upper_ns'),
                    bars=[e['object_name'] for e in read(folder/'measurement.json').get('bar_events',[])
                          if e['vehicle']==vehicle]))
                break
    emit(out/'historical_pressure.csv',rows)
    emit(out/'historical_first_base_miss.csv',firsts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=CURRENT/'offline')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    records=list(summary())
    write_json(args.output/'historical_meeting_rows.json',records)
    pressure(args.output)
    for p in records:
        print(p['batch'],p['wind'],p['paired'],f"{p['before_cm']:.2f} -> {p['after_cm']:.2f}",
              f"{p['bend_cm_reduced']:+.2f}",f"{p['delta_dpu_pct']:+.2f}%",
              p['finished_a'],p['finished_c'],p['bars_a'],p['bars_c'])


if __name__=='__main__':
    main()
