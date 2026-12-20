"""Evaluate independent physical opportunity and original-deadline gates."""
import argparse
import ast
import csv
from pathlib import Path

from .frozen_schedule import open_schedule
from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .model_segment_trials import estimated_cut
from .parallel48_fleet import ROOT
from .parallel48_segment_analysis import option, bounded_wait
from .run_fullroute import read


def evaluate(root,stage,dest):
    d=root/'segment'/stage; _,rows=open_schedule(d/'gate3_freeze.json')
    table=dest/f'{stage}_physical_steps.csv'
    evidence={}
    if table.is_file():
        with table.open(encoding='utf-8',newline='') as f:
            evidence={(r['trial'],int(r['tag'])):r for r in csv.DictReader(f)}
    profile=read(root/'runtime/seven_profile.json')['costs']
    cost={m:profile[str(m)]['service_us']+80 for m in (19,22)}
    rows_out=[]; block_hits={}
    for r in rows:
        path=d/r['id']/'result.json'
        if not path.is_file():
            rows_out.extend(dict(trial=r['id'],block=r['block'],missing=True) for _ in r['windows'])
            continue
        data=read(path)
        slots={(j['vehicle'],j['release_ms']):j for j in data['requests']}
        for w in r['windows']:
            long,short=(slots[tuple(w[k])] for k in ('long','short'))
            x=dict(trial=r['id'],block=r['block'],long=long['tag'],short=short['tag'],gap_ms=r['gap_ms'],phase_ms=r['phase_ms'],cut=r['cut'])
            suffix=[]
            for job in (long,short):
                ev=evidence.get((r['id'],job['tag']),{})
                suffix.extend(ast.literal_eval(ev.get('two_successors') or '[]'))
            a,_=long.get('dpu_segments',[{},{}]); ready=short.get('visible_ns',0); start=long.get('dpu_start_ns',0)
            x.update(front_started=bool(a.get('api_start_ns')),arrived_in_prefix=0<a.get('api_start_ns',0)<ready<=a.get('api_end_ns',0),
                     actual_yield=long.get('segment_peer')==short['tag'],two_each_on_time=len(suffix)==4 and all(j['status']=='adopted' for j in suffix))
            rows_out.append(x)
            if not x['arrived_in_prefix'] or not (long.get('cutoff_ns') and short.get('cutoff_ns')):continue
            spec=estimated_cut(r['cut']); release=(ready-start)/1000
            variants=option(release,cost[22],spec['front_us'],spec['resumed_us'],cost[19])
            insertion=variants.get('yield')
            if insertion is None:continue
            prediction=long.get('segment_probe',{}).get('predicted_ns')
            wait=bounded_wait(release,cost[22],cost[19],(prediction-start)/1000 if prediction else None)
            due=tuple((j['cutoff_ns']-start)/1000-6000 for j in (long,short))
            fits=lambda arm:all(end<limit for end,limit in zip(arm,due,strict=True))
            phase=evidence.get((r['id'],short['tag']),{})
            long_phase=evidence.get((r['id'],long['tag']),{})
            references=[v[1] for v in (variants['whole'],wait) if fits(v)]
            gain=min(references)-insertion[1] if references else None
            phase_ok=phase.get('trace_valid')==long_phase.get('trace_valid')=='True'
            edge=float(phase['queue_after_prior_us']) if phase.get('queue_after_prior_us') else None
            # This brackets a take opportunity, conditional on the device gain
            # surviving delivery. It does not prove different applied thrust.
            uncertainty=(data['clock_offset_ns'][1]-data['clock_offset_ns'][0])/1000
            nominal=bool(phase_ok and edge is not None and edge>0 and gain is not None and gain>edge)
            robust=bool(nominal and gain>edge+uncertainty)
            hard=not references and fits(insertion)
            x.update(original_whole_fits=fits(variants['whole']),predicted_wait_fits=fits(wait),
                     inserted_fits=fits(insertion),vs_best_reference_us=gain,queue_to_previous_take_us=edge,
                     measured_clock_width_us=uncertainty,conditional_cross=nominal,robust_cross=robust,hard=hard)
            if x['two_each_on_time'] and fits(insertion) and (hard or robust):block_hits.setdefault(r['block'],x)
    emit(dest/f'{stage}_opportunity_gate.csv',rows_out)
    write_json(dest/f'{stage}_release_gate.json',dict(qualified=len(block_hits)>=2,eligible_blocks=sorted(block_hits),
        settings=[dict(gap_ms=x['gap_ms'],phase_ms=x['phase_ms'],cut=x['cut']) for x in block_hits.values()],
        windows=len(rows_out),front_started=sum(bool(r.get('front_started')) for r in rows_out),
        in_prefix=sum(bool(r.get('arrived_in_prefix')) for r in rows_out),actual_yields=sum(bool(r.get('actual_yield')) for r in rows_out)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('segment-development','segment-phase'))
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--dest',type=Path);a=p.parse_args()
    evaluate(a.root,a.stage,a.dest or a.root/'analysis/trace')
