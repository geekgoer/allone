"""Join real world steps with PS requests and engine rod callbacks."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .base19_segment import gate_times
from .frozen_schedule import open_schedule
from .fullroute_plan import write_json
from .gate_risk_audit import emit
from .parallel48_fleet import ROOT
from .parallel48_segment_trace import decode
from .gate_risk import gate_frame
from .run_fullroute import read, track_metrics


def poll_points(file,sensors,items,origin):
    # Use real poll times on the aircraft clock, including the polls with no command.
    by=defaultdict(dict); world={}; world_zero=None
    with file.open(encoding='utf-8') as stream:
        next(stream)
        for line in csv.DictReader(stream):
            f=int(line['frame']); kind=line['stage']
            if kind=='world_step':
                at=int(line['wall_ns']); world[f]=at
                if world_zero is None and at>=origin:world_zero=f
            if kind=='take_poll' and line['sensor'] in sensors:
                by[sensors[line['sensor']]][f]=int(line['sample_ns'])
    results={}
    for cmd in items:
        took=cmd.get('taken_frame'); queued=cmd.get('queued_ns')
        if took is None or queued is None:continue
        poll=by[cmd['vehicle']].get(took-1)
        results[cmd['id']]=dict(prior_take_ns=poll,queue_after_prior_us=(queued-poll)/1000 if poll else None,
                               first_integration_wall_ns=world.get(cmd.get('first_integration_frame')),
                               take_aligned=took-world_zero if world_zero is not None else None,
                               integrate_aligned=cmd['first_integration_frame']-world_zero if world_zero is not None and cmd['first_integration_frame'] is not None else None)
    return results


def audit(root,stage,dest):
    folder=root/'segment'/stage; _,specs=open_schedule(folder/'gate3_freeze.json')
    dest.mkdir(exist_ok=True,parents=True); trials=[]; commands=[]
    for row in specs:
        p=folder/row['id']; trace=p/'physical_trace.csv'
        meta=dict(trial=row['id'],condition=row.get('condition'),block=row['block'],arm=row['arm'],trace=trace.is_file())
        trials.append(meta)
        evidence=('config','result','start_clock','contact','tracks')
        if not all((p/f'{f}.json').is_file() for f in evidence):continue
        cfg,raw,clock,hit,tr=(read(p/f'{f}.json') for f in evidence); origin=clock['release_origin_ns']
        items={}; polls={}; meta.update(adopted=sum(j['status']=='adopted' for j in raw['requests']),
            planned=len(raw['requests']),api_us=raw['dpu_us'],
            contacts=len({e['vehicle'] for e in hit['events'] if e['object_name'].startswith('FullRoute_')}))
        times=[(j['adoption_upper_ns']-j['release_ns'])/1e6 for j in raw['requests'] if j.get('adoption_upper_ns')]
        meta['adoption_from_release_p99_ms']=float(np.percentile(times,99)) if times else None
        speed=[(s[-1]['sim_ns']-s[0]['sim_ns'])/(s[-1]['host_ns']-s[0]['host_ns']) for s in tr.values()
               if len(s)>1 and s[-1]['host_ns']>s[0]['host_ns']]
        meta['sim_wall_ratio']=float(np.median(speed)) if speed else None
        if trace.is_file():
            sensors=read(trace.with_suffix('.sensors.json'))
            decoded=decode(trace,sensors); assert decoded['origin_ns']==origin
            write_json(dest/f'{row["id"]}_decoded.json',decoded)
            items={c['id']:c for c in decoded['commands']}
            meta.update(valid=decoded['physical_comparison_allowed'],lost=decoded['lost'],frames=decoded['world_frames'],
                        median_wall_step_us=float(np.median(decoded['wall_step_us'])) if decoded['wall_step_us'] else None)
            polls=poll_points(trace,sensors,items.values(),origin)
        targets={tuple(w[k]) for w in row.get('windows',[]) for k in ('long','short')}
        wanted={row['trace_tag']} if stage in ('delay','trace-control') else {j['tag'] for j in raw['requests'] if
            (j['vehicle'],j['release_ms']) in targets}
        gt=gate_times(row['case'],tr,origin)
        by=defaultdict(list)
        for j in raw['requests']:by[j['vehicle']].append(j)
        for j in raw['requests']:
            if j['tag'] not in wanted:continue
            dest_job=items.get(j['wire_id'],{})
            if dest_job:assert dest_job['vehicle']==j['vehicle']
            v=j['vehicle']; i=row['case']['vehicles'].index(v)
            lane=[s for s in tr[v] if s['host_ns']>=origin]
            contacts=[e for e in hit['events'] if e['vehicle']==v and e['object_name'].startswith('FullRoute_')]
            rod=min(contacts,key=lambda e:e['sim_ns'],default={})
            crossing=gt[v].get('3'); before=None
            if rod:
                before=next((s for s in reversed(lane) if s['sim_ns']<=rod['sim_ns']),None)
            elif crossing is not None:
                before=next((s for s in reversed(lane) if s['host_ns']<=origin+crossing['relative_ns']),None)
            lateral=float(np.asarray(before['velocity']) @ gate_frame(row['case'],i,3)[2]) if before else None
            clearance=track_metrics(lane,row['case'],i,None)['margin_by_gate_m'][2]
            successors=[dict(tag=x['tag'],status=x['status'],adopt=x.get('adoption_upper_ns'))
                        for x in by[j['vehicle']] if x['release_ms']>j['release_ms']][:2]
            commands.append(dict(trial=row['id'],block=row['block'],arm=row['arm'],tag=j['tag'],wire=j['wire_id'],
                status=j['status'],vehicle=j['vehicle'],release_ms=j['release_ms'],model=j['model'],
                device_start_ns=j.get('dpu_start_ns'),input_visible_ns=j.get('visible_ns'),
                device_done_ns=j.get('dpu_done_ns'),send_ns=j.get('command_send_ns'),origin_ns=origin,
                cutoff_ns=j.get('cutoff_ns'),front=j.get('dpu_segments'),peer=j.get('segment_yield_check'),
                actual_yield=bool(j.get('segment_peer')),two_successors=successors,trace_valid=meta.get('valid'),
                gate3=crossing,third_cm=None if clearance is None else 100*clearance,
                before_gate_or_rod_lateral_mps=lateral,first_rod=rod.get('object_name'),first_rod_sim_ns=rod.get('sim_ns'),
                integration_provenance=dest_job.get('status'),
                **{k:v for k,v in dest_job.items() if k not in ('vehicle','status')},**polls.get(j['wire_id'],{})))
    emit(dest/f'{stage}_trials.csv',trials); emit(dest/f'{stage}_physical_steps.csv',commands)
    print(stage,len(trials),sum(bool(r.get('valid')) for r in trials),'valid traces',len(commands),'commands')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=('delay','segment-development','segment-phase','segment-holdout','trace-control'))
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--dest',type=Path)
    a=p.parse_args();audit(a.root,a.stage,a.dest or a.root/'analysis/trace')
