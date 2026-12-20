"""Freeze three-lane physical-adoption diagnostics on the private trace project."""
import argparse
from copy import deepcopy
from pathlib import Path
from shutil import copyfile

from .base19_trials import model_hashes
from .frozen_schedule import open_schedule
from .fullroute_plan import write_json
from .gate3_timing import freeze as freeze_layout
from .model_segment_trials import DEFAULT, releases, segment_rows
from .parallel48_fleet import ROOT
from .run_fullroute import read
from .run_single_period_contrast import digest


def sensitivity():
    freeze=DEFAULT/'model-holdout/gate3_freeze.json'
    _,rows=open_schedule(freeze)
    order=0
    for original in rows:
        b=original['block']
        if b not in (1,2):break
        vehicle='Drone2' if b==1 else 'Drone1'
        for steps in ((0,1,2) if b==1 else (2,1,0)):
            row=deepcopy(original); order+=1; c=row['case']
            jobs=releases(c,c['initial_phase_ms'],{})
            tag=next(k for k,j in enumerate(jobs,1) if j['vehicle']==vehicle and j['release_ms']==row['anchor'])
            c['parallel48_trace']=dict(enabled=True,delay_vehicle=vehicle,delay_tag=tag,steps=steps)
            row.update(id=f'delay_{b}_{steps}',arm=f'delay{steps}',order=order,jobs=jobs,
                       roles={v:'once19' for v in c['vehicles']},batch='delay',trace_target=vehicle,trace_tag=tag)
            yield row


def segment_development(root,phase_only=False):
    path=root/'segment/parallel48_segment_development.json'
    for r in read(path)['rows']:
        r['case']['parallel48_trace']={'enabled':True}
        if phase_only:
            r['id']=r['id'].replace('segment-development','segment-phase')
            r['case']['recovery']['segment_phase']={'physical_evidence':False}
        yield r


def freeze(root,stage,gate=None):
    segment=root/'segment'; path=segment/stage
    if (path/'gate3_freeze.json').exists():raise FileExistsError(path)
    if stage=='delay': rows=list(sensitivity())
    elif stage=='trace-control':
        row=next(sensitivity()); row['id']='trace_disabled_1_0'; row['case'].pop('parallel48_trace'); rows=[row]
    elif stage=='segment-holdout':
        witness=read(gate) if gate else {}
        if not witness.get('qualified') or len(witness.get('eligible_blocks',[]))<2:raise ValueError('holdout gate did not pass')
        choices=[(x['gap_ms'],x['phase_ms'],x['cut']) for x in witness['settings']]
        controls=((400,1,4),(600,2,5),(200,1,5))
        choices=(choices+[q for q in controls if q not in choices])[:3]
        rows=list(segment_rows('segment-holdout',choices))
        for r in rows:
            r['case']['parallel48_trace']={'enabled':True}
            if r['arm']=='yield':r['case']['recovery']['segment_phase']={'physical_evidence':False}
    else: rows=list(segment_development(root,stage=='segment-phase'))
    runtime=segment/'build_phase_verified' if stage in ('segment-phase','segment-holdout') else root/'runtime'
    binary=runtime/'arm_resources/ps_central_admission'
    plugin=segment/'Blocks_trace/Plugins/AirSim/Binaries/Win64/UE4Editor-AirSim.dll'
    plugin_hash=digest(plugin)
    assert plugin_hash==(segment/'trace_dll_sha256.txt').read_text().strip()
    freeze_layout(path,rows,stage,0,profile_path=root/'runtime/seven_profile.json',binary_sha256=digest(binary),
                  model_elf_sha256=model_hashes(),plugin_sha256=plugin_hash,plan_source_sha256=digest(Path(__file__)))
    assert len(rows)=={'delay':6,'trace-control':1,'segment-holdout':12}.get(stage,3) and all(r['admission']['feasible'] for r in rows)
    sim=read(DEFAULT/'model-holdout/sim_model16.json')
    for v,xyz in zip(rows[0]['case']['vehicles'],rows[0]['case']['offsets'],strict=True):
        sim['Vehicles'][v].update(zip('XYZ',xyz))
    write_json(path/'sim_model16.json',sim)
    rt=path/'runtime'; (rt/'arm_resources').mkdir(exist_ok=True)
    copyfile(binary,rt/'arm_resources/ps_central_admission')
    for f in ('board_binary.txt','goldens_board.json'):copyfile(runtime/f,rt/f)
    print(stage,len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=('delay','segment-development','segment-phase','trace-control','segment-holdout'))
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--gate',type=Path);a=p.parse_args();freeze(a.root,a.stage,a.gate)
