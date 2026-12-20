"""Recompute recorded 48-aircraft and trace flights and hash the original evidence."""
import argparse
from pathlib import Path

from .gate_risk_audit import emit
from .parallel48_audit import run as audit_fleet
from .parallel48_fleet import ROOT
from .parallel48_segment_gate import evaluate
from .parallel48_trace_audit import audit as audit_trace
from .run_single_period_contrast import digest


FLEET_STAGES=('technical','technical-retry','development','formal','supplement')
TRACE_STAGES=('delay','segment-development','segment-phase','segment-holdout','trace-control')


def hash_raw(root,dest,do_trace=True):
    roots=[*(root/'fleet48'/stage for stage in FLEET_STAGES),root/'model/model-development',root/'model/device_rotation']
    if do_trace:roots.extend(root/'segment'/stage for stage in TRACE_STAGES)
    manifest=[]
    for folder in roots:
        for path in sorted(folder.rglob('*')):
            if path.is_file() and 'arm_resources' not in path.parts:
                manifest.append(dict(path=path.relative_to(root).as_posix(),size=path.stat().st_size,sha256=digest(path)))
    emit(dest,manifest)
    print('Raw files checked:',len(manifest))


def run(root,out,do_trace=True):
    out.mkdir(parents=True,exist_ok=False)
    for stage in FLEET_STAGES:
        if not (root/'fleet48'/stage/'gate3_freeze.json').is_file():continue
        audit_fleet(root,stage,out/stage)
    if do_trace:
        for stage in TRACE_STAGES:
            if not (root/'segment'/stage/'gate3_freeze.json').is_file():continue
            audit_trace(root,stage,out/'trace')
            if stage in ('segment-development','segment-phase'):
                evaluate(root,stage,out/'trace')
    hash_raw(root,out/'raw_sha256.csv',do_trace)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--dest',type=Path,required=True);p.add_argument('--skip-trace',action='store_true')
    a=p.parse_args();run(a.root,a.dest,not a.skip_trace)
