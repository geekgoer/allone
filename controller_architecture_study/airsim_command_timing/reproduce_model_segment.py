"""Recompute the campaign from frozen input files without board or AirSim."""
import argparse
from pathlib import Path

from .gate_risk_audit import emit
from .model_segment_audit import run as audit_flight
from .model_segment_decision import run as track_qualification
from .model_segment_replay import DEFAULT_HANDOFF, device_audit, quality
from .model_segment_trials import DEFAULT
from .run_fullroute import read
from .run_single_period_contrast import digest


STAGES=('model-development','model-holdout','segment-development')


def same_table_controls(root,dest):
    prior=root.parent/'central_45_base19_risk_segment_20261216_001/segment_design/formal/segment_audit.json'
    trials=read(prior)['repeats']
    items=[]
    for row in trials:
        for lane,delta in (('short','short_earlier'),('long','long_later')):
            v,t=row[lane]
            items.append(dict(block=row['block'],repeat=row['flight'],lane=lane,vehicle=v,release_ms=t,
                positive_means='earlier' if lane=='short' else 'later',source=str(prior),**row[delta]))
    emit(dest/'historical_same_table_control.csv',items)


def run(root,dest,handoff):
    dest.mkdir(parents=True,exist_ok=False)
    for stage in STAGES: audit_flight(root,stage,dest)
    track_qualification(root,dest)
    device_audit(root,dest)
    if handoff is not None: quality(root,handoff,dest)
    same_table_controls(root,dest)
    manifest=[]
    for name in (*STAGES,'device'):
        for path in sorted((root/name).rglob('*')):
            if path.is_file(): manifest.append(dict(file=path.relative_to(root).as_posix(),sha256=digest(path)))
    emit(dest/'raw_sha256.csv',manifest)
    checks=[]
    for path in sorted(dest.iterdir()):
        original=root/'analysis'/path.name
        if original.is_file(): checks.append(dict(file=path.name,sha256=digest(path),same=digest(path)==digest(original)))
    emit(dest/'recompute_hashes.csv',checks)
    print(f'{len(manifest)} raw files hashed, {sum(x["same"] for x in checks)}/{len(checks)} prior derived files match')
    assert all(x['same'] for x in checks),[x['file'] for x in checks if not x['same']]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=DEFAULT)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--handoff',type=Path,default=DEFAULT_HANDOFF)
    p.add_argument('--skip-package',action='store_true')
    a=p.parse_args()
    run(a.root,a.dest,None if a.skip_package else a.handoff)
