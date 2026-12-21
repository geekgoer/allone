"""Run custody and deterministic rechecks without an AirSim or DPU connection."""
import argparse
from pathlib import Path

from . import contact48_audit, contact48_dispatch, contact48_history
from .contact48_plan import OUT, fleet
from .gate_risk_audit import emit


def compare(out,dest,scopes):
    rows=[]
    for directory in scopes:
        for p in sorted((dest/directory).rglob('*')):
            if not p.is_file():continue
            source=out/p.relative_to(dest)
            sha=fleet.digest(p)
            rows.append(dict(path=p.relative_to(dest).as_posix(),sha256=sha,
                             matches=source.exists() and fleet.digest(source)==sha))
    emit(dest/'recheck_hashes.csv',rows)
    return rows


def run(out,dest,old=True):
    out=out.resolve()
    dest.mkdir(parents=True)
    scopes=[]
    if old:
        contact48_dispatch.run(out,dest/'audit_old')
        contact48_history.run(out,dest/'audit_old')
        scopes.append('audit_old')
    for stage in ('development','formal','recovery','phase_matched','phase_recovery'):
        if (out/stage/'gate3_freeze.json').exists():
            p='analysis/'+stage
            contact48_audit.run(out,stage,dest/p,formal_analysis=dest/'analysis/formal')
            scopes.append(p)
    matches=compare(out,dest,scopes)
    roots=('freeze','runtime','development','formal','recovery','phase_matched','phase_recovery')
    raw=[dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=fleet.digest(p))
        for root in roots for p in sorted((out/root).rglob('*')) if p.is_file()]
    emit(dest/'raw_manifest.csv',raw)
    print('Recomputed matches',sum(x['matches'] for x in matches),'/',len(matches),'raw inputs',len(raw),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--skip-old',action='store_true')
    a=p.parse_args()
    run(a.out,a.dest,not a.skip_old)
