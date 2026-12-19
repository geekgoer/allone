"""Freeze the 60-aircraft model-19 continuity experiment from the prior tables."""
import argparse
from pathlib import Path
from shutil import copyfile

from .frozen_schedule import open_schedule
from .fullroute_plan import write_json
from .gate3_timing import freeze
from .gate_rescue19 import PLUGIN
from .local53_fleet_plan import model_hashes
from .run_fullroute import read
from .run_single_period_contrast import digest


ROOT = Path('controller_architecture_study/results')
OLD = ROOT/'central_local53_fleet_20261218_001'
DEFAULT = ROOT/'central_60_continuity_20261219_001'
ORDER = {4:'EO LD LP ED EP LO',5:'LD ED EO LO LP EP',6:'ED LO LD EP EO LP',
         7:'LO EP ED LP LD EO',8:'EP LP LO EO ED LD'}
NEXT2_ORDER = {4:'LG EP LD EQ LP LQ AQ',5:'EP LP EQ LQ AQ LG LD',6:'LD LG LQ AQ EQ LP EP',
               7:'AQ LQ LG LP EP LD EQ',8:'EQ AQ LP LD LQ EP LG'}


def make(out, next2=False):
    (out/'analysis').mkdir(parents=True,exist_ok=True)
    old = read(OLD/'analysis/fleet_freeze.json')['rows']
    sources = {(r['block'],r['arm']):r for r in old if r['n']==60}
    binary = out/'runtime/fleet_board/arm_resources/ps_central_admission'
    profile = OLD/'runtime/seven_profile.json'
    elfs = model_hashes()
    assert PLUGIN.is_file()
    calibration=read(out/'replay/calibration.json') if next2 else None
    if next2:
        for block in NEXT2_ORDER:
            basis={}
            for arm in 'AL':
                pos=sources[block,arm]['slot']
                _,rows=open_schedule(OLD/f'fleet_{pos:02d}'/'gate3_freeze.json')
                basis[arm]=[(j['vehicle'],j['release_ms'],j['model']) for j in next(rows)['jobs']
                            if j['study_role']=='base']
            assert basis['L']==basis['A'] and len(basis['A'])==12533
    for stage, trials in (
        ('technical',[(4,'LQ'),(5,'EQ')] if next2 else [(5,'LD'),(4,'LP')]),
        ('formal',[(block,arm) for block,order in (NEXT2_ORDER if next2 else ORDER).items() for arm in order.split()]),
    ):
        manifest = []
        for number,(block,arm) in enumerate(trials,1):
            src = sources[block,arm[0]]
            original = OLD/f'fleet_{src["slot"]:02d}'
            old_freeze = original/'gate3_freeze.json'
            assert digest(old_freeze)==src['sha256']
            _,rows = open_schedule(old_freeze)
            row = next(rows)
            assert row['n']==60 and row['arm']==arm[0] and row['strict_admission']['feasible']
            assert row['case']['api_budget_us']==22140000 and all(j['model']==19 and not j['optional'] for j in row['jobs'])
            row['case']['fleet60_continuity']=arm[1]
            if next2:
                row['case']['fleet60_next2']={k:calibration[k] for k in
                    ('step_ns','infer_ns','ready_ns','slow_ready_ns','margin_ns')}
            row.update(id=f'{stage}_{number:02d}_{arm}',order=number,arm=arm,batch=stage)
            folder=out/stage/f'slot_{number:02d}'
            freeze(folder,[row],stage,0,profile_path=profile,binary_sha256=digest(binary),
                   model_elf_sha256=elfs,plugin_sha256=digest(PLUGIN),prior_table_sha256=digest(old_freeze),
                   policy_header_sha256=digest(Path(__file__).with_name('admission_next2.hpp' if next2 else 'continuity_dispatch.hpp')))
            copyfile(original/'sim_model16.json',folder/'sim_model16.json')
            _,frozen_rows=open_schedule(folder/'gate3_freeze.json')
            r=next(frozen_rows)
            assert r==row and r['admission']['feasible']
            manifest.append(dict(slot=number,id=row['id'],block=block,arm=arm,condition=row['condition'],
                                 n=60,planned=len(row['jobs']),previous=src['slot'],
                                 sha256=digest(folder/'gate3_freeze.json')))
        if stage=='formal':
            assert sum(r['planned'] for r in manifest)==(465283 if next2 else 402606)
            arms=('EP','EQ','AQ','LD','LP','LG','LQ') if next2 else ('EO','ED','EP','LO','LD','LP')
            for arm in arms:
                group=[r for r in manifest if r['arm']==arm]
                assert len(group)==5 and sum(r['planned'] for r in group)=={'A':62665,'E':67095,'L':67107}[arm[0]]
            assert all({r['arm'] for r in manifest if r['block']==block}==set(arms) for block in ORDER)
        campaign='next2' if next2 else 'continuity'
        write_json(out/f'analysis/{campaign}-{stage}_freeze.json',dict(rows=manifest,binary_sha256=digest(binary)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path,nargs='?',default=DEFAULT)
    p.add_argument('--next2',action='store_true')
    a=p.parse_args()
    make(a.out,a.next2)
